"""Runner: build a run from its config, restore its weights, train it.

Assembly (config -> components) lives in assembly.py and shape loading in
data.py; this module only wires the result to the callbacks and the training
orchestrator.
"""

import torch

from src.resnet_lddmm.learning.callbacks.checkpointing import CheckpointWriter
from src.resnet_lddmm.learning.callbacks.validation import ValidationRunner
from src.resnet_lddmm.learning.trainers.E3_end2end import TrainingOrchestrator
from src.resnet_lddmm.resnet_flow.assembly import build
from src.resnet_lddmm.resnet_flow.callbacks import (
    DiagnosticsCallback, EncoderGraphLogger, GradientLogger, LossLogger,
    NetworkStructureInspector, PoseLogger, PoseShapeExporter, RequiresGradMonitor,
    TrajectoryExporter, VerboseCallback,
)
from src.resnet_lddmm.resnet_flow.checkpoint import checkpoint_step, load_checkpoint, resolve_checkpoint
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg


def restore_from(cfg, stepper):
    """cfg.init -> the named checkpoint loaded into ``stepper``.

    The read half of CheckpointWriter, and the training-side counterpart to what
    apply does with a finished run. Lives in the composition root rather than in
    a callback because the step it returns has to reach ``orchestrator.run``,
    which a callback -- fired from inside that call -- cannot do.

    Args:
        cfg: ExperimentCfg; a None or absent ``init`` means train from scratch
        stepper: the built Registration

    Returns:
        The step to number this run from: the checkpoint's when
        ``continue_step_count`` is set, else 0.

    Raises:
        FileNotFoundError: if nothing matches cfg.init.checkpoint
        ValueError: if the file is not a checkpoint of this pipeline, or lacks a
            part the config asked for
        RuntimeError: from load_state_dict, if the config no longer describes the
            checkpoint's architecture
    """
    init = getattr(cfg, "init", None)
    if init is None:
        return 0

    ref = resolve_checkpoint(init.checkpoint, step=init.step)
    state = load_checkpoint(ref)

    # Named parts the file does not carry, reported together. Skipping them
    # silently would leave the run initialised from LESS than the config says --
    # the one failure mode a partial restore has to be loud about, since a flow
    # that quietly stayed random still trains and still converges to something.
    parts = init.parts
    if parts is None:
        # Everything the file carries: older checkpoints and deterministic runs
        # have no noise, controls or sampler part.
        parts = tuple(p for p in type(init).PARTS if p in state)
    missing = [p for p in parts if p not in state]
    if missing:
        raise ValueError(
            f"{ref.path} has no {', '.join(missing)} to restore; it holds "
            f"{sorted(k for k in state if k != 'path')}. Adjust init.parts."
        )

    stepper.load_state_dict({p: state[p] for p in parts})

    written_at = checkpoint_step(state)
    start_step = (written_at + 1) if (init.continue_step_count and written_at is not None) else 0
    print(f"[INIT] restored {', '.join(parts)} from {ref.path}"
          + (f" (step {written_at}); continuing from step {start_step}"
             if start_step else " (step counter starts at 0)"))
    return start_step


def run(cfg: ExperimentCfg, callbacks=None):
    """Load config, build stepper, run orchestrator.

    Args:
        cfg: ExperimentCfg instance
        callbacks: optional list of callbacks (default: VerboseCallback + TrajectoryExporter + DiagnosticsCallback)

    Returns:
        TrainingContext from orchestrator.run
    """
    if callbacks is None:
        # Default callbacks: verbose logging, trajectory export, diagnostics
        log_every = getattr(cfg.train, 'log_every', 50)
        save_every = getattr(cfg.train, 'save_every', 100)
        export_shapes = getattr(cfg.train, 'export_shapes', 0)
        export_strategy = getattr(cfg.train, 'export_strategy', 'sequential')
        freeze_flow_at_identity = getattr(cfg, 'freeze_flow_at_identity', False)
        # Seed rng for export strategy if seed is set
        export_rng = None
        if cfg.train.seed is not None:
            export_rng = torch.Generator(device="cpu")
            export_rng.manual_seed(cfg.train.seed)
        callbacks = [
            NetworkStructureInspector(),
            VerboseCallback(log_every=log_every, pose_only_mode=freeze_flow_at_identity),
            GradientLogger(every_n_steps=log_every),
            RequiresGradMonitor(every_n_steps=log_every),
            TrajectoryExporter(every_n_steps=save_every, export_shapes=export_shapes,
                             export_strategy=export_strategy, rng=export_rng),
            DiagnosticsCallback(every_n_steps=save_every),
            # The weights themselves, to output_dir/checkpoints. Everything else in
            # this list writes something DERIVED from the model -- geometry, metrics,
            # gradient stats -- none of which can reconstruct it, so without this a
            # finished run leaves nothing to evaluate or resume from. Saves
            # {step, flow, codes, optimizer} (the encoder rides along inside `codes`,
            # which is an nn.Module holding it), plus a final.pt on train end so the
            # last weights survive a run that doesn't stop on the cadence.
            CheckpointWriter(every_n_steps=save_every),
        ]

    stepper, loader, transform = build(cfg)

    # Weights, if the config names a checkpoint to start from. AFTER build (the
    # modules and optimizer have to exist to load into) and BEFORE the callback
    # list is finalised, so a bad init.checkpoint fails before any output is
    # written rather than a few steps in.
    start_step = restore_from(cfg, stepper)

    # Add EncoderGraphLogger if using encoder
    if cfg.code.kind == "encoder":
        graph_log_cadence = getattr(cfg.train, 'save_every', 100)
        callbacks.append(EncoderGraphLogger(every_n_steps=graph_log_cadence))

    # Add PoseLogger if using encoder pose
    if getattr(cfg, 'use_encoder_pose', False):
        pose_log_cadence = getattr(cfg.train, 'log_every', 50)
        augmentation_kind = cfg.augmentation.kind if hasattr(cfg, 'augmentation') else 'se3'
        callbacks.append(PoseLogger(every_n_steps=pose_log_cadence, augmentation_kind=augmentation_kind))
        # The pose as GEOMETRY rather than as a matrix: phi(T) before and after the
        # predicted pose, plus the sample it should land on. Shares save_every with the
        # trajectory export, since both write .vtp and are read the same way.
        callbacks.append(PoseShapeExporter(every_n_steps=save_every,
                                           export_shapes=export_shapes or 2))

    # train.val_every: the loss in eval mode, on the training batches. With noise and
    # noise.eval_policy "zero" that scores the drift alone, the one number a noisy
    # and a deterministic run share. Every callback sees it as on_validation_end.
    if cfg.train.val_every:
        callbacks.append(ValidationRunner(loader, every_n_steps=cfg.train.val_every))

    # The loss breakdown as JSON. LAST in the list on purpose: metrics is one dict
    # shared by every callback, so running last is what lets DiagnosticsCallback's
    # diag/* and the gradient stats land in the same record instead of a step late.
    # (re-read the cadence rather than reusing log_every: that name only exists on
    # the branch that builds the default list, not when callbacks were passed in)
    callbacks.append(LossLogger(every_n_steps=getattr(cfg.train, 'log_every', 50)))

    # Hand the frame transform to every exporter that wants one. This runs AFTER all
    # appends above: PoseShapeExporter is added conditionally further up, and assigning
    # before that left it with transform=None, silently exporting the normalised frame
    # under world/ as well.
    for cb in callbacks:
        if isinstance(cb, (TrajectoryExporter, PoseShapeExporter)):
            cb.transform = transform

    orchestrator = TrainingOrchestrator(
        stepper=stepper,
        dataloader=loader,
        callbacks=callbacks,
        log_dir=cfg.output_dir,
    )
    # train.steps is how many steps to RUN, so a resumed run takes that many more
    # rather than stopping the moment the counter passes it.
    return orchestrator.run(num_steps=cfg.train.steps, start_step=start_step)
