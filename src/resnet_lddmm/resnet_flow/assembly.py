"""Assembly: config -> components. The ONE place Registry.create is called.

config -> conditioning, field, noise, integrator -> flow -> shapes (data.py) ->
losses, code source, optimizer -> Registration stepper. runner.run drives what
this builds; apply calls build_flow and build_code_source to rebuild a trained
model.
"""

import dataclasses
import json
import os
import random

import numpy as np
import torch

from src.resnet_lddmm.learning.loader.loaders import CohortBatchLoader, OneBatchLoader
from src.resnet_lddmm.learning.losses.composer import LossComposer, LossTerm
from src.resnet_lddmm.learning.registry import Registry
from src.resnet_lddmm.resnet_flow import registrations  # side effect: registers all components
from src.resnet_lddmm.resnet_flow.codes import SELF_POSING_KINDS
from src.resnet_lddmm.resnet_flow.config import CENTERING_DOMAINS, ExperimentCfg
from src.resnet_lddmm.resnet_flow.data import load_cohort, load_pair, spatial_dim
from src.resnet_lddmm.resnet_flow.device import DeviceLoader, resolve_device
from src.resnet_lddmm.resnet_flow.losses.field_weights import resolve_point_weight_field
from src.resnet_lddmm.resnet_flow.flow import Flow
from src.resnet_lddmm.resnet_flow.io import export_shape
from src.resnet_lddmm.resnet_flow.landmarks import build_landmark_term_kwargs
from src.resnet_lddmm.resnet_flow.losses import BidirectionalMappingError, UnidirectionalMappingError
from src.resnet_lddmm.resnet_flow.noise_fields import PathSampler, entropy_nodes, make_kernel
from src.resnet_lddmm.resnet_flow.poses import TRANSLATING_KINDS
from src.resnet_lddmm.resnet_flow.registration.stepper import Registration

# Data terms taking the per-direction ChamferSideCfg config shape
# ({source_to_target: {...}, target_to_source: {...}} in data_kwargs) and owning
# their precision internally. Membership here decides three things, and a new
# member that misses any one of them fails SILENTLY rather than loudly:
#   * _add_field_weighted_chamfer resolves field_name/field_source at all
#     (missing -> pred_w/tgt_w stay None, the configured field never applies),
#   * build() forces the loss.sigma-derived composer weight to 1.0
#     (missing -> loss.sigma compounds with the per-direction base_sigmas),
#   * _reject_in_cohort refuses the term (missing -> fields silently ignored there).
FIELD_WEIGHTED_DATA_NAMES = ("field_weighted_chamfer",
                             "field_weighted_point2plane_chamfer")


def _encoder_layers_to_list_of_dicts(encoder_config):
    """Convert EncoderConfig.layers (dataclass objects) to list of dicts for Registry.create.

    EncoderConfig stores layers as EncoderLayerConfig dataclass instances;
    Registry.create(**kwargs) expects dicts to pass as kwargs to GroupEncoder.__init__.
    """
    return [
        {
            "in_irreps": layer.in_irreps,
            "target_irreps": layer.target_irreps,
            "spatial_sh_lmax": layer.spatial_sh_lmax,
            "interaction_sh_lmax": layer.interaction_sh_lmax,
        }
        for layer in encoder_config.layers
    ]


def _build_encoder_code_source(encoder_config, graph_spec, n_z):
    """Factory to instantiate EncoderCodes with graph builder and encoder.

    Creates a GraphBuilder and GroupEncoder from spec/config, then wraps
    in EncoderCodes for training. This is only called when code.kind == "encoder".

    Args:
        encoder_config: EncoderConfig instance (from spec.py)
        graph_spec: GraphSpec instance (from spec.py)
        n_z: latent dimension (int)

    Returns:
        EncoderCodes instance ready to use in training
    """
    if encoder_config is None:
        raise ValueError("encoder_config required for code.kind='encoder'")
    if graph_spec is None:
        raise ValueError("graph_spec required for code.kind='encoder'")

    # Create GraphBuilder
    graph_builder = Registry.create("graph_builder", "radius", spec=graph_spec)

    # Create GroupEncoder with layer specs from encoder_config
    layers_as_dicts = _encoder_layers_to_list_of_dicts(encoder_config)
    encoder = Registry.create(
        "encoder", "group_encoder",
        layers_cfg=layers_as_dicts,
        latent_dim=n_z,
        readout=encoder_config.readout,
        readout_heads=encoder_config.readout_heads,
        supernode_sh_lmax=encoder_config.supernode_sh_lmax,
        transformer_type=encoder_config.transformer_type,
        transformer_cfg=encoder_config.transformer_cfg,
        supernode_samples=encoder_config.supernode_samples,
        supernode_seed=encoder_config.supernode_seed,
        area_pool=encoder_config.area_pool,
        latent_mode=encoder_config.latent_mode,
        pose_mode=encoder_config.pose_mode,
        verbose=encoder_config.verbose,
    )

    # Create EncoderCodes wrapping both
    code_source = Registry.create(
        "code", "encoder",
        graph_builder=graph_builder,
        encoder=encoder,
        n_z=n_z,
    )

    return code_source


def seed_everything(seed):
    """Mirrors seeding: returns loader rng or None if seed is None."""
    if seed is None:
        return None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    key = torch.Generator(device="cpu")
    key.manual_seed(seed)
    return key


# Everything that only exists in 3D, as (is it configured?, why it cannot be 2D).
# Checked at build time so a 2D run fails on the config line, not on a shape error
# deep inside a rotation or a tensor product.
_THREE_D_ONLY = (
    (lambda cfg: cfg.field.kind.startswith("equivariant"),
     "field.kind={kind!r} is built on e3nn irreps, which are 3D vectors"),
    (lambda cfg: cfg.code.kind == "encoder",
     "code.kind='encoder' is an SO(3)-equivariant e3nn encoder"),
    (lambda cfg: cfg.code.pose.kind != "none" or getattr(cfg, "use_encoder_pose", False),
     "poses are SO(3)/SE(3) (code.pose / use_pose)"),
    (lambda cfg: cfg.augmentation.kind != "none",
     "augmentation.kind={aug!r} draws SO(3)/SE(3) elements"),
    (lambda cfg: cfg.loss.landmark_weight > 0,
     "landmark guidance reads Slicer fiducial CSVs (x, y, z) and 3D heatmap meshes"),
)


def _validate_dim(cfg):
    """Reject 3D-only components in a run whose cfg.dim is not 3."""
    dim = spatial_dim(cfg)
    if dim == 3:
        return
    for configured, why in _THREE_D_ONLY:
        if configured(cfg):
            reason = why.format(kind=cfg.field.kind, aug=cfg.augmentation.kind)
            raise ValueError(f"dim={dim}: {reason}, so it is only available with dim=3.")


def _validate_pose_config(cfg, use_pose):
    """Reject pose configurations that would be silent no-ops.

    Both directions are checked, because both fail QUIETLY otherwise:

      * a run that asks for a pose but names no source applies none -- the
        steppers duck-type on ``get_pose``, and a source without one simply
        returns (None, None). With the flow frozen that leaves no parameters at
        all, and the first backward raises about grad_fn instead of about config.
      * a pose source that is never applied trains six parameters that touch
        nothing, and the run looks like it is doing rigid alignment while the
        output is unchanged.

    Args:
        cfg: ExperimentCfg
        use_pose: the resolved use_pose / use_encoder_pose flag

    Raises:
        ValueError: naming the specific inconsistency
    """
    pose_kind = cfg.code.pose.kind
    self_posing = cfg.code.kind in SELF_POSING_KINDS

    if use_pose and pose_kind == "none" and not self_posing:
        raise ValueError(
            f"use_pose=true but code.kind={cfg.code.kind!r} supplies no pose and "
            f"code.pose.kind is 'none'. Add a pose source, e.g.\n"
            f"    code:\n      kind: {cfg.code.kind}\n      pose:\n"
            f"        kind: se3\n        max_angle_deg: 30\n        max_translation: 0.1\n"
            f"(or use code.kind='encoder', which predicts its own)."
        )

    if pose_kind != "none" and not use_pose:
        raise ValueError(
            f"code.pose.kind={pose_kind!r} builds a pose that nothing applies. "
            f"Set use_pose=true, or remove the pose block."
        )

    if pose_kind != "none" and self_posing:
        raise ValueError(
            f"code.kind={cfg.code.kind!r} predicts its own pose; a code.pose block "
            f"would be built and never read. Remove one of them."
        )

    # Pair only for now: one shared rotation is meaningless across a cohort, and
    # the per-shape indexing that would make it meaningful is not wired up.
    if pose_kind != "none" and cfg.train.mode == "cohort":
        raise ValueError(
            f"code.pose.kind={pose_kind!r} is implemented for train.mode='pair' only. "
            f"Cohort poses need one per shape, indexed by shape id."
        )


def set_default_dtype(cfg):
    """cfg.dtype -> the process-wide default dtype.

    Call BEFORE anything is constructed: nn.Module parameters take the default
    dtype at __init__, so setting this later would leave a float32 model reading
    float64 data. Process-wide, by PyTorch's design -- there is no per-model
    equivalent.
    """
    torch.set_default_dtype(getattr(torch, getattr(cfg, "dtype", "float32")))


def build_conditioning(cfg):
    """cfg.code -> the Conditioning module the field is built around, or None.

    Two orthogonal axes: position_aware (grid interpolation or broadcast?) and
    conditioning_method (concat or FiLM modulation?). An unconditioned run
    (code.kind == "none") has no conditioning at all -- including when that code
    source carries a pose, since a pose does not condition the field.
    """
    if cfg.code.kind == "none":
        return None
    dim = spatial_dim(cfg)
    if cfg.code.position_aware:
        return Registry.create(
            "conditioning", "position_aware",
            n_z=cfg.code.n_z,
            g=cfg.code.grid,
            channels=cfg.code.grid_channels,
            spatial_dim=dim,
        )
    # Broadcast-based conditioning (concat or FiLM). FiLM modulates the POSITION,
    # so its output is one feature per spatial axis.
    if cfg.code.conditioning_method == "film":
        return Registry.create("conditioning", "film", n_z=cfg.code.n_z, output_dim=dim)
    return Registry.create("conditioning", cfg.code.conditioning_method, n_z=cfg.code.n_z)


def build_field(cfg, conditioning):
    """cfg.field -> the VelocityField, dispatching on cfg.field.kind.

    Args:
        cfg: ExperimentCfg
        conditioning: Conditioning module or None, from build_conditioning

    Returns:
        VelocityField instance
    """
    if cfg.field.kind == "stationary":
        return Registry.create(
            "field", "stationary",
            activation=cfg.field.activation,
            conditioning=conditioning,
            spatial_dim=spatial_dim(cfg),
        )
    if cfg.field.kind == "equivariant_stationary":
        return Registry.create(
            "field", "equivariant_stationary",
            hidden_irreps=cfg.field.hidden_irreps,
            gate_hidden_dim=cfg.field.gate_hidden_dim,
            use_tensor_product_self=cfg.field.use_tensor_product_self,
            layers_cfg=cfg.field.layers,
            conditioning=conditioning
        )
    return Registry.create(
        "field", cfg.field.kind,
        num_blocks=cfg.field.num_steps,
        width=cfg.field.width,
        activation=cfg.field.activation,
        conditioning=conditioning,
        spatial_dim=spatial_dim(cfg),
    )


def build_noise(cfg):
    """cfg.noise -> the flow's NoiseField σ; NoNoise for kind "none".

    The grid covers the domain joint_normalize puts the shapes in (cfg.centering),
    in cfg.dim dimensions, plus the margin on every side.

    Args:
        cfg: ExperimentCfg

    Returns:
        NoiseField instance
    """
    noise_cfg = cfg.noise
    if noise_cfg.kind == "none":
        return Registry.create("noise", "none")
    noise = Registry.create(
        "noise", noise_cfg.kind,
        kernel=make_kernel(noise_cfg.kernel, noise_cfg.radius),
        spatial_dim=spatial_dim(cfg),
        spacing=noise_cfg.spacing,
        domain=CENTERING_DOMAINS[cfg.centering],
        margin=noise_cfg.grid_margin,
        amplitude=noise_cfg.amplitude,
        amplitudes=noise_cfg.amplitudes,
        learn=noise_cfg.learn,
        channels=noise_cfg.channels,
        seed=next((s for s in (noise_cfg.seed, cfg.train.seed) if s is not None), 0),
    )
    print(f"[noise] {noise_cfg.kind}: {noise.num_centres} centres, "
          f"J = {noise.channels} Brownian channels")
    return noise


def build_path_sampler(cfg):
    """cfg.noise -> the PathSampler training draws Brownian paths from; None without noise.

    Seeded with noise.seed, else train.seed, so a seeded run draws the same paths
    every time. Its generator is private: switching noise on leaves every other
    random draw of the run (initialisation, subsampling, batches) unchanged.

    Args:
        cfg: ExperimentCfg

    Returns:
        PathSampler, or None for noise.kind "none"
    """
    if cfg.noise.kind == "none":
        return None
    seed = cfg.noise.seed if cfg.noise.seed is not None else cfg.train.seed
    return PathSampler(seed, eval_policy=cfg.noise.eval_policy)


def build_integrator(cfg):
    """cfg.integrator -> the Integrator; Identity when the config freezes the flow.

    Args:
        cfg: ExperimentCfg

    Returns:
        Integrator instance
    """
    if getattr(cfg, "freeze_flow_at_identity", False):
        return Registry.create("integrator", "identity")
    return Registry.create("integrator", cfg.integrator.kind, **cfg.integrator.options)


def build_flow(cfg):
    """cfg -> the flow module, freshly initialised.

    The ONE definition of the deformation architecture, so that the module a
    checkpoint was written from is by construction the module its weights load
    back into: a state_dict mismatch can then only come from a changed config,
    never from two copies of this branch drifting apart. Training calls it from
    build(); apply calls it to reconstruct the same model around a checkpoint.

    Args:
        cfg: ExperimentCfg

    Returns:
        Flow: drift field, noise field and integrator (Identity when the config
        freezes the flow)
    """
    return Flow(
        field=build_field(cfg, build_conditioning(cfg)),
        integrator=build_integrator(cfg),
        noise=build_noise(cfg),
        num_steps=cfg.field.num_steps,
        substeps=cfg.integrator.substeps,
        last_substeps=cfg.integrator.last_substeps,
    )


def build_pose_source(pose_cfg, num_shapes=1):
    """cfg.code.pose -> a PoseSource, or None when the run has no pose.

    Separate from the code source because the two are orthogonal: this is injected
    into whichever code source the config names, so `pose` and `code.kind` vary
    independently instead of multiplying into combined kinds.

    Args:
        pose_cfg: PoseCfg with .kind and its bounds
        num_shapes: rows in the pose table; 1 for pair mode

    Returns:
        PoseSource instance, or None for kind "none"
    """
    if pose_cfg.kind == "none":
        return None

    kwargs = {"num_shapes": num_shapes, "max_angle_deg": pose_cfg.max_angle_deg}
    if pose_cfg.kind in TRANSLATING_KINDS:
        kwargs["max_translation"] = pose_cfg.max_translation
    return Registry.create("pose", pose_cfg.kind, **kwargs)


def build_code_source(code_cfg, num_shapes=1, pose=None):
    """cfg.code -> the ShapeCode (none, auto_decoder or encoder).

    Args:
        code_cfg: CodeCfg instance with all settings
        num_shapes: rows in the code table; 1 in pair mode, the cohort size otherwise
        pose: optional PoseSource from build_pose_source, injected into the code
            source. The encoder predicts its own and takes none.

    Returns:
        ShapeCode instance ready to use in training
    """
    if code_cfg.kind == "encoder":
        return _build_encoder_code_source(
            code_cfg.encoder_config,
            code_cfg.graph_spec,
            code_cfg.n_z
        )
    if code_cfg.kind == "auto_decoder":
        return Registry.create("code", "auto_decoder", num_shapes=num_shapes,
                               n_z=code_cfg.n_z, pose=pose)
    return Registry.create("code", code_cfg.kind, pose=pose)


def build_mapping_error(cfg, num_vertices):
    """cfg.loss -> the mapping error, its subsample sized for ``num_vertices``.

    Args:
        cfg: ExperimentCfg
        num_vertices: vertex count of the (first) template-side shape

    Returns:
        BidirectionalMappingError or UnidirectionalMappingError
    """
    subsample_n = cfg.loss.resolve_subsample_count(num_vertices)
    subsample_n = subsample_n if subsample_n > 0 else None
    if cfg.loss.direction == "bidirectional":
        return BidirectionalMappingError(subsample_n=subsample_n)
    return UnidirectionalMappingError(subsample_n=subsample_n,
                                      pose_application=cfg.pose_application)


def _build_loss_terms(loss_cfg):
    """cfg.loss.terms -> (composer entries, {name: term module}).

    Zero-weight entries are dropped rather than computed and multiplied by zero,
    matching how isometry has always been skipped when disabled.

    Args:
        loss_cfg: LossCfg with a .terms list of {kind, weight, name, kwargs} dicts

    Returns:
        (list of LossTerm, dict mapping metric name -> instantiated term)

    Raises:
        ValueError: on a missing 'kind', or a name colliding with another term
    """
    specs = list(loss_cfg.terms)

    # First-class weights, configured like every other term (isometry_weight,
    # kinetic_weight, ...). Strictly > 0 to be built at all: at 0 the term is never
    # instantiated and its extra work never runs, rather than being computed and
    # multiplied by zero. A new gated term is one entry here.
    for prefix, kind in (("equivariant_deformation", "equivariant_deformation_loss"),
                         ("pose_supervision", "pose_supervision_loss"),
                         ("flow_rotation_penalty", "flow_rotation_penalty")):
        weight = float(getattr(loss_cfg, f"{prefix}_weight", 0.0) or 0.0)
        if weight > 0:
            specs.append({
                "kind": kind,
                "weight": weight,
                "kwargs": dict(getattr(loss_cfg, f"{prefix}_kwargs", None) or {}),
            })

    entries, modules = [], {}
    for spec in specs:
        if "kind" not in spec:
            raise ValueError(f"loss term needs a 'kind': {spec}")
        name = spec.get("name", spec["kind"])
        if name in modules:
            raise ValueError(
                f"duplicate loss term name {name!r}; give one of them an explicit "
                f"'name' so their metrics stay distinguishable"
            )
        weight = float(spec.get("weight", 1.0))
        if weight <= 0:
            continue
        # Registry.create raises with the list of valid names on an unknown kind.
        modules[name] = Registry.create("loss_term", spec["kind"], **spec.get("kwargs", {}))
        entries.append(LossTerm(name, weight=weight))
    return entries, modules


def _add_landmark_term(cfg, template_shape, transform, composer, loss_terms):
    """Resolve + attach the landmark-guidance term, if cfg.loss.landmark_weight > 0.

    Lives here rather than in ``_build_loss_terms`` because it needs data that
    only exists AFTER shapes are loaded -- the template's ``point_fields`` and
    the FrameTransform both come out of ``load_pair``/``joint_normalize``, which
    runs later than ``_build_loss_terms`` in ``build()``. See landmarks.py and
    ``losses.terms.LandmarkGuidanceLoss``.

    Args:
        cfg: ExperimentCfg
        template_shape: the NORMALISED template Shape (must still carry
            ``point_fields``)
        transform: the FrameTransform training runs in
        composer: LossComposer already built; a "landmark" LossTerm is appended
            to it in place when enabled
        loss_terms: {name: module} dict already built by ``_build_loss_terms``

    Returns:
        ``loss_terms`` unchanged when disabled; otherwise a NEW dict (the
        caller's dict is not mutated) with a "landmark" entry added.

    Raises:
        ValueError: ``loss.landmark_weight > 0`` but ``cfg.landmarks`` is unset.
    """
    if cfg.loss.landmark_weight <= 0:
        return loss_terms

    if not cfg.landmarks:
        raise ValueError(
            "loss.landmark_weight > 0 but no `landmarks:` folder is configured; "
            "set `landmarks: <path to landmark CSVs>` or drop landmark_weight."
        )

    kwargs = build_landmark_term_kwargs(cfg, template_shape, transform, **cfg.loss.landmark_kwargs)
    labels = kwargs.pop("labels")

    loss_terms = dict(loss_terms or {})
    loss_terms["landmark"] = Registry.create("loss_term", "landmark_guidance", **kwargs)
    composer.terms.append(LossTerm("landmark", weight=cfg.loss.landmark_weight))

    # A quick visual sanity check -- did the argmax-resolved template vertices
    # land on the right anatomy? Written once, at build time, next to the other
    # reference shapes so it can be opened alongside template_points.vtp.
    export_shape(kwargs["template_points"][0], None, transform,
                 os.path.join(cfg.output_dir, "landmarks_template.vtp"),
                 label="Landmarks (template)")

    print(f"[landmarks] guiding on {len(labels)} labels: {', '.join(labels)}")
    return loss_terms


def _add_field_weighted_chamfer(cfg, source_norm, target_norm, transform, mapping_error, data_term):
    """Resolve each direction's point-weight field (if any) and attach it to mapping_error.

    A no-op whenever cfg.loss.data_name is not in FIELD_WEIGHTED_DATA_NAMES -- the
    field_name/field_source keys only exist in THAT data term's own config shape
    (ChamferSideCfg), so nothing here applies to any other data_name.

    Lives here rather than in _build_loss_terms because, like landmark
    resolution, it needs the NORMALISED shapes and cannot run until after
    load_pair -- Registry.create builds ``data_term`` itself earlier, with only
    the raw config dict available.

    Args:
        cfg: ExperimentCfg
        source_norm, target_norm: NORMALISED shapes (point_fields AND faces intact)
        transform: the run's FrameTransform, forwarded to the sanity-check
            export so the visualised mesh lands back in world coordinates
        mapping_error: the already-built UnidirectionalMappingError for this
            run; gets its point-weight fields attached IN PLACE
        data_term: the already-built FieldWeightedCDData, read back only for
            its already-validated field_name/field_source/field_transform/
            field_scale attributes -- avoids re-parsing cfg.loss.data_kwargs a
            second time.

    Raises:
        ValueError: cfg.loss.direction == "bidirectional" -- BidirectionalMappingError
            has no field-gathering path yet.
    """
    if cfg.loss.data_name not in FIELD_WEIGHTED_DATA_NAMES:
        return

    if cfg.loss.direction == "bidirectional":
        raise ValueError(
            f"data_name={cfg.loss.data_name!r} is not supported under "
            "loss.direction='bidirectional' yet -- BidirectionalMappingError has "
            "no field-gathering path (and no normal-gathering path either). Use "
            "direction='forward' (the default), or drop field_name/field_source "
            "from both directions."
        )

    # Fail at BUILD time, not at the first training step: the target's normals are
    # a static input, so "the file has none" is knowable before a single gradient
    # step has been paid for.
    if cfg.loss.data_name == "field_weighted_point2plane_chamfer":
        if target_norm.normals is None:
            raise ValueError(
                f"data_name={cfg.loss.data_name!r} needs a 'normal' point array on "
                f"the target ({cfg.target}), but it carries none. Either re-run "
                "scan_fusion (it writes the field itself under compute_normals: "
                "true, on the final post-min_support topology), or bake it onto "
                "the existing file with:\n"
                f"    python scripts/write_surface_normals.py {cfg.target}\n"
                "(the target has faces, so these are exact mesh normals, not "
                "estimated ones). io.load_shape reads the array back automatically "
                "and joint_normalize carries it through unchanged -- its single "
                "uniform scale leaves normal DIRECTIONS untouched."
            )
        # A NaN normal is unrecoverable and does not announce itself until the
        # whole loss goes NaN, some steps in. Both producers guard their own
        # division, so reaching this means the array was written by something
        # else -- catch it here rather than after a wasted run.
        if not torch.isfinite(target_norm.normals).all():
            n_bad = int((~torch.isfinite(target_norm.normals).all(dim=-1)).sum())
            raise ValueError(
                f"the target's 'normal' array has {n_bad} non-finite row(s) "
                f"({cfg.target}). A NaN normal propagates through the entire data "
                "term and silently destroys the run. Re-bake it with "
                "scripts/write_surface_normals.py, which returns degenerate "
                "vertices as the ZERO vector instead (scored as zero plane-distance, "
                "falling back to the point-to-point component)."
            )

    template_field = resolve_point_weight_field(
        data_term.source_to_target_field_name, data_term.source_to_target_field_source,
        fallback_shape=source_norm,
        field_transform=data_term.source_to_target_field_transform,
        field_scale=data_term.source_to_target_field_scale,
    )
    sample_field = resolve_point_weight_field(
        data_term.target_to_source_field_name, data_term.target_to_source_field_source,
        fallback_shape=target_norm,
        field_transform=data_term.target_to_source_field_transform,
        field_scale=data_term.target_to_source_field_scale,
    )
    mapping_error.set_point_weight_fields(template_field=template_field, sample_field=sample_field)

    # A visual sanity check, same spirit as landmarks_template.vtp: the
    # RESOLVED weight (post-transform, if any), written onto the FULL mesh it
    # came from -- with connectivity, so it opens as an actual surface in
    # ParaView rather than a bare point cloud, colourable by "chamfer_weight".
    for label, shape, field, filename in (
        ("source_to_target (template)", source_norm, template_field, "field_weighted_chamfer_source.vtp"),
        ("target_to_source (target)", target_norm, sample_field, "field_weighted_chamfer_target.vtp"),
    ):
        if field is None:
            print(f"[field_weighted_chamfer] {label}: no field configured (constant)")
            continue
        print(f"[field_weighted_chamfer] {label}: field over {field.shape[0]} "
              f"vertices, range [{field.min().item():.4g}, {field.max().item():.4g}]")
        export_shape(shape.points[0], shape.faces, transform,
                     os.path.join(cfg.output_dir, filename),
                     label=f"FieldWeightedChamfer ({label})",
                     point_fields={"chamfer_weight": field.numpy()})


def build(cfg: ExperimentCfg):
    """Assemble all components from config: the ONLY place Registry.create is called.

    Args:
        cfg: ExperimentCfg with source/target paths and component kinds

    Returns:
        (stepper, loader, transform); the stepper is a Registration
    """
    set_default_dtype(cfg)
    _validate_dim(cfg)
    cfg.validate()

    seed_everything(cfg.train.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Validate encoder_pose configuration
    use_encoder_pose = getattr(cfg, 'use_encoder_pose', False)
    _validate_pose_config(cfg, use_encoder_pose)
    freeze_flow_at_identity = getattr(cfg, 'freeze_flow_at_identity', False)

    # Validate freeze_flow_at_identity first (most specific)
    if freeze_flow_at_identity and not use_encoder_pose:
        raise ValueError(
            "freeze_flow_at_identity requires use_encoder_pose=true (spelled "
            "use_pose in current configs). Freezing the flow leaves the pose as the "
            "only learnable thing, so without one the loss has no parameters at all."
        )

    if freeze_flow_at_identity and cfg.loss.direction == "bidirectional":
        raise ValueError(
            "freeze_flow_at_identity requires unidirectional flow. "
            "Set loss.direction='forward' or disable freeze_flow_at_identity."
        )

    # Then validate use_encoder_pose
    if use_encoder_pose and cfg.loss.direction == "bidirectional":
        raise ValueError(
            "use_encoder_pose currently supports unidirectional flow only. "
            "Set loss.direction='forward' or disable use_encoder_pose."
        )

    pose_application = getattr(cfg, 'pose_application', 'post')
    if pose_application == "pre":
        if cfg.loss.direction == "bidirectional":
            raise ValueError(
                "pose_application='pre' is implemented for unidirectional flow only. "
                "Set loss.direction='forward'."
            )
        if not use_encoder_pose:
            raise ValueError(
                "pose_application='pre' requires use_encoder_pose=true; there is no "
                "pose to apply otherwise."
            )
        # The whole point of "pre" is to give the flow-cost terms a path to the pose.
        # Detaching inside the isometry term cuts that path while leaving the loss
        # VALUE responsive to the pose -- the failure would look like a weak signal
        # rather than a severed one, so it is called out here.
        if cfg.loss.isometry_weight > 0 and cfg.loss.isometry_detach:
            print(
                "[POSE-PRE] loss.isometry_detach=true: the isometry term still cannot "
                "reach the pose. Set loss.isometry_detach=false to couple them "
                "(kinetic couples either way)."
            )
        if freeze_flow_at_identity:
            print(
                "[POSE-PRE] freeze_flow_at_identity=true: the flow is the identity, so "
                "its cost terms are constant and 'pre' changes nothing."
            )

    # Conditioning + field, noise and integrator (Identity when the config freezes
    # the flow). Shared verbatim with apply, which rebuilds this same module to load
    # a checkpoint into.
    flow = build_flow(cfg)

    # Registry.create: data term and isometry loss (shared). The Gaussian likelihood
    # also takes loss.quotient, which the guided control shares (build_control).
    data_kwargs = dict(cfg.loss.data_kwargs)
    if cfg.loss.data_name == "gaussian":
        data_kwargs["quotient"] = cfg.loss.quotient
    data_term = Registry.create("data_term", cfg.loss.data_name, **data_kwargs)
    iso_loss = Registry.create(
        "iso_loss", "isometry",
        loss_type=cfg.loss.isometry_type,
        sample_points=cfg.loss.isometry_samples,
        detach_trajectory=cfg.loss.isometry_detach
    ) if cfg.loss.isometry_weight > 0 else None

    # Build loss composer (shared). data/kinetic/code_reg/isometry are produced by
    # the mapping error and code source; cfg.loss.terms adds anything else.
    #
    # field_weighted_chamfer manages precision PER DIRECTION internally (see
    # ChamferSideCfg.base_sigma / FieldWeightedCDData) -- applying loss.sigma on
    # top here as well would silently compound two independent sigmas into one
    # undocumented product, so it is forced to a no-op (1.0) for that data term.
    if cfg.loss.data_name in FIELD_WEIGHTED_DATA_NAMES:
        data_weight = 1.0
        print(f"[loss] data_name={cfg.loss.data_name!r} manages its own "
              "per-direction base_sigma; loss.sigma is not applied on top "
              "(data_weight forced to 1.0).")
    else:
        data_weight = 1.0 / (2 * cfg.loss.sigma**2)
    extra_terms, loss_terms = _build_loss_terms(cfg.loss)
    terms = [
        LossTerm("data", weight=data_weight),
        LossTerm("kinetic", weight=cfg.loss.kinetic_weight),
        LossTerm("code_reg", weight=cfg.loss.code_reg_weight),
        LossTerm("isometry", weight=cfg.loss.isometry_weight),
        *extra_terms,
    ]
    # The stochastic_lddmm objective's KL, at weight 1 so the loss stays minus the
    # ELBO, and the neighbour prior on per-centre noise amplitudes.
    if cfg.control.kind != "none":
        terms.append(LossTerm("control_kl", weight=1.0))
    if cfg.noise.smoothness > 0:
        terms.append(LossTerm("noise_smoothness", weight=cfg.noise.smoothness))
    if cfg.noise.entropy > 0:
        terms.append(LossTerm("noise_entropy", weight=cfg.noise.entropy))
    composer = LossComposer(terms)

    # Build augmentation (shared across pair/cohort)
    # Only pass seed for so3 and se3; none doesn't accept it
    aug_kwargs = {}
    if cfg.augmentation.kind in ("so3", "se3"):
        aug_kwargs["seed"] = cfg.augmentation.seed
    if cfg.augmentation.kind == "se3":
        aug_kwargs["translation_scale"] = cfg.augmentation.translation_scale

    augmentation = Registry.create(
        "augmentation", cfg.augmentation.kind,
        **aug_kwargs
    )

    # Shapes, loader and code source: the only things that differ by mode. Pair
    # mode is a cohort of one: the template Shape and one sample Shape.
    if cfg.train.mode == "cohort":
        _reject_in_cohort(cfg)
        cohort, template, transform = load_cohort(cfg)
        reference = cohort[0]
        loader = CohortBatchLoader(cohort, template, batch_size=cfg.train.batch)
        num_shapes = len(cohort)
    else:
        template, target, transform = load_pair(cfg)
        # The full template Shape (point_fields intact) is what landmark
        # resolution needs.
        loss_terms = _add_landmark_term(cfg, template, transform, composer, loss_terms)
        reference = template
        loader = OneBatchLoader((template, target))
        num_shapes = 1

    # The entropy loss integrates over the band around the shapes (entropy_nodes).
    if cfg.noise.entropy > 0:
        shapes = [template] + (cohort if cfg.train.mode == "cohort" else [target])
        D = template.points.shape[-1]
        nodes, cell = entropy_nodes(torch.cat([s.points.reshape(-1, D) for s in shapes]),
                                    radius=cfg.noise.radius, spacing=cfg.noise.spacing / 2,
                                    domain=CENTERING_DOMAINS[cfg.centering])
        flow.noise.set_entropy_domain(nodes, cell)
        print(f"[noise] entropy over {nodes.shape[0]} nodes within {cfg.noise.radius:g} "
              f"of the shapes")

    mapping_error = build_mapping_error(cfg, reference.points.shape[1])
    if cfg.train.mode != "cohort":
        _add_field_weighted_chamfer(cfg, template, target, transform, mapping_error, data_term)

    # One pose per shape; only pair mode may carry one (see _validate_pose_config).
    code_source = build_code_source(cfg.code, num_shapes=num_shapes,
                                    pose=build_pose_source(cfg.code.pose, num_shapes=num_shapes))

    control = build_control(cfg, flow, num_shapes)
    loader = _to_device(cfg, loader, flow, code_source, control, data_term, iso_loss,
                        mapping_error, *loss_terms.values())
    optimizer = torch.optim.Adam(_param_groups(cfg, flow, code_source, control),
                                 lr=cfg.train.lr)

    stepper = Registration(flow, code_source, data_term, mapping_error, composer, optimizer,
                           iso_loss=iso_loss, augmentation=augmentation,
                           use_encoder_pose=use_encoder_pose, loss_terms=loss_terms,
                           save_full=cfg.loss.save_full, sampler=build_path_sampler(cfg),
                           mc_samples=cfg.noise.mc_samples, antithetic=cfg.noise.antithetic,
                           control=control, grad_clip=cfg.train.grad_clip)

    _dump_config(cfg, "cohort" if cfg.train.mode == "cohort" else "pair")
    return stepper, loader, transform


def _to_device(cfg, loader, *components):
    """cfg.device -> the components moved there and the loader wrapped to deliver there.

    Before the optimizer is created, so it holds the moved parameters. On the CPU this
    does nothing at all: the loader comes back as it was.
    """
    device = resolve_device(cfg.device)
    if device.type == "cpu":
        return loader
    for component in components:
        if component is not None and hasattr(component, "to"):
            component.to(device)
    print(f"[device] {device} ({torch.cuda.get_device_name(device)})")
    return DeviceLoader(loader, device)


def build_control(cfg, flow, num_shapes):
    """cfg.control -> the PathControl of the path posterior; None for kind "none".

    Args:
        cfg: ExperimentCfg
        flow: the built Flow (its K and noise channels size the control table)
        num_shapes: rows of the per-shape table; the cohort size

    Returns:
        PathControl, or None
    """
    if cfg.control.kind == "none":
        return None
    kwargs = {"num_shapes": num_shapes, "steps": flow.num_steps,
              "channels": flow.noise.channels}
    if cfg.control.kind == "guided":
        kwargs.update(obs_sigma=cfg.loss.sigma, correction=cfg.control.correction,
                      quotient=cfg.loss.quotient, refresh_every=cfg.control.refresh_every)
    return Registry.create("control", cfg.control.kind, **kwargs)


def _param_groups(cfg, flow, code_source, control):
    """The optimizer's parameter groups: the drift, then what else is learned.

    Weight decay on the drift only. Decaying a pose would pull it toward the
    identity rather than regularise it (pose bounds already constrain it), codes
    are regularised through the composer, and decay would pull learned noise
    amplitudes and path controls toward 0 -- the prior has its own terms for that
    (control_kl, noise_smoothness). The noise, the codes and the controls take their
    own learning rates. Groups without parameters are left out, so a deterministic
    run's optimizer is exactly [drift, codes].
    """
    groups = [{"params": list(flow.field.parameters()), "weight_decay": cfg.loss.weight_decay}]
    noise_params = [p for p in flow.noise.parameters() if p.requires_grad]
    if noise_params:
        groups.append({"params": noise_params, "weight_decay": 0.0,
                       "lr": cfg.noise.lr or cfg.train.lr})
    groups.append({"params": list(code_source.parameters()), "weight_decay": 0.0,
                   "lr": cfg.code.lr or cfg.train.lr})
    if control is not None:
        control_params = [p for p in control.parameters() if p.requires_grad]
        if control_params:
            groups.append({"params": control_params, "weight_decay": 0.0,
                           "lr": cfg.control.lr or cfg.train.lr})
    return groups


def _reject_in_cohort(cfg):
    """Pair-only features, refused in cohort mode before any shape is loaded."""
    if cfg.loss.landmark_weight > 0:
        raise NotImplementedError(
            "loss.landmark_weight > 0 is not supported under train.mode='cohort': "
            "cohort mode has no single template Shape to resolve heatmap_<label> "
            "landmarks against (see landmarks.py). Use mode='pair', or drop "
            "landmark_weight."
        )
    if cfg.loss.data_name in FIELD_WEIGHTED_DATA_NAMES:
        raise NotImplementedError(
            f"data_name={cfg.loss.data_name!r} is not supported under "
            "train.mode='cohort' yet: field resolution runs only in pair mode "
            "(see assembly._add_field_weighted_chamfer), so pred_w/tgt_w would "
            "silently stay None here even with field_name configured. Use "
            "mode='pair', or drop field_name/field_source from both directions."
        )


def _dump_config(cfg, mode):
    """Dump the FULL config to output dir for provenance.

    Every config class from ExperimentCfg down (FieldCfg, CodeCfg, EncoderConfig,
    GraphSpec, ...) is a plain dataclass, so dataclasses.asdict recurses through
    the whole tree -- this must capture every field, not a hand-picked subset,
    since a field left out here is a field a resumed/compared run can't recover.
    """
    config_path = os.path.join(cfg.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump({"mode": mode, **dataclasses.asdict(cfg)}, f, indent=2)

