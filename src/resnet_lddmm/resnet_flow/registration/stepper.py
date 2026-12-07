"""Registration: the training stepper, for pair and cohort mode alike.

Pair mode is a cohort of one: the loader yields (template, sample) with the sample
a Shape, where cohort mode yields a CohortBatch of several shapes with their ids.
Everything the stepper does with them -- augment, encode, realise the flow once,
score it, add the configured terms -- is the same, so there is one class.

With a noise field the stepper also owns the PathSampler. Each step draws M
Brownian paths (noise.mc_samples), realises and scores the flow once per path,
and averages the loss values: a Monte Carlo estimate of the expected loss
E_W[loss]. Without noise there is one realisation with no path, as before.

With a path control (loss.objective: stochastic_lddmm) each path is steered by the
posterior of its shape, and the step reports the control's energy as
``control_kl``: the loss is then minus the ELBO per shape. Eval under the "zero"
policy runs neither noise nor control -- the drift alone.
"""

import dataclasses

import torch

from src.resnet_lddmm.resnet_flow.augmentation.none import NoAugmentation
from src.resnet_lddmm.resnet_flow.losses.terms import LossContext
from src.resnet_lddmm.resnet_flow.losses import BidirectionalMappingError
from src.resnet_lddmm.resnet_flow.registration.full_resolution import full_resolution_trajectories


class Registration:
    """Registers samples to a template with a learned flow and per-shape codes.

    Uses a mapping error strategy (unidirectional or bidirectional) for the data
    and kinetic terms, plus optional code regularisation, isometry and configured
    terms. Implements the training loop (train_step / eval_step) and the
    four-method protocol (state_dict, load_state_dict, train, eval) the callbacks
    and checkpointing rely on.

    Each step binds the flow to its code and path ONCE per path (``flow.realize``)
    and hands that realization to every consumer, so the mapping error, the
    configured terms and the full-resolution export all apply the same map.
    """

    def __init__(self, flow, code_source, data_term, mapping_error, composer, optimizer,
                 iso_loss=None, augmentation=None, use_encoder_pose=False, loss_terms=None,
                 save_full=False, sampler=None, mc_samples=1, antithetic=False,
                 control=None, grad_clip=None):
        """Initialize the registration stepper.

        Args:
            flow: Flow instance
            code_source: ShapeCode instance (NoCode, AutoDecoderCodes, EncoderCodes)
            data_term: DataTerm instance (e.g., CDData or L2Data)
            mapping_error: UnidirectionalMappingError or BidirectionalMappingError
            composer: LossComposer instance
            optimizer: torch optimizer, param groups [flow, code source]
            iso_loss: IsometryLoss instance (optional, created by assembly if enabled)
            augmentation: Augmentation instance (optional; defaults to NoAugmentation)
            use_encoder_pose: apply the code source's pose (get_pose) in the mapping error
            loss_terms: dict of {name: term module} from cfg.loss.terms (optional)
            save_full: record each step's full-resolution trajectories for export
                (loss.save_full); only does work while the loss subsamples
            sampler: PathSampler the Brownian paths come from; None without noise
            mc_samples: M, paths per shape and step; the loss values are averaged
            antithetic: draw the paths as (W, −W) pairs; needs an even M
            control: PathControl steering each shape's path (the path
                posterior); None for the prior. Needs a sampler.
            grad_clip: clip the global norm of every optimised parameter's gradient
                to this before each step (train.grad_clip); None = off. The norm
                before clipping is reported as diag/grad_norm.

        Raises:
            ValueError: Monte Carlo settings or a control without a sampler, an odd
                M with antithetic pairs, or a grad_clip that is not positive
        """
        if grad_clip is not None and not grad_clip > 0:
            raise ValueError(f"grad_clip must be positive or None, got {grad_clip}")
        if mc_samples < 1:
            raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
        if sampler is None and (mc_samples != 1 or antithetic):
            raise ValueError("mc_samples and antithetic need a sampler: without noise "
                             "every path gives the same map")
        if antithetic and mc_samples % 2:
            raise ValueError(f"antithetic pairs need an even mc_samples, got {mc_samples}")
        if control is not None and sampler is None:
            raise ValueError("a path control steers the noise, so it needs a sampler")
        self.flow = flow
        self.code_source = code_source
        self.data_term = data_term
        self.mapping_error = mapping_error
        self.composer = composer
        self.optimizer = optimizer
        self.iso_loss = iso_loss
        self.augmentation = NoAugmentation() if augmentation is None else augmentation
        self.use_encoder_pose = use_encoder_pose
        self.loss_terms = loss_terms or {}
        self.is_bidirectional = isinstance(mapping_error, BidirectionalMappingError)
        self.save_full = save_full
        self.sampler = sampler
        self.mc_samples = mc_samples
        self.antithetic = antithetic
        self.control = control
        self.grad_clip = grad_clip
        # What the last step saw, for callbacks. With several paths per step, the
        # realization and result are those of the FIRST path: one row per shape,
        # like the batch they are exported against.
        self.augmented_sample = None
        self.last_phi = None      # the step's FlowRealization
        self.last_result = None   # the step's MappingResult
        self.last_fwd_traj_full = None  # full-resolution trajectories when save_full
        self.last_bwd_traj_full = None

    def _values(self, template, sample):
        """Compute the forward trajectory and per-term loss values.

        Args:
            template: batch with .points [1, N, D] (canonical reference, where the flow starts)
            sample: Shape or CohortBatch with .points [B, M, D] (input to augment and encode)

        Returns:
            (fwd_traj, values) with values keyed by composer term name
        """
        # Random SO(3)/SE(3) element on the sample points; every other field of the
        # batch (faces, weights, normals, shape ids) is carried over unchanged.
        augmented_sample = dataclasses.replace(sample, points=self.augmentation(sample.points))
        self.augmented_sample = augmented_sample

        code = self.code_source(augmented_sample)

        encoder_pose = None
        if self.use_encoder_pose and hasattr(self.code_source, 'get_pose'):
            encoder_pose = self.code_source.get_pose()

        paths = self._paths(augmented_sample.points)
        control = self._bind_control(code, template, augmented_sample)

        per_path = []
        for m, path in enumerate(paths):
            # This path's deformation, bound once: every consumer below applies THIS map.
            phi = self.flow.realize(code, path, control=control)
            result = self.mapping_error(phi, self.data_term, template, augmented_sample,
                                        encoder_pose=encoder_pose)
            values = {"data": result.data, "kinetic": result.kinetic}
            if result.fwd.control_energy is not None:
                values["control_kl"] = result.fwd.control_energy.mean()

            if m == 0:
                self.last_phi = phi
                self.last_result = result
                if self.save_full:
                    self.last_fwd_traj_full, self.last_bwd_traj_full = full_resolution_trajectories(
                        phi, template, augmented_sample, self.mapping_error.subsample_n,
                        self.is_bidirectional)
                # Once per step: the codes do not depend on the path.
                values["code_reg"] = self.code_source.penalty()
                smoothness = self.flow.noise.smoothness()
                if smoothness is not None:
                    values["noise_smoothness"] = smoothness
                entropy = self.flow.noise.entropy()
                if entropy is not None:
                    values["noise_entropy"] = entropy

            # The realization carries the code the trajectory was flowed with, which a
            # conditioned field cannot do without.
            if self.iso_loss is not None:
                values["isometry"] = self.iso_loss(result.fwd, phi)

            # Configured extra terms (loss.terms). Each returns a scalar or None; the
            # composer skips None, so mode-dependent terms need no branch here. Adding
            # a term is a registry line plus config -- this block never changes.
            if self.loss_terms:
                ctx = LossContext(
                    phi=phi,
                    template_points=result.template_points,
                    sample_points=result.sample_points,
                    fwd_traj=result.fwd,
                    bwd_traj=result.bwd,
                    pred=None,
                    encoder_pose=result.pose,
                    augmentation_pose=self.augmentation.last_element(),
                    data_term=self.data_term,
                    code_source=self.code_source,
                    template=template,
                    sample=augmented_sample,
                )
                values.update({name: term(ctx) for name, term in self.loss_terms.items()})
            per_path.append(values)

        return self.last_result.fwd, _average(per_path)

    def _bind_control(self, code, template, sample):
        """This step's path control, or None: none configured, or eval's zero path."""
        if self.control is None or self.sampler.policy != "sample":
            return None
        targets = sample.points
        shape_ids = getattr(sample, "shape_ids", None)
        if shape_ids is None:                       # pair mode: a cohort of one
            shape_ids = torch.zeros(targets.shape[0], dtype=torch.long, device=targets.device)
        return self.control.bind(self.flow, code, template.points.expand_as(targets),
                                 targets, shape_ids)

    def _paths(self, like):
        """This step's Brownian paths, one per Monte Carlo sample; [None] without noise.

        In eval the sampler's policy decides: "zero" is one zero path (the drift
        alone, which M copies of would only repeat), "sample" draws as in training.

        Args:
            like: the sample points [B, N, D]; the paths take their batch, dtype
                and device

        Returns:
            list of BrownianPath [K, R, B, J], or [None]
        """
        if self.sampler is None:
            return [None]
        spec = self.flow.path_spec(like.shape[0])
        paths = []
        for m in range(1 if self.sampler.policy == "zero" else self.mc_samples):
            if self.antithetic and m % 2:
                paths.append(paths[-1].antithetic())
            else:
                paths.append(self.sampler.sample(spec, dtype=like.dtype, device=like.device))
        return paths

    def train_step(self, template, sample):
        """One gradient step: forward, loss, backward, clip (if set), optimizer step.

        Returns:
            (trajectory, loss_float, breakdown_dict); with grad_clip the breakdown
            also carries diag/grad_norm, the norm before clipping
        """
        self.optimizer.zero_grad()
        traj, values = self._values(template, sample)
        loss, breakdown = self.composer.compute(values)
        loss.backward()
        if self.grad_clip is not None:
            params = [p for group in self.optimizer.param_groups for p in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            breakdown = {**breakdown, "diag/grad_norm": float(norm)}
        self.optimizer.step()
        return traj, loss.item(), breakdown

    @torch.no_grad()
    def eval_step(self, template, sample):
        """Evaluate the loss without gradient accumulation.

        Returns:
            (trajectory, loss_float, breakdown_dict)
        """
        traj, values = self._values(template, sample)
        loss, breakdown = self.composer.compute(values)
        return traj, loss.item(), breakdown

    def state_dict(self):
        """Serialize the run's state, one part per key (config.InitCfg.PARTS).

        "flow" is the flow without its noise field, "noise" the noise field alone,
        so a deterministic run's flow warm-starts a noisy one (parts: [flow]).
        "controls" and "sampler" exist only when the run has them.

        Returns:
            Dict with keys "flow", "noise", "codes", "optimizer", and "controls" /
            "sampler" when present
        """
        state = {
            "flow": {k: v for k, v in self.flow.state_dict().items()
                     if not k.startswith("noise.")},
            "noise": self.flow.noise.state_dict(),
            "codes": self.code_source.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.control is not None:
            state["controls"] = self.control.state_dict()
        if self.sampler is not None:
            state["sampler"] = self.sampler.state_dict()
        return state

    def load_state_dict(self, state):
        """Restore whichever of flow, codes and optimizer ``state`` carries.

        Absent keys are skipped rather than an error, which is what makes a
        PARTIAL restore possible: a warm start hands in ``{"flow": ...}`` alone
        so the new run keeps its own fresh optimizer. WHICH parts to restore is
        the caller's policy (see config.InitCfg.parts) -- this class only owns
        what its state consists of.

        Args:
            state: dict with any subset of the parts of state_dict

        Raises:
            RuntimeError: a part does not match this run's modules
            ValueError: a controls or sampler part for a run that has none
        """
        if "flow" in state:
            # The drift strictly; noise.* keys are the noise part's -- though a
            # checkpoint written before the split carries them here, and they load.
            missing, unexpected = self.flow.load_state_dict(state["flow"], strict=False)
            missing = [k for k in missing if not k.startswith("noise.")]
            if missing or unexpected:
                raise RuntimeError(
                    f"flow checkpoint does not match this flow: missing {missing}, "
                    f"unexpected {unexpected}"
                )
        if "noise" in state:
            self.flow.noise.load_state_dict(state["noise"])
        for part, owner in (("controls", self.control), ("sampler", self.sampler)):
            if part in state:
                if owner is None:
                    raise ValueError(f"the checkpoint's {part!r} part has nowhere to go: "
                                     f"this run has no {part}. Leave it out of init.parts.")
                owner.load_state_dict(state[part])
        if "codes" in state:
            self.code_source.load_state_dict(state["codes"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

    def train(self):
        """Set flow, code source and path sampler to training mode."""
        self.flow.train()
        self.code_source.train()
        if self.sampler is not None:
            self.sampler.train()

    def eval(self):
        """Set flow, code source and path sampler to evaluation mode.

        The sampler switches to noise.eval_policy; "zero" evaluates the drift alone.
        """
        self.flow.eval()
        self.code_source.eval()
        if self.sampler is not None:
            self.sampler.eval()


def _average(per_path):
    """Each loss value averaged over the paths that produced it: the Monte Carlo mean.

    One path returns its values unchanged. A value only some paths produce
    (code_reg, first path only) is averaged over those; one that is None for
    every path stays None, which the composer skips.
    """
    if len(per_path) == 1:
        return per_path[0]
    averaged = {}
    for values in per_path:
        for name in values:
            if name in averaged:
                continue
            present = [v[name] for v in per_path if v.get(name) is not None]
            averaged[name] = sum(present) / len(present) if present else None
    return averaged
