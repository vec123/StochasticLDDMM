"""Registration: the training stepper, for pair and cohort mode alike.

Pair mode is a cohort of one: the loader yields (template, sample) with the sample
a Shape, where cohort mode yields a CohortBatch of several shapes with their ids.
Everything the stepper does with them -- augment, encode, realise the flow once,
score it, add the configured terms -- is the same, so there is one class.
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

    Each step binds the flow to its code ONCE (``flow.realize``) and hands that
    realization to every consumer, so the mapping error, the configured terms and
    the full-resolution export all apply the same map.
    """

    def __init__(self, flow, code_source, data_term, mapping_error, composer, optimizer,
                 iso_loss=None, augmentation=None, use_encoder_pose=False, loss_terms=None,
                 save_full=False):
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
        """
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
        # What the last step saw, for callbacks.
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

        # The step's deformation, bound once: every consumer below applies THIS map.
        phi = self.flow.realize(code)
        self.last_phi = phi

        result = self.mapping_error(phi, self.data_term, template, augmented_sample,
                                    encoder_pose=encoder_pose)
        self.last_result = result

        if self.save_full:
            self.last_fwd_traj_full, self.last_bwd_traj_full = full_resolution_trajectories(
                phi, template, augmented_sample, self.mapping_error.subsample_n,
                self.is_bidirectional)

        values = {
            "data": result.data,
            "kinetic": result.kinetic,
            "code_reg": self.code_source.penalty(),
        }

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

        return result.fwd, values

    def train_step(self, template, sample):
        """One gradient step: forward, loss, backward, optimizer step.

        Returns:
            (trajectory, loss_float, breakdown_dict)
        """
        self.optimizer.zero_grad()
        traj, values = self._values(template, sample)
        loss, breakdown = self.composer.compute(values)
        loss.backward()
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
        """Serialize flow, codes, and optimizer state.

        Returns:
            Dict with keys "flow", "codes", "optimizer"
        """
        return {
            "flow": self.flow.state_dict(),
            "codes": self.code_source.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state):
        """Restore whichever of flow, codes and optimizer ``state`` carries.

        Absent keys are skipped rather than an error, which is what makes a
        PARTIAL restore possible: a warm start hands in ``{"flow": ...}`` alone
        so the new run keeps its own fresh optimizer. WHICH parts to restore is
        the caller's policy (see config.InitCfg.parts) -- this class only owns
        what its state consists of.

        Args:
            state: dict with any subset of "flow", "codes", "optimizer"
        """
        if "flow" in state:
            self.flow.load_state_dict(state["flow"])
        if "codes" in state:
            self.code_source.load_state_dict(state["codes"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

    def train(self):
        """Set flow and code source to training mode."""
        self.flow.train()
        self.code_source.train()

    def eval(self):
        """Set flow and code source to evaluation mode."""
        self.flow.eval()
        self.code_source.eval()
