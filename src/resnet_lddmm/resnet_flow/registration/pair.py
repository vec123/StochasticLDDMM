"""Pair registration stepper for Milestone A (per-pair training)."""

import torch
from src.resnet_lddmm.learning.losses.composer import LossComposer
from src.resnet_lddmm.resnet_flow.losses.terms import LossContext
from src.resnet_lddmm.resnet_flow.losses import BidirectionalMappingError
from src.resnet_lddmm.resnet_flow.io import Shape
from src.resnet_lddmm.resnet_flow.registration.full_resolution import full_resolution_trajectories


class PairRegistration:
    """One-to-one shape registration with optional code regularisation.

    Uses a mapping error strategy (unidirectional or bidirectional) to compute
    data and kinetic terms. Optionally includes code regularization and isometry loss.
    Implements both the training loop (train_step) and the four-method protocol
    (state_dict, load_state_dict, train, eval) for reused callbacks.

    Each step binds the flow to its code ONCE (``flow.realize``) and hands that
    realization to every consumer, so the mapping error, the configured terms and
    the full-resolution export all apply the same map.
    """

    def __init__(self, flow, code_source, data_term, mapping_error, composer, optimizer, iso_loss=None, augmentation=None, use_encoder_pose=False, loss_terms=None, save_full=False):
        """Initialize the registration stepper.

        Args:
            flow: NeuralODEFlow instance
            code_source: ShapeCode instance (e.g., NoCode or AutoDecoderCodes)
            data_term: DataTerm instance (e.g., CDData or L2Data)
            mapping_error: MappingError strategy (UnidirectionalMappingError or BidirectionalMappingError)
            composer: LossComposer instance
            optimizer: torch optimizer instance
            iso_loss: IsometryLoss instance (optional, created by runner if enabled)
            augmentation: Augmentation instance (optional; defaults to NoAugmentation)
            use_encoder_pose: bool, whether to extract and apply encoder pose from code_source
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
        self.augmentation = augmentation
        self.use_encoder_pose = use_encoder_pose
        self.loss_terms = loss_terms or {}
        if self.augmentation is None:
            from src.resnet_lddmm.resnet_flow.augmentation.none import NoAugmentation
            self.augmentation = NoAugmentation()
        self.is_bidirectional = isinstance(mapping_error, BidirectionalMappingError)
        self.save_full = save_full
        self.backward_traj = None  # Stored when bidirectional
        self.augmented_sample = None  # Store augmented sample for logger access
        self.last_phi = None  # The step's FlowRealization, for callbacks
        self.last_fwd_traj_full = None  # Full-resolution trajectories when save_full
        self.last_bwd_traj_full = None

    def _values(self, template, sample):
        """Compute trajectory and per-term loss values.

        Args:
            template: batch-like with .points [B,N,3] (canonical reference, where flow starts)
            sample: batch-like with .points [B,M,3] (input to be augmented and encoded)

        Returns:
            (fwd_traj, values_dict) where values_dict has keys for data, kinetic, code_reg, isometry
        """
        # Set template on field if it's a contextual field
        if hasattr(self.flow.field, 'set_template'):
            self.flow.field.set_template(template.points)

        # Apply augmentation to sample points (random SO(3) or SE(3) transformation)
        augmented_points = self.augmentation(sample.points)

        # Create augmented batch with transformed points, preserving other fields
        augmented_sample = Shape(
            points=augmented_points,
            faces=sample.faces,
            weights=sample.weights,
            normals=getattr(sample, 'normals', None),
        )

        # Store augmented sample for logger access
        self.augmented_sample = augmented_sample

        code = self.code_source(augmented_sample)

        # Extract encoder pose if enabled
        encoder_pose = None
        if self.use_encoder_pose and hasattr(self.code_source, 'get_pose'):
            encoder_pose = self.code_source.get_pose()

        # The step's deformation, bound once: every consumer below applies THIS map.
        phi = self.flow.realize(code)
        self.last_phi = phi

        # Use mapping error strategy: flow deforms template to match augmented sample
        # template is the canonical reference (fixed), sample is what we compare against
        data, kinetic = self.mapping_error(phi, self.data_term, template, augmented_sample, encoder_pose=encoder_pose)

        # Use trajectory computed by mapping_error (avoids double computation with subsampling)
        fwd_traj = self.mapping_error.last_fwd_traj

        # For bidirectional mode, use backward trajectory from mapping_error
        if self.is_bidirectional:
            self.backward_traj = self.mapping_error.last_bwd_traj
        else:
            self.backward_traj = None

        if self.save_full:
            self.last_fwd_traj_full, self.last_bwd_traj_full = full_resolution_trajectories(
                phi, template, augmented_sample, self.mapping_error.subsample_n,
                self.is_bidirectional)

        values = {
            "data": data,
            "kinetic": kinetic,
            "code_reg": self.code_source.penalty(),
        }

        # Add isometry loss if enabled. The realization carries the code the
        # trajectory was flowed with, which a conditioned field cannot do without.
        if self.iso_loss is not None:
            values["isometry"] = self.iso_loss(fwd_traj, phi)

        # Configured extra terms (loss.terms). Each returns a scalar or None; the
        # composer skips None, so mode-dependent terms need no branch here. Adding
        # a term is a registry line plus config -- this block never changes.
        if self.loss_terms:
            ctx = LossContext(
                phi=phi,
                template_points=self.mapping_error.last_template_points,
                sample_points=self.mapping_error.last_sample_points,
                fwd_traj=fwd_traj,
                bwd_traj=self.backward_traj,
                pred=None,
                encoder_pose=self.mapping_error.last_effective_pose,
                augmentation_pose=self.augmentation.last_element(),
                data_term=self.data_term,
                code_source=self.code_source,
                template=template,
                sample=augmented_sample,
            )
            values.update({name: term(ctx) for name, term in self.loss_terms.items()})

        return fwd_traj, values

    def train_step(self, template, sample):
        """One gradient step: forward, loss, backward, optimizer step.

        Args:
            template: template (canonical reference)
            sample: sample shape (input to encode and augment)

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
        """Evaluate loss without gradient accumulation.

        Args:
            template: template (canonical reference)
            sample: sample shape (input to encode and augment)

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
        what its state consists of, and validating the parts here would put that
        policy in two places.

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
