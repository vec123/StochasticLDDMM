"""Cohort registration stepper for Milestone B (multi-shape training). STEPS T27 T29."""

import torch
import torch.nn as nn
from src.resnet_lddmm.learning.losses.composer import LossComposer
from src.resnet_lddmm.resnet_flow.losses.terms import LossContext
from src.resnet_lddmm.resnet_flow.losses import BidirectionalMappingError
from src.resnet_lddmm.resnet_flow.registration.full_resolution import full_resolution_trajectories


class CohortRegistration:
    """Multi-shape registration with shared flow Θ and per-shape codes Z.

    Registers a cohort of shapes to a shared template using a learned flow
    and per-shape latent codes. Uses bidirectional mapping error and two
    optimizer parameter groups: flow Θ with weight decay, codes Z without
    (since code regularization flows through the composer for visibility).
    Implements the four-method protocol (state_dict, load_state_dict, train, eval).

    Each step binds the flow to the batch's codes ONCE (``flow.realize``) and hands
    that realization to every consumer -- see PairRegistration.
    """

    def __init__(self, flow, code_source, data_term, mapping_error, composer, optimizer, iso_loss=None, augmentation=None, use_encoder_pose=False, loss_terms=None, save_full=False):
        """Initialize the cohort registration stepper.

        Args:
            flow: NeuralODEFlow instance
            code_source: ShapeCode instance (must be AutoDecoderCodes for T27)
            data_term: DataTerm instance
            mapping_error: MappingError strategy (BidirectionalMappingError)
            composer: LossComposer instance
            optimizer: torch optimizer with param groups [flow_params, code_params]
            iso_loss: IsometryLoss instance (optional)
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
        self.backward_traj = None
        self.augmented_sample_batch = None  # Store augmented sample batch for logger access
        self.last_phi = None  # The step's FlowRealization, for callbacks
        self.last_fwd_traj_full = None  # Full-resolution trajectories when save_full
        self.last_bwd_traj_full = None

    def _values(self, template, sample_batch):
        """Compute trajectory and per-term loss values.

        Args:
            template: batch-like with .points [B,N,3] (canonical reference)
            sample_batch: batch-like with .points [B,M,3] and .shape_ids [B] (input to augment and encode)

        Returns:
            (fwd_traj, values_dict) where values_dict has keys for data, kinetic, code_reg, isometry
        """
        # Apply augmentation to sample points (random SO(3) or SE(3) transformation)
        augmented_points = self.augmentation(sample_batch.points)

        # Create augmented batch with transformed points, preserving other fields
        augmented_sample_batch = type(sample_batch)(
            points=augmented_points,
            shape_ids=sample_batch.shape_ids,
            weights=sample_batch.weights,
            faces=sample_batch.faces,
        )

        # Store augmented sample batch for logger access
        self.augmented_sample_batch = augmented_sample_batch

        code = self.code_source(augmented_sample_batch)

        # Extract encoder pose if enabled
        encoder_pose = None
        if self.use_encoder_pose and hasattr(self.code_source, 'get_pose'):
            encoder_pose = self.code_source.get_pose()

        # The step's deformation, bound once: every consumer below applies THIS map.
        phi = self.flow.realize(code)
        self.last_phi = phi

        # Use mapping error strategy: flow deforms template to match augmented samples
        data, kinetic = self.mapping_error(phi, self.data_term, template, augmented_sample_batch, encoder_pose=encoder_pose)

        # Use trajectory computed by mapping_error (avoids double computation with subsampling)
        fwd_traj = self.mapping_error.last_fwd_traj

        # For bidirectional mode, use backward trajectory from mapping_error
        if self.is_bidirectional:
            self.backward_traj = self.mapping_error.last_bwd_traj
        else:
            self.backward_traj = None

        if self.save_full:
            self.last_fwd_traj_full, self.last_bwd_traj_full = full_resolution_trajectories(
                phi, template, augmented_sample_batch, self.mapping_error.subsample_n,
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
                sample=augmented_sample_batch,
            )
            values.update({name: term(ctx) for name, term in self.loss_terms.items()})

        return fwd_traj, values

    def train_step(self, template, sample_batch, debug_gradients=False):
        """One gradient step: forward, loss, backward, optimizer step.

        Args:
            template: template (canonical reference)
            sample_batch: sample shape batch with shape_ids (input to augment and encode)
            debug_gradients: if True, print detailed gradient statistics

        Returns:
            (trajectory, loss_float, breakdown_dict)
        """
        self.optimizer.zero_grad()
        traj, values = self._values(template, sample_batch)
        loss, breakdown = self.composer.compute(values)

        loss.backward()

        if debug_gradients:
            self._log_gradient_stats()

        self.optimizer.step()
        return traj, loss.item(), breakdown

    def _log_gradient_stats(self):
        """Log detailed gradient statistics for debugging."""
        print("\n" + "="*60)
        print("GRADIENT DEBUG STATS")
        print("="*60)

        # Encoder gradients
        print("\n[ENCODER]")
        encoder_stats = self._compute_param_stats(self.code_source.encoder.parameters())
        self._print_stats("encoder", encoder_stats)

        # Flow gradients
        print("\n[FLOW]")
        flow_stats = self._compute_param_stats(self.flow.parameters())
        self._print_stats("flow", flow_stats)

        # Code source (embeddings) gradients
        print("\n[CODE SOURCE]")
        code_stats = self._compute_param_stats(self.code_source.parameters())
        self._print_stats("code_source", code_stats)

        print("="*60 + "\n")

    def _compute_param_stats(self, parameters):
        """Compute gradient statistics for a parameter group."""
        grad_norms = []
        grad_means = []
        param_count = 0
        has_nan = False
        has_inf = False
        no_grad_count = 0

        for param in parameters:
            param_count += 1
            if param.grad is None:
                no_grad_count += 1
            else:
                grad = param.grad.data
                if torch.isnan(grad).any():
                    has_nan = True
                if torch.isinf(grad).any():
                    has_inf = True
                grad_norms.append(grad.norm().item())
                grad_means.append(grad.mean().item())

        return {
            'grad_norms': grad_norms,
            'grad_means': grad_means,
            'param_count': param_count,
            'no_grad_count': no_grad_count,
            'has_nan': has_nan,
            'has_inf': has_inf,
        }

    def _print_stats(self, name, stats):
        """Print gradient statistics."""
        if stats['no_grad_count'] == stats['param_count']:
            print(f"  [{name}] ❌ NO GRADIENTS ({stats['param_count']} params)")
            return

        norms = stats['grad_norms']
        means = stats['grad_means']

        if norms:
            print(f"  [{name}] ✓ {len(norms)}/{stats['param_count']} params have gradients")
            print(f"    norm:  min={min(norms):.2e}, max={max(norms):.2e}, mean={sum(norms)/len(norms):.2e}")
            print(f"    mean:  min={min(means):.2e}, max={max(means):.2e}, mean={sum(means)/len(means):.2e}")
            if stats['has_nan']:
                print(f"    ⚠️  NaN detected in {name} gradients!")
            if stats['has_inf']:
                print(f"    ⚠️  Inf detected in {name} gradients!")

    @torch.no_grad()
    def eval_step(self, template, sample_batch):
        """Evaluate loss without gradient accumulation.

        Args:
            template: template (canonical reference)
            sample_batch: sample shape batch with shape_ids (input to augment and encode)

        Returns:
            (trajectory, loss_float, breakdown_dict)
        """
        traj, values = self._values(template, sample_batch)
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
