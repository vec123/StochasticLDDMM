"""Flow: the (stochastic) deformation model -- drift field, noise field, integrator.

    dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

The drift is the ResNet (``field``, one block per step for a time-varying field),
the noise is a NoiseField (NoNoise by default), and the integrator decides how
both are discretised, forwards and inversely. Freezing the flow at the identity
(pose-only training) is the Identity integrator, not a different model.
"""

from typing import Optional

import torch.nn as nn
from torch import Tensor

from src.resnet_lddmm.resnet_flow.fields.base import VelocityField
from src.resnet_lddmm.resnet_flow.integrators import Euler, Identity, Integrator
from src.resnet_lddmm.resnet_flow.noise_fields import (
    BrownianPath, NoiseField, NoNoise, PathSpec, time_grid,
)
from src.resnet_lddmm.resnet_flow.realization import FlowRealization


class Flow(nn.Module):
    """A deformation flow, applied ONLY through a realization.

    ``flow.realize(code, path)`` binds the code and the Brownian path once; the
    realization is what deforms points, forward and inverse. Calling the flow
    directly raises, so no consumer can deform points with a code or a noise path
    of its own -- see FlowRealization.

    Holds the modules (field, noise), not the randomness: paths come from a
    PathSampler owned by whoever runs the flow.
    """

    def __init__(self, field: VelocityField, integrator: Optional[Integrator] = None,
                 noise: Optional[NoiseField] = None, num_steps: int = 10, substeps: int = 1,
                 last_substeps: int = 0):
        """
        Args:
            field: the drift network; maps positions to velocities
            integrator: forward and inverse scheme; Euler (the ResNet step) by default
            noise: the noise field; NoNoise by default
            num_steps: K, drift blocks over [0, 1]
            substeps: R, Brownian increments per drift block in the paths this flow
                asks for (path_spec)
            last_substeps: the last block's increments instead, halving towards
                t = 1 (noise_fields.time_grid); 0 for R equal ones like the others
        """
        super().__init__()
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        if last_substeps < 0:
            raise ValueError(f"last_substeps must be >= 0, got {last_substeps}")
        self.field = field
        self.noise = NoNoise() if noise is None else noise
        self.integrator = Euler() if integrator is None else integrator
        self.num_steps = num_steps
        self.substeps = substeps
        self.last_substeps = last_substeps

    @property
    def spatial_dim(self) -> int:
        """D: the flow deforms points in R^D."""
        return self.field.spatial_dim

    @property
    def frozen(self) -> bool:
        """True when the flow is held at the identity map (pose-only training)."""
        return isinstance(self.integrator, Identity)

    def path_spec(self, batch: int) -> PathSpec:
        """The shape of a Brownian path for ``batch`` shapes under this flow: [K, R, B, J],
        R the most substeps a block has, with the time grid (time_grid)."""
        grid = time_grid(self.num_steps, self.substeps, self.last_substeps)
        resolution = self.substeps if grid is None else max(self.substeps, self.last_substeps)
        return PathSpec(steps=self.num_steps, resolution=resolution, batch=batch,
                        channels=self.noise.channels, grid=grid)

    def realize(self, code: Optional[Tensor] = None, path: Optional[BrownianPath] = None,
                control=None, record_bridge: bool = False) -> FlowRealization:
        """Bind this flow to a code and a path: the map one step applies everywhere.

        Args:
            code: [B, n_z] per-shape code, or None for an unconditioned field
            path: Brownian increments [K, R, B, J], or None for the drift alone
            control: u(k, r, here) -> [B, J], a path posterior's control
                (controls/), or None for the prior
            record_bridge: retain effective Brownian increments and proposal/prior
                log-density ratios for likelihood-based bridge inference

        Returns:
            FlowRealization
        """
        return FlowRealization(self, code, path, control, record_bridge=record_bridge)

    def forward(self, *args, **kwargs):
        raise TypeError(
            f"{type(self).__name__} is applied through a realization: "
            f"flow.realize(code)(points), or .inverse(points). One realization per "
            f"step is what guarantees every consumer applies the same map."
        )

    def inverse(self, *args, **kwargs):
        raise TypeError(
            f"{type(self).__name__}.inverse is applied through a realization: "
            f"flow.realize(code).inverse(points)."
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Pose-only checkpoints written before the Identity integrator existed hold
        # the flow under an IdentityFlowWrapper, i.e. with a "wrapped_flow." prefix.
        # Strip it so they load into the flow they describe.
        legacy = prefix + "wrapped_flow."
        for key in [k for k in state_dict if k.startswith(legacy)]:
            state_dict[prefix + key[len(legacy):]] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
