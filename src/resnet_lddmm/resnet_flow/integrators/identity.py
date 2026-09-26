"""Identity: the flow frozen at the identity map.

Pose-only training (``freeze_flow_at_identity``): the encoder learns rotation and
translation while the template is not deformed at all. An integrator rather than
a wrapper module, so the flow keeps its field and its state_dict keys; freezing
is a choice of scheme, not a different model.
"""

import torch

from src.resnet_lddmm.resnet_flow.integrators.base import Integrator
from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory


class Identity(Integrator):
    """φ = id: every snapshot is the input, every velocity zero (kinetic energy 0)."""

    def forward(self, q0, dynamics):
        return self._still(q0, dynamics)

    def inverse(self, q1, dynamics):
        return self._still(q1, dynamics)

    @staticmethod
    def _still(q, dynamics):
        dynamics.check(q)
        K = dynamics.steps
        return Trajectory(
            points=q.unsqueeze(0).expand(K + 1, -1, -1, -1),
            velocities=torch.zeros(K, *q.shape, device=q.device, dtype=q.dtype),
            dt=dynamics.dt,
        )
