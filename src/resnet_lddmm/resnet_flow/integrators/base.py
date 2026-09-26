"""Integrator ABCs.

An integrator maps points through one realisation of the flow, forwards
(template -> sample) and inversely (sample -> template), and reports the path as a
Trajectory. It holds configuration only (substeps, iterations, adjoint), never
state, so one instance serves every realisation.

The inverse is part of the scheme, not a generic reversal: for the stochastic
schemes it runs the same path backwards (increments in reverse order, negated),
which is the inverse of a Stratonovich flow.
"""

import abc
from typing import Tuple

import torch
from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators.dynamics import Dynamics
from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory


class Integrator(abc.ABC):
    """Integrates Dynamics over [0, 1]."""

    @abc.abstractmethod
    def forward(self, q0: Tensor, dynamics: Dynamics) -> Trajectory:
        """φ(q0): from t = 0 to t = 1.

        Args:
            q0: [B, N, D] initial points
            dynamics: drift, noise and path of this realisation

        Returns:
            Trajectory with points [K+1, B, N, D] (points[k] at t_k) and
            velocities [K, B, N, D]
        """

    @abc.abstractmethod
    def inverse(self, q1: Tensor, dynamics: Dynamics) -> Trajectory:
        """φ⁻¹(q1): from t = 1 back to t = 0, on the same path.

        Returns:
            Trajectory in integration order: points[0] = q1, points[K] ≈ φ⁻¹(q1);
            velocities[j] belongs to drift block K−1−j
        """

    def __repr__(self):
        return f"{type(self).__name__}()"


class SteppingIntegrator(Integrator):
    """A one-step scheme: the loop over blocks and substeps, written once.

    Subclasses define a single substep in each direction; this class runs block
    k's R substeps (forwards, or backwards in reverse order), and records the
    points at every block boundary and the block's drift velocity: the mean of
    its substeps' velocities, which a single substep returns unchanged.
    """

    @abc.abstractmethod
    def step(self, q: Tensor, dynamics: Dynamics, k: int, r: int) -> Tuple[Tensor, Tensor]:
        """Substep r of block k, forwards.

        Returns:
            (moved points, the drift velocity the substep applied), both [B, N, D]
        """

    @abc.abstractmethod
    def step_back(self, q: Tensor, dynamics: Dynamics, k: int, r: int) -> Tuple[Tensor, Tensor]:
        """Undo substep r of block k: (moved points, drift velocity undone)."""

    def forward(self, q0, dynamics):
        self._check(q0, dynamics)
        return self._run(q0, dynamics, blocks=range(dynamics.steps),
                         substeps=lambda: range(dynamics.resolution), step=self.step)

    def inverse(self, q1, dynamics):
        self._check(q1, dynamics)
        return self._run(q1, dynamics, blocks=reversed(range(dynamics.steps)),
                         substeps=lambda: reversed(range(dynamics.resolution)),
                         step=self.step_back)

    def _check(self, q, dynamics):
        dynamics.check(q)

    @staticmethod
    def _run(q, dynamics, blocks, substeps, step):
        points = [q]
        velocities = []
        for k in blocks:
            block = []
            for r in substeps():
                q, v = step(q, dynamics, k, r)
                block.append(v)
            points.append(q)
            # One substep: its velocity as is, so R = 1 stays bit-identical to the
            # plain ResNet step.
            velocities.append(block[0] if len(block) == 1 else torch.stack(block).mean(0))
        return Trajectory(
            points=torch.stack(points),
            velocities=torch.stack(velocities),
            dt=dynamics.dt,
        )
