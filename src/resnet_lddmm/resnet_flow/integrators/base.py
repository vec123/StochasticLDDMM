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
from typing import Optional, Tuple

import torch
from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators.dynamics import Dynamics
from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory
from src.resnet_lddmm.resnet_flow.noise_fields import NoiseAt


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

    The loop also owns the noise increment: it draws ΔW for each substep, shifts
    it by the control when the dynamics has one (forwards only), sums the control
    energy, and hands the step the increment to apply -- None when there is no
    noise, so a deterministic step never touches the path. With noise it also
    evaluates the field at the substep's start point once (``noise.at(q)``), for
    the control and the step to share.
    """

    @abc.abstractmethod
    def step(self, q: Tensor, dynamics: Dynamics, k: int, r: int,
             dw: Optional[Tensor], here: Optional[NoiseAt]) -> Tuple[Tensor, Tensor]:
        """Substep r of block k, forwards, applying the noise increment ``dw``.

        Args:
            dw: [B, J] increment of this substep (control included), or None
                when the realisation is deterministic
            here: the noise field at q (dynamics.noise.at(q)), or None with dw

        Returns:
            (moved points, the drift velocity the substep applied), both [B, N, D]
        """

    @abc.abstractmethod
    def step_back(self, q: Tensor, dynamics: Dynamics, k: int, r: int,
                  dw: Optional[Tensor], here: Optional[NoiseAt]) -> Tuple[Tensor, Tensor]:
        """Undo substep r of block k: (moved points, drift velocity undone)."""

    def forward(self, q0, dynamics):
        self._check(q0, dynamics)
        return self._run(q0, dynamics, blocks=range(dynamics.steps),
                         substeps=lambda k: range(dynamics.substeps(k)), step=self.step)

    def inverse(self, q1, dynamics):
        self._check(q1, dynamics)
        if dynamics.control is not None:
            raise ValueError("a path control steers the forward flow only; its "
                             "inverse is not defined")
        return self._run(q1, dynamics, blocks=reversed(range(dynamics.steps)),
                         substeps=lambda k: reversed(range(dynamics.substeps(k))),
                         step=self.step_back)

    def _check(self, q, dynamics):
        dynamics.check(q)

    @staticmethod
    def _run(q, dynamics, blocks, substeps, step):
        points = [q]
        velocities = []
        energy = None
        for k in blocks:
            block, weights = [], []
            for r in substeps(k):
                dw, here = None, None
                if not dynamics.is_deterministic:
                    here = dynamics.noise.at(q)
                    dw, cost = dynamics.controlled_increment(k, r, here)
                    if cost is not None:
                        energy = cost if energy is None else energy + cost
                q, v = step(q, dynamics, k, r, dw, here)
                block.append(v)
                weights.append(dynamics.fraction(k, r))
            points.append(q)
            # One substep: its velocity as is, so R = 1 stays bit-identical to the
            # plain ResNet step. Several: their mean over the block's time, a plain
            # mean when they are equally long.
            if len(block) == 1:
                velocities.append(block[0])
            elif len(set(weights)) == 1:
                velocities.append(torch.stack(block).mean(0))
            else:
                velocities.append(sum(w * v for w, v in zip(weights, block)))
        return Trajectory(
            points=torch.stack(points),
            velocities=torch.stack(velocities),
            dt=dynamics.dt,
            control_energy=energy,
        )
