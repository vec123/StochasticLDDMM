"""Trajectory: integrated path with points, velocities, and derived quantities."""

from dataclasses import dataclass
from typing import Optional

from torch import Tensor


@dataclass(frozen=True)
class Trajectory:
    """Result of integrating a flow: points and drift velocities along a path.

    One entry per drift block k (not per substep): an integrator that splits a
    block into substeps still reports the block's start and end.
    """

    points: Tensor
    """[K+1, B, N, D] — shape at steps 0 through K (K+1 snapshots)."""

    velocities: Tensor
    """[K, B, N, D] — the DRIFT velocity of each step (K snapshots).

    What a scheme applied, averaged over its stages and substeps, so that
    points[k+1] = points[k] ± dt · velocities[k] + (noise of step k), with − for an
    inverse. (ReversibleHeun with R > 1 reports the trapezoid of the block's two
    end values instead; see its docstring.) The noise is never included: it is not
    a control, and has no kinetic energy.
    """

    dt: float
    """Integrator step size (typically 1/K). Single source of truth for all scaling."""

    control_energy: Optional[Tensor] = None
    """[B] — the KL of the controlled path law to the prior, per shape: ½ ∫ |u|² dt
    (Girsanov), plus the narrowed increments' spread term (integrators.dynamics).
    None when the realisation had no control."""

    @property
    def end(self) -> Tensor:
        """Terminal shape: points[-1], shape [B, N, D]."""
        return self.points[-1]

    def kinetic_energy(self) -> Tensor:
        """Total kinetic energy: ½ ∫ ||v(t)||² dt, summed over spatial dimensions.

        Computes: 0.5 × sum over [batch, points] of ||v||² × dt.
        Returns scalar.
        """
        return 0.5 * self.velocities.pow(2).sum(-1).mean(dim=(1, 2)).sum() * self.dt
