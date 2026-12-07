"""NoiseField ABC: the spatial part σ of Eulerian (Kunita / Holm) noise.

The noise enters a flow as

    dφ_t(x) = (drift) dt + Σ_{l=1..J} σ_l(φ_t(x)) ∘ dW_t^l

with ONE J-dimensional Brownian motion W per shape, shared by every point. That
sharing is what keeps a sample a diffeomorphism: nearby points get nearly the same
displacement because they read the same smooth fields σ_l with the same dW.

A NoiseField is the collection {σ_l}. It never sees time, never draws randomness
and never takes a step; those belong to path.py, sampler.py and steps.py. It only
answers "what displacement does this increment dW produce at these points".
"""

import abc

import torch
import torch.nn as nn
from torch import Tensor


class NoiseField(nn.Module, abc.ABC):
    """J smooth vector fields σ_l : R^D -> R^D, evaluated in batches.

    Shapes throughout: x is [B, N, D] (B shapes, N points), an increment dw is
    [B, J] (one per shape, shared by its N points).

    ``displacement`` is the hot path, read through ``at(x)`` by the integrators.
    ``coefficients``, ``ito_correction`` and ``covariance`` exist for tests and
    diagnostics; the step does not need them.
    """

    @property
    @abc.abstractmethod
    def channels(self) -> int:
        """J, the number of fields σ_l, i.e. the dimension of the Brownian motion."""

    @property
    def is_null(self) -> bool:
        """True for a field that is identically zero, so a driver can skip it."""
        return False

    def at(self, x: Tensor) -> "NoiseAt":
        """The fields at the points x, for several reads there (see NoiseAt)."""
        return NoiseAt(self, x)

    @abc.abstractmethod
    def displacement(self, x: Tensor, dw: Tensor) -> Tensor:
        """Σ_l σ_l(x) dw_l: the frozen field that one increment dw defines.

        Linear in dw, which the step relies on (scaling dw scales the field).

        Args:
            x: [B, N, D] points
            dw: [B, J] one increment per shape

        Returns:
            [B, N, D]
        """

    @abc.abstractmethod
    def coefficients(self, x: Tensor) -> Tensor:
        """σ_l(x) for every l, stacked: [B, N, D, J]. Diagnostics and tests only."""

    @abc.abstractmethod
    def ito_correction(self, x: Tensor) -> Tensor:
        """½ Σ_l (σ_l · ∇) σ_l (x): [B, N, D].

        The drift that turns the Stratonovich SDE into its Itô form. A step that is
        truly Stratonovich moves points on average by this times the increment
        variance; the tests use that to tell the two apart.
        """

    def variance(self, x: Tensor) -> Tensor:
        """Σ_l |σ_l(x)|², the pointwise noise variance per unit time: [B, N].

        On a well-designed grid this is flat over the domain (the noise is
        stationary there), and its gradient is what drives the Itô correction.
        """
        return self.coefficients(x).pow(2).sum(dim=(-2, -1))

    def covariance(self, x: Tensor, y: Tensor = None) -> Tensor:
        """Σ_l σ_l(x_i) σ_l(y_j)ᵀ: [B, N, M, D, D].

        The covariance per unit time of the displacements of two point sets under
        the same increment -- the "Lagrangian noise" of the IPMI paper. It is what
        ties points together: large for near points, zero for points no field
        reaches in common.

        Args:
            x: [B, N, D]
            y: [B, M, D], or None for x itself
        """
        cx = self.coefficients(x)
        cy = cx if y is None else self.coefficients(y)
        return torch.einsum("bndl,bmel->bnmde", cx, cy)

    def gram(self, x: Tensor) -> Tensor:
        """Σ_l σ_l(x) σ_l(x)ᵀ over all N points at once, as [B, N·D, N·D].

        The covariance per unit time of the whole point set's displacement: what a
        guided path control inverts (controls.guided).
        """
        c = self.coefficients(x).flatten(1, 2)                 # [B, N·D, J]
        return c @ c.transpose(1, 2)

    def adjoint(self, x: Tensor, y: Tensor) -> Tensor:
        """σ(x)ᵀ y: [B, J] for a covector y [B, N, D] on the points."""
        return torch.einsum("bndl,bnd->bl", self.coefficients(x), y)

    def smoothness(self):
        """A prior on the field's LEARNED spatial parameters, as a scalar; None if none.

        Called once per training step and weighted by noise.smoothness. A field
        with nothing learned per location returns None, which the loss skips.
        """
        return None

    def entropy(self):
        """−∫_Ω log det σ(x)σ(x)ᵀ dx over the field's entropy domain, a scalar; None if none.

        Called once per training step and weighted by noise.entropy. A field with
        nothing learned, or no domain set, returns None, which the loss skips.
        """
        return None

    def _check(self, x: Tensor, dw: Tensor = None):
        """Shape guard shared by the concrete fields' public methods."""
        if x.dim() != 3:
            raise ValueError(f"points must be [B, N, D], got {tuple(x.shape)}")
        if dw is not None and dw.shape != (x.shape[0], self.channels):
            raise ValueError(
                f"increment must be [B, J] = [{x.shape[0]}, {self.channels}] "
                f"for points {tuple(x.shape)}, got {tuple(dw.shape)}"
            )


class NoiseAt:
    """A noise field at one point set x: σ(x), read more than once.

    A substep reads σ at its start point several times -- the displacement of
    its increment, and a path control's σ(q)ᵀ -- and for a kernel field every
    read rebuilds the same kernel matrix. ``noise.at(x)`` is where a field keeps
    what does not depend on the increment, so it is evaluated once; this default
    has nothing to keep and forwards to the field's own methods.

    Attributes:
        noise: the NoiseField
        points: x, [B, N, D]
    """

    def __init__(self, noise: NoiseField, points: Tensor):
        self.noise = noise
        self.points = points

    def displacement(self, dw: Tensor) -> Tensor:
        """σ(x) dw, [B, N, D]; see NoiseField.displacement."""
        return self.noise.displacement(self.points, dw)

    def adjoint(self, y: Tensor) -> Tensor:
        """σ(x)ᵀ y, [B, J]; see NoiseField.adjoint."""
        return self.noise.adjoint(self.points, y)

    def ito_correction(self) -> Tensor:
        """½ Σ_l (σ_l · ∇) σ_l (x), [B, N, D]; see NoiseField.ito_correction."""
        return self.noise.ito_correction(self.points)
