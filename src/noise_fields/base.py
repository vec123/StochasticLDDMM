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

    ``displacement`` is the hot path. ``coefficients``, ``ito_correction`` and
    ``covariance`` exist for tests and diagnostics; the step does not need them.
    """

    @property
    @abc.abstractmethod
    def channels(self) -> int:
        """J, the number of fields σ_l, i.e. the dimension of the Brownian motion."""

    @property
    def is_null(self) -> bool:
        """True for a field that is identically zero, so a driver can skip it."""
        return False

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

    def _check(self, x: Tensor, dw: Tensor = None):
        """Shape guard shared by the concrete fields' public methods."""
        if x.dim() != 3:
            raise ValueError(f"points must be [B, N, D], got {tuple(x.shape)}")
        if dw is not None and dw.shape != (x.shape[0], self.channels):
            raise ValueError(
                f"increment must be [B, J] = [{x.shape[0]}, {self.channels}] "
                f"for points {tuple(x.shape)}, got {tuple(dw.shape)}"
            )
