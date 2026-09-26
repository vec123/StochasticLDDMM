"""Brownian paths: the random part of one realisation, drawn once and then shared.

A path holds every increment a flow will consume: K drift steps, each split into R
Brownian increments, for B shapes, in J channels. Drawing it up front (instead of
inside the integrator) is what lets the forward map, its inverse, a full-
resolution recompute and every chunk of an apply run on the SAME noise.

Time runs over [0, 1] as in the integrators, so dt = 1/K and each increment is
N(0, dt/R) per channel.
"""

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class PathSpec:
    """The shape of a path: what a flow needs, before any randomness.

    Attributes:
        steps: K, drift steps over [0, 1]
        resolution: R, Brownian increments per drift step
        batch: B, shapes (each has its own independent path)
        channels: J, the noise field's number of fields
    """

    steps: int
    resolution: int
    batch: int
    channels: int

    def __post_init__(self):
        for name in ("steps", "resolution", "batch"):
            if getattr(self, name) < 1:
                raise ValueError(f"PathSpec.{name} must be >= 1, got {getattr(self, name)}")
        if self.channels < 0:
            raise ValueError(f"PathSpec.channels must be >= 0, got {self.channels}")

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        """(K, R, B, J), the shape of BrownianPath.dw."""
        return (self.steps, self.resolution, self.batch, self.channels)

    @property
    def dt(self) -> float:
        """1/K, the drift step."""
        return 1.0 / self.steps

    @property
    def increment_variance(self) -> float:
        """dt/R, the variance of one increment in one channel."""
        return self.dt / self.resolution


@dataclass(frozen=True, eq=False)
class BrownianPath:
    """Increments ΔW_{k,r} of a J-dimensional Brownian motion, per shape.

    Immutable: every transformation returns a new path, so a realisation that
    holds one can never see it change under it.

    Attributes:
        dw: [K, R, B, J]; entry [k, r] is the r-th increment inside drift step k
        is_zero: all increments are zero AND known to be. Drivers use this to do no
            arithmetic at all, so a zero path is exactly the deterministic flow.
    """

    dw: Tensor
    is_zero: bool = False

    def __post_init__(self):
        if self.dw.dim() != 4:
            raise ValueError(f"dw must be [K, R, B, J], got {tuple(self.dw.shape)}")

    # -- construction ------------------------------------------------------

    @classmethod
    def zeros(cls, spec: PathSpec, dtype=None, device=None) -> "BrownianPath":
        """The zero path: the drift alone."""
        return cls(torch.zeros(spec.shape, dtype=dtype, device=device), is_zero=True)

    # -- shape -------------------------------------------------------------

    @property
    def spec(self) -> PathSpec:
        return PathSpec(*self.dw.shape)

    @property
    def steps(self) -> int:
        return self.dw.shape[0]

    @property
    def resolution(self) -> int:
        return self.dw.shape[1]

    @property
    def batch(self) -> int:
        return self.dw.shape[2]

    @property
    def channels(self) -> int:
        return self.dw.shape[3]

    # -- access ------------------------------------------------------------

    def increment(self, k: int, r: int) -> Tensor:
        """ΔW_{k,r}: [B, J]."""
        return self.dw[k, r]

    def total(self) -> Tensor:
        """W_1 − W_0, the sum of all increments: [B, J]."""
        return self.dw.sum(dim=(0, 1))

    # -- transformations ---------------------------------------------------

    def shifted(self, h: Tensor) -> "BrownianPath":
        """The path of W + ∫h dt for a control h piecewise constant per drift step.

        This is how a posterior enters (Girsanov): ΔW_{k,r} += h_k · dt/R. The
        integrators never know; they just see different increments.

        Args:
            h: [B, K, J], one control vector per shape and drift step
        """
        K, R, B, J = self.dw.shape
        if h.shape != (B, K, J):
            raise ValueError(f"control must be [B, K, J] = [{B}, {K}, {J}], got {tuple(h.shape)}")
        drift = h.permute(1, 0, 2).unsqueeze(1) * (1.0 / (K * R))
        return BrownianPath(self.dw + drift)

    def antithetic(self) -> "BrownianPath":
        """−W: as likely as W, and the odd part of any estimator cancels between them."""
        return BrownianPath(-self.dw, is_zero=self.is_zero)

    def repeat(self, m: int) -> "BrownianPath":
        """Each shape's path m times in a row: B -> B·m, like code.repeat_interleave(m)."""
        return BrownianPath(self.dw.repeat_interleave(m, dim=2), is_zero=self.is_zero)

    def coarsened(self, factor: int) -> "BrownianPath":
        """The same Brownian motion seen at R/factor increments per drift step.

        Consecutive groups of ``factor`` increments are summed, so the coarse path is
        the fine one sampled more sparsely -- not a new draw. Convergence tests
        compare a coarse and a fine solve along one path this way.
        """
        K, R, B, J = self.dw.shape
        if factor < 1 or R % factor:
            raise ValueError(f"factor must divide the resolution R={R}, got {factor}")
        coarse = self.dw.reshape(K, R // factor, factor, B, J).sum(dim=2)
        return BrownianPath(coarse, is_zero=self.is_zero)

    def detach(self) -> "BrownianPath":
        return BrownianPath(self.dw.detach(), is_zero=self.is_zero)

    def to(self, *args, **kwargs) -> "BrownianPath":
        """As Tensor.to: device and/or dtype."""
        return BrownianPath(self.dw.to(*args, **kwargs), is_zero=self.is_zero)

    @staticmethod
    def cat(paths) -> "BrownianPath":
        """Paths of the same K, R, J side by side along the batch."""
        paths = list(paths)
        return BrownianPath(torch.cat([p.dw for p in paths], dim=2),
                            is_zero=all(p.is_zero for p in paths))
