"""Brownian paths: the random part of one realisation, drawn once and then shared.

A path holds every increment a flow will consume: K drift steps, each split into R
Brownian increments, for B shapes, in J channels. Drawing it up front (instead of
inside the integrator) is what lets the forward map, its inverse, a full-
resolution recompute and every chunk of an apply run on the SAME noise.

Time runs over [0, 1] as in the integrators, so dt = 1/K and each increment is
N(0, dt/R) per channel.

A time grid (``grid``) makes the substeps unequal: block k then has len(grid[k])
substeps covering the fractions grid[k] of it, and substep r's increment is
N(0, dt·grid[k][r]). R is the most substeps any block has; a block with fewer
leaves the rest of its row zero, and the integrators never visit it.
``time_grid`` builds the one the flows use: every block split evenly but the last,
whose substeps halve towards t = 1, where a guided posterior needs them.
"""

import dataclasses
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

# Per drift block, the fractions of it its substeps cover, in order; None for R
# equal substeps in every block.
Grid = Optional[Tuple[Tuple[float, ...], ...]]


def graded_fractions(n: int) -> Tuple[float, ...]:
    """n substeps of one block, halving towards its end: 1/2, 1/4, ..., 2^-(n-1), 2^-(n-1).

    Each substep is as long as the time left after it (the last excepted), so a
    guided control, whose gain grows like 1/(1 − t), stays as accurate on every one.
    """
    if n < 1:
        raise ValueError(f"a block needs at least one substep, got {n}")
    if n == 1:
        return (1.0,)
    return tuple(2.0 ** -j for j in range(1, n)) + (2.0 ** -(n - 1),)


def time_grid(steps: int, substeps: int, last: int = 0) -> Grid:
    """The flows' grid: ``substeps`` equal substeps per block, ``last`` graded ones in
    the last block (graded_fractions). None when ``last`` is 0: the uniform grid.
    """
    if last < 0:
        raise ValueError(f"last must be >= 0, got {last}")
    if not last:
        return None
    return ((1.0 / substeps,) * substeps,) * (steps - 1) + (graded_fractions(last),)


def _check_grid(grid: Grid, steps: int, resolution: int):
    if grid is None:
        return
    if len(grid) != steps:
        raise ValueError(f"the grid has {len(grid)} blocks but the path {steps}")
    if max(len(block) for block in grid) != resolution:
        raise ValueError(f"the grid's longest block has {max(len(b) for b in grid)} "
                         f"substeps but the path's resolution is {resolution}")
    for k, block in enumerate(grid):
        if not block or min(block) <= 0 or abs(sum(block) - 1.0) > 1e-9:
            raise ValueError(f"block {k} of the grid must be positive fractions summing "
                             f"to 1, got {block}")


class _TimeGrid:
    """Where the substeps of each drift block fall, for classes with steps,
    resolution and grid."""

    def substeps(self, k: int) -> int:
        """How many substeps block k has."""
        return self.resolution if self.grid is None else len(self.grid[k])

    def fraction(self, k: int, r: int) -> float:
        """The fraction of block k that substep r covers."""
        return 1.0 / self.resolution if self.grid is None else self.grid[k][r]

    def start(self, k: int, r: int) -> float:
        """The fraction of block k gone by when substep r starts."""
        return r / self.resolution if self.grid is None else sum(self.grid[k][:r])

    def fractions(self, dtype=None, device=None) -> Tensor:
        """fraction(k, r) as [K, R]; 0 where a block has no substep r."""
        table = torch.zeros(self.steps, self.resolution, dtype=dtype, device=device)
        for k in range(self.steps):
            for r in range(self.substeps(k)):
                table[k, r] = self.fraction(k, r)
        return table


@dataclass(frozen=True)
class PathSpec(_TimeGrid):
    """The shape of a path: what a flow needs, before any randomness.

    Attributes:
        steps: K, drift steps over [0, 1]
        resolution: R, Brownian increments per drift step (the most, with a grid)
        batch: B, shapes (each has its own independent path)
        channels: J, the noise field's number of fields
        grid: per block, the fractions of it its substeps cover; None for R
            equal ones (see time_grid)
    """

    steps: int
    resolution: int
    batch: int
    channels: int
    grid: Grid = None

    def __post_init__(self):
        for name in ("steps", "resolution", "batch"):
            if getattr(self, name) < 1:
                raise ValueError(f"PathSpec.{name} must be >= 1, got {getattr(self, name)}")
        if self.channels < 0:
            raise ValueError(f"PathSpec.channels must be >= 0, got {self.channels}")
        _check_grid(self.grid, self.steps, self.resolution)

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
        """dt/R, the variance of one increment in one channel; uniform grids only."""
        if self.grid is not None:
            raise ValueError("the increments of a graded grid differ in variance; "
                             "use variances()")
        return self.dt / self.resolution

    def variances(self, dtype=None) -> Tensor:
        """The variance of increment [k, r] in one channel, [K, R]: dt·fraction(k, r)."""
        return self.fractions(dtype) * self.dt


@dataclass(frozen=True, eq=False)
class BrownianPath(_TimeGrid):
    """Increments ΔW_{k,r} of a J-dimensional Brownian motion, per shape.

    Immutable: every transformation returns a new path, so a realisation that
    holds one can never see it change under it.

    Attributes:
        dw: [K, R, B, J]; entry [k, r] is the r-th increment inside drift step k
        is_zero: all increments are zero AND known to be. Drivers use this to do no
            arithmetic at all, so a zero path is exactly the deterministic flow.
        grid: the time grid the increments were drawn on; None for R equal
            substeps per block (see time_grid)
    """

    dw: Tensor
    is_zero: bool = False
    grid: Grid = None

    def __post_init__(self):
        if self.dw.dim() != 4:
            raise ValueError(f"dw must be [K, R, B, J], got {tuple(self.dw.shape)}")
        _check_grid(self.grid, self.dw.shape[0], self.dw.shape[1])

    # -- construction ------------------------------------------------------

    @classmethod
    def zeros(cls, spec: PathSpec, dtype=None, device=None) -> "BrownianPath":
        """The zero path: the drift alone."""
        return cls(torch.zeros(spec.shape, dtype=dtype, device=device), is_zero=True,
                   grid=spec.grid)

    def _with(self, dw: Tensor, is_zero: bool) -> "BrownianPath":
        """A path on this one's grid."""
        return dataclasses.replace(self, dw=dw, is_zero=is_zero)

    # -- shape -------------------------------------------------------------

    @property
    def spec(self) -> PathSpec:
        return PathSpec(*self.dw.shape, grid=self.grid)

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

        This is how a posterior enters (Girsanov): ΔW_{k,r} += h_k · dt/R, or
        h_k · dt·fraction(k, r) on a graded grid. The integrators never know; they
        just see different increments.

        Args:
            h: [B, K, J], one control vector per shape and drift step
        """
        K, R, B, J = self.dw.shape
        if h.shape != (B, K, J):
            raise ValueError(f"control must be [B, K, J] = [{B}, {K}, {J}], got {tuple(h.shape)}")
        if self.grid is None:
            drift = h.permute(1, 0, 2).unsqueeze(1) * (1.0 / (K * R))
        else:
            widths = self.fractions(h.dtype, h.device) / K                  # [K, R]
            drift = h.permute(1, 0, 2).unsqueeze(1) * widths[:, :, None, None]
        return self._with(self.dw + drift, is_zero=False)

    def antithetic(self) -> "BrownianPath":
        """−W: as likely as W, and the odd part of any estimator cancels between them."""
        return self._with(-self.dw, is_zero=self.is_zero)

    def repeat(self, m: int) -> "BrownianPath":
        """Each shape's path m times in a row: B -> B·m, like code.repeat_interleave(m)."""
        return self._with(self.dw.repeat_interleave(m, dim=2), is_zero=self.is_zero)

    def coarsened(self, factor: int) -> "BrownianPath":
        """The same Brownian motion seen at R/factor increments per drift step.

        Consecutive groups of ``factor`` increments are summed, so the coarse path is
        the fine one sampled more sparsely -- not a new draw. Convergence tests
        compare a coarse and a fine solve along one path this way. Uniform grids
        only.
        """
        K, R, B, J = self.dw.shape
        if self.grid is not None:
            raise ValueError("coarsened needs a uniform grid")
        if factor < 1 or R % factor:
            raise ValueError(f"factor must divide the resolution R={R}, got {factor}")
        coarse = self.dw.reshape(K, R // factor, factor, B, J).sum(dim=2)
        return BrownianPath(coarse, is_zero=self.is_zero)

    def detach(self) -> "BrownianPath":
        return self._with(self.dw.detach(), is_zero=self.is_zero)

    def to(self, *args, **kwargs) -> "BrownianPath":
        """As Tensor.to: device and/or dtype."""
        return self._with(self.dw.to(*args, **kwargs), is_zero=self.is_zero)

    @staticmethod
    def cat(paths) -> "BrownianPath":
        """Paths of the same K, R, J and grid side by side along the batch."""
        paths = list(paths)
        if any(p.grid != paths[0].grid for p in paths):
            raise ValueError("paths on different time grids cannot be concatenated")
        return BrownianPath(torch.cat([p.dw for p in paths], dim=2),
                            is_zero=all(p.is_zero for p in paths), grid=paths[0].grid)
