"""Dynamics: the SDE one realisation of the flow integrates.

    dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l,   t ∈ [0, 1]

bundled with everything that is fixed for one realisation: the drift network and
its code z, the noise field σ and the Brownian path W. Integrators take one of
these and nothing else, so every scheme sees the same model and differs only in
how it discretises it.

Time grid. The drift has K blocks (one per ResNet step for a time-varying field),
block k acting on [t_k, t_{k+1}), dt = 1/K. The path splits each block into R
Brownian increments, and the self-stepping schemes take one substep of h = dt/R
per increment, using block k's drift throughout block k. R = 1 is the ResNet's own
grid: one step per block. A path on a graded time grid (noise_fields.time_grid)
gives block k substeps(k) substeps of unequal widths width(k, r) instead.

Deterministic realisations -- no noise field, no path, or the zero path -- are
recognised here (``is_deterministic``) so every scheme can skip the noise without
doing arithmetic on zeros, which keeps them bit-identical to a scheme that never
had noise.

Control. A path posterior steers the noise: substep r of block k draws its
increment from N(u·h, h·LLᵀ) instead of the prior's N(0, h·I), so it uses
u(k, r, q)·h + L ΔW_{k,r}, with u and L evaluated at the substep's START point q
(non-anticipative, as Girsanov requires). A control returns the rate u alone
(L = I: the path is W + ∫ u dt) or a Steering that also narrows the increment. It
is called as u(k, r, here) with here = noise.at(q), the noise field at q, so the
control reads σ(q)ᵀ from the same evaluation the step displaces with. The
stepping schemes apply it and report its KL to the prior per shape
(Trajectory.control_energy): ½∫|u|² dt, plus ½(tr LLᵀ − J − log det LLᵀ) per
narrowed increment.
"""

import dataclasses
from typing import Callable, Optional

import torch
from torch import Tensor

from src.resnet_lddmm.resnet_flow.noise_fields import BrownianPath, NoiseAt, NoiseField, NoNoise


@dataclasses.dataclass(frozen=True)
class Steering:
    """One substep's increment under a control: N(rate·h, h·spread spreadᵀ).

    Attributes:
        rate: u, [B, J]
        spread: L, [B, J, J], lower triangular with a positive diagonal; None for I,
            the prior's spread
    """

    rate: Tensor
    spread: Optional[Tensor] = None


@dataclasses.dataclass(frozen=True, eq=False)
class Dynamics:
    """Drift, noise and path of one realisation.

    Attributes:
        field: the drift network, called as field(x, step=k, code=code) -> [B, N, D]
        steps: K, the number of drift blocks over [0, 1]
        code: [B, n_z] per-shape code, or None for an unconditioned field
        noise: the noise field σ; NoNoise for none
        path: the Brownian increments, [K, R, B, J]; None for no noise
        control: u(k, r, here) -> [B, J] or a Steering, the path control of a
            path posterior, with here = noise.at(q) at the substep's start
            points q; None for the prior. Needs a noise field and a path.
    """

    field: Callable
    steps: int
    code: Optional[Tensor] = None
    noise: NoiseField = dataclasses.field(default_factory=NoNoise)
    path: Optional[BrownianPath] = None
    control: Optional[Callable] = None
    record_bridge: bool = False
    bridge_increments: list = dataclasses.field(default_factory=list, repr=False, compare=False)
    bridge_log_ratios: list = dataclasses.field(default_factory=list, repr=False, compare=False)

    def __post_init__(self):
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.control is not None and (self.path is None or self.noise.is_null):
            raise ValueError("a control steers the noise path, so it needs a noise "
                             "field and a path")
        if self.path is None:
            return
        if self.path.steps != self.steps:
            raise ValueError(
                f"path has {self.path.steps} drift steps but the dynamics has {self.steps}"
            )
        if self.path.channels != self.noise.channels:
            raise ValueError(
                f"path has {self.path.channels} channels but the noise field has "
                f"{self.noise.channels}"
            )

    # -- time grid ---------------------------------------------------------

    @property
    def resolution(self) -> int:
        """R, substeps (Brownian increments) per drift block; 1 without a path.

        On a graded grid, the most any block has (see substeps).
        """
        return 1 if self.path is None else self.path.resolution

    @property
    def dt(self) -> float:
        """1/K, one drift block."""
        return 1.0 / self.steps

    @property
    def substep(self) -> float:
        """h = dt/R, one Brownian increment. Uniform grids only; see width."""
        if self.path is not None and self.path.grid is not None:
            raise ValueError("this path's substeps differ in width; use width(k, r)")
        return self.dt / self.resolution

    def substeps(self, k: int) -> int:
        """How many substeps block k has; 1 without a path."""
        return 1 if self.path is None else self.path.substeps(k)

    def fraction(self, k: int, r: int) -> float:
        """The fraction of block k that substep r covers."""
        return 1.0 if self.path is None else self.path.fraction(k, r)

    def width(self, k: int, r: int) -> float:
        """h, the length of substep r of block k: dt/R on a uniform grid."""
        if self.path is None or self.path.grid is None:
            return self.substep
        return self.dt * self.path.fraction(k, r)

    @property
    def is_deterministic(self) -> bool:
        """No noise to apply: null field, no path, or a zero path without a control."""
        return (self.noise.is_null or self.path is None
                or (self.path.is_zero and self.control is None))

    # -- evaluation --------------------------------------------------------

    def drift(self, x: Tensor, k: int) -> Tensor:
        """v_k(x): block k of the drift network, [B, N, D]."""
        return self.field(x, step=k, code=self.code)

    def increment(self, k: int, r: int) -> Tensor:
        """ΔW_{k,r}, [B, J]: the path's own increment, without any control."""
        return self.path.increment(k, r)

    def controlled_increment(self, k: int, r: int, here: NoiseAt):
        """The increment substep r of block k applies at q, and its KL to the prior's.

        Args:
            here: the noise field at the substep's start point q (noise.at(q)),
                which the control reads q and σ(q)ᵀ from

        Returns:
            (u·h + L ΔW [B, J], ½|u|²h + ½(tr LLᵀ − J − log det LLᵀ) [B]), L = I for
            a control that returns the rate alone; without a control, (ΔW, None)
        """
        dw = self.path.increment(k, r)
        if self.control is None:
            if self.record_bridge:
                self.bridge_increments.append((k, r, dw))
                self.bridge_log_ratios.append(dw.new_zeros(dw.shape[0]))
            return dw, None
        steering = self.control(k, r, here)
        if not isinstance(steering, Steering):
            steering = Steering(steering)
        u, L = steering.rate, steering.spread
        h = self.width(k, r)
        cost = 0.5 * h * u.pow(2).sum(-1)
        if L is None:
            effective = dw + h * u
            if self.record_bridge:
                ratio = 0.5 * (dw.pow(2).sum(-1) - effective.pow(2).sum(-1)) / h
                self.bridge_increments.append((k, r, effective))
                self.bridge_log_ratios.append(ratio)
            return effective, cost
        log_det = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)
        cost = cost + 0.5 * (L.pow(2).sum((-2, -1)) - L.shape[-1] - log_det)
        effective = (L @ dw.unsqueeze(-1)).squeeze(-1) + h * u
        if self.record_bridge:
            ratio = (0.5 * (dw.pow(2).sum(-1) - effective.pow(2).sum(-1)) / h
                     + 0.5 * log_det)
            self.bridge_increments.append((k, r, effective))
            self.bridge_log_ratios.append(ratio)
        return effective, cost

    def check(self, q: Tensor):
        """Points must be one [B, N, D] batch, B the path's."""
        if q.dim() != 3:
            raise ValueError(f"points must be [B, N, D], got {tuple(q.shape)}")
        if self.path is not None and q.shape[0] != self.path.batch:
            raise ValueError(
                f"points carry a batch of {q.shape[0]} but the path has {self.path.batch}"
            )
