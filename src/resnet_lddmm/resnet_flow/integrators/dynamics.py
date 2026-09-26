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
grid: one step per block.

Deterministic realisations -- no noise field, no path, or the zero path -- are
recognised here (``is_deterministic``) so every scheme can skip the noise without
doing arithmetic on zeros, which keeps them bit-identical to a scheme that never
had noise.
"""

import dataclasses
from typing import Callable, Optional

from torch import Tensor

from src.resnet_lddmm.resnet_flow.noise_fields import BrownianPath, NoiseField, NoNoise


@dataclasses.dataclass(frozen=True, eq=False)
class Dynamics:
    """Drift, noise and path of one realisation.

    Attributes:
        field: the drift network, called as field(x, step=k, code=code) -> [B, N, D]
        steps: K, the number of drift blocks over [0, 1]
        code: [B, n_z] per-shape code, or None for an unconditioned field
        noise: the noise field σ; NoNoise for none
        path: the Brownian increments, [K, R, B, J]; None for no noise
    """

    field: Callable
    steps: int
    code: Optional[Tensor] = None
    noise: NoiseField = dataclasses.field(default_factory=NoNoise)
    path: Optional[BrownianPath] = None

    def __post_init__(self):
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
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
        """R, substeps (Brownian increments) per drift block; 1 without a path."""
        return 1 if self.path is None else self.path.resolution

    @property
    def dt(self) -> float:
        """1/K, one drift block."""
        return 1.0 / self.steps

    @property
    def substep(self) -> float:
        """h = dt/R, one Brownian increment."""
        return self.dt / self.resolution

    @property
    def is_deterministic(self) -> bool:
        """No noise to apply: null field, no path, or a path known to be zero."""
        return self.noise.is_null or self.path is None or self.path.is_zero

    # -- evaluation --------------------------------------------------------

    def drift(self, x: Tensor, k: int) -> Tensor:
        """v_k(x): block k of the drift network, [B, N, D]."""
        return self.field(x, step=k, code=self.code)

    def increment(self, k: int, r: int) -> Tensor:
        """ΔW_{k,r}, [B, J]."""
        return self.path.increment(k, r)

    def check(self, q: Tensor):
        """Points must be one [B, N, D] batch, B the path's."""
        if q.dim() != 3:
            raise ValueError(f"points must be [B, N, D], got {tuple(q.shape)}")
        if self.path is not None and q.shape[0] != self.path.batch:
            raise ValueError(
                f"points carry a batch of {q.shape[0]} but the path has {self.path.batch}"
            )
