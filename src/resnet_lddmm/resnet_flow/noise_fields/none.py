"""NoNoise: the null noise field, J = 0.

The default for a flow that has no noise. Drivers recognise it through ``is_null``
and do no arithmetic at all, so a deterministic run stays bit-identical to one
that never heard of noise -- the methods below exist so NoNoise still honours the
contract when someone calls them directly.
"""

from torch import Tensor

from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseField


class NoNoise(NoiseField):
    """σ ≡ 0: no channels, no parameters, any dimension."""

    @property
    def channels(self) -> int:
        return 0

    @property
    def is_null(self) -> bool:
        return True

    def displacement(self, x: Tensor, dw: Tensor) -> Tensor:
        self._check(x, dw)
        return x.new_zeros(x.shape)

    def coefficients(self, x: Tensor) -> Tensor:
        self._check(x)
        return x.new_zeros(*x.shape, 0)

    def ito_correction(self, x: Tensor) -> Tensor:
        self._check(x)
        return x.new_zeros(x.shape)
