"""Radial kernels k(r) for the spatial profile of a noise field.

Every kernel here is normalised the same way:

    k(0) = 1,    k(r) = 1 - r² / (2ρ²) + o(r²)

so the radius ρ is the Gaussian's standard deviation for ALL of them. What that buys:
the Jacobian of a noise field near a centre, and with it the local deformation and
the Itô correction, has the same scale whichever kernel is picked, so swapping the
kernel changes the tails and the smoothness, not how hard the noise pushes. (The
textbook Matérn length scale ℓ is √3 ρ for Matérn 3/2 and √(5/3) ρ for 5/2.)

All four are C² as functions of x ∈ R^D, which the Stratonovich step needs: its
correction term is (σ·∇)σ.

Kernels take DISTANCES r, not squared distances: the gradient of √(r²) at r = 0 is
0 · ∞ in autograd, and a point sitting exactly on a centre is not rare on a regular
grid. Callers get r from ``torch.cdist``, whose backward returns 0 there.
"""

import abc
import math

import torch
from torch import Tensor


class RadialKernel(abc.ABC):
    """k(x, δ) = f(|x − δ| / ρ), with f normalised as in the module docstring.

    Not an nn.Module: the radius is fixed configuration, not a parameter.

    Subclasses implement the profile f(s) and the ratio f'(s)/s, both of the scaled
    distance s = r/ρ. The ratio rather than f' because it is what the gradient
    needs, and it stays finite at s = 0 where f'(s) (x−δ)/r is 0/0.
    """

    name: str
    support: float = math.inf  # in units of ρ; k(r) = 0 for r >= support · ρ
    # k(|x − δ|) = Π_d k(|x_d − δ_d|): true of the Gaussian alone. On a grid of
    # centres the kernel matrix is then an outer product of one factor per axis
    # (KernelGridNoise), D·n evaluations per point instead of n^D.
    separable: bool = False

    def __init__(self, radius: float):
        if not radius > 0:
            raise ValueError(f"kernel radius must be positive, got {radius}")
        self.radius = float(radius)

    def __call__(self, r: Tensor) -> Tensor:
        """k(r) for distances r >= 0, any shape."""
        return self.profile(r / self.radius)

    def gradient_scale(self, r: Tensor) -> Tensor:
        """g(r) such that ∇_x k(|x − δ|) = g(r) · (x − δ).

        Equal to k'(r)/r away from 0, and to its limit -1/ρ² at the centre.
        """
        return self.slope_ratio(r / self.radius) / self.radius ** 2

    def along_axis(self, offset: Tensor) -> Tensor:
        """The factor one axis contributes for signed offsets x_d − δ_d; separable kernels only."""
        raise NotImplementedError(f"{type(self).__name__} is not separable")

    @abc.abstractmethod
    def profile(self, s: Tensor) -> Tensor:
        """f(s), s = r/ρ >= 0."""

    @abc.abstractmethod
    def slope_ratio(self, s: Tensor) -> Tensor:
        """f'(s)/s, with its limit f''(0) = -1 at s = 0."""

    def __repr__(self):
        return f"{type(self).__name__}(radius={self.radius})"


class Gaussian(RadialKernel):
    """f(s) = exp(-s²/2). Smooth everywhere; infinite support."""

    name = "gaussian"
    separable = True

    def along_axis(self, offset):
        return self.profile(offset / self.radius)

    def profile(self, s):
        return torch.exp(-0.5 * s * s)

    def slope_ratio(self, s):
        return -torch.exp(-0.5 * s * s)


class Matern32(RadialKernel):
    """f(s) = (1 + s) exp(-s). Matérn ν = 3/2 at ℓ = √3 ρ; C² but not C³ at 0."""

    name = "matern32"

    def profile(self, s):
        return (1.0 + s) * torch.exp(-s)

    def slope_ratio(self, s):
        return -torch.exp(-s)


class Matern52(RadialKernel):
    """f(s) = (1 + a + a²/3) exp(-a), a = √3 s. Matérn ν = 5/2 at ℓ = √(5/3) ρ."""

    name = "matern52"

    def profile(self, s):
        a = math.sqrt(3.0) * s
        return (1.0 + a + a * a / 3.0) * torch.exp(-a)

    def slope_ratio(self, s):
        a = math.sqrt(3.0) * s
        return -(1.0 + a) * torch.exp(-a)


class CubicBSpline(RadialKernel):
    """The cubic B-spline, compactly supported on r < 2√3 ρ.

    In u = s/√3 (the spline's own knot spacing):

        f = 1 − 3/2 u² + 3/4 u³     for u < 1
        f = 1/4 (2 − u)³            for 1 <= u < 2
        f = 0                       beyond

    C² everywhere, including at both knots. Compact support is what makes a large
    grid cheap later: each point sees only the centres within 2√3 ρ.
    """

    name = "cubic_bspline"
    support = 2.0 * math.sqrt(3.0)

    def profile(self, s):
        u = s / math.sqrt(3.0)
        inner = 1.0 - 1.5 * u * u + 0.75 * u * u * u
        outer = 0.25 * torch.clamp(2.0 - u, min=0.0) ** 3
        return torch.where(u < 1.0, inner, outer)

    def slope_ratio(self, s):
        # f'(s)/s = (df/du)/(3u); the inner branch simplifies to -1 + 3/4 u, which is
        # finite at u = 0. The outer branch is only selected for u >= 1, but
        # torch.where evaluates both, so its division is guarded against u = 0.
        u = s / math.sqrt(3.0)
        inner = -1.0 + 0.75 * u
        outer = -0.25 * torch.clamp(2.0 - u, min=0.0) ** 2 / torch.clamp(u, min=1.0)
        return torch.where(u < 1.0, inner, outer)


KERNELS = {cls.name: cls for cls in (Gaussian, Matern32, Matern52, CubicBSpline)}


def make_kernel(name: str, radius: float) -> RadialKernel:
    """Kernel by config name: gaussian | matern32 | matern52 | cubic_bspline."""
    try:
        return KERNELS[name](radius)
    except KeyError:
        raise ValueError(
            f"unknown kernel {name!r}; choose one of {sorted(KERNELS)}"
        ) from None
