"""Kernel noise: fields σ_{c,e}(x) = λ_{c,e} k(|x − δ_c|) e_e around fixed centres δ_c.

One field per centre and per axis, so J = C·D and an increment dw [B, J] reads as a
[B, C, D] displacement vector attached to each centre. The frozen field it defines

    X(x) = Σ_c k(|x − δ_c|) (λ_c ⊙ dw_c)

is one [B,N,C] @ [B,C,D] product: O(N·C) per evaluation.

With C centres on a regular grid whose spacing is at most about the kernel radius,
the pointwise variance Σ_l |σ_l|² is nearly flat, so the noise is stationary: it
does not prefer one part of the domain. Near the edge of the grid the variance
falls off, and its gradient is a spurious Itô drift (``ito_correction``) pulling
points inwards. The margin pushes that edge away from the data.
"""

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseField
from src.resnet_lddmm.resnet_flow.noise_fields.kernels import RadialKernel

# How many amplitudes λ there are, as the shape they broadcast from to [C, D].
# shared: one λ (stochlandyn's reduced_parameters); per_direction: one per axis;
# per_centre: one per centre; per_channel: one per (centre, axis) field.
AMPLITUDE_MODES = ("shared", "per_direction", "per_centre", "per_channel")


def grid_centres(spatial_dim: int, spacing: float, domain: Tuple[float, float] = (0.0, 1.0),
                 margin: float = 0.0) -> Tensor:
    """Centres of a regular grid covering the cube [lo − margin, hi + margin]^D.

    The grid is symmetric about the domain's midpoint and has as many nodes per
    axis as it takes to reach both ends at the given spacing, so it covers at
    least the requested cube (by less than one spacing more).

    Args:
        spatial_dim: D
        spacing: distance between neighbouring centres, normalised units
        domain: (lo, hi), the per-axis interval the data are normalised into
        margin: how far past the domain the grid extends on every side

    Returns:
        [n^D, D] centres, in the default dtype
    """
    lo, hi = (float(v) for v in domain)
    if not hi > lo:
        raise ValueError(f"domain must be (lo, hi) with lo < hi, got {domain}")
    if not spacing > 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}")

    length = (hi - lo) + 2.0 * margin
    # The 1e-9 keeps a length that is an exact multiple of the spacing from
    # gaining a node to float round-off.
    n = int(math.ceil(length / spacing - 1e-9)) + 1
    axis = 0.5 * (lo + hi) + spacing * (torch.arange(n, dtype=torch.float64) - 0.5 * (n - 1))
    mesh = torch.meshgrid(*[axis] * spatial_dim, indexing="ij")
    return torch.stack(mesh, dim=-1).reshape(-1, spatial_dim).to(torch.get_default_dtype())


class KernelNoise(NoiseField):
    """Radial-kernel fields around arbitrary centres, one per centre and axis.

    The centres are a non-persistent buffer: they are rebuilt from configuration,
    so a checkpoint carries only the amplitudes. The amplitudes are log-
    parameterised (λ > 0 always) and are an nn.Parameter only when ``learn`` is
    set; otherwise a buffer, so they never reach an optimiser by accident. The
    state_dict key is ``log_amplitude`` either way.
    """

    def __init__(self, kernel: RadialKernel, centres, *, amplitude: float,
                 amplitudes: str = "shared", learn: bool = False):
        """
        Args:
            kernel: radial profile, see kernels.make_kernel
            centres: [C, D] field centres δ_c
            amplitude: initial λ (> 0) for every field
            amplitudes: one of AMPLITUDE_MODES
            learn: make the amplitudes a trainable parameter
        """
        super().__init__()
        centres = torch.as_tensor(centres, dtype=torch.get_default_dtype())
        if centres.dim() != 2 or centres.shape[0] == 0:
            raise ValueError(f"centres must be a non-empty [C, D] array, got {tuple(centres.shape)}")
        if amplitudes not in AMPLITUDE_MODES:
            raise ValueError(f"amplitudes must be one of {AMPLITUDE_MODES}, got {amplitudes!r}")
        if not amplitude > 0:
            raise ValueError(
                f"amplitude must be positive, got {amplitude}; for no noise use NoNoise"
            )

        self.kernel = kernel
        self.amplitudes = amplitudes
        self.learn = bool(learn)
        self.register_buffer("centres", centres, persistent=False)

        C, D = centres.shape
        shape = {"shared": (1, 1), "per_direction": (1, D),
                 "per_centre": (C, 1), "per_channel": (C, D)}[amplitudes]
        log_amplitude = torch.full(shape, math.log(amplitude))
        if self.learn:
            self.log_amplitude = nn.Parameter(log_amplitude)
        else:
            self.register_buffer("log_amplitude", log_amplitude)

    # -- shape -------------------------------------------------------------

    @property
    def spatial_dim(self) -> int:
        return self.centres.shape[1]

    @property
    def num_centres(self) -> int:
        return self.centres.shape[0]

    @property
    def channels(self) -> int:
        return self.num_centres * self.spatial_dim

    @property
    def amplitude(self) -> Tensor:
        """λ as [C, D]: row c scales the D fields of centre c, one per axis."""
        return self.log_amplitude.exp().expand(self.num_centres, self.spatial_dim)

    # -- NoiseField --------------------------------------------------------

    def displacement(self, x: Tensor, dw: Tensor) -> Tensor:
        self._check(x, dw)
        weights = self.amplitude * dw.reshape(-1, self.num_centres, self.spatial_dim)
        return self._kernel_matrix(x) @ weights

    def coefficients(self, x: Tensor) -> Tensor:
        self._check(x)
        B, N, D = x.shape
        eye = torch.eye(D, dtype=x.dtype, device=x.device)
        # σ_{c,e}(x)_d = k_c(x) λ_{c,e} [d == e], flattened with l = c·D + e to
        # match dw.view(B, C, D) in displacement.
        sigma = torch.einsum("bnc,ce,de->bndce", self._kernel_matrix(x), self.amplitude, eye)
        return sigma.reshape(B, N, D, self.channels)

    def ito_correction(self, x: Tensor) -> Tensor:
        """½ Σ_{c,e} λ²_{c,e} k_c ∂_e k_c e_e, in closed form.

        With ∇k_c = g_c (x − δ_c) (kernels.gradient_scale), component e is
        ½ Σ_c λ²_{c,e} k_c g_c (x_e − δ_{c,e}): two [N,C] @ [C,D] products.
        """
        self._check(x)
        r = self._distances(x)
        a = self.kernel(r) * self.kernel.gradient_scale(r)
        lam2 = self.amplitude.pow(2)
        return 0.5 * (x * (a @ lam2) - a @ (lam2 * self.centres))

    def variance(self, x: Tensor) -> Tensor:
        self._check(x)
        return self._kernel_matrix(x).pow(2) @ self.amplitude.pow(2).sum(dim=-1)

    # -- internals ---------------------------------------------------------

    def _distances(self, x: Tensor) -> Tensor:
        """|x_n − δ_c| as [B, N, C].

        The direct (non-matmul) cdist: every entry is computed from its own
        difference, so a point's distances do not depend on which other points
        share the batch, and the backward is 0 rather than NaN on a centre.
        """
        B, N, D = x.shape
        if D != self.spatial_dim:
            raise ValueError(
                f"points are {D}D but the noise field's centres are {self.spatial_dim}D"
            )
        r = torch.cdist(x.reshape(B * N, D), self.centres,
                        compute_mode="donot_use_mm_for_euclid_dist")
        return r.view(B, N, self.num_centres)

    def _kernel_matrix(self, x: Tensor) -> Tensor:
        """k(|x_n − δ_c|) as [B, N, C]."""
        return self.kernel(self._distances(x))

    def extra_repr(self) -> str:
        return (f"kernel={self.kernel!r}, centres={self.num_centres}, "
                f"dim={self.spatial_dim}, amplitudes={self.amplitudes!r}, learn={self.learn}")


class KernelGridNoise(KernelNoise):
    """KernelNoise with its centres on a regular grid over the data domain.

    Keep spacing <= about the kernel radius: coarser grids leave the variance
    visibly bumpy between centres, and the noise then prefers some places.
    """

    def __init__(self, kernel: RadialKernel, spatial_dim: int, spacing: float, *,
                 domain: Sequence[float] = (0.0, 1.0), margin: float = 0.0,
                 amplitude: float, amplitudes: str = "shared", learn: bool = False):
        """
        Args:
            kernel: radial profile, see kernels.make_kernel
            spatial_dim: D
            spacing: centre spacing, normalised units
            domain: (lo, hi) per-axis interval the data are normalised into
            margin: grid extends this far past the domain on every side
            amplitude, amplitudes, learn: as KernelNoise
        """
        super().__init__(
            kernel, grid_centres(spatial_dim, spacing, tuple(domain), margin),
            amplitude=amplitude, amplitudes=amplitudes, learn=learn,
        )
        self.spacing = float(spacing)
        self.domain = tuple(float(v) for v in domain)
        self.margin = float(margin)

    def extra_repr(self) -> str:
        return (f"{super().extra_repr()}, spacing={self.spacing}, "
                f"domain={self.domain}, margin={self.margin}")
