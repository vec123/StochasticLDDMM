"""Kernel noise: fields σ_{c,e}(x) = k(|x − δ_c|) L_c e_e around fixed centres δ_c.

One field per centre and per axis, so J = C·D and an increment dw [B, J] reads as a
[B, C, D] displacement vector attached to each centre. The frozen field it defines

    X(x) = Σ_c k(|x − δ_c|) L_c dw_c

is one [B,N,C] @ [B,C,D] product: O(N·C) per evaluation. On a grid, a Gaussian's
kernel matrix is built as an outer product of one factor per axis (separable), and
``at(x)`` builds it once for every read at the same points. L_c is the centre's
amplitude: diagonal, L_c = diag(λ_c), in every mode but ``per_centre_matrix``, where
it is a full lower-triangular factor and the centre's local noise covariance
A_c = L_c L_cᵀ is an ellipse of any orientation.

Those modes give every centre channels of its own, so two points covary only through
centres both are near: correlation dies off beyond a few kernel radii. The ``mixing``
mode instead has J channels shared by all centres, channel l being the field
Σ_c k_c(x) M_c[:, l] with M_c ∈ R^{D×J}. Centres then covary as M_c M_c'ᵀ, and
distant points can move together. The per-centre modes are its special case
J = C·D with M block-diagonal.

With C centres on a regular grid whose spacing is at most about the kernel radius,
the pointwise variance Σ_l |σ_l|² is nearly flat, so the noise is stationary: it
does not prefer one part of the domain. Near the edge of the grid the variance
falls off, and its gradient is a spurious Itô drift (``ito_correction``) pulling
points inwards. The margin pushes that edge away from the data.
"""

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd.function import once_differentiable

from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseAt, NoiseField
from src.resnet_lddmm.resnet_flow.noise_fields.kernels import RadialKernel


class _Distances(torch.autograd.Function):
    """|x_m − δ_c| as [M, C]: torch.cdist forward, an analytic backward.

    The forward is cdist in its direct (non-matmul) mode, so every entry is computed
    from its own difference. Its backward is replaced: with w = ∂L/∂r / r,

        ∂L/∂x_m = Σ_c w_mc (x_m − δ_c) = x_m Σ_c w_mc − (w δ)_m,

    two reductions over [M, C], and 0 where r = 0, as cdist gives. cdist's own
    backward on the CPU costs ~10x its forward and dominated a noisy training step.
    """

    @staticmethod
    def forward(ctx, x, centres):
        r = torch.cdist(x, centres, compute_mode="donot_use_mm_for_euclid_dist")
        ctx.save_for_backward(x, centres, r)
        return r

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_r):
        x, centres, r = ctx.saved_tensors
        w = torch.where(r > 0, grad_r / r, torch.zeros_like(r))
        grad_x = x * w.sum(dim=1, keepdim=True) - w @ centres
        grad_centres = None
        if ctx.needs_input_grad[1]:
            grad_centres = centres * w.sum(dim=0)[:, None] - w.T @ x
        return grad_x, grad_centres


class _KernelMatrix(torch.autograd.Function):
    """k(|x_m − δ_c|) as [M, C], as ONE autograd node.

    With ∇_x k(|x − δ|) = g(r) (x − δ) (RadialKernel.gradient_scale, finite at r = 0),
    the backward is, with a = ∂L/∂k · g(r),

        ∂L/∂x_m = x_m Σ_c a_mc − (a δ)_m,

    instead of backpropagating through the profile's elementwise operations one by
    one. The forward is unchanged: the same distances, the same k(r).
    """

    @staticmethod
    def forward(ctx, x, centres, kernel):
        r = torch.cdist(x, centres, compute_mode="donot_use_mm_for_euclid_dist")
        ctx.save_for_backward(x, centres, r)
        ctx.kernel = kernel
        return kernel(r)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_k):
        x, centres, r = ctx.saved_tensors
        a = grad_k * ctx.kernel.gradient_scale(r)
        grad_x = x * a.sum(dim=1, keepdim=True) - a @ centres
        grad_centres = None
        if ctx.needs_input_grad[1]:
            grad_centres = centres * a.sum(dim=0)[:, None] - a.T @ x
        return grad_x, grad_centres, None

# How many amplitudes there are. The first four are λ as the shape they broadcast
# from to [C, D] -- shared: one λ (stochlandyn's reduced_parameters); per_direction:
# one per axis; per_centre: one per centre; per_channel: one per (centre, axis)
# field, i.e. anisotropy along the coordinate axes only. per_centre_matrix: a full
# D x D factor per centre, L_c = diag(exp a_c) U_c with U_c unit lower-triangular
# (the "shear" b_c), so each centre's noise is an ellipse of any orientation.
# mixing: J channels shared by every centre, M_c = λ·mixing_c [D, J], so centres
# covary and the noise can correlate distant points.
AMPLITUDE_MODES = ("shared", "per_direction", "per_centre", "per_channel", "per_centre_matrix",
                   "mixing")
# The modes with parameters per centre, which a smoothness prior can act on.
SPATIAL_MODES = ("per_centre", "per_channel", "per_centre_matrix", "mixing")


def grid_axis(spacing: float, domain: Tuple[float, float] = (0.0, 1.0),
              margin: float = 0.0) -> Tensor:
    """The node coordinates along one axis of grid_centres' grid, [n] in float64.

    Symmetric about the domain's midpoint, with as many nodes as it takes to reach
    both ends of [lo − margin, hi + margin] at the given spacing, so it covers at
    least that interval (by less than one spacing more).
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
    return 0.5 * (lo + hi) + spacing * (torch.arange(n, dtype=torch.float64) - 0.5 * (n - 1))


def grid_centres(spatial_dim: int, spacing: float, domain: Tuple[float, float] = (0.0, 1.0),
                 margin: float = 0.0) -> Tensor:
    """Centres of a regular grid covering the cube [lo − margin, hi + margin]^D.

    The product of D copies of grid_axis, axis 0 varying slowest: centre
    (i_0, ..., i_{D−1}) is row Σ_d i_d n^(D−1−d).

    Args:
        spatial_dim: D
        spacing: distance between neighbouring centres, normalised units
        domain: (lo, hi), the per-axis interval the data are normalised into
        margin: how far past the domain the grid extends on every side

    Returns:
        [n^D, D] centres, in the default dtype
    """
    axis = grid_axis(spacing, domain, margin)
    mesh = torch.meshgrid(*[axis] * spatial_dim, indexing="ij")
    return torch.stack(mesh, dim=-1).reshape(-1, spatial_dim).to(torch.get_default_dtype())


def entropy_nodes(points: Tensor, radius: float, spacing: float,
                  domain: Tuple[float, float] = (0.0, 1.0)):
    """Quadrature nodes of Ω for the entropy loss: the band around the shapes.

    A regular grid of the given spacing over the domain cube widened by ``radius``,
    keeping the nodes within ``radius`` of some landmark. Ω stops there because
    nothing but the entropy acts on the noise where no shape goes: integrated
    over the whole cube, the loss would drive the noise there without bound.

    Args:
        points: [P, D] every landmark of every shape, normalised frame
        radius: the band's half-width, normalised units (the kernel radius)
        spacing: node spacing, normalised units
        domain: (lo, hi), the per-axis interval the data are normalised into

    Returns:
        (nodes [Q, D], cell volume spacing^D)
    """
    D = points.shape[-1]
    grid = grid_centres(D, spacing, domain, margin=radius).to(points)
    keep = torch.cdist(grid, points).min(dim=1).values <= radius
    return grid[keep], float(spacing) ** D


class KernelNoise(NoiseField):
    """Radial-kernel fields around arbitrary centres, one per centre and axis.

    The centres are a non-persistent buffer: they are rebuilt from configuration,
    so a checkpoint carries only the amplitudes. The amplitudes are log-
    parameterised (λ > 0 always) and are an nn.Parameter only when ``learn`` is
    set; otherwise a buffer, so they never reach an optimiser by accident. The
    state_dict key is ``log_amplitude`` either way (the log-diagonal of L_c), plus
    ``shear`` [C, D(D−1)/2] in the ``per_centre_matrix`` mode, initialised to 0 so
    every mode starts from the same isotropic field.

    The ``mixing`` mode has one shared λ and ``mixing`` [C, D, J], dimensionless, so
    M_c = λ·mixing_c. It starts at N(0, 1/J) entries: the pointwise variance is then
    that of the isotropic field in expectation, with random low-rank correlations.
    """

    def __init__(self, kernel: RadialKernel, centres, *, amplitude: float,
                 amplitudes: str = "shared", learn: bool = False,
                 channels: Optional[int] = None, seed: int = 0):
        """
        Args:
            kernel: radial profile, see kernels.make_kernel
            centres: [C, D] field centres δ_c
            amplitude: initial λ (> 0) for every field
            amplitudes: one of AMPLITUDE_MODES
            learn: make the amplitudes a trainable parameter
            channels: J, the ``mixing`` mode's number of channels, at least D; None
                in every other mode, where J = C·D
            seed: seeds the ``mixing`` mode's initial M; unused otherwise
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
        if (amplitudes == "mixing") != (channels is not None):
            raise ValueError(f"channels is the mixing mode's J, and only its: got "
                             f"channels={channels!r} with amplitudes={amplitudes!r}")
        if channels is not None and not channels >= D:
            raise ValueError(f"channels must be >= D = {D}, so a point can move in every "
                             f"direction (σσᵀ is singular otherwise); got {channels}")
        shape = {"shared": (1, 1), "per_direction": (1, D), "per_centre": (C, 1),
                 "per_channel": (C, D), "per_centre_matrix": (C, D), "mixing": (1, 1)}[amplitudes]
        self._register("log_amplitude", torch.full(shape, math.log(amplitude)))
        if self.is_mixing:
            g = torch.Generator().manual_seed(int(seed))
            self._register("mixing", torch.randn(C, D, channels, generator=g) / math.sqrt(channels))
        if self.is_matrix:
            self._register("shear", torch.zeros(C, D * (D - 1) // 2))
            # The shear's place in U_c: U_c = I + (b_c @ embedding) viewed [D, D], so
            # factor is a few small products rather than an index_put per call.
            rows, cols = torch.tril_indices(D, D, offset=-1)
            embedding = torch.zeros(D * (D - 1) // 2, D * D)
            embedding[torch.arange(rows.numel()), rows * D + cols] = 1.0
            self.register_buffer("_shear_embedding", embedding, persistent=False)
            self.register_buffer("_identity", torch.eye(D).flatten(), persistent=False)

    def _register(self, name, value):
        if self.learn:
            setattr(self, name, nn.Parameter(value))
        else:
            self.register_buffer(name, value)

    # -- shape -------------------------------------------------------------

    @property
    def spatial_dim(self) -> int:
        return self.centres.shape[1]

    @property
    def num_centres(self) -> int:
        return self.centres.shape[0]

    @property
    def channels(self) -> int:
        if self.is_mixing:
            return self.mixing.shape[-1]
        return self.num_centres * self.spatial_dim

    @property
    def is_matrix(self) -> bool:
        return self.amplitudes == "per_centre_matrix"

    @property
    def is_mixing(self) -> bool:
        return self.amplitudes == "mixing"

    @property
    def amplitude(self) -> Tensor:
        """λ as [C, D]: row c scales the D fields of centre c, one per axis.

        In the ``per_centre_matrix`` mode, the diagonal scale exp(a_c) of L_c; in the
        ``mixing`` mode, the overall scale of M.
        """
        return self.log_amplitude.exp().expand(self.num_centres, self.spatial_dim)

    @property
    def factor(self) -> Tensor:
        """L_c as [C, D, D]: field (c, e) is k_c(x) times column e of L_c.

        In the ``mixing`` mode M_c = λ·mixing_c as [C, D, J]: channel l is the field
        Σ_c k_c(x) M_c[:, l].
        """
        if self.is_mixing:
            return self.log_amplitude.exp() * self.mixing
        if not self.is_matrix:
            return torch.diag_embed(self.amplitude)
        C, D = self.num_centres, self.spatial_dim
        unit = (self._identity + self.shear @ self._shear_embedding).view(C, D, D)
        return self.amplitude.unsqueeze(-1) * unit

    @property
    def local_covariance(self) -> Tensor:
        """A_c = L_c L_cᵀ as [C, D, D]: centre c's noise covariance per unit time.

        In the ``mixing`` mode, M_c M_cᵀ: the centre's covariance with itself only;
        centres c and c' also covary, by M_c M_c'ᵀ.
        """
        L = self.factor
        return L @ L.transpose(-1, -2)

    # -- NoiseField --------------------------------------------------------

    def at(self, x: Tensor) -> "_KernelAt":
        return _KernelAt(self, x)

    def displacement(self, x: Tensor, dw: Tensor) -> Tensor:
        return self.at(x).displacement(dw)

    def coefficients(self, x: Tensor) -> Tensor:
        self._check(x)
        B, N, D = x.shape
        if self.is_mixing:
            return self._mixed(self._kernel_matrix(x))
        # σ_{c,e}(x)_d = k_c(x) L_c[d, e], flattened with l = c·D + e to match
        # dw.view(B, C, D) in displacement.
        if self.is_matrix:
            sigma = torch.einsum("bnc,cde->bndce", self._kernel_matrix(x), self.factor)
        else:
            eye = torch.eye(D, dtype=x.dtype, device=x.device)
            sigma = torch.einsum("bnc,ce,de->bndce", self._kernel_matrix(x), self.amplitude, eye)
        return sigma.reshape(B, N, D, self.channels)

    def ito_correction(self, x: Tensor) -> Tensor:
        """½ Σ_c k_c g_c A_c (x − δ_c), in closed form.

        Field (c, e) is k_c ℓ_ce with ℓ_ce column e of L_c, so, with
        ∇k_c = g_c (x − δ_c) (kernels.gradient_scale),
        (σ·∇)σ = k_c g_c (ℓ_ce · (x − δ_c)) ℓ_ce, and summing over e gives
        A_c = L_c L_cᵀ. For a diagonal L_c, component e is
        ½ Σ_c λ²_{c,e} k_c g_c (x_e − δ_{c,e}): two [N,C] @ [C,D] products.

        In the ``mixing`` mode channel l is σ_l = Σ_c k_c m_cl, m_cl = M_c[:, l], so
        (σ_l·∇)σ_l = Σ_c g_c ((x − δ_c)·σ_l) m_cl = (x·σ_l) H_l − Σ_e σ_le P_le with
        H_l = Σ_c g_c m_cl and P_le = Σ_c g_c δ_ce m_cl: D + 2 [N,C] @ [C,D·J] products.
        """
        self._check(x)
        r = self._distances(x)
        if self.is_mixing:
            k, g = self.kernel(r), self.kernel.gradient_scale(r)
            sigma = self._mixed(k)                                          # [B, N, D, J]
            along = torch.einsum("bne,bnel->bnl", x, sigma)                 # x·σ_l
            across = sum(self._mixed(g * self.centres[:, e]) * sigma[:, :, e, None, :]
                         for e in range(self.spatial_dim))                  # Σ_e σ_le P_le
            return 0.5 * (torch.einsum("bndl,bnl->bnd", self._mixed(g), along) - across.sum(-1))
        a = self.kernel(r) * self.kernel.gradient_scale(r)
        if self.is_matrix:
            A = self.local_covariance
            return 0.5 * (torch.einsum("bnc,cde,bne->bnd", a, A, x)
                          - a @ torch.einsum("cde,ce->cd", A, self.centres))
        lam2 = self.amplitude.pow(2)
        return 0.5 * (x * (a @ lam2) - a @ (lam2 * self.centres))

    def variance(self, x: Tensor) -> Tensor:
        self._check(x)
        if self.is_mixing:
            return self.coefficients(x).pow(2).sum(dim=(-2, -1))
        if self.is_matrix:
            trace = self.local_covariance.diagonal(dim1=-2, dim2=-1).sum(-1)
            return self._kernel_matrix(x).pow(2) @ trace
        return self._kernel_matrix(x).pow(2) @ self.amplitude.pow(2).sum(dim=-1)

    def log_det_covariance(self, x: Tensor) -> Tensor:
        """log det σ(x)σ(x)ᵀ at every point, [B, N]: the log-volume of the local noise.

        σ(x)σ(x)ᵀ = Σ_c k_c(x)² A_c, the D×D covariance per unit time of one point's
        displacement. Finite wherever some centre reaches x. In the ``mixing`` mode,
        Σ_l σ_l(x)σ_l(x)ᵀ, as the centres covary.
        """
        self._check(x)
        if self.is_mixing:
            sigma = self.coefficients(x)
            cov = torch.einsum("bndl,bnel->bnde", sigma, sigma)
        else:
            cov = torch.einsum("bnc,cde->bnde", self._kernel_matrix(x).pow(2),
                               self.local_covariance)
        return 2.0 * torch.linalg.cholesky(cov).diagonal(dim1=-2, dim2=-1).log().sum(-1)

    def set_entropy_domain(self, nodes: Tensor, cell_volume: float):
        """Where entropy() integrates: quadrature nodes [Q, D], each standing for a
        cell of ``cell_volume`` (see entropy_nodes). A buffer rebuilt from the data
        each run, so checkpoints do not carry it."""
        if nodes.dim() != 2 or nodes.shape[1] != self.spatial_dim or nodes.shape[0] == 0:
            raise ValueError(f"entropy nodes must be a non-empty [Q, {self.spatial_dim}] "
                             f"array, got {tuple(nodes.shape)}")
        self.register_buffer("entropy_nodes", nodes.to(self.centres), persistent=False)
        self.entropy_cell = float(cell_volume)

    def entropy(self):
        """−∫_Ω log det σ(x)σ(x)ᵀ dx by the midpoint rule over the entropy nodes.

        Minimising it rewards noise: it is minus the differential entropy of the
        local noise, up to constants, integrated over Ω. None when the amplitudes
        are fixed or no domain was set.
        """
        nodes = getattr(self, "entropy_nodes", None)
        if nodes is None or not self.learn:
            return None
        return -self.entropy_cell * self.log_det_covariance(nodes[None]).sum()

    def gram(self, x: Tensor) -> Tensor:
        """Σ_c k_c(x_n) k_c(x_m) A_c as [B, N·D, N·D], without forming σ.

        Block (d, e) is K diag(A_·de) Kᵀ, one [N, C] @ [C, N] product each: D² of
        them for a full A_c, D for a diagonal one (the rest are zero). In the
        ``mixing`` mode σσᵀ from the coefficients, [N·D, J] with J small.
        """
        if self.is_mixing:
            return super().gram(x)
        self._check(x)
        B, N, D = x.shape
        K = self._kernel_matrix(x)                                  # [B, N, C]
        Kt = K.transpose(1, 2)
        A = self.local_covariance                                   # [C, D, D]
        zero = x.new_zeros(B, N, N)
        rows = []
        for d in range(D):
            rows.append(torch.stack([
                (K * A[:, d, e]) @ Kt if (self.is_matrix or d == e) else zero
                for e in range(D)], dim=-1))                        # [B, N, N, D]
        gram = torch.stack(rows, dim=2)                             # [B, N, D, N, D]
        return gram.reshape(B, N * D, N * D)

    def adjoint(self, x: Tensor, y: Tensor) -> Tensor:
        """σ(x)ᵀ y as [B, J]: entry (c, e) is Σ_n k_c(x_n) (L_cᵀ y_n)_e."""
        return self.at(x).adjoint(y)

    # -- internals ---------------------------------------------------------

    def _mixed(self, weights: Tensor) -> Tensor:
        """Σ_c w_nc M_c as [B, N, D, J], for per-centre weights w [B, N, C].

        With w the kernel matrix, the ``mixing`` mode's coefficients σ_l(x_n).
        """
        B, N, C = weights.shape
        L = self.factor
        return (weights @ L.reshape(C, -1)).view(B, N, *L.shape[1:])

    def _distances(self, x: Tensor) -> Tensor:
        """|x_n − δ_c| as [B, N, C].

        The direct (non-matmul) cdist: every entry is computed from its own
        difference, so a point's distances do not depend on which other points
        share the batch, and the backward is 0 rather than NaN on a centre (see
        _Distances for the backward itself).
        """
        B, N, D = x.shape
        if D != self.spatial_dim:
            raise ValueError(
                f"points are {D}D but the noise field's centres are {self.spatial_dim}D"
            )
        r = _Distances.apply(x.reshape(B * N, D), self.centres)
        return r.view(B, N, self.num_centres)

    def _kernel_matrix(self, x: Tensor) -> Tensor:
        """k(|x_n − δ_c|) as [B, N, C]; one autograd node (_KernelMatrix)."""
        B, N, D = x.shape
        if D != self.spatial_dim:
            raise ValueError(
                f"points are {D}D but the noise field's centres are {self.spatial_dim}D"
            )
        k = _KernelMatrix.apply(x.reshape(B * N, D), self.centres, self.kernel)
        return k.view(B, N, self.num_centres)

    def extra_repr(self) -> str:
        channels = f", channels={self.channels}" if self.is_mixing else ""
        return (f"kernel={self.kernel!r}, centres={self.num_centres}, "
                f"dim={self.spatial_dim}, amplitudes={self.amplitudes!r}{channels}, "
                f"learn={self.learn}")


class _KernelAt(NoiseAt):
    """KernelNoise at x: the kernel matrix k(|x_n − δ_c|) [B, N, C], built on first
    use and shared by every read after it."""

    def __init__(self, noise: KernelNoise, points: Tensor):
        noise._check(points)
        super().__init__(noise, points)
        self._kernel = None

    @property
    def kernel(self) -> Tensor:
        if self._kernel is None:
            self._kernel = self.noise._kernel_matrix(self.points)
        return self._kernel

    def displacement(self, dw: Tensor) -> Tensor:
        noise = self.noise
        noise._check(self.points, dw)
        if noise.is_mixing:
            # M_c dw at every centre, [B, C, D], laid out by one matmul.
            weights = dw @ noise.factor.reshape(-1, noise.channels).T
            return self.kernel @ weights.view(-1, noise.num_centres, noise.spatial_dim)
        dw = dw.reshape(-1, noise.num_centres, noise.spatial_dim)
        if noise.is_matrix:
            # einsum hands back a permuted view; bmm on the CPU copies such an
            # operand matrix by matrix, forwards and backwards, so lay it out once.
            weights = torch.einsum("cde,bce->bcd", noise.factor, dw).contiguous()
        else:
            weights = noise.amplitude * dw
        return self.kernel @ weights

    def adjoint(self, y: Tensor) -> Tensor:
        noise = self.noise
        pulled = self.kernel.transpose(1, 2) @ y                    # [B, C, D]
        if noise.is_mixing:
            return pulled.reshape(pulled.shape[0], -1) @ noise.factor.reshape(-1, noise.channels)
        if noise.is_matrix:
            pulled = torch.einsum("cde,bcd->bce", noise.factor, pulled)
        else:
            pulled = noise.amplitude * pulled
        return pulled.reshape(self.points.shape[0], noise.channels)


class KernelGridNoise(KernelNoise):
    """KernelNoise with its centres on a regular grid over the data domain.

    Keep spacing <= about the kernel radius: coarser grids leave the variance
    visibly bumpy between centres, and the noise then prefers some places.
    """

    def __init__(self, kernel: RadialKernel, spatial_dim: int, spacing: float, *,
                 domain: Sequence[float] = (0.0, 1.0), margin: float = 0.0,
                 amplitude: float, amplitudes: str = "shared", learn: bool = False,
                 channels: Optional[int] = None, seed: int = 0):
        """
        Args:
            kernel: radial profile, see kernels.make_kernel
            spatial_dim: D
            spacing: centre spacing, normalised units
            domain: (lo, hi) per-axis interval the data are normalised into
            margin: grid extends this far past the domain on every side
            amplitude, amplitudes, learn, channels, seed: as KernelNoise
        """
        centres = grid_centres(spatial_dim, spacing, tuple(domain), margin)
        super().__init__(kernel, centres, amplitude=amplitude, amplitudes=amplitudes,
                         learn=learn, channels=channels, seed=seed)
        self.spacing = float(spacing)
        self.domain = tuple(float(v) for v in domain)
        self.margin = float(margin)
        self.nodes_per_axis = round(centres.shape[0] ** (1.0 / spatial_dim))
        # The nodes along one axis, [n]; rebuilt from configuration like the centres.
        self.register_buffer("axis", grid_axis(spacing, tuple(domain), margin)
                             .to(torch.get_default_dtype()), persistent=False)

    def _kernel_matrix(self, x: Tensor) -> Tensor:
        """k(|x_n − δ_c|) as [B, N, C]; for a separable kernel, the outer product of
        one [B, N, n] factor per axis, in the centres' order (grid_centres).

        That costs D·n kernel evaluations per point instead of n^D distances and
        kernel evaluations, and needs no cdist: the same matrix, up to the rounding
        of a product of exponentials against the exponential of a sum.
        """
        if not self.kernel.separable:
            return super()._kernel_matrix(x)
        if x.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"points are {x.shape[-1]}D but the noise field's centres are {self.spatial_dim}D"
            )
        k = None
        for d in range(self.spatial_dim):
            factor = self.kernel.along_axis(x[..., d, None] - self.axis)    # [B, N, n]
            k = factor if k is None else (k.unsqueeze(-1) * factor.unsqueeze(-2)).flatten(-2)
        return k

    def spatial_parameters(self):
        """The per-centre parameters on the grid, [n, ..., n, P]; None if not spatial.

        per_centre: log λ; per_channel: log λ per axis; per_centre_matrix: the
        log-diagonal a_c and the shear b_c of L_c, both dimensionless; mixing: M_c/λ,
        dimensionless, so the prior smooths each channel's field across the grid.
        """
        if self.amplitudes not in SPATIAL_MODES:
            return None
        if self.is_mixing:
            theta = self.mixing.reshape(self.num_centres, -1)
            return theta.reshape(*[self.nodes_per_axis] * self.spatial_dim, theta.shape[-1])
        theta = self.log_amplitude
        if self.is_matrix:
            theta = torch.cat([theta, self.shear], dim=-1)
        return theta.reshape(*[self.nodes_per_axis] * self.spatial_dim, theta.shape[-1])

    def smoothness(self):
        """Σ over neighbouring grid nodes of |θ_c − θ_c'|², θ the spatial parameters.

        A Gaussian Markov random field prior on the learned amplitudes: nodes the
        data do not reach take the values of their neighbours instead of staying
        wherever they started. None unless the amplitudes are learned per centre.
        """
        theta = self.spatial_parameters()
        if theta is None or not self.learn:
            return None
        return sum(theta.diff(dim=axis).pow(2).sum() for axis in range(self.spatial_dim))

    def extra_repr(self) -> str:
        return (f"{super().extra_repr()}, spacing={self.spacing}, "
                f"domain={self.domain}, margin={self.margin}")
