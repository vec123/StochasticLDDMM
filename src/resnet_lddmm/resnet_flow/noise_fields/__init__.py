"""Eulerian (Kunita / Holm) noise for flows of diffeomorphisms.

    dφ_t(x) = (drift) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

The noise side only; stepping it is the integrators' job (resnet_flow.integrators):

    kernels   radial profiles k(r) for σ
    base      NoiseField ABC: the fields σ_l
    none      NoNoise, the null field
    grid      KernelNoise / KernelGridNoise: kernels around (grid) centres
    path      PathSpec, BrownianPath: the increments of W
    sampler   PathSampler: draws paths from a private generator
"""

from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseField
from src.resnet_lddmm.resnet_flow.noise_fields.grid import (
    AMPLITUDE_MODES, KernelGridNoise, KernelNoise, grid_centres,
)
from src.resnet_lddmm.resnet_flow.noise_fields.kernels import (
    KERNELS, CubicBSpline, Gaussian, Matern32, Matern52, RadialKernel, make_kernel,
)
from src.resnet_lddmm.resnet_flow.noise_fields.none import NoNoise
from src.resnet_lddmm.resnet_flow.noise_fields.path import BrownianPath, PathSpec
from src.resnet_lddmm.resnet_flow.noise_fields.sampler import PathSampler

__all__ = [
    "AMPLITUDE_MODES", "BrownianPath", "CubicBSpline", "Gaussian", "KERNELS",
    "KernelGridNoise", "KernelNoise", "Matern32", "Matern52", "NoNoise", "NoiseField",
    "PathSampler", "PathSpec", "RadialKernel", "grid_centres", "make_kernel",
]
