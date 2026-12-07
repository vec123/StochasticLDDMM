"""Eulerian (Kunita / Holm) noise for flows of diffeomorphisms.

    dφ_t(x) = (drift) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

The noise side only; stepping it is the integrators' job (resnet_flow.integrators):

    kernels   radial profiles k(r) for σ
    base      NoiseField ABC: the fields σ_l; NoiseAt, the fields at one point set
    none      NoNoise, the null field
    grid      KernelNoise / KernelGridNoise: kernels around (grid) centres
    path      PathSpec, BrownianPath: the increments of W
    sampler   PathSampler: draws paths from a private generator
"""

from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseAt, NoiseField
from src.resnet_lddmm.resnet_flow.noise_fields.grid import (
    AMPLITUDE_MODES, SPATIAL_MODES, KernelGridNoise, KernelNoise, entropy_nodes, grid_axis,
    grid_centres,
)
from src.resnet_lddmm.resnet_flow.noise_fields.kernels import (
    KERNELS, CubicBSpline, Gaussian, Matern32, Matern52, RadialKernel, make_kernel,
)
from src.resnet_lddmm.resnet_flow.noise_fields.none import NoNoise
from src.resnet_lddmm.resnet_flow.noise_fields.path import (
    BrownianPath, PathSpec, graded_fractions, time_grid,
)
from src.resnet_lddmm.resnet_flow.noise_fields.sampler import PathSampler

__all__ = [
    "AMPLITUDE_MODES", "BrownianPath", "CubicBSpline", "Gaussian", "KERNELS",
    "KernelGridNoise", "KernelNoise", "Matern32", "Matern52", "NoNoise", "NoiseAt", "NoiseField",
    "PathSampler", "PathSpec", "RadialKernel", "SPATIAL_MODES", "entropy_nodes", "graded_fractions",
    "grid_axis", "grid_centres", "make_kernel", "time_grid",
]
