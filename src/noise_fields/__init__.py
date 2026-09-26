"""Eulerian (Kunita / Holm) noise for flows of diffeomorphisms.

    dφ_t(x) = (drift) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

This package is the noise side only, and knows nothing about networks or
registration:

    kernels   radial profiles k(r) for σ
    base      NoiseField ABC: the fields σ_l
    none      NoNoise, the null field
    grid      KernelNoise / KernelGridNoise: kernels around (grid) centres
    path      PathSpec, BrownianPath: the increments of W
    sampler   PathSampler: draws paths from a private generator
    steps     NoiseStep: moving points by one increment (Stratonovich)
    driver    NoiseDriver / NullDriver: what an integrator calls
"""

from src.noise_fields.base import NoiseField
from src.noise_fields.driver import NoiseDriver, NullDriver, make_driver
from src.noise_fields.grid import AMPLITUDE_MODES, KernelGridNoise, KernelNoise, grid_centres
from src.noise_fields.kernels import (
    KERNELS, CubicBSpline, Gaussian, Matern32, Matern52, RadialKernel, make_kernel,
)
from src.noise_fields.none import NoNoise
from src.noise_fields.path import BrownianPath, PathSpec
from src.noise_fields.sampler import PathSampler
from src.noise_fields.steps import CorrectedEuler, FrozenFieldFlow, NoiseStep

__all__ = [
    "AMPLITUDE_MODES", "BrownianPath", "CorrectedEuler", "CubicBSpline",
    "FrozenFieldFlow", "Gaussian", "KERNELS", "KernelGridNoise", "KernelNoise",
    "Matern32", "Matern52", "NoNoise", "NoiseDriver", "NoiseField", "NoiseStep",
    "NullDriver", "PathSampler", "PathSpec", "RadialKernel", "grid_centres",
    "make_driver", "make_kernel",
]
