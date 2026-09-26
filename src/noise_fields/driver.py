"""Noise drivers: a noise field, a step and a path, bound together for one realisation.

An integrator interleaves drift and noise. After drift step k it asks the driver
to ``advance`` the points through that step's R increments; the inverse
integrator asks it to ``retreat`` through them before undoing drift step k. It
never sees the field, the path or the scheme, so a new noise model needs no
integrator change, and the deterministic flow is just the NullDriver.
"""

from torch import Tensor

from src.noise_fields.base import NoiseField
from src.noise_fields.path import BrownianPath
from src.noise_fields.steps import NoiseStep


class NullDriver:
    """No noise: both directions return the points untouched, with no arithmetic.

    Returning ``q`` itself (not q + 0) is what keeps a deterministic flow bit-
    identical to one without any noise machinery.
    """

    is_null = True

    def advance(self, q: Tensor, k: int) -> Tensor:
        return q

    def retreat(self, q: Tensor, k: int) -> Tensor:
        return q


class NoiseDriver:
    """Applies drift step k's increments of one path, forwards or backwards."""

    is_null = False

    def __init__(self, noise: NoiseField, step: NoiseStep, path: BrownianPath):
        if path.channels != noise.channels:
            raise ValueError(
                f"path has {path.channels} channels but the noise field has {noise.channels}"
            )
        self.noise = noise
        self.step = step
        self.path = path

    def advance(self, q: Tensor, k: int) -> Tensor:
        """Through ΔW_{k,0}, ..., ΔW_{k,R-1} in order.

        Args:
            q: [B, N, D] points after drift step k
            k: drift step index

        Returns:
            [B, N, D]
        """
        self._check(q)
        for r in range(self.path.resolution):
            q = self.step.forward(self.noise, q, self.path.increment(k, r))
        return q

    def retreat(self, q: Tensor, k: int) -> Tensor:
        """Undo ``advance(·, k)``: the same increments in reverse order, each inverted."""
        self._check(q)
        for r in reversed(range(self.path.resolution)):
            q = self.step.inverse(self.noise, q, self.path.increment(k, r))
        return q

    def _check(self, q: Tensor):
        if q.shape[0] != self.path.batch:
            raise ValueError(
                f"points carry a batch of {q.shape[0]} but the path has {self.path.batch}"
            )


def make_driver(noise: NoiseField, step: NoiseStep, path: BrownianPath):
    """NullDriver when there is nothing to apply (null field or zero path), else NoiseDriver."""
    if noise.is_null or path.is_zero:
        return NullDriver()
    return NoiseDriver(noise, step, path)
