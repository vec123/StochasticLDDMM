"""Noise steps: how points move under one Brownian increment.

One increment dw freezes the noise into a single smooth vector field
X(x) = Σ_l σ_l(x) dw_l (NoiseField.displacement). A noise step moves points along
that field. Which scheme does it decides which SDE is being solved:

- Following X for unit time (FrozenFieldFlow) is x + X + ½(X·∇)X + O(|X|³). Its
  mean over dw is the Itô correction times the increment variance, which is
  exactly the Stratonovich SDE: this is the Castell–Gaines idea, stepping by the
  flow of a frozen field.
- A single Euler move x + X(x) has mean zero: that is the Itô SDE instead, a
  different model, and nothing about it looks wrong at a glance. Which is why the
  tests measure the mean.

Stratonovich also makes the inverse simple: the map of increment dw is undone by
the map of −dw, so every step's inverse is its forward with negated increments.
"""

import abc

from torch import Tensor

from src.noise_fields.base import NoiseField


class NoiseStep(abc.ABC):
    """Moves points by one increment of a noise field. Stateless."""

    @abc.abstractmethod
    def forward(self, noise: NoiseField, q: Tensor, dw: Tensor) -> Tensor:
        """
        Args:
            noise: the noise field σ
            q: [B, N, D] points
            dw: [B, J] one increment per shape

        Returns:
            [B, N, D] moved points
        """

    def inverse(self, noise: NoiseField, q: Tensor, dw: Tensor) -> Tensor:
        """The step of −dw, which undoes forward up to the scheme's error."""
        return self.forward(noise, q, -dw)


class FrozenFieldFlow(NoiseStep):
    """Flow of the frozen field X for unit time, by S Heun substeps.

    Each substep: X1 = X(q)/S, X2 = X(q + X1)/S, q += ½(X1 + X2). Second order in
    X, which is the order the Stratonovich correction lives at, and derivative-
    free. S is the folding knob: every substep is a displacement of about 1/S of
    the increment's, small next to the kernel radius when S is large enough.
    """

    def __init__(self, substeps: int = 2):
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        self.substeps = int(substeps)

    def forward(self, noise, q, dw):
        # X is linear in dw, so X/S is the field of dw/S.
        dw = dw / self.substeps
        for _ in range(self.substeps):
            x1 = noise.displacement(q, dw)
            x2 = noise.displacement(q + x1, dw)
            q = q + 0.5 * (x1 + x2)
        return q

    def __repr__(self):
        return f"FrozenFieldFlow(substeps={self.substeps})"


class CorrectedEuler(NoiseStep):
    """Euler–Maruyama on the Itô form: q + X(q) + ito_correction(q) · h.

    A test oracle, not a scheme to train with: it needs the correction in closed
    form, and h -- the increment variance -- is a property of the path, not of
    one increment, so it is fixed at construction. Its mean move is the
    Stratonovich drift by construction, which is what FrozenFieldFlow's is
    checked against.
    """

    def __init__(self, increment_variance: float):
        if not increment_variance > 0:
            raise ValueError(f"increment_variance must be positive, got {increment_variance}")
        self.increment_variance = float(increment_variance)

    def forward(self, noise, q, dw):
        return q + noise.displacement(q, dw) + self.increment_variance * noise.ito_correction(q)

    def __repr__(self):
        return f"CorrectedEuler(increment_variance={self.increment_variance})"
