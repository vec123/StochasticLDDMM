"""Euler (deterministic) and Euler–Maruyama.

Forward substep, h = dt/R:

    Euler            q + h v_k(q)
    Euler–Maruyama   q + h v_k(q) + σ(q) ΔW + h c(q),   c = ½ Σ_l (σ_l·∇)σ_l

Euler with R = 1 IS the ResNet: one block, one residual update. Its inverse is
the flow's original predictor-corrector (ModifiedEuler), bit for bit (see
_PicardInverse).

The correction c is what makes Euler–Maruyama solve the Stratonovich model the
other schemes solve: EM is an Itô scheme, and the Itô form of dφ = v dt + σ∘dW is
dφ = (v + c) dt + σ dW. Without c it converges to a different flow -- one that
drifts towards (or away from) regions of higher noise variance -- which is still
available as ``stratonovich=False``, for comparison only.
"""

from src.resnet_lddmm.resnet_flow.integrators.base import SteppingIntegrator


class _PicardInverse(SteppingIntegrator):
    """Shared by both Euler schemes: an explicit step q ↦ q + F(q), inverted by
    fixed-point iteration.

    The exact inverse y of q = y + F(y) solves y = q − F(y). Iterating that from
    y = q converges while F is a contraction (h·Lip(v) < 1, a small ΔW); two
    iterations -- predictor, corrector -- are the original ModifiedEuler's
    predictor/corrector, exactly. Each extra iteration costs one evaluation of F and shrinks the
    residual by another factor of about h·Lip(v).
    """

    def __init__(self, inverse_iterations: int = 2):
        if inverse_iterations < 1:
            raise ValueError(f"inverse_iterations must be >= 1, got {inverse_iterations}")
        self.inverse_iterations = int(inverse_iterations)

    def _noise(self, q, dynamics, k, r):
        """The non-drift part of F at q; only called with noise to apply."""
        raise NotImplementedError

    def step(self, q, dynamics, k, r):
        v = dynamics.drift(q, k)
        if dynamics.is_deterministic:
            return q + dynamics.substep * v, v
        return q + dynamics.substep * v + self._noise(q, dynamics, k, r), v

    def step_back(self, q, dynamics, k, r):
        y = q
        for _ in range(self.inverse_iterations):
            v = dynamics.drift(y, k)
            if dynamics.is_deterministic:
                y_next = q - dynamics.substep * v
            else:
                y_next = q - dynamics.substep * v - self._noise(y, dynamics, k, r)
            y = y_next
        # v is the velocity of the last iteration: the one the returned point used.
        return y, v


class Euler(_PicardInverse):
    """Forward Euler on the drift; the ResNet step. Deterministic only.

    Given noise to apply it raises rather than silently dropping it: a stochastic
    realisation needs EulerMaruyama, Heun or ReversibleHeun.
    """

    def _check(self, q, dynamics):
        super()._check(q, dynamics)
        if not dynamics.is_deterministic:
            raise ValueError(
                "Euler is deterministic, but this realisation has noise; "
                "use EulerMaruyama, Heun or ReversibleHeun"
            )

    def __repr__(self):
        return f"Euler(inverse_iterations={self.inverse_iterations})"


class EulerMaruyama(_PicardInverse):
    """Euler–Maruyama, strong order 0.5. One drift and one noise evaluation per substep.

    With nothing to apply (null field, zero path) it is Euler, bit for bit.
    """

    def __init__(self, stratonovich: bool = True, inverse_iterations: int = 2):
        """
        Args:
            stratonovich: add the Itô correction c, so the scheme solves the
                Stratonovich model (default). False solves the Itô SDE instead.
            inverse_iterations: fixed-point iterations of the inverse substep
        """
        super().__init__(inverse_iterations)
        self.stratonovich = bool(stratonovich)

    def _noise(self, q, dynamics, k, r):
        displacement = dynamics.noise.displacement(q, dynamics.increment(k, r))
        if self.stratonovich:
            displacement = displacement + dynamics.substep * dynamics.noise.ito_correction(q)
        return displacement

    def __repr__(self):
        return (f"EulerMaruyama(stratonovich={self.stratonovich}, "
                f"inverse_iterations={self.inverse_iterations})")
