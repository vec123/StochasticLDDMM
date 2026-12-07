"""Heun: the stochastic trapezoidal predictor–corrector, Stratonovich.

With F(y) = h v_k(y) + σ(y) ΔW (drift and noise frozen for one substep):

    q̃  = q + F(q)
    q' = q + ½ (F(q) + F(q̃))

Second order in F, so it reproduces the ½(σ·∇)σ term of the exact flow and
converges to the Stratonovich SDE with no correction term -- the same scheme as
noise_fields.FrozenFieldFlow, applied to drift and noise together. Strong order
0.5 for general noise (1 for commuting fields), 2 on the drift alone. Two drift
and two noise evaluations per substep, all matrix-free.

The inverse runs the same scheme on the reversed SDE: F replaced by
−h v_k − σ ΔW, substeps and blocks in reverse order. It undoes the forward step up
to O(|F|³) per substep.
"""

from src.resnet_lddmm.resnet_flow.integrators.base import SteppingIntegrator


class Heun(SteppingIntegrator):
    """Stochastic Heun; deterministic Heun when there is no noise to apply."""

    def step(self, q, dynamics, k, r, dw, here):
        return self._heun(q, dynamics, k, r, dw, here, sign=1.0)

    def step_back(self, q, dynamics, k, r, dw, here):
        return self._heun(q, dynamics, k, r, dw, here, sign=-1.0)

    @staticmethod
    def _heun(q, dynamics, k, r, dw, here, sign):
        h = sign * dynamics.width(k, r)
        stochastic = dw is not None
        # One increment for both stages -- control included, evaluated at q -- so a
        # controlled substep is the plain Heun step along the shifted path.
        dw = sign * dw if stochastic else None

        v1 = dynamics.drift(q, k)
        f1 = h * v1
        if stochastic:
            f1 = f1 + here.displacement(dw)

        predicted = q + f1
        v2 = dynamics.drift(predicted, k)
        f2 = h * v2
        if stochastic:
            f2 = f2 + dynamics.noise.displacement(predicted, dw)

        return q + 0.5 * (f1 + f2), 0.5 * (v1 + v2)
