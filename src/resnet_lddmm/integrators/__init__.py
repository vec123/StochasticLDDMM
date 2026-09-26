"""Integrators for (stochastic) flows of diffeomorphisms.

    dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

    dynamics          Dynamics: drift network + code, noise field + path, time grid
    trajectory        Trajectory: what every integrator returns
    base              Integrator ABC; SteppingIntegrator, the block/substep loop
    euler             Euler (deterministic; R = 1 is the ResNet step), EulerMaruyama
    heun              Heun (stochastic trapezoid, Stratonovich)
    reversible_heun   ReversibleHeun, via torchsde (optionally with its adjoint)

Every scheme solves the same Stratonovich model; they differ in cost, order,
memory and how exactly the inverse undoes the forward map. The noise side lives
in src.noise_fields.
"""

from src.resnet_lddmm.integrators.base import Integrator, SteppingIntegrator
from src.resnet_lddmm.integrators.dynamics import Dynamics
from src.resnet_lddmm.integrators.euler import Euler, EulerMaruyama
from src.resnet_lddmm.integrators.heun import Heun
from src.resnet_lddmm.integrators.reversible_heun import ReversibleHeun
from src.resnet_lddmm.integrators.trajectory import Trajectory

INTEGRATORS = {
    "euler": Euler,
    "euler_maruyama": EulerMaruyama,
    "heun": Heun,
    "reversible_heun": ReversibleHeun,
}

__all__ = [
    "Dynamics", "Euler", "EulerMaruyama", "Heun", "INTEGRATORS", "Integrator",
    "ReversibleHeun", "SteppingIntegrator", "Trajectory",
]
