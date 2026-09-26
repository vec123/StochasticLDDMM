"""Integrators for (stochastic) flows of diffeomorphisms.

    dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

    dynamics          Dynamics: drift network + code, noise field + path, time grid
    trajectory        Trajectory: what every integrator returns
    base              Integrator ABC; SteppingIntegrator, the block/substep loop
    euler             Euler (deterministic; R = 1 is the ResNet step), EulerMaruyama
    heun              Heun (stochastic trapezoid, Stratonovich)
    reversible_heun   ReversibleHeun, via torchsde (optionally with its adjoint)
    identity          Identity, the flow frozen at the identity map

Every scheme solves the same Stratonovich model; they differ in cost, order,
memory and how exactly the inverse undoes the forward map. The noise side lives
in resnet_flow.noise_fields. Config names are registered in registrations.py.
"""

from src.resnet_lddmm.resnet_flow.integrators.base import Integrator, SteppingIntegrator
from src.resnet_lddmm.resnet_flow.integrators.dynamics import Dynamics
from src.resnet_lddmm.resnet_flow.integrators.euler import Euler, EulerMaruyama
from src.resnet_lddmm.resnet_flow.integrators.heun import Heun
from src.resnet_lddmm.resnet_flow.integrators.identity import Identity
from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory

__all__ = [
    "Dynamics", "Euler", "EulerMaruyama", "Heun", "Identity", "Integrator",
    "ReversibleHeun", "SteppingIntegrator", "Trajectory",
]


def __getattr__(name):
    # ReversibleHeun pulls in torchsde; importing it only on first use keeps every
    # other integrator -- and Trajectory, which half the package imports --
    # usable without that dependency.
    if name == "ReversibleHeun":
        from src.resnet_lddmm.resnet_flow.integrators.reversible_heun import ReversibleHeun
        return ReversibleHeun
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
