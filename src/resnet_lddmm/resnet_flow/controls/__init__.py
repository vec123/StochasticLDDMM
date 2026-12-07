"""Path controls: the path posterior of the stochastic LDDMM cohort model.

    prior       dφ = v_θ(t, φ) dt + σ_λ(φ) ∘ dW
    posterior   the same, with shape i's path steered: dW -> u_i(t, φ_t) dt + dW,
                each increment optionally narrowed (integrators.dynamics.Steering)
    ELBO_i      E[ log p(S_i | φ_1(T)) ] − KL(path law under u_i ‖ prior)

    base        PathControl: a module that binds one step's batch to a control
    open_loop   OpenLoopControl: u_i(t) from a per-shape table, blind to the state
    guided      GuidedControl: u_i(t, q), steering towards S_i from where the
                points are, plus the open-loop table as a learned correction

Only a control that reacts to the state can narrow a shape's posterior below the
prior's spread, and the noise amplitude is only estimated without bias when it
can (see GuidedControl). The integrators apply the control and report its energy
(integrators.dynamics).
"""

from src.resnet_lddmm.resnet_flow.controls.base import PathControl
from src.resnet_lddmm.resnet_flow.controls.guided import GuidedControl
from src.resnet_lddmm.resnet_flow.controls.open_loop import OpenLoopControl

__all__ = ["GuidedControl", "OpenLoopControl", "PathControl"]
