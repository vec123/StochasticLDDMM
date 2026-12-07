"""Reversible Heun (Kidger et al. 2021), solved by torchsde.

    z' = 2y − z + f(z) h + g(z) ΔW
    y' = y + ½ (f(z) + f(z')) h + ½ (g(z) + g(z')) ΔW

A Stratonovich scheme with one drift and one diffusion evaluation per step, whose
step is algebraically reversible on the pair (y, z). torchsde's adjoint uses that
to recompute the forward pass exactly while backpropagating: gradients are exact
(up to float), and memory does not grow with the substeps (``adjoint=True``).

One torchsde solve per drift block. Each evaluation of f serves the end of one
step and the start of the next, so a single solve over [0, 1] would evaluate a
time-varying ResNet at t_k with block k for one step and block k−1 for the other.
The jump between blocks then drives the scheme's parasitic mode (z − y flips sign
every step and is never damped): it drops to first order and its inverse stops
improving with K. Instead, block k is solved on its own, from the (y, z, g) the
previous block ended with, with f re-evaluated by block k at the boundary. Every
step then lies inside one block, as in the other schemes, the chain stays
algebraically reversible (the re-evaluated f is a function of z), and the cost is
one extra drift evaluation per block.

Two more differences from the self-stepping schemes:

1. The diffusion is MATERIALISED. torchsde's general-noise solvers need σ(x) as a
   [B, N·D, J] matrix, i.e. N·D·J numbers per shape per evaluation, with J = C·D
   for a kernel grid. That is fine for landmarks and coarse grids and expensive
   for dense meshes on fine grids, where Heun (matrix-free) is the better choice.
2. The inverse integrates the reversed SDE, −v dt + σ∘dW̃ with W̃ the path run
   backwards, from z = y. Reversibility is of the pair (y, z), and an inverse
   starts from points that have no z, so it is a solve, not a reconstruction.

Time. Each block runs on an integer clock, one unit per substep, with the drift
scaled by h, so every time torchsde asks about is an exact integer and the
Brownian increment is looked up exactly.
"""

import torch
import torch.nn as nn
import torchsde
from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators.base import Integrator
from src.resnet_lddmm.resnet_flow.integrators.dynamics import Dynamics
from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory


class ReversibleHeun(Integrator):
    """torchsde's reversible Heun, forwards and inversely, on a Dynamics' own path.

    Trajectory.velocities[k] is the trapezoid of block k's drift at its two ends,
    ½(v_k(z_k) + v_k(z_{k+1})): exactly the drift the block applied when R = 1,
    and without extra evaluations for any R.
    """

    def __init__(self, adjoint: bool = False):
        """
        Args:
            adjoint: backpropagate with torchsde's reversible adjoint (exact
                gradients, memory O(K) instead of O(K·R)) instead of through the
                solver's operations. Cannot differentiate through the Brownian
                path itself (e.g. a learned control); that needs adjoint=False.
        """
        self.adjoint = bool(adjoint)

    def forward(self, q0, dynamics):
        return self._solve(q0, dynamics, reverse=False)

    def inverse(self, q1, dynamics):
        return self._solve(q1, dynamics, reverse=True)

    def _solve(self, q: Tensor, dynamics: Dynamics, reverse: bool) -> Trajectory:
        dynamics.check(q)
        if dynamics.control is not None:
            raise ValueError("ReversibleHeun does not apply path controls; use "
                             "EulerMaruyama or Heun for loss.objective: stochastic_lddmm")
        if dynamics.path is not None and dynamics.path.grid is not None:
            raise ValueError("ReversibleHeun steps a uniform time grid; a graded one "
                             "(integrator.last_substeps) needs EulerMaruyama or Heun")
        if self.adjoint and dynamics.path is not None and dynamics.path.dw.requires_grad:
            raise ValueError(
                "the adjoint cannot differentiate through the Brownian path; "
                "use ReversibleHeun(adjoint=False)"
            )
        B, N, D = q.shape
        K, R = dynamics.steps, dynamics.resolution
        stochastic = not dynamics.is_deterministic
        channels = dynamics.noise.channels if stochastic else 0
        h = -dynamics.substep if reverse else dynamics.substep
        ts = torch.tensor([0.0, float(R)], dtype=q.dtype, device=q.device)

        y = q.reshape(B, N * D)
        z = y
        g = _BlockSDE(dynamics, 0, h, (B, N, D), channels).diffusion(z)
        points, velocities = [q], []

        for k in (reversed(range(K)) if reverse else range(K)):
            sde = _BlockSDE(dynamics, k, h, (B, N, D), channels)
            f = sde.drift(z)  # block k's drift at the boundary, not block k∓1's
            bm = _PathBrownian(self._increments(dynamics, k, reverse, q))
            sde.answer_contract_check(y)
            if self.adjoint:
                ys, (f_end, g, z) = torchsde.sdeint_adjoint(
                    sde, y, ts, bm=bm, dt=1.0, extra_solver_state=(f, g, z), extra=True,
                    method="reversible_heun", adjoint_method="adjoint_reversible_heun",
                    adjoint_params=_adjoint_params(dynamics),
                )
            else:
                ys, (f_end, g, z) = torchsde.sdeint(
                    sde, y, ts, bm=bm, dt=1.0, extra_solver_state=(f, g, z), extra=True,
                    method="reversible_heun",
                )
            y = ys[-1]
            points.append(y.view(B, N, D))
            velocities.append(((f + f_end) / (2 * h)).view(B, N, D))

        return Trajectory(points=torch.stack(points), velocities=torch.stack(velocities),
                          dt=dynamics.dt)

    @staticmethod
    def _increments(dynamics, k, reverse, q):
        """Block k's R increments in integration order, [R, B, J].

        The reversed SDE runs the path backwards: reverse order, negated.
        """
        if dynamics.is_deterministic:
            return q.new_zeros(dynamics.resolution, q.shape[0], 0)
        dw = dynamics.path.dw[k].to(dtype=q.dtype, device=q.device)
        return -dw.flip(0) if reverse else dw

    def __repr__(self):
        return f"ReversibleHeun(adjoint={self.adjoint})"


def _adjoint_params(dynamics: Dynamics):
    """Every tensor the drift and diffusion depend on that may need a gradient.

    The adjoint only returns gradients for what it is told about, so anything
    missing here would silently get none: the network's and the noise field's
    parameters, and the code (an input, but typically a learned embedding).
    """
    params = []
    for module in (dynamics.field, dynamics.noise):
        if isinstance(module, nn.Module):
            params.extend(module.parameters())
    if dynamics.code is not None and dynamics.code.requires_grad:
        params.append(dynamics.code)
    return tuple(params)


def _clock(t) -> int:
    """A torchsde time as an index on the integer clock; off-grid times are errors."""
    t = float(t)
    i = round(t)
    if abs(t - i) > 1e-6:
        raise ValueError(f"torchsde asked for time {t}, which is not on the path's grid")
    return int(i)


class _BlockSDE(nn.Module):
    """Drift block k and the noise field as torchsde's SDE, state [B, N·D].

    One instance per block and direction, never mutated: torchsde's adjoint keeps
    the SDE object and calls it again during the backward pass.

    Only ``f_and_g`` is defined; it is all reversible Heun and its adjoint call.
    """

    noise_type = "general"
    sde_type = "stratonovich"

    def __init__(self, dynamics: Dynamics, block: int, h: float, shape, channels: int):
        super().__init__()
        self.dynamics = dynamics
        self.block = block
        self.h = h
        self.shape = shape
        self.channels = channels
        self._contract_probe = None

    def drift(self, y: Tensor) -> Tensor:
        """h · v_k, [B, N·D]; h < 0 for the reversed SDE."""
        B, N, D = self.shape
        return (self.h * self.dynamics.drift(y.view(B, N, D), self.block)).reshape(B, N * D)

    def diffusion(self, y: Tensor) -> Tensor:
        """σ(x) as a [B, N·D, J] matrix (J = 0 without noise)."""
        B, N, D = self.shape
        if self.channels == 0:
            return y.new_zeros(B, N * D, 0)
        return self.dynamics.noise.coefficients(y.view(B, N, D)).reshape(B, N * D, self.channels)

    def answer_contract_check(self, y0: Tensor):
        """Let the next call on exactly ``y0`` return zeros of the right shape.

        sdeint's contract check evaluates f_and_g once at (t0, y0) only to read the
        output shapes. Since the solver is always handed its initial state, it
        never evaluates at y0 itself, so that one call is answered for free
        instead of costing a drift and a full diffusion matrix per block.
        """
        self._contract_probe = y0

    def f_and_g(self, t, y):
        if self._contract_probe is not None and y is self._contract_probe:
            self._contract_probe = None
            B, N, D = self.shape
            return y.new_zeros(B, N * D), y.new_zeros(B, N * D, self.channels)
        return self.drift(y), self.diffusion(y)


class _PathBrownian(torchsde.BaseBrownian):
    """Discrete increments as torchsde's Brownian motion on the integer clock.

    W(b) − W(a) is the sum of increments a..b−1; a single step returns the stored
    increment itself (not a difference of cumulative sums), so the solver sees
    exactly the path's numbers and gradients flow back to them.
    """

    def __init__(self, dw: Tensor):
        self._dw = dw  # [T, B, J]

    def __call__(self, ta, tb=None, return_U=False, return_A=False):
        if return_U or return_A:
            raise ValueError("this Brownian motion carries no Lévy area")
        if tb is None:
            ta, tb = 0, ta
        i, j = _clock(ta), _clock(tb)
        if j < i:
            return -self(tb, ta)
        if j == i + 1:
            return self._dw[i]
        if j == i:
            return self._dw.new_zeros(self.shape)
        return self._dw[i:j].sum(0)

    def __repr__(self):
        return f"_PathBrownian(steps={self._dw.shape[0]}, shape={tuple(self.shape)})"

    @property
    def dtype(self):
        return self._dw.dtype

    @property
    def device(self):
        return self._dw.device

    @property
    def shape(self):
        return self._dw.shape[1:]

    @property
    def levy_area_approximation(self):
        return "none"
