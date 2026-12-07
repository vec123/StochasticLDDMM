"""GuidedControl: steer each shape's path towards it from where the points are.

The exact posterior control is the Doob transform u*(t, x) = σ(x)ᵀ ∇_x log p(S | φ_t = x).
Approximating p(S | φ_t = x) by a Gaussian -- the landmarks keep moving with the
drift and diffuse with the noise for the remaining time 1 − t, then S is observed
with noise σ_obs -- gives the guided control

    u(t, x) = σ(x)ᵀ [ (1 − t) G(x) + σ_obs² I ]⁻¹ [ (S − x̄₁) − (x − x̄_t) ],

with x̄ the drift's own path from the template (no noise, detached) and
G(x) = σ(x)σ(x)ᵀ the noise's Gram matrix at the path's own points. S − x̄₁ is what
the drift leaves unexplained; x − x̄_t is how far this path has already strayed. It
is exact for a constant σ and a drift that shifts all paths alike, and otherwise a
good first guess: the same construction as the guided proposals used to simulate
landmark bridges (Delyon & Hu; Schauer, van der Meulen & van Zanten; Arnaudon, Holm
& Sommer), here inside the stochastic_lddmm objective. An open-loop table on top learns
what the approximation misses.

Unlike an open-loop control it reacts to the state, so it can pull every sampled
path in towards S_i: the posterior narrows as it should, and the ELBO no longer
has to shrink the noise amplitude to fit the data.

G at x, where σ(x)ᵀ is applied, not on the drift's path x̄_t. With fewer channels
than coordinates (J < N·D) G has a null space, where the bracket's inverse is
1/σ_obs²; a Gram taken on x̄_t but applied with σ(x)ᵀ at points up to a kernel
radius away leaks into it, and the leak is amplified by 1/σ_obs². The leak grows
with the noise: on the hands (J = 64, N·D = 112) doubling the noise variance took
the bound from 179 to 10⁷ nats per shape, so training kept the noise far below the
data's spread. With both at x the push-through identity gives the same control as

    u(t, x) = [ (1 − t) σ(x)ᵀσ(x) + σ_obs² I_J ]⁻¹ σ(x)ᵀ r,

whose gain along an eigenvalue λ of σᵀσ, λ / ((1 − t) λ + σ_obs²), stays below
1 / (1 − t) at any noise level and for any J. Each path solves whichever of the
J×J and N·D×N·D systems is smaller. The factor depends on the path's own points,
so it is differentiated with the rest: cut, it would leave the gradient of no bound.

On shape space (loss.quotient) only the residual's component P r off the group's
orbit through S is observed, P = I − UUᵀ (losses/quotient.py). The same Gaussian
approximation then gives

    u(t, x) = σ(x)ᵀ P [ (1 − t) P G(x) P + σ_obs² I ]⁻¹ P [ (S − x̄₁) − (x − x̄_t) ]:

the posterior steers only what the likelihood sees and leaves the translation,
rotation and scale of the path to the prior. P commutes with the bracket, so this
is the exact posterior for a constant σ, as without the quotient. Both forms above
hold with σ replaced by Pσ, the noise as the likelihood sees it.

Stability: u is evaluated at each substep's start t, where 1 − t >= h, so the
feedback gain times the substep stays below 1 even for a tiny σ_obs.

Narrowed increments. Given x and S the same approximation also says how far the
next increment's posterior narrows: its covariance is h(I − M),
M = h σᵀ[(1 − t)G + σ_obs² I]⁻¹σ, not the prior's h·I. A control that only shifts
the increment keeps h·I, and the extra spread of the last substeps lands on the
landmarks as misfit: a gap that grows with the noise and shrinks only with finer
substeps. Narrowed, each step is the exact posterior of a linear-Gaussian step at
any step size. On the hands it took 16 nats per shape off the bound at twice the
fitted noise variance, and finer substeps no longer changed it. In the channel form
M = h A⁻¹σᵀσ with A the J×J matrix above, and the control returns its rate with the
Cholesky factor of I − M (integrators.dynamics.Steering). With more channels than
coordinates (J > N·D, the per-centre modes) that J×J factor would cost more than
the step, and the increments keep the prior's spread.

Cost, per step: at bind time the drift's path from the template, without gradients.
Without a code it is the same for every shape and kept for ``refresh_every`` binds
(control.refresh_every): it is an approximation already, so a path a few optimizer
steps old still gives a valid bound. Per substep and path: σ at its points, the
Gram of the smaller form and its Cholesky factor, and in the channel form the
factor of I − M.
"""

import torch

from src.resnet_lddmm.resnet_flow.controls.base import copies
from src.resnet_lddmm.resnet_flow.controls.open_loop import OpenLoopControl
from src.resnet_lddmm.resnet_flow.integrators.dynamics import Steering
from src.resnet_lddmm.resnet_flow.losses.quotient import QUOTIENTS, orbit_basis, project_out


class GuidedControl(OpenLoopControl):
    """The guided control, plus the per-shape open-loop table as a learned correction."""

    def __init__(self, num_shapes: int, steps: int, channels: int, obs_sigma: float,
                 correction: bool = True, quotient: str = "none", refresh_every: int = 1):
        """
        Args:
            num_shapes, steps, channels: as OpenLoopControl (the correction's table)
            obs_sigma: σ_obs, the landmarks' observation noise (loss.sigma)
            correction: add the learned open-loop table; False for the guide alone
            quotient: the likelihood's shape space (loss.quotient); "none" for raw
                coordinates
            refresh_every: recompute the drift's path every this many binds (one
                per training step); 1 = every bind. Only without a code: with one
                it is recomputed at every bind.
        """
        super().__init__(num_shapes, steps, channels)
        if not obs_sigma > 0:
            raise ValueError(f"obs_sigma must be positive, got {obs_sigma}")
        if quotient not in QUOTIENTS:
            raise ValueError(f"quotient must be one of {QUOTIENTS}, got {quotient!r}")
        if refresh_every < 1:
            raise ValueError(f"refresh_every must be >= 1, got {refresh_every}")
        self.obs_sigma = float(obs_sigma)
        self.correction = bool(correction)
        self.quotient = quotient
        self.refresh_every = int(refresh_every)
        self._guide = None      # the kept drift path, see _drift_path
        if not self.correction:
            self.table.requires_grad_(False)

    def bind(self, flow, code, template, targets, shape_ids):
        K = flow.num_steps
        B, N, D = targets.shape
        grid = flow.path_spec(B)                                    # where each substep starts
        basis = orbit_basis(targets, self.quotient)                 # None: raw coordinates
        table = self.table[shape_ids] if self.correction else None
        noise = flow.noise
        reference = self._drift_path(flow, code, template)
        goal = project_out(targets - reference[-1], basis).reshape(B, N * D)   # P (S − x̄₁)
        channel_form = noise.channels <= N * D                      # the smaller system
        eye = torch.eye(noise.channels if channel_form else N * D,
                        dtype=targets.dtype, device=targets.device)
        variance = self.obs_sigma ** 2

        def control(k, r, here):
            q = here.points
            m = copies(q, B)                                        # stacked Monte Carlo paths
            s = grid.start(k, r)
            drift_path = reference[k] + s * (reference[k + 1] - reference[k])
            stray = project_out(q.view(m, B, N, D) - drift_path, basis)
            residual = (goal - stray.reshape(m, B, N * D)).reshape(m * B, N * D, 1)
            sigma = _seen(noise.coefficients(q), basis, m, B)      # P σ(q), [m·B, N·D, J]
            remaining = 1.0 - (k + s) / K
            if channel_form:
                gram = sigma.mT @ sigma
                factor = torch.linalg.cholesky(remaining * gram + variance * eye)
                u = torch.cholesky_solve(sigma.mT @ residual, factor).squeeze(-1)
                shrink = grid.fraction(k, r) / K * torch.cholesky_solve(gram, factor)   # M
                spread = torch.linalg.cholesky(eye - 0.5 * (shrink + shrink.mT))
            else:
                gram = remaining * sigma @ sigma.mT + variance * eye
                u = (sigma.mT @ torch.cholesky_solve(residual, torch.linalg.cholesky(gram))).squeeze(-1)
                spread = None
            if table is not None:
                u = (u.view(m, B, -1) + table[:, k]).view(m * B, -1)
            return Steering(u, spread)                              # u [m·B, J]

        return control

    def _drift_path(self, flow, code, template):
        """The drift's own path from the template, without gradients.

        Without a code every shape's drift path is the template's, so one serves the
        whole batch, and it is kept for refresh_every binds while the template stays
        the same.

        Returns:
            [K+1, 1 or B, N, D]
        """
        if code is None:
            template = template[:1]
            kept = self._guide
            if (kept is not None and kept["age"] < self.refresh_every
                    and kept["template"].shape == template.shape
                    and kept["template"].device == template.device
                    and torch.equal(kept["template"], template)):
                kept["age"] += 1
                return kept["reference"]
        with torch.no_grad():
            reference = flow.realize(code)(template).points
        if code is None:
            self._guide = {"template": template, "reference": reference, "age": 1}
        return reference

    def extra_repr(self) -> str:
        return (f"{super().extra_repr()}, obs_sigma={self.obs_sigma}, "
                f"correction={self.correction}, quotient={self.quotient!r}, "
                f"refresh_every={self.refresh_every}")


def _seen(sigma, basis, m, B):
    """P σ as [m·B, N·D, J]: the noise's channels without their orbit components.

    Args:
        sigma: [m·B, N, D, J] σ at m stacked copies of a batch of B shapes
        basis: [B, N·D, k] from orbit_basis, or None
    """
    rows, N, D, J = sigma.shape
    if basis is not None:
        channels = sigma.view(m, B, N, D, J).permute(0, 4, 1, 2, 3)          # [m, J, B, N, D]
        sigma = project_out(channels, basis).permute(0, 2, 3, 4, 1)
    return sigma.reshape(rows, N * D, J)
