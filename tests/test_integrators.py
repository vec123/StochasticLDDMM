"""integrators: Euler, Euler–Maruyama, Heun and reversible Heun on one Dynamics.

Run from the repository root:

    python -m unittest tests.test_integrators

Paths come from seeded PathSamplers, so every test is deterministic.
"""

import unittest

import torch
import torch.nn as nn

from src.resnet_lddmm.resnet_flow.noise_fields import (
    BrownianPath, KernelGridNoise, KernelNoise, NoNoise, PathSampler, PathSpec, make_kernel,
)
from src.resnet_lddmm.learning.registry import Registry
from src.resnet_lddmm.resnet_flow import registrations  # noqa: F401  (registers integrators)
from src.resnet_lddmm.resnet_flow.integrators import (
    Dynamics, Euler, EulerMaruyama, Heun, Identity, ReversibleHeun,
)
from src.resnet_lddmm.resnet_flow.conditioning.film import ConcatConditioning
from src.resnet_lddmm.resnet_flow.fields.time_varying import TimeVaryingField

_DTYPE = None
STOCHASTIC = (EulerMaruyama, Heun, ReversibleHeun)


def setUpModule():
    global _DTYPE
    _DTYPE = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(_DTYPE)


def _field(K, dim=2, n_z=None, std=0.1, seed=0):
    """A time-varying ResNet field, perturbed away from its zero initialisation."""
    torch.manual_seed(seed)
    conditioning = None if n_z is None else ConcatConditioning(n_z=n_z)
    field = TimeVaryingField(num_blocks=K, width=16, conditioning=conditioning, spatial_dim=dim)
    for block in field.blocks:
        nn.init.normal_(block.proj.weight, std=std)
    return field


def _grid_noise(dim=2, amplitude=0.05, learn=False):
    return KernelGridNoise(make_kernel("gaussian", 0.3), dim, 0.25, margin=0.3,
                           amplitude=amplitude, learn=learn)


def _path(noise, K, R, B, seed=1):
    return PathSampler(seed=seed).sample(PathSpec(K, R, B, noise.channels))


def _points(B=3, N=20, dim=2, seed=2):
    return torch.rand(B, N, dim, generator=torch.Generator().manual_seed(seed))


def _resnet_forward(q, field, code, K):
    """The flow's original ForwardEuler, verbatim: q_{k+1} = q_k + dt v_k(q_k)."""
    dt = 1.0 / K
    points, velocities = [q], []
    for k in range(K):
        v = field(q, step=k, code=code)
        q = q + dt * v
        points.append(q)
        velocities.append(v)
    return torch.stack(points), torch.stack(velocities)


def _resnet_inverse(q, field, code, K):
    """The flow's original ModifiedEuler, verbatim: predictor, then corrector."""
    dt = 1.0 / K
    points, velocities = [q], []
    for k in reversed(range(K)):
        v_hat = field(q, step=k, code=code)
        q_pred = q - dt * v_hat
        v = field(q_pred, step=k, code=code)
        q = q - dt * v
        points.append(q)
        velocities.append(v)
    return torch.stack(points), torch.stack(velocities)


class _Linear(nn.Module):
    """v(x) = A x, stationary: the exact flow is x ↦ exp(A) x."""

    def __init__(self):
        super().__init__()
        self.A = torch.tensor([[-0.3, -1.0], [1.0, -0.2]])

    def forward(self, x, step=None, code=None):
        return x @ self.A.T


class EulerIsTheResNetStep(unittest.TestCase):
    """Euler must stay the flow's original ForwardEuler / ModifiedEuler, bit for bit."""

    def test_bitwise_equal_to_forward_and_modified_euler(self):
        for dim, n_z in ((2, None), (3, 4)):
            K = 4
            field = _field(K, dim=dim, n_z=n_z, std=0.3)
            q = _points(dim=dim)
            code = None if n_z is None else torch.randn(3, n_z)
            dynamics = Dynamics(field, K, code=code)
            for new, (points, velocities) in (
                    (Euler().forward(q, dynamics), _resnet_forward(q, field, code, K)),
                    (Euler().inverse(q, dynamics), _resnet_inverse(q, field, code, K))):
                self.assertTrue(torch.equal(new.points, points), f"{dim}D")
                self.assertTrue(torch.equal(new.velocities, velocities), f"{dim}D")
                self.assertEqual(new.dt, 1.0 / K)

    def test_no_noise_to_apply_is_euler_bit_for_bit(self):
        # Euler–Maruyama without noise does no noise arithmetic at all.
        K, q = 3, _points()
        field, noise = _field(K), _grid_noise()
        euler = Euler().forward(q, Dynamics(field, K))
        for dynamics in (Dynamics(field, K, noise=noise),                       # no path
                         Dynamics(field, K, noise=noise,                        # zero path
                                  path=BrownianPath.zeros(PathSpec(K, 1, 3, noise.channels))),
                         Dynamics(field, K, noise=NoNoise(),                    # null field
                                  path=_path(NoNoise(), K, 1, 3))):
            self.assertTrue(torch.equal(EulerMaruyama().forward(q, dynamics).points, euler.points))

    def test_euler_refuses_noise(self):
        K, noise = 2, _grid_noise()
        dynamics = Dynamics(_field(K), K, noise=noise, path=_path(noise, K, 1, 3))
        with self.assertRaisesRegex(ValueError, "deterministic"):
            Euler().forward(_points(), dynamics)
        with self.assertRaisesRegex(ValueError, "deterministic"):
            Euler().inverse(_points(), dynamics)

    def test_more_inverse_iterations_shrink_the_residual(self):
        K = 4
        dynamics = Dynamics(_field(K, std=0.3), K)
        q = _points()
        end = Euler().forward(q, dynamics).end
        residual = [(Euler(inverse_iterations=n).inverse(end, dynamics).end - q).abs().max().item()
                    for n in (2, 4, 8)]
        self.assertLess(residual[1], residual[0] / 5)
        self.assertLess(residual[2], residual[1])


class DeterministicOrder(unittest.TestCase):
    """On an ODE with a known flow: Euler is first order, both Heuns second."""

    def test_orders_on_a_linear_field(self):
        field, q = _Linear(), _points()
        exact = q @ torch.linalg.matrix_exp(field.A).T
        orders = {Euler: (1.8, 2.2), Heun: (3.6, 4.4), ReversibleHeun: (3.6, 4.4)}
        for scheme, (lo, hi) in orders.items():
            errors = [(scheme().forward(q, Dynamics(field, K)).end - exact).abs().max().item()
                      for K in (16, 32, 64)]
            for coarse, fine in zip(errors, errors[1:]):
                self.assertTrue(lo < coarse / fine < hi, f"{scheme.__name__}: {errors}")


class StochasticConvergence(unittest.TestCase):
    """Refining R along ONE Brownian path: every scheme converges to the same flow."""

    @classmethod
    def setUpClass(cls):
        # One strongly curved noise field, so that the Itô correction is large
        # enough to see: the Itô and Stratonovich flows differ by about 0.02 here.
        cls.K, cls.B = 2, 64
        cls.field = _field(cls.K)
        cls.noise = KernelNoise(make_kernel("gaussian", 0.3), torch.tensor([[0.5, 0.5]]),
                                amplitude=0.2)
        cls.q = 0.5 + 0.3 * (_points(B=cls.B, N=10) - 0.5)
        cls.fine = _path(cls.noise, cls.K, 128, cls.B)
        cls.reference = Heun().forward(cls.q, cls._dynamics(128)).end

    @classmethod
    def _dynamics(cls, R):
        return Dynamics(cls.field, cls.K, noise=cls.noise, path=cls.fine.coarsened(128 // R))

    def _errors(self, scheme):
        return [(scheme.forward(self.q, self._dynamics(R)).end - self.reference)
                .norm(dim=-1).mean().item() for R in (1, 4, 16, 64)]

    def test_all_schemes_converge_to_the_stratonovich_flow(self):
        for scheme in (EulerMaruyama(), Heun(), ReversibleHeun()):
            errors = self._errors(scheme)
            self.assertTrue(all(b < a for a, b in zip(errors, errors[1:])), f"{scheme}: {errors}")
            # Strong order 0.5 is a factor 8 over R = 1 -> 64; all do better here.
            self.assertLess(errors[-1], errors[0] / 8, f"{scheme}: {errors}")

    def test_uncorrected_euler_maruyama_converges_elsewhere(self):
        # Plain EM solves the Itô SDE: refining stalls at the Itô–Stratonovich gap.
        ito = self._errors(EulerMaruyama(stratonovich=False))
        stratonovich = self._errors(EulerMaruyama())
        self.assertGreater(ito[-1], 0.01)
        self.assertGreater(ito[-1], 4 * stratonovich[-1])
        self.assertLess(ito[-2] - ito[-1], 0.1 * ito[-1])


class Inverses(unittest.TestCase):
    """inverse(forward(x)) -> x, on the same path, as the substeps shrink."""

    def test_inverse_residual_shrinks_with_resolution(self):
        K, B = 2, 3
        field, noise, q = _field(K, std=0.3), _grid_noise(), _points(B=B)
        fine = _path(noise, K, 16, B)
        for scheme in (EulerMaruyama(), Heun(), ReversibleHeun()):
            residual = []
            for R in (1, 16):
                dynamics = Dynamics(field, K, noise=noise, path=fine.coarsened(16 // R))
                end = scheme.forward(q, dynamics).end
                residual.append((scheme.inverse(end, dynamics).end - q).norm(dim=-1).max().item())
            self.assertLess(residual[1], residual[0] / 4, f"{scheme}: {residual}")

    def test_deterministic_inverses(self):
        K = 8
        dynamics = Dynamics(_field(K, std=0.3), K)
        q = _points()
        for scheme in (Euler(), EulerMaruyama(), Heun(), ReversibleHeun()):
            end = scheme.forward(q, dynamics).end
            back = scheme.inverse(end, dynamics).end
            self.assertLess((back - q).abs().max().item(), 5e-3, repr(scheme))


class TrajectoryContract(unittest.TestCase):

    def test_shapes_and_dt_per_block(self):
        K, R, B, N = 3, 4, 2, 7
        for dim in (2, 3):
            noise = _grid_noise(dim=dim)
            dynamics = Dynamics(_field(K, dim=dim), K, noise=noise, path=_path(noise, K, R, B))
            q = _points(B=B, N=N, dim=dim)
            for scheme in STOCHASTIC:
                for traj in (scheme().forward(q, dynamics), scheme().inverse(q, dynamics)):
                    self.assertEqual(tuple(traj.points.shape), (K + 1, B, N, dim))
                    self.assertEqual(tuple(traj.velocities.shape), (K, B, N, dim))
                    self.assertEqual(traj.dt, 1.0 / K)
                    self.assertTrue(torch.equal(traj.points[0], q))

    def test_velocities_are_the_drift_each_block_applied(self):
        # Without noise: points[k+1] = points[k] ± dt · velocities[k], also when a
        # block is split into substeps (R = 2 via a zero path). Reversible Heun
        # only reports the block's end values, which is exact for R = 1.
        K, B = 3, 2
        noise = _grid_noise()
        q = _points(B=B)
        cases = [(scheme, R) for scheme in (EulerMaruyama(), Heun()) for R in (1, 2)]
        cases.append((ReversibleHeun(), 1))
        for scheme, R in cases:
            dynamics = Dynamics(_field(K, std=0.3), K, noise=noise,
                                path=BrownianPath.zeros(PathSpec(K, R, B, noise.channels)))
            for traj, sign in ((scheme.forward(q, dynamics), 1.0), (scheme.inverse(q, dynamics), -1.0)):
                torch.testing.assert_close(traj.points[1:] - traj.points[:-1],
                                           sign * traj.dt * traj.velocities, msg=f"{scheme} R={R}")

    def test_reversible_heun_blocks_do_not_mix(self):
        # Every step lies inside one block: on the ResNet the scheme is second order
        # in R, its inverse improves with R, and it converges to Heun's flow.
        K, B = 8, 3
        noise = _grid_noise()
        field, q = _field(K, std=0.3), _points(B=B)
        zero = lambda R: Dynamics(field, K, noise=noise,
                                  path=BrownianPath.zeros(PathSpec(K, R, B, noise.channels)))
        reference = Heun().forward(q, zero(64)).end
        errors, residuals = [], []
        for R in (1, 2, 4):
            end = ReversibleHeun().forward(q, zero(R)).end
            errors.append((end - reference).abs().max().item())
            residuals.append((ReversibleHeun().inverse(end, zero(R)).end - q).abs().max().item())
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 3.0, errors)
        self.assertLess(residuals[-1], residuals[0] / 8, residuals)


class ReversibleHeunViaTorchsde(unittest.TestCase):

    def test_adjoint_gradients_equal_backprop(self):
        K, B, n_z = 3, 2, 3
        field = _field(K, n_z=n_z, std=0.3)
        noise = _grid_noise(learn=True)
        path = _path(noise, K, 2, B)
        grads = []
        for adjoint in (False, True):
            field.zero_grad()
            noise.zero_grad()
            q = _points(B=B).requires_grad_(True)
            code = torch.randn(B, n_z, generator=torch.Generator().manual_seed(3)).requires_grad_(True)
            traj = ReversibleHeun(adjoint=adjoint).forward(
                q, Dynamics(field, K, code=code, noise=noise, path=path))
            (traj.end.pow(2).sum() + traj.kinetic_energy()).backward()
            grads.append([q.grad, code.grad, noise.log_amplitude.grad,
                          field.blocks[0].proj.weight.grad.clone()])
        for backprop, adjoint in zip(*grads):
            torch.testing.assert_close(adjoint, backprop, rtol=1e-10, atol=1e-12)

    def test_path_gradients_need_backprop(self):
        # A learned control shifts the path; only backprop can differentiate that.
        K, B = 2, 2
        noise = _grid_noise()
        control = torch.zeros(B, K, noise.channels, requires_grad=True)
        path = _path(noise, K, 1, B).shifted(control)
        dynamics = Dynamics(_field(K), K, noise=noise, path=path)
        ReversibleHeun().forward(_points(B=B), dynamics).end.sum().backward()
        self.assertGreater(control.grad.abs().max().item(), 0.0)
        with self.assertRaisesRegex(ValueError, "adjoint"):
            ReversibleHeun(adjoint=True).forward(_points(B=B), dynamics)

    def test_without_noise(self):
        K = 4
        for field in (_field(K), _Linear()):
            for dynamics in (Dynamics(field, K), Dynamics(field, K, noise=NoNoise())):
                traj = ReversibleHeun().forward(_points(), dynamics)
                self.assertTrue(torch.isfinite(traj.points).all())
        # z starts at y, so on a stationary field the first step is Heun's.
        dynamics = Dynamics(_Linear(), K)
        torch.testing.assert_close(ReversibleHeun().forward(_points(), dynamics).points[1],
                                   Heun().forward(_points(), dynamics).points[1])


class DynamicsContract(unittest.TestCase):

    def test_mismatches_are_errors(self):
        noise = _grid_noise()
        field = _field(2)
        with self.assertRaisesRegex(ValueError, "drift steps"):
            Dynamics(field, 3, noise=noise, path=_path(noise, 2, 1, 3))
        with self.assertRaisesRegex(ValueError, "channels"):
            Dynamics(field, 2, noise=NoNoise(), path=_path(noise, 2, 1, 3))
        dynamics = Dynamics(field, 2, noise=noise, path=_path(noise, 2, 1, 3))
        for scheme in STOCHASTIC:
            with self.assertRaisesRegex(ValueError, "batch"):
                scheme().forward(_points(B=4), dynamics)
            with self.assertRaisesRegex(ValueError, r"\[B, N, D\]"):
                scheme().forward(torch.rand(20, 2), dynamics)

    def test_time_grid(self):
        noise = _grid_noise()
        dynamics = Dynamics(_field(4), 4, noise=noise, path=_path(noise, 4, 3, 1))
        self.assertEqual(dynamics.resolution, 3)
        self.assertEqual(dynamics.dt, 0.25)
        self.assertAlmostEqual(dynamics.substep, 0.25 / 3)
        self.assertEqual(Dynamics(_field(4), 4).resolution, 1)

    def test_registry(self):
        for name, cls in (("euler", Euler), ("euler_maruyama", EulerMaruyama), ("heun", Heun),
                          ("reversible_heun", ReversibleHeun), ("identity", Identity)):
            self.assertIsInstance(Registry.create("integrator", name), cls)


if __name__ == "__main__":
    unittest.main()
