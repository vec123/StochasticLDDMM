"""The stochastic LDDMM cohort model: path controls, learned noise fields, their training.

Run from the repository root:

    python -m unittest tests.test_stochastic_lddmm

The linear-Gaussian test is the one that checks the objective itself: with a
constant noise field and no drift the marginal likelihood is known in closed form,
the guided control is the exact posterior, and the loss must equal −log p(S)
(minus the likelihood's constant) -- while the best open-loop control pays the
predicted gap on top.
"""

import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

from src.resnet_lddmm.learning.loader.loaders import CohortBatchLoader
from src.resnet_lddmm.resnet_flow import assembly, runner
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg
from src.resnet_lddmm.resnet_flow.controls import GuidedControl, OpenLoopControl
from src.resnet_lddmm.resnet_flow.fields.base import VelocityField
from src.resnet_lddmm.resnet_flow.flow import Flow
from src.resnet_lddmm.resnet_flow.generate import sample_prior
from src.resnet_lddmm.resnet_flow.integrators import (
    Dynamics, EulerMaruyama, Heun, ReversibleHeun,
)
from src.resnet_lddmm.resnet_flow.io import Shape
from src.resnet_lddmm.resnet_flow.losses.data_terms import GaussianData
from src.resnet_lddmm.resnet_flow.losses.quotient import (
    QUOTIENTS, orbit_basis, project_matrix, project_out,
)
from src.resnet_lddmm.resnet_flow.noise_fields import (
    KERNELS, KernelGridNoise, KernelNoise, PathSampler, entropy_nodes, make_kernel,
)
from src.resnet_lddmm.resnet_flow.noise_fields.base import NoiseField
from src.resnet_lddmm.resnet_flow.noise_fields.grid import _Distances, _KernelMatrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import align_hands  # noqa: E402


class Zero(VelocityField):
    def __init__(self, dim=2):
        super().__init__()
        self.spatial_dim = dim

    def forward(self, x, step=None, code=None):
        return torch.zeros_like(x)


class Swirl(VelocityField):
    """A nonlinear drift, so the tests see a non-trivial field."""

    def __init__(self):
        super().__init__()
        self.spatial_dim = 2

    def forward(self, x, step=None, code=None):
        return torch.stack([-x[..., 1], x[..., 0]], -1) * (1.0 + x.pow(2).sum(-1, keepdim=True))


def _grid_noise(amplitudes="per_centre_matrix", learn=True):
    return KernelGridNoise(make_kernel("gaussian", 0.3), 2, 0.25, margin=0.25,
                           amplitude=0.1, amplitudes=amplitudes, learn=learn)


def _mixing_noise(channels=6, dim=2, kernel="gaussian", amplitude=0.1, seed=0):
    return KernelGridNoise(make_kernel(kernel, 0.3), dim, 0.25, margin=0.25, amplitude=amplitude,
                           amplitudes="mixing", channels=channels, learn=True, seed=seed)


class ControlledDynamics(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.flow = Flow(Swirl(), integrator=Heun(), noise=_grid_noise(learn=False),
                         num_steps=4, substeps=2)
        self.q = torch.rand(3, 6, 2)
        self.path = PathSampler(0).sample(self.flow.path_spec(3))

    def test_zero_control_is_the_prior(self):
        J = self.flow.noise.channels
        prior = self.flow.realize(path=self.path)(self.q)
        steered = self.flow.realize(path=self.path,
                                   control=lambda k, r, here: here.points.new_zeros(3, J))(self.q)
        self.assertTrue(torch.equal(prior.points, steered.points))
        self.assertIsNone(prior.control_energy)
        self.assertTrue(torch.equal(steered.control_energy, torch.zeros(3)))

    def test_open_loop_control_is_a_shifted_path(self):
        h = torch.randn(3, 4, self.flow.noise.channels)            # [B, K, J]
        for integrator in (Heun(), EulerMaruyama()):
            with self.subTest(integrator=type(integrator).__name__):
                flow = Flow(Swirl(), integrator=integrator, noise=self.flow.noise,
                            num_steps=4, substeps=2)
                steered = flow.realize(path=self.path, control=lambda k, r, here: h[:, k])(self.q)
                shifted = flow.realize(path=self.path.shifted(h))(self.q)
                torch.testing.assert_close(steered.points, shifted.points)
                # ½ ∫ |u|² dt, u constant per block.
                torch.testing.assert_close(steered.control_energy,
                                           0.5 * h.pow(2).sum(-1).sum(-1) / 4)

    def test_controls_run_forward_only(self):
        control = lambda k, r, here: here.points.new_zeros(3, self.flow.noise.channels)
        with self.assertRaisesRegex(ValueError, "forward flow only"):
            self.flow.realize(path=self.path, control=control).inverse(self.q)
        with self.assertRaisesRegex(ValueError, "needs a noise field and a path"):
            Dynamics(Swirl(), 4, control=control)
        rh = Flow(Swirl(), integrator=ReversibleHeun(), noise=self.flow.noise, num_steps=4)
        with self.assertRaisesRegex(ValueError, "does not apply path controls"):
            rh.realize(path=PathSampler(0).sample(rh.path_spec(3)), control=control)(self.q)


class MatrixNoise(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.noise = _grid_noise()
        with torch.no_grad():
            self.noise.log_amplitude.normal_(-1.5, 0.4)
            self.noise.shear.normal_(0.0, 0.8)
        self.x = torch.rand(2, 5, 2)

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    def test_zero_shear_is_per_channel(self):
        diagonal = _grid_noise("per_channel")
        matrix = _grid_noise()
        dw = torch.randn(2, matrix.channels)
        torch.testing.assert_close(matrix.displacement(self.x, dw), diagonal.displacement(self.x, dw))
        torch.testing.assert_close(matrix.ito_correction(self.x), diagonal.ito_correction(self.x))

    def test_consistent_with_its_coefficients(self):
        noise, x = self.noise, self.x
        dw = torch.randn(2, noise.channels)
        coef = noise.coefficients(x)
        torch.testing.assert_close(noise.displacement(x, dw), torch.einsum("bndl,bl->bnd", coef, dw))
        torch.testing.assert_close(noise.variance(x), coef.pow(2).sum((-2, -1)))
        y = torch.randn_like(x)
        torch.testing.assert_close(noise.gram(x), NoiseField.gram(noise, x))
        torch.testing.assert_close(noise.adjoint(x, y), NoiseField.adjoint(noise, x, y))
        A = noise.local_covariance
        torch.testing.assert_close(A, A.transpose(-1, -2))
        self.assertTrue(bool((torch.linalg.eigvalsh(A) > 0).all()))

    def test_ito_correction_matches_autograd(self):
        sigma = lambda p: self.noise.coefficients(p.view(1, 1, 2))[0, 0]     # [D, J]
        for p in self.x[0]:
            J = torch.autograd.functional.jacobian(sigma, p)                 # [D, J, D]
            expected = 0.5 * torch.einsum("dle,el->d", J, sigma(p))
            torch.testing.assert_close(self.noise.ito_correction(p.view(1, 1, 2))[0, 0], expected)

    def test_smoothness_prior(self):
        self.assertIsNone(_grid_noise(learn=False).smoothness())
        self.assertIsNone(_grid_noise("shared").smoothness())
        penalty = self.noise.smoothness()
        grads = torch.autograd.grad(penalty, [self.noise.log_amplitude, self.noise.shear])
        self.assertTrue(all(g.abs().sum() > 0 for g in grads))
        flat = _grid_noise("per_centre")
        self.assertEqual(float(flat.smoothness()), 0.0)             # constant map: no cost
        self.assertEqual(sorted(self.noise.state_dict()), ["log_amplitude", "shear"])

    def test_entropy(self):
        noise = self.noise
        self.assertIsNone(noise.entropy())                          # no domain yet
        # log det σσᵀ from the coefficients: Σ_l σ_l σ_lᵀ per point.
        coef = noise.coefficients(self.x)
        expected = torch.logdet(torch.einsum("bndl,bnel->bnde", coef, coef))
        torch.testing.assert_close(noise.log_det_covariance(self.x), expected)
        nodes = torch.rand(9, 2)
        noise.set_entropy_domain(nodes, 0.01)
        torch.testing.assert_close(noise.entropy(),
                                   -0.01 * noise.log_det_covariance(nodes[None]).sum())
        # Minimising it rewards noise: every log-amplitude's gradient is <= 0.
        grad, = torch.autograd.grad(noise.entropy(), noise.log_amplitude)
        self.assertTrue(bool((grad <= 0).all()) and bool((grad < 0).any()))
        # Fixed amplitudes: nothing to act on.
        fixed = _grid_noise(learn=False)
        fixed.set_entropy_domain(nodes, 0.01)
        self.assertIsNone(fixed.entropy())
        with self.assertRaisesRegex(ValueError, "entropy nodes"):
            noise.set_entropy_domain(torch.rand(4, 3), 0.01)

    def test_entropy_domain_is_the_band_around_the_shapes(self):
        points = torch.tensor([[0.2, 0.2], [0.25, 0.3]])
        nodes, cell = entropy_nodes(points, radius=0.1, spacing=0.05)
        self.assertAlmostEqual(cell, 0.05 ** 2)
        self.assertLessEqual(float(torch.cdist(nodes, points).min(1).values.max()), 0.1)
        # Every grid node that close is kept: the band is covered, nothing else.
        self.assertGreater(nodes.shape[0], 10)
        self.assertLess(float(nodes.max()), 0.4)

    def test_kernel_backward(self):
        c = torch.rand(6, 2, requires_grad=True)
        x = torch.rand(20, 2, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(_Distances.apply, (x, c)))
        for name in KERNELS:
            with self.subTest(kernel=name):
                kernel = make_kernel(name, 0.3)
                self.assertTrue(torch.autograd.gradcheck(
                    lambda a, b: _KernelMatrix.apply(a, b, kernel), (x, c)))
                on_centre = c[:2].detach().clone().requires_grad_(True)
                grad = torch.autograd.grad(_KernelMatrix.apply(on_centre, c.detach(), kernel)[0, 0],
                                           on_centre)[0]
                self.assertEqual(grad[0].abs().sum().item(), 0.0)


class MixingNoise(unittest.TestCase):
    """amplitudes: mixing -- J channels shared by every centre."""

    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.noise = _mixing_noise()
        self.x = torch.rand(2, 5, 2)

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    def test_block_diagonal_mixing_is_the_per_centre_matrix(self):
        # The per-centre modes are the special case J = C·D with M block-diagonal.
        matrix = _grid_noise()
        with torch.no_grad():
            matrix.log_amplitude.normal_(-1.5, 0.4)
            matrix.shear.normal_(0.0, 0.8)
        C, D = matrix.num_centres, 2
        mixing = _mixing_noise(channels=C * D, amplitude=1.0)
        with torch.no_grad():
            mixing.mixing.zero_()
            for c in range(C):
                mixing.mixing[c, :, c * D:(c + 1) * D] = matrix.factor[c]
        x, dw, y = self.x, torch.randn(2, C * D), torch.randn_like(self.x)
        for read in (lambda n: n.coefficients(x), lambda n: n.displacement(x, dw),
                     lambda n: n.adjoint(x, y), lambda n: n.ito_correction(x),
                     lambda n: n.variance(x), lambda n: n.gram(x),
                     lambda n: n.log_det_covariance(x), lambda n: n.local_covariance):
            torch.testing.assert_close(read(mixing), read(matrix))

    def test_consistent_with_its_coefficients(self):
        noise, x = self.noise, self.x
        dw, y = torch.randn(2, noise.channels), torch.randn_like(x)
        coef = noise.coefficients(x)
        self.assertEqual(tuple(coef.shape), (2, 5, 2, 6))
        torch.testing.assert_close(noise.displacement(x, dw), torch.einsum("bndl,bl->bnd", coef, dw))
        torch.testing.assert_close(noise.variance(x), coef.pow(2).sum((-2, -1)))
        torch.testing.assert_close(noise.gram(x), NoiseField.gram(noise, x))
        torch.testing.assert_close(noise.adjoint(x, y), NoiseField.adjoint(noise, x, y))
        torch.testing.assert_close(noise.log_det_covariance(x),
                                   torch.logdet(torch.einsum("bndl,bnel->bnde", coef, coef)))

    def test_ito_correction_matches_autograd(self):
        for name in KERNELS:
            for dim in (2, 3):
                with self.subTest(kernel=name, dim=dim):
                    noise = _mixing_noise(channels=4, dim=dim, kernel=name)
                    sigma = lambda p: noise.coefficients(p.view(1, 1, dim))[0, 0]      # [D, J]
                    for p in torch.rand(4, dim) * 1.4 - 0.2:
                        J = torch.autograd.functional.jacobian(sigma, p)          # [D, J, D]
                        expected = 0.5 * torch.einsum("dle,el->d", J, sigma(p))
                        torch.testing.assert_close(noise.ito_correction(p.view(1, 1, dim))[0, 0],
                                                   expected)

    def test_distant_points_can_move_together(self):
        # 1.2 apart, four radii: per-centre channels leave them independent, one
        # channel shared by every centre moves them as one.
        x = torch.tensor([[[-0.1, 0.5], [1.1, 0.5]]])
        corr = lambda cov: (cov[0, 1, 0, 0] / (cov[0, 0, 0, 0] * cov[1, 1, 0, 0]).sqrt()).item()
        self.assertLess(corr(_grid_noise().covariance(x)[0]), 0.05)
        noise = self.noise
        with torch.no_grad():
            noise.mixing.zero_()
            noise.mixing[:, 0, 0] = 1.0
            noise.mixing[:, 1, 1] = 1.0
        self.assertGreater(corr(noise.covariance(x)[0]), 0.999)

    def test_initial_variance_is_the_isotropic_fields(self):
        # E[M_c M_c'ᵀ] = λ² δ_cc' I: in expectation the same pointwise noise as the
        # per-centre modes start from; many channels make the average visible.
        x = torch.rand(1, 20, 2)
        torch.testing.assert_close(_mixing_noise(channels=4000).variance(x),
                                   _grid_noise("shared").variance(x), rtol=0.1, atol=0)

    def test_parameters_seed_and_channels(self):
        noise = self.noise
        self.assertEqual(noise.channels, 6)
        self.assertEqual(sorted(noise.state_dict()), ["log_amplitude", "mixing"])
        self.assertEqual(sorted(n for n, _ in noise.named_parameters()), ["log_amplitude", "mixing"])
        torch.testing.assert_close(_mixing_noise().mixing, noise.mixing)
        self.assertFalse(torch.equal(_mixing_noise(seed=1).mixing, noise.mixing))
        with self.assertRaisesRegex(ValueError, ">= D"):
            _mixing_noise(channels=1)
        for amplitudes, channels in (("mixing", None), ("per_centre", 4)):
            with self.assertRaisesRegex(ValueError, "channels"):
                KernelGridNoise(make_kernel("gaussian", 0.3), 2, 0.25, amplitude=0.1,
                                amplitudes=amplitudes, channels=channels)

    def test_smoothness_and_entropy(self):
        noise = self.noise
        grad, = torch.autograd.grad(noise.smoothness(), noise.mixing)
        self.assertGreater(grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            noise.mixing.copy_(noise.mixing[:1].clone().expand_as(noise.mixing))
        self.assertEqual(float(noise.smoothness()), 0.0)            # the same M everywhere
        noise.set_entropy_domain(torch.rand(9, 2), 0.01)
        grad, = torch.autograd.grad(noise.entropy(), noise.log_amplitude)
        self.assertLess(grad.item(), 0.0)                           # it rewards noise


class LinearGaussian(unittest.TestCase):
    """dX = λ dW (a constant field, no drift), S = X₁ + N(0, σ²): all in closed form.

    −ELBO per shape, without the likelihood's constant, is
        guided (the exact posterior)   |r|²/(2(λ²+σ²)) + (D/2) log(1 + λ²/σ²)
        open loop, constant c          (|r − λc|² + Dλ²)/(2σ²) + |c|²/2
    """

    lam, sigma, D = 0.2, 0.1, 2

    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        # One centre, a huge radius: σ(x) = λ I to within 1e-5 near the origin.
        noise = KernelNoise(make_kernel("gaussian", 300.0), torch.zeros(1, 2),
                            amplitude=self.lam)
        self.flow = Flow(Zero(), integrator=Heun(), noise=noise, num_steps=10, substeps=4)
        self.B = 4000
        self.T = torch.tensor([[0.1, 0.2]]).expand(self.B, 1, 2)
        self.r = torch.tensor([0.3, -0.2])
        self.S = self.T + self.r
        self.path = PathSampler(0).sample(self.flow.path_spec(self.B))

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    def _loss(self, control):
        u = control.bind(self.flow, None, self.T, self.S, torch.zeros(self.B, dtype=torch.long))
        trajectory = self.flow.realize(path=self.path, control=u)(self.T)
        data = (self.S - trajectory.end).pow(2).sum((-2, -1)) / (2 * self.sigma ** 2)
        return float((data + trajectory.control_energy).mean())

    def test_guided_control_is_the_exact_posterior(self):
        loss = self._loss(GuidedControl(1, 10, 2, obs_sigma=self.sigma, correction=False))
        l2, s2 = self.lam ** 2, self.sigma ** 2
        exact = float(self.r.pow(2).sum()) / (2 * (l2 + s2)) + self.D / 2 * math.log(1 + l2 / s2)
        self.assertAlmostEqual(loss / exact, 1.0, delta=0.02)
        # Every open-loop control is worse, by at least the predicted gap.
        best_open_loop = float(self.r.pow(2).sum()) / (2 * (l2 + s2)) + self.D * l2 / (2 * s2)
        self.assertGreater(best_open_loop - loss, 0.9 * (best_open_loop - exact))

    def test_narrowed_steps_are_exact_on_a_coarse_grid(self):
        # One substep per block. Shifted but not narrowed, the increments would keep
        # their prior spread and the bound would miss by ~5% here; Monte Carlo
        # error is ~0.4%.
        coarse = Flow(Zero(), integrator=Heun(), noise=self.flow.noise, num_steps=10, substeps=1)
        B = 20000
        T, S = self.T[:1].expand(B, 1, 2), self.S[:1].expand(B, 1, 2)
        u = GuidedControl(1, 10, 2, obs_sigma=self.sigma, correction=False).bind(
            coarse, None, T, S, torch.zeros(B, dtype=torch.long))
        trajectory = coarse.realize(path=PathSampler(0).sample(coarse.path_spec(B)), control=u)(T)
        data = (S - trajectory.end).pow(2).sum((-2, -1)) / (2 * self.sigma ** 2)
        loss = float((data + trajectory.control_energy).mean())
        l2, s2 = self.lam ** 2, self.sigma ** 2
        exact = float(self.r.pow(2).sum()) / (2 * (l2 + s2)) + self.D / 2 * math.log(1 + l2 / s2)
        self.assertAlmostEqual(loss / exact, 1.0, delta=0.015)

    def test_open_loop_expectation(self):
        control = OpenLoopControl(1, 10, 2)
        c = torch.tensor([1.0, -0.5])
        with torch.no_grad():
            control.table[:] = c
        expected = (float((self.r - self.lam * c).pow(2).sum()) + self.D * self.lam ** 2) \
            / (2 * self.sigma ** 2) + 0.5 * float(c.pow(2).sum())
        self.assertAlmostEqual(self._loss(control) / expected, 1.0, delta=0.02)


class ConstantNoise(NoiseField):
    """σ fixed per landmark, independent of position: a linear-Gaussian test double.

    Not an Eulerian field (it reads the landmark's index, not its place), but it
    gives any noise covariance G = σσᵀ over the landmarks -- correlated, and not
    commuting with a shape-space projection -- with an exact Heun step and a
    closed-form marginal likelihood.
    """

    def __init__(self, coefficients):
        super().__init__()
        self.register_buffer("c", coefficients)                   # [N, D, J]

    @property
    def channels(self):
        return self.c.shape[-1]

    def displacement(self, x, dw):
        return torch.einsum("ndj,bj->bnd", self.c, dw)

    def coefficients(self, x):
        return self.c.expand(x.shape[0], -1, -1, -1)

    def ito_correction(self, x):
        return torch.zeros_like(x)


class ShapeSpace(unittest.TestCase):
    """loss.quotient: the residual's translation / rotation / scale removed at S."""

    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.S = torch.randn(3, 7, 2)

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    @staticmethod
    def _rotate(points, angle):
        c, s = math.cos(angle), math.sin(angle)
        centre = points.mean(1, keepdim=True)
        return (points - centre) @ torch.tensor([[c, s], [-s, c]]) + centre

    def test_orbit_basis(self):
        self.assertIsNone(orbit_basis(self.S, "none"))
        for removed in ("affine", "similarity"):
            with self.assertRaisesRegex(ValueError, "quotient must be one of"):
                orbit_basis(self.S, removed)
        for D, quotient, k in ((2, "translation", 2), (2, "rigid", 3),
                               (3, "translation", 3), (3, "rigid", 6)):
            with self.subTest(D=D, quotient=quotient):
                U = orbit_basis(torch.randn(3, 9, D), quotient)
                self.assertEqual(U.shape, (3, 9 * D, k))
                torch.testing.assert_close(U.transpose(1, 2) @ U, torch.eye(k).expand(3, k, k))
        # A 3D shape on a line has no rotation about that line: one direction fewer,
        # and the projection must not remove a real shape change in its place.
        line = torch.linspace(0, 1, 6)[:, None] * torch.tensor([1.0, 2.0, 0.5])
        U = orbit_basis(line[None], "rigid")
        self.assertEqual(int((U.norm(dim=1) > 0.5).sum()), 5)

    def test_projection_removes_the_group(self):
        basis = orbit_basis(self.S, "rigid")
        shift = torch.tensor([0.3, -1.2])
        # Translation: exactly.
        self.assertLess(float(project_out(self.S + shift - self.S, basis).abs().max()), 1e-12)
        # Rotation: to first order, so what remains shrinks like eps^2.
        for eps in (1e-2, 1e-3):
            with self.subTest(eps=eps):
                r = self._rotate(self.S, eps) - self.S
                self.assertLess(float(project_out(r, basis).norm() / r.norm()), 3 * eps)
        # A projector: idempotent, and project_matrix is P M P.
        r = torch.randn_like(self.S)
        torch.testing.assert_close(project_out(project_out(r, basis), basis), project_out(r, basis))
        M = torch.randn(3, 14, 14)
        P = torch.eye(14) - basis @ basis.transpose(1, 2)
        torch.testing.assert_close(project_matrix(M, basis), P @ M @ P)
        self.assertIs(project_out(r, None), r)

    def test_gaussian_data_on_shape_space(self):
        with self.assertRaisesRegex(ValueError, "quotient must be one of"):
            GaussianData("affine")
        plain, shape = GaussianData(), GaussianData("rigid")
        placed = self._rotate(self.S, 0.2) + torch.tensor([2.0, -1.0])
        self.assertGreater(float(plain(placed, self.S)), 1.0)
        # Where the model puts the shape is free; a real shape change still costs,
        # the same in both.
        self.assertLess(float(shape(self.S + torch.tensor([2.0, -1.0]), self.S)), 1e-20)
        bend = project_out(torch.randn_like(self.S), orbit_basis(self.S, "rigid"))
        torch.testing.assert_close(shape(self.S + bend, self.S), plain(self.S + bend, self.S))
        per_point = shape(placed, self.S, per_point=True)
        torch.testing.assert_close(per_point.sum(-1).mean(), shape(placed, self.S))

    def test_the_loss_is_smallest_near_the_target(self):
        # The test the removed similarity quotient failed: its loss fell with the
        # model's size, to 0 for a model shrunk to a point. Scaling a nearby shape
        # about its centroid must cost, whichever quotient.
        prediction = self.S + 0.05 * torch.randn_like(self.S)
        centre = prediction.mean(1, keepdim=True)
        scales = torch.linspace(0.0, 2.0, 41)
        for quotient in QUOTIENTS:
            with self.subTest(quotient=quotient):
                term = GaussianData(quotient)
                losses = torch.stack([term(centre + c * (prediction - centre), self.S)
                                      for c in scales])
                self.assertLess(abs(float(scales[losses.argmin()]) - 1.0), 0.1)
                self.assertGreater(float(losses[0]), 10 * float(losses.min()))


class LinearGaussianShapeSpace(unittest.TestCase):
    """dX = σ dW with a constant, correlated σ; S observed on shape space: P S.

    With M = P G P + σ_obs² I (G = σσᵀ, P the projector off the orbit at S) the
    loss without the likelihood's constant is exactly

        ½ (P r)ᵀ M⁻¹ (P r) + ½ log det(M / σ_obs²),

    and the guided control -- with the projection -- is the exact posterior, so its
    loss must match. P = I recovers the raw-coordinate model.
    """

    sigma = 0.1

    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        N, D = 4, 2
        self.noise = ConstantNoise(0.04 * torch.randn(N, D, N * D))
        self.flow = Flow(Zero(), integrator=Heun(), noise=self.noise, num_steps=10, substeps=4)
        self.B = 4000
        template = torch.tensor([[0.0, 0.0], [1.0, 0.1], [1.1, 1.0], [-0.1, 1.2]])
        self.T = template.expand(self.B, N, D)
        self.S = self.T + torch.tensor([[0.3, -0.2], [0.1, 0.25], [-0.2, 0.1], [0.05, -0.3]])
        self.path = PathSampler(0).sample(self.flow.path_spec(self.B))

    def tearDown(self):
        torch.set_default_dtype(self.dtype)

    def _loss(self, quotient, control_quotient=None):
        control = GuidedControl(1, 10, self.noise.channels, obs_sigma=self.sigma, correction=False,
                                quotient=quotient if control_quotient is None else control_quotient)
        u = control.bind(self.flow, None, self.T, self.S, torch.zeros(self.B, dtype=torch.long))
        trajectory = self.flow.realize(path=self.path, control=u)(self.T)
        data = GaussianData(quotient)(trajectory.end, self.S) / (2 * self.sigma ** 2)
        return float(data + trajectory.control_energy.mean())

    def _exact(self, quotient):
        S, T = self.S[:1], self.T[:1]
        basis = orbit_basis(S, quotient)
        G = self.noise.gram(T)
        M = project_matrix(G, basis)[0] + self.sigma ** 2 * torch.eye(G.shape[-1])
        r = project_out(S - T, basis).reshape(-1)
        return float(0.5 * r @ torch.linalg.solve(M, r) + 0.5 * torch.logdet(M / self.sigma ** 2))

    def test_guided_control_is_the_exact_posterior(self):
        for quotient in QUOTIENTS:
            with self.subTest(quotient=quotient):
                self.assertAlmostEqual(self._loss(quotient) / self._exact(quotient), 1.0, delta=0.02)

    def test_the_control_must_share_the_quotient(self):
        # Steering the motions the likelihood ignores wastes KL: a looser bound.
        exact = self._exact("rigid")
        self.assertGreater(self._loss("rigid", control_quotient="none") / exact, 1.05)


class StochasticLDDMMTraining(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ellipse = lambda a, bend: np.stack([a * np.cos(t), 0.6 * np.sin(t) + bend * np.cos(t) ** 2], 1)
        cls.cohort = os.path.join(cls.root, "cohort")
        os.makedirs(cls.cohort)
        for k, (a, bend) in enumerate(((1.1, 0.1), (0.9, -0.2), (1.0, 0.25), (1.05, 0.0))):
            np.save(os.path.join(cls.cohort, f"shape_{k}.npy"), ellipse(a, bend))
        cls.template = os.path.join(cls.root, "template.npy")
        np.save(cls.template, ellipse(1.0, 0.0))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, name, stochastic=True, **overrides):
        d = {"dim": 2, "source": self.cohort, "target": self.template,
             "output_dir": os.path.join(self.root, "runs", name),
             "field": {"kind": "time_varying", "num_steps": 3, "width": 16},
             "integrator": {"kind": "heun"},
             "train": {"mode": "cohort", "steps": 2, "batch": 4, "lr": 1e-2, "seed": 0,
                       "save_every": 1, "log_every": 1},
             "loss": {"data_name": "gaussian" if stochastic else "l2", "sigma": 0.05,
                      "subsample_M": 0}}
        if stochastic:
            d["noise"] = {"kind": "kernel_grid", "radius": 0.3, "spacing": 0.25,
                          "amplitude": 0.02, "amplitudes": "per_centre_matrix", "learn": True,
                          "smoothness": 0.5, "entropy": 0.5, "lr": 1e-2}
            d["control"] = {"kind": "guided"}
            d["loss"]["objective"] = "stochastic_lddmm"
        d.update(overrides)
        return ExperimentCfg.from_dict(d)

    def test_training_steps_and_eval(self):
        stepper, loader, _ = assembly.build(self._cfg("steps"))
        batch = next(iter(loader))
        noise_before = stepper.flow.noise.log_amplitude.detach().clone()
        _, loss, breakdown = stepper.train_step(*batch)
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(set(breakdown),
                         {"data", "kinetic", "control_kl", "noise_smoothness", "noise_entropy"})
        self.assertGreater(stepper.flow.noise.entropy_nodes.shape[0], 0)
        self.assertGreater(breakdown["control_kl"], 0.0)
        # The noise amplitudes learn, in their own group without weight decay.
        self.assertFalse(torch.equal(noise_before, stepper.flow.noise.log_amplitude))
        groups = stepper.optimizer.param_groups
        self.assertEqual([g["weight_decay"] for g in groups[1:]], [0.0, 0.0, 0.0])
        self.assertEqual(groups[1]["lr"], 1e-2)
        # Eval: the drift alone -- no noise, no control.
        stepper.eval()
        _, _, breakdown = stepper.eval_step(*batch)
        self.assertNotIn("control_kl", breakdown)
        self.assertTrue(stepper.last_phi.path.is_zero)
        self.assertIsNone(stepper.last_phi.dynamics.control)

    def test_mixing_channels_train(self):
        noise = {"kind": "kernel_grid", "radius": 0.3, "spacing": 0.25, "amplitude": 0.02,
                 "amplitudes": "mixing", "channels": 4, "learn": True, "smoothness": 0.5,
                 "entropy": 0.5, "lr": 1e-2}
        stepper, loader, _ = assembly.build(self._cfg("mixing", noise=noise))
        self.assertEqual(stepper.flow.noise.channels, 4)
        before = stepper.flow.noise.mixing.detach().clone()
        _, loss, breakdown = stepper.train_step(*next(iter(loader)))
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(breakdown["control_kl"], 0.0)
        self.assertFalse(torch.equal(before, stepper.flow.noise.mixing))

    def test_every_flow_starts_from_the_template(self):
        noise = {"kind": "kernel_grid", "radius": 0.3, "spacing": 0.25, "amplitude": 0.02,
                 "amplitudes": "per_centre_matrix", "learn": True, "mc_samples": 2,
                 "antithetic": True}
        stepper, loader, _ = assembly.build(self._cfg("starts", noise=noise))
        template, batch = next(iter(loader))
        starts = []
        forward = stepper.flow.integrator.forward

        def recording(q0, dynamics):
            starts.append(q0.detach().clone())
            return forward(q0, dynamics)

        stepper.flow.integrator.forward = recording
        stepper.train_step(template, batch)
        # The guided control's drift-only reference -- the template once, it has no
        # code -- then one flow per path.
        self.assertEqual(len(starts), 1 + 2)
        self.assertEqual(starts[0].shape, template.points.shape)
        for q0 in starts[1:]:
            self.assertEqual(q0.shape, batch.points.shape)
        for q0 in starts:
            self.assertTrue(torch.equal(q0, template.points.expand_as(q0)))
        # The next step starts from the same template: nothing moved it.
        stepper.train_step(*next(iter(loader)))
        self.assertTrue(all(torch.equal(q0, template.points.expand_as(q0)) for q0 in starts[3:]))

    def test_the_guide_is_kept_for_refresh_every_steps(self):
        stepper, loader, _ = assembly.build(self._cfg("refresh", control={"kind": "guided",
                                                                         "refresh_every": 2}))
        self.assertEqual(stepper.control.refresh_every, 2)
        references = []
        forward = stepper.flow.integrator.forward

        def recording(q0, dynamics):
            if dynamics.path is None:                   # the guide's drift-only reference
                references.append(q0)
            return forward(q0, dynamics)

        stepper.flow.integrator.forward = recording
        batches = iter(loader)
        for _ in range(3):
            self.assertTrue(math.isfinite(stepper.train_step(*next(batches))[1]))
        # Computed at the first step, reused at the second, recomputed at the third.
        self.assertEqual(len(references), 2)

    def test_shape_space_and_clipping(self):
        cfg = self._cfg("clipped", loss={"objective": "stochastic_lddmm", "data_name": "gaussian",
                                         "sigma": 0.05, "subsample_M": 0,
                                         "quotient": "rigid"},
                        train={"mode": "cohort", "steps": 2, "batch": 4, "lr": 1e-2, "seed": 0,
                               "grad_clip": 1e-3})
        stepper, loader, _ = assembly.build(cfg)
        self.assertEqual(stepper.data_term.quotient, "rigid")
        self.assertEqual(stepper.control.quotient, "rigid")
        _, loss, breakdown = stepper.train_step(*next(iter(loader)))
        self.assertTrue(math.isfinite(loss))
        # The norm before clipping is reported; the optimizer stepped with the
        # clipped gradient, still in .grad.
        self.assertGreater(breakdown["diag/grad_norm"], 1e-3)
        grads = [p.grad for g in stepper.optimizer.param_groups for p in g["params"]
                 if p.grad is not None]
        self.assertAlmostEqual(float(torch.stack([g.norm() for g in grads]).norm()), 1e-3, places=6)
        # Off by default: nothing extra in the breakdown.
        stepper, loader, _ = assembly.build(self._cfg("unclipped"))
        _, _, breakdown = stepper.train_step(*next(iter(loader)))
        self.assertNotIn("diag/grad_norm", breakdown)

    def test_checkpoint_parts(self):
        cfg = self._cfg("parts")
        runner.run(cfg)
        from src.resnet_lddmm.resnet_flow.checkpoint import load_checkpoint, resolve_checkpoint
        state = load_checkpoint(resolve_checkpoint(os.path.join(cfg.output_dir, "checkpoints")))
        self.assertTrue({"flow", "noise", "codes", "controls", "optimizer", "sampler"} <= set(state))
        self.assertFalse(any(k.startswith("noise.") for k in state["flow"]))

        # Resume: every part the checkpoint carries, by default.
        resumed = self._cfg("resumed", init={"checkpoint": os.path.join(cfg.output_dir, "checkpoints")})
        stepper, _, _ = assembly.build(resumed)
        runner.restore_from(resumed, stepper)
        self.assertTrue(torch.equal(stepper.flow.noise.shear, state["noise"]["shear"]))
        self.assertTrue(torch.equal(stepper.control.table, state["controls"]["table"]))

        # A deterministic run warm-starts the stochastic_lddmm one through its drift.
        drift = self._cfg("drift", stochastic=False)
        runner.run(drift)
        warm = self._cfg("warm", init={"checkpoint": os.path.join(drift.output_dir, "checkpoints"),
                                       "parts": ["flow"]})
        stepper, _, _ = assembly.build(warm)
        runner.restore_from(warm, stepper)
        self.assertTrue(torch.allclose(stepper.flow.noise.amplitude, torch.tensor(0.02)))
        # ...but a noisy checkpoint's parts cannot land in a deterministic run.
        back = self._cfg("back", stochastic=False,
                         init={"checkpoint": os.path.join(cfg.output_dir, "checkpoints")})
        stepper, _, _ = assembly.build(back)
        with self.assertRaises((RuntimeError, ValueError)):
            runner.restore_from(back, stepper)

    def test_loader_reports_the_selected_shapes(self):
        shapes = [Shape(points=torch.full((1, 3, 2), float(k)), faces=None) for k in range(6)]
        loader = CohortBatchLoader(shapes, shapes[0], batch_size=3,
                                   rng=torch.Generator().manual_seed(0))
        for _, (_, batch) in zip(range(5), loader):
            # Shape k is filled with k, so its id must be its value.
            torch.testing.assert_close(batch.points[:, 0, 0].long(), batch.shape_ids)


class Scripts(unittest.TestCase):

    def test_procrustes_removes_a_similarity(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(12, 2))
        shapes = []
        for angle, scale, shift in ((0.3, 1.5, (2, -1)), (-1.0, 0.7, (0, 3)), (2.0, 1.0, (1, 1))):
            R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            shapes.append(scale * base @ R + np.array(shift))
        aligned, mean, _ = align_hands.procrustes(np.stack(shapes))
        np.testing.assert_allclose(aligned, np.broadcast_to(mean, aligned.shape), atol=1e-9)
        # Rigid keeps the sizes.
        aligned, _, _ = align_hands.procrustes(np.stack(shapes), scale=False)
        sizes = np.linalg.norm(aligned, axis=(1, 2))
        np.testing.assert_allclose(sizes / sizes[0], [1.0, 0.7 / 1.5, 1.0 / 1.5])

    def test_sample_prior(self):
        template = torch.rand(1, 7, 2)
        drift = Flow(Swirl(), num_steps=3)
        samples = sample_prior(drift, template, 4, seed=0)
        self.assertTrue(torch.equal(samples[0], samples[3]))      # no noise: one map
        noisy = Flow(Swirl(), integrator=Heun(), noise=_grid_noise(learn=False), num_steps=3)
        a, b = sample_prior(noisy, template, 4, seed=0), sample_prior(noisy, template, 4, seed=0)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a[0], a[1]))


if __name__ == "__main__":
    unittest.main()
