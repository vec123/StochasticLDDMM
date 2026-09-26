"""noise_fields: kernels, fields, paths, sampler, steps and drivers, in isolation.

Run from the repository root:

    python -m unittest tests.test_noise_fields

The statistical tests (covariance, Stratonovich mean) draw from fixed generators,
so they are deterministic; their tolerances are several standard errors wide.
"""

import math
import unittest

import torch

from src.noise_fields import (
    KERNELS, BrownianPath, CorrectedEuler, FrozenFieldFlow, KernelGridNoise,
    KernelNoise, NoiseDriver, NoNoise, NullDriver, PathSampler, PathSpec,
    grid_centres, make_driver, make_kernel,
)

_DTYPE = None


def setUpModule():
    global _DTYPE
    _DTYPE = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(_DTYPE)


def _kernel_value(kernel, x, centre):
    """k(|x − δ|) for x [M, D] and one centre [D], the way the fields compute it."""
    r = torch.cdist(x, centre[None], compute_mode="donot_use_mm_for_euclid_dist")[:, 0]
    return kernel(r)


def _noise(kernel="gaussian", dim=2, amplitudes="shared", learn=False, seed=0):
    """A small grid field; per_channel amplitudes are randomised so the tests see them."""
    noise = KernelGridNoise(make_kernel(kernel, 0.3), dim, 0.25, domain=(0, 1), margin=0.25,
                            amplitude=0.1, amplitudes=amplitudes, learn=learn)
    if amplitudes != "shared":
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            noise.log_amplitude.add_(0.5 * torch.randn(noise.log_amplitude.shape, generator=g))
    return noise


class Kernels(unittest.TestCase):

    def test_normalised_to_the_gaussian_curvature(self):
        # k(0) = 1 and k(r) = 1 − r²/(2ρ²) + o(r²) for every kernel, so ρ means
        # the same local length scale whichever kernel is chosen.
        rho = 0.4
        for name in KERNELS:
            k = make_kernel(name, rho)
            self.assertEqual(k(torch.tensor(0.0)).item(), 1.0, name)
            eps = 1e-3 * rho
            curvature = (1.0 - k(torch.tensor(eps))) * 2 * rho ** 2 / eps ** 2
            self.assertAlmostEqual(curvature.item(), 1.0, delta=1e-2, msg=name)
            self.assertAlmostEqual(k.gradient_scale(torch.tensor(0.0)).item(),
                                   -1.0 / rho ** 2, places=10, msg=name)

    def test_gradient_scale_matches_autograd(self):
        g = torch.Generator().manual_seed(1)
        for name in KERNELS:
            for dim in (2, 3):
                k = make_kernel(name, 0.3)
                centre = torch.rand(dim, generator=g)
                # Radii from 0 to past the B-spline's support (2√3·0.3 ≈ 1.04).
                x = centre + 1.3 * (torch.rand(200, dim, generator=g) - 0.5) * 2
                x.requires_grad_(True)
                grad, = torch.autograd.grad(_kernel_value(k, x, centre).sum(), x)
                r = (x - centre).norm(dim=-1, keepdim=True)
                expected = k.gradient_scale(r) * (x - centre)
                torch.testing.assert_close(grad, expected.detach(), rtol=1e-9, atol=1e-12,
                                           msg=f"{name} {dim}D")

    def test_gradient_on_a_centre_is_zero_not_nan(self):
        # Points exactly on a grid node are common; √(r²) would give NaN there.
        for name in KERNELS:
            k = make_kernel(name, 0.3)
            centre = torch.tensor([0.5, 0.25])
            x = centre.clone()[None].requires_grad_(True)
            grad, = torch.autograd.grad(_kernel_value(k, x, centre).sum(), x)
            self.assertTrue(torch.equal(grad, torch.zeros_like(grad)), name)

    def test_cubic_bspline_is_compact_and_c1_at_its_knots(self):
        rho = 0.3
        k = make_kernel("cubic_bspline", rho)
        edge = 2 * math.sqrt(3) * rho
        self.assertTrue(torch.equal(k(torch.tensor([edge, edge + 0.1, 5.0])), torch.zeros(3)))
        for knot in (math.sqrt(3) * rho, edge):
            below, above = torch.tensor(knot - 1e-9), torch.tensor(knot + 1e-9)
            self.assertAlmostEqual(k(below).item(), k(above).item(), places=7)
            self.assertAlmostEqual(k.gradient_scale(below).item(),
                                   k.gradient_scale(above).item(), places=6)

    def test_unknown_kernel_and_bad_radius(self):
        with self.assertRaisesRegex(ValueError, "unknown kernel"):
            make_kernel("wendland", 0.3)
        with self.assertRaisesRegex(ValueError, "positive"):
            make_kernel("gaussian", 0.0)


class GridCentres(unittest.TestCase):

    def test_counts_and_symmetry(self):
        for dim in (2, 3):
            centres = grid_centres(dim, 0.25, domain=(0, 1))
            self.assertEqual(tuple(centres.shape), (5 ** dim, dim))
            torch.testing.assert_close(centres.mean(0), torch.full((dim,), 0.5))

    def test_grid_covers_domain_plus_margin(self):
        centres = grid_centres(2, 0.25, domain=(-0.5, 0.5), margin=0.3)
        self.assertLessEqual(centres.min().item(), -0.8)
        self.assertGreaterEqual(centres.max().item(), 0.8)
        # ...and by less than one spacing.
        self.assertGreater(centres.min().item(), -0.8 - 0.25)

    def test_rejects_bad_arguments(self):
        for kwargs in ({"domain": (1, 0)}, {"margin": -0.1}):
            with self.assertRaises(ValueError):
                grid_centres(2, 0.25, **kwargs)
        with self.assertRaises(ValueError):
            grid_centres(2, 0.0)


class KernelNoiseContract(unittest.TestCase):

    def test_displacement_is_coefficients_times_increment(self):
        g = torch.Generator().manual_seed(2)
        for dim in (2, 3):
            noise = _noise(dim=dim, amplitudes="per_channel")
            x = torch.rand(3, 40, dim, generator=g)
            dw = torch.randn(3, noise.channels, generator=g)
            disp = noise.displacement(x, dw)
            self.assertEqual(disp.shape, x.shape)
            expected = torch.einsum("bndl,bl->bnd", noise.coefficients(x), dw)
            torch.testing.assert_close(disp, expected)
            torch.testing.assert_close(noise.displacement(x, 2.5 * dw), 2.5 * disp)

    def test_channels_are_per_centre_and_axis(self):
        noise = _noise(dim=3)
        self.assertEqual(noise.channels, noise.num_centres * 3)
        # Channel l = c·D + e pushes along axis e only.
        coeff = noise.coefficients(torch.rand(1, 5, 3))
        for l in range(6):
            others = [d for d in range(3) if d != l % 3]
            self.assertTrue(torch.equal(coeff[..., others, l], torch.zeros(1, 5, 2)))

    def test_amplitude_modes(self):
        C = _noise().num_centres
        expected_shapes = {"shared": (1, 1), "per_direction": (1, 2),
                           "per_centre": (C, 1), "per_channel": (C, 2)}
        for mode, shape in expected_shapes.items():
            noise = _noise(amplitudes=mode)
            self.assertEqual(tuple(noise.log_amplitude.shape), shape, mode)
            self.assertEqual(tuple(noise.amplitude.shape), (C, 2), mode)
        with self.assertRaisesRegex(ValueError, "amplitudes"):
            _noise(amplitudes="per_point")
        with self.assertRaisesRegex(ValueError, "NoNoise"):
            KernelNoise(make_kernel("gaussian", 0.3), torch.zeros(1, 2), amplitude=0.0)

    def test_checkpoint_carries_only_amplitudes_and_learn_controls_parameters(self):
        fixed, learned = _noise(), _noise(learn=True)
        self.assertEqual(list(fixed.parameters()), [])
        self.assertEqual([n for n, _ in learned.named_parameters()], ["log_amplitude"])
        # Centres are rebuilt from config; both flavours share one state_dict key.
        self.assertEqual(set(fixed.state_dict()), {"log_amplitude"})
        self.assertEqual(set(learned.state_dict()), {"log_amplitude"})
        learned.load_state_dict(fixed.state_dict())

    def test_gradients_reach_points_and_learned_amplitudes(self):
        noise = _noise(learn=True)
        x = torch.rand(2, 10, 2, requires_grad=True)
        dw = torch.randn(2, noise.channels)
        noise.displacement(x, dw).pow(2).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertNotEqual(noise.log_amplitude.grad.item(), 0.0)

    def test_ito_correction_matches_autograd(self):
        # ½ Σ_l (∂σ_l/∂x) σ_l, with the Jacobian from autograd, for every kernel.
        g = torch.Generator().manual_seed(3)
        for name in KERNELS:
            for dim in (2, 3):
                noise = _noise(kernel=name, dim=dim, amplitudes="per_channel")
                points = torch.rand(6, dim, generator=g) * 1.4 - 0.2
                expected = []
                for p in points:
                    sigma = lambda y: noise.coefficients(y.view(1, 1, dim))[0, 0]  # [D, J]
                    jac = torch.autograd.functional.jacobian(sigma, p)          # [D, J, D]
                    expected.append(0.5 * torch.einsum("dlf,fl->d", jac, sigma(p)))
                torch.testing.assert_close(
                    noise.ito_correction(points[None]), torch.stack(expected)[None],
                    rtol=1e-8, atol=1e-12, msg=f"{name} {dim}D")

    def test_ito_correction_is_the_variance_gradient_for_shared_amplitudes(self):
        # Σ_l (σ_l·∇)σ_l = ½∇V/D when every field has the same λ: the correction is
        # the pull towards (or away from) regions of higher noise variance.
        for dim in (2, 3):
            noise = _noise(dim=dim)
            x = (torch.rand(1, 20, dim) * 1.6 - 0.3).requires_grad_(True)
            grad_v, = torch.autograd.grad(noise.variance(x).sum(), x)
            torch.testing.assert_close(noise.ito_correction(x), grad_v / (4 * dim))

    def test_variance_matches_coefficients(self):
        noise = _noise(amplitudes="per_channel")
        x = torch.rand(2, 30, 2)
        torch.testing.assert_close(noise.variance(x), noise.coefficients(x).pow(2).sum((-2, -1)))

    def test_shape_errors(self):
        noise = _noise(dim=2)
        with self.assertRaisesRegex(ValueError, "3D but"):
            noise.displacement(torch.rand(1, 4, 3), torch.zeros(1, noise.channels))
        with self.assertRaisesRegex(ValueError, "increment"):
            noise.displacement(torch.rand(2, 4, 2), torch.zeros(1, noise.channels))

    def test_a_point_moves_the_same_whatever_else_is_in_the_cloud(self):
        # Subsampling must not change where a point goes (up to matmul round-off).
        noise = _noise(amplitudes="per_channel")
        x = torch.rand(1, 100, 2)
        dw = torch.randn(1, noise.channels)
        idx = torch.tensor([3, 50, 97])
        torch.testing.assert_close(noise.displacement(x, dw)[:, idx],
                                   noise.displacement(x[:, idx], dw), rtol=0, atol=1e-14)


class NullField(unittest.TestCase):

    def test_no_noise(self):
        noise = NoNoise()
        x = torch.rand(2, 7, 3)
        self.assertTrue(noise.is_null)
        self.assertEqual(noise.channels, 0)
        self.assertEqual(list(noise.parameters()), [])
        self.assertTrue(torch.equal(noise.displacement(x, torch.zeros(2, 0)), torch.zeros_like(x)))
        self.assertEqual(tuple(noise.coefficients(x).shape), (2, 7, 3, 0))
        self.assertTrue(torch.equal(noise.ito_correction(x), torch.zeros_like(x)))
        self.assertTrue(torch.equal(noise.variance(x), torch.zeros(2, 7)))


class Statistics(unittest.TestCase):
    """What the noise does to points, by Monte Carlo against closed forms."""

    def test_covariance_of_displacements(self):
        # Cov(σ(x_i)ΔW, σ(x_j)ΔW) = Σ_l σ_l(x_i) σ_l(x_j)ᵀ h: the IPMI paper's
        # Lagrangian noise. Near points move together, far points independently.
        noise = _noise(amplitudes="per_channel")
        h, M = 0.01, 40_000
        # Correlation falls off like exp(−d²/4ρ²): ≈ 1 for the first pair, ≈ 0 for
        # the third point, 1.4 away.
        points = torch.tensor([[[0.10, 0.10], [0.15, 0.12], [1.10, 1.10]]])
        g = torch.Generator().manual_seed(4)
        dw = torch.randn(M, noise.channels, generator=g) * math.sqrt(h)
        disp = noise.displacement(points.expand(M, -1, -1), dw).reshape(M, -1)   # [M, N·D]
        empirical = torch.cov(disp.T)
        expected = noise.covariance(points)[0].permute(0, 2, 1, 3).reshape(6, 6) * h
        scale = expected.diagonal().max()
        self.assertLess((empirical - expected).abs().max() / scale, 0.03)
        # The two near points are strongly correlated, the far one is not.
        corr = expected / expected.diagonal().sqrt().outer(expected.diagonal().sqrt())
        self.assertGreater(corr[0, 2].item(), 0.9)
        self.assertLess(corr[0, 4].abs().item(), 0.05)

    def test_grid_noise_is_stationary_inside_the_domain(self):
        # Spacing <= radius and a margin of a few radii: flat variance, and so
        # (next test's identity) almost no Itô drift inside the domain.
        rho, lam = 0.2, 0.1
        noise = KernelGridNoise(make_kernel("gaussian", rho), 2, 0.1, domain=(0, 1),
                                margin=3 * rho, amplitude=lam)
        x = torch.rand(1, 2000, 2, generator=torch.Generator().manual_seed(5))
        v = noise.variance(x)
        self.assertLess((v.max() / v.min()).item(), 1.01)
        drift_scale = lam ** 2 / rho
        self.assertLess(noise.ito_correction(x).norm(dim=-1).max().item(), 0.02 * drift_scale)
        # Outside the grid the variance falls off and the drift is not small.
        outside = torch.tensor([[[1.0 + 3 * rho + 0.1, 0.5]]])
        self.assertGreater(noise.ito_correction(outside).norm().item(), 0.1 * drift_scale)


class Steps(unittest.TestCase):

    def _single_centre(self):
        # One strongly curved field: a large, easily measured Stratonovich drift.
        return KernelNoise(make_kernel("gaussian", 0.3), torch.zeros(1, 2), amplitude=0.5)

    def test_frozen_field_flow_is_stratonovich_and_euler_is_ito(self):
        noise = self._single_centre()
        h, M = 0.01, 20_000
        g = torch.Generator().manual_seed(6)
        dw = torch.randn(M, noise.channels, generator=g) * math.sqrt(h)
        dw = torch.cat([dw, -dw])  # antithetic: the odd, zero-mean part cancels exactly
        x = torch.tensor([0.25, 0.1]).expand(2 * M, 1, 2)

        target = h * noise.ito_correction(x[:1])[0, 0]
        oracle = (CorrectedEuler(h).forward(noise, x, dw) - x).mean(0)[0]
        torch.testing.assert_close(oracle, target)
        for S in (1, 2, 4):
            mean = (FrozenFieldFlow(S).forward(noise, x, dw) - x).mean(0)[0]
            self.assertLess(((mean - target).norm() / target.norm()).item(), 0.1, f"S={S}")

        euler = noise.displacement(x, dw).mean(0)[0]
        self.assertLess(euler.norm().item(), 1e-3 * target.norm().item())

    def test_inverse_residual_shrinks_with_substeps(self):
        noise = _noise(amplitudes="per_channel")
        g = torch.Generator().manual_seed(7)
        x = torch.rand(4, 50, 2, generator=g)
        dw = torch.randn(4, noise.channels, generator=g) * math.sqrt(0.05)
        residual = {}
        for S in (1, 2, 4, 8):
            step = FrozenFieldFlow(S)
            back = step.inverse(noise, step.forward(noise, x, dw), dw)
            residual[S] = (back - x).norm(dim=-1).max().item()
        self.assertGreater(residual[1], 0.0)
        self.assertLess(residual[2], residual[1])
        self.assertLess(residual[4], residual[2])
        self.assertLess(residual[8], residual[4])
        self.assertLess(residual[4] / residual[1], 0.15)   # Heun: about S⁻²

    def test_zero_increment_is_the_identity_exactly(self):
        noise = _noise()
        x = torch.rand(2, 20, 2)
        q = FrozenFieldFlow(3).forward(noise, x, torch.zeros(2, noise.channels))
        self.assertTrue(torch.equal(q, x))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            FrozenFieldFlow(0)
        with self.assertRaises(ValueError):
            CorrectedEuler(0.0)


class Paths(unittest.TestCase):

    def _path(self, K=3, R=4, B=2, J=5, seed=8):
        return BrownianPath(torch.randn(K, R, B, J, generator=torch.Generator().manual_seed(seed)))

    def test_spec(self):
        spec = PathSpec(steps=4, resolution=2, batch=3, channels=6)
        self.assertEqual(spec.shape, (4, 2, 3, 6))
        self.assertEqual(spec.dt, 0.25)
        self.assertEqual(spec.increment_variance, 0.125)
        for bad in ({"steps": 0}, {"resolution": 0}, {"batch": 0}, {"channels": -1}):
            with self.assertRaises(ValueError):
                PathSpec(**{"steps": 1, "resolution": 1, "batch": 1, "channels": 1, **bad})

    def test_zero_path(self):
        spec = PathSpec(3, 2, 4, 5)
        path = BrownianPath.zeros(spec)
        self.assertTrue(path.is_zero)
        self.assertEqual(path.spec, spec)
        self.assertEqual(tuple(path.increment(1, 1).shape), (4, 5))
        self.assertTrue(path.antithetic().is_zero and path.repeat(2).is_zero)

    def test_shifted_adds_the_control_per_drift_step(self):
        path = self._path()
        h = torch.randn(2, 3, 5)                 # [B, K, J]
        shifted = path.shifted(h)
        self.assertFalse(shifted.is_zero)
        # Each of the R increments of step k gains h_k·dt/R; step k gains h_k·dt.
        torch.testing.assert_close((shifted.dw - path.dw).sum(1), h.permute(1, 0, 2) / 3)
        torch.testing.assert_close(shifted.total() - path.total(), h.sum(1) / 3)
        with self.assertRaisesRegex(ValueError, "control"):
            path.shifted(torch.randn(3, 2, 5))

    def test_coarsened_is_the_same_motion(self):
        path = self._path(R=4)
        coarse = path.coarsened(2)
        self.assertEqual(coarse.resolution, 2)
        torch.testing.assert_close(coarse.increment(1, 0), path.increment(1, 0) + path.increment(1, 1))
        torch.testing.assert_close(coarse.total(), path.total())
        with self.assertRaises(ValueError):
            path.coarsened(3)

    def test_batch_operations(self):
        path = self._path()
        repeated = path.repeat(3)
        self.assertEqual(repeated.batch, 6)
        self.assertTrue(torch.equal(repeated.dw[:, :, 3], path.dw[:, :, 1]))
        self.assertTrue(torch.equal(path.antithetic().dw, -path.dw))
        both = BrownianPath.cat([path, path.antithetic()])
        self.assertEqual(both.batch, 4)
        self.assertTrue(torch.equal(both.dw[:, :, 2:], -both.dw[:, :, :2]))


class Sampler(unittest.TestCase):

    spec = PathSpec(steps=5, resolution=2, batch=3, channels=8)

    def test_reproducible_from_a_seed(self):
        a = PathSampler(seed=1).sample(self.spec)
        b = PathSampler(seed=1).sample(self.spec)
        c = PathSampler(seed=2).sample(self.spec)
        self.assertTrue(torch.equal(a.dw, b.dw))
        self.assertFalse(torch.equal(a.dw, c.dw))

    def test_does_not_touch_the_global_rng(self):
        state = torch.get_rng_state()
        PathSampler(seed=1).sample(self.spec)
        PathSampler().sample(self.spec)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_increments_have_variance_dt_over_r(self):
        spec = PathSpec(steps=4, resolution=5, batch=100, channels=100)
        dw = PathSampler(seed=3).sample(spec).dw
        self.assertAlmostEqual(dw.mean().item(), 0.0, delta=0.005)
        self.assertAlmostEqual(dw.var().item() / spec.increment_variance, 1.0, delta=0.02)

    def test_policies(self):
        sampler = PathSampler(seed=0)
        self.assertFalse(sampler.sample(self.spec).is_zero)
        sampler.eval()
        eval_path = sampler.sample(self.spec)
        self.assertTrue(eval_path.is_zero)
        self.assertTrue(torch.equal(eval_path.dw, torch.zeros(self.spec.shape)))
        sampler.train()
        self.assertFalse(sampler.sample(self.spec).is_zero)
        self.assertFalse(PathSampler(eval_policy="sample").eval().sample(self.spec).is_zero)
        self.assertTrue(sampler.sample(PathSpec(5, 2, 3, 0)).is_zero)
        with self.assertRaisesRegex(ValueError, "eval_policy"):
            PathSampler(eval_policy="drift")

    def test_state_dict_resumes_the_stream(self):
        sampler = PathSampler(seed=4)
        sampler.sample(self.spec)
        state = sampler.state_dict()
        expected = sampler.sample(self.spec)
        resumed = PathSampler(seed=99)
        resumed.load_state_dict(state)
        self.assertTrue(torch.equal(resumed.sample(self.spec).dw, expected.dw))


class Drivers(unittest.TestCase):

    def _setup(self, R=3, B=2):
        noise = _noise(amplitudes="per_channel")
        spec = PathSpec(steps=4, resolution=R, batch=B, channels=noise.channels)
        return noise, PathSampler(seed=5).sample(spec)

    def test_make_driver_picks_the_null_driver_when_nothing_moves(self):
        noise, path = self._setup()
        step = FrozenFieldFlow(2)
        self.assertIsInstance(make_driver(noise, step, path), NoiseDriver)
        self.assertIsInstance(make_driver(noise, step, BrownianPath.zeros(path.spec)), NullDriver)
        zero_channels = BrownianPath.zeros(PathSpec(4, 3, 2, 0))
        self.assertIsInstance(make_driver(NoNoise(), step, zero_channels), NullDriver)

    def test_null_driver_returns_the_same_tensor(self):
        q = torch.rand(2, 5, 2)
        self.assertIs(NullDriver().advance(q, 0), q)
        self.assertIs(NullDriver().retreat(q, 0), q)

    def test_advance_runs_the_r_increments_of_step_k_in_order(self):
        noise, path = self._setup()
        step = FrozenFieldFlow(2)
        q = torch.rand(2, 30, 2)
        expected = q
        for r in range(3):
            expected = step.forward(noise, expected, path.increment(2, r))
        self.assertTrue(torch.equal(NoiseDriver(noise, step, path).advance(q, 2), expected))

    def test_retreat_undoes_advance(self):
        noise, path = self._setup()
        driver = NoiseDriver(noise, FrozenFieldFlow(8), path)
        q = torch.rand(2, 30, 2)
        moved = driver.advance(q, 1)
        movement = (moved - q).abs().max().item()
        self.assertGreater(movement, 1e-2)
        self.assertLess((driver.retreat(moved, 1) - q).abs().max().item(), 1e-2 * movement)

    def test_mismatches_are_errors(self):
        noise, path = self._setup()
        driver = NoiseDriver(noise, FrozenFieldFlow(), path)
        with self.assertRaisesRegex(ValueError, "batch"):
            driver.advance(torch.rand(3, 5, 2), 0)
        with self.assertRaisesRegex(ValueError, "channels"):
            NoiseDriver(noise, FrozenFieldFlow(), BrownianPath(torch.zeros(4, 3, 2, 7)))


if __name__ == "__main__":
    unittest.main()
