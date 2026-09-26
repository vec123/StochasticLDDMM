"""The noise: and integrator: config blocks, their build functions and their rules.

Run from the repository root:

    python -m unittest tests.test_stochastic_config
"""

import dataclasses
import inspect
import json
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from src.resnet_lddmm.learning.registry import Registry
from src.resnet_lddmm.resnet_flow import assembly
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg, IntegratorCfg, NoiseCfg
from src.resnet_lddmm.resnet_flow.integrators import (
    Euler, EulerMaruyama, Heun, Identity, ReversibleHeun,
)
from src.resnet_lddmm.resnet_flow.noise_fields import (
    AMPLITUDE_MODES, KERNELS, KernelGridNoise, NoNoise, PathSampler, PathSpec,
)
from src.resnet_lddmm.resnet_flow.noise_fields.sampler import POLICIES

# The hands setting: 17 x 17 centres over [0, 1]^2 with the default 2·radius margin.
GRID = {"kind": "kernel_grid", "radius": 0.15, "spacing": 0.1, "amplitude": 0.02}


def _cfg(**overrides):
    d = {"dim": 2, "source": "a.npy", "target": "b.npy", "output_dir": "unused",
         "field": {"kind": "time_varying", "num_steps": 4, "width": 16}}
    d.update(overrides)
    return ExperimentCfg.from_dict(d)


class Defaults(unittest.TestCase):

    def test_no_blocks_is_the_deterministic_resnet(self):
        cfg = _cfg()
        self.assertEqual(cfg.noise, NoiseCfg())
        self.assertEqual(cfg.integrator, IntegratorCfg())
        self.assertEqual(cfg.loss.objective, "expected")
        flow = assembly.build_flow(cfg)
        self.assertIs(type(flow.integrator), Euler)
        self.assertEqual(flow.integrator.inverse_iterations, 2)
        self.assertIsInstance(flow.noise, NoNoise)
        self.assertEqual(flow.substeps, 1)
        self.assertFalse(any(k.startswith("noise.") for k in flow.state_dict()))

    def test_freezing_builds_the_identity(self):
        flow = assembly.build_flow(_cfg(freeze_flow_at_identity=True))
        self.assertIsInstance(flow.integrator, Identity)
        self.assertTrue(flow.frozen)


class Building(unittest.TestCase):

    def test_kernel_grid_over_the_centering_domain(self):
        cfg = _cfg(noise=GRID, integrator={"kind": "heun", "substeps": 2})
        flow = assembly.build_flow(cfg)
        noise = flow.noise
        self.assertIsInstance(noise, KernelGridNoise)
        self.assertIs(type(flow.integrator), Heun)
        # [0, 1] plus 0.3 either side at spacing 0.1: 17 nodes per axis.
        self.assertEqual(noise.num_centres, 17 ** 2)
        self.assertEqual(noise.channels, 2 * 17 ** 2)
        self.assertEqual(noise.domain, (0.0, 1.0))
        self.assertAlmostEqual(noise.margin, 0.3)
        self.assertEqual(noise.kernel.name, "gaussian")
        torch.testing.assert_close(noise.amplitude, torch.full((289, 2), 0.02))
        # Fixed λ: a buffer, so no optimiser can reach it.
        self.assertEqual(list(noise.parameters()), [])
        self.assertIn("noise.log_amplitude", flow.state_dict())
        self.assertEqual(flow.path_spec(3), PathSpec(steps=4, resolution=2, batch=3,
                                                     channels=578))

    def test_grid_follows_centering_and_margin(self):
        noise = assembly.build_flow(_cfg(noise={**GRID, "margin": 0.0}, centering="origin",
                                         integrator={"kind": "heun"})).noise
        self.assertEqual(noise.domain, (-0.5, 0.5))
        self.assertEqual(noise.num_centres, 11 ** 2)
        torch.testing.assert_close(noise.centres.mean(0), torch.zeros(2), rtol=0, atol=1e-6)

    def test_integrator_options_reach_the_constructor(self):
        cases = (
            ({"kind": "euler", "inverse_iterations": 3}, {}, Euler,
             {"inverse_iterations": 3}),
            ({"kind": "euler_maruyama", "stratonovich": False, "inverse_iterations": 4}, GRID,
             EulerMaruyama, {"stratonovich": False, "inverse_iterations": 4}),
            ({"kind": "reversible_heun", "adjoint": True}, GRID, ReversibleHeun,
             {"adjoint": True}),
        )
        for integrator, noise, cls, attributes in cases:
            with self.subTest(kind=integrator["kind"]):
                built = assembly.build_flow(_cfg(integrator=integrator, noise=noise)).integrator
                self.assertIs(type(built), cls)
                for name, value in attributes.items():
                    self.assertEqual(getattr(built, name), value)

    def test_a_sampled_path_moves_the_built_flow(self):
        torch.manual_seed(0)
        flow = assembly.build_flow(_cfg(noise=GRID, integrator={"kind": "heun", "substeps": 2}))
        path = PathSampler(seed=0).sample(flow.path_spec(1))
        points = torch.rand(1, 10, 2)
        noisy = flow.realize(path=path)(points).end
        drift = flow.realize()(points).end
        self.assertTrue(torch.isfinite(noisy).all())
        self.assertGreater((noisy - drift).abs().max().item(), 1e-4)

    def test_dumped_config_loads_back(self):
        # apply rebuilds the flow from the run's config.json, which lists every key
        # of every block -- including the ones the chosen kind does not read.
        for overrides in ({}, {"noise": {**GRID, "margin": 0.2, "mc_samples": 4,
                                         "antithetic": True, "seed": 7},
                               "integrator": {"kind": "reversible_heun", "substeps": 3,
                                              "adjoint": True}}):
            with self.subTest(noisy=bool(overrides)):
                cfg = _cfg(**overrides)
                reloaded = ExperimentCfg.from_dict(json.loads(json.dumps(dataclasses.asdict(cfg))))
                self.assertEqual(reloaded.noise, cfg.noise)
                self.assertEqual(reloaded.integrator, cfg.integrator)

    def test_yaml_exponents_without_a_dot_are_numbers(self):
        # PyYAML reads 2e-2 as the string "2e-2".
        noise = NoiseCfg(kind="kernel_grid", radius="1e-1", spacing=0.1, amplitude="2e-2")
        self.assertEqual((noise.radius, noise.amplitude), (0.1, 0.02))


class Rules(unittest.TestCase):

    def assertRejected(self, pattern, error=ValueError, **overrides):
        with self.assertRaisesRegex(error, pattern):
            _cfg(**overrides)

    def test_euler_cannot_apply_noise(self):
        self.assertRejected("deterministic ResNet step", noise=GRID)
        self.assertRejected("deterministic ResNet step", noise=GRID,
                            integrator={"kind": "euler"})

    def test_learning_the_noise_needs_the_variational_objective(self):
        self.assertRejected("needs loss.objective: variational",
                            noise={**GRID, "learn": True}, integrator={"kind": "heun"})
        # Under the variational objective noise.learn is legal; only the objective
        # itself is still missing.
        self.assertRejected("Phase 7", NotImplementedError, noise={**GRID, "learn": True},
                            integrator={"kind": "heun"}, loss={"objective": "variational"})

    def test_objective(self):
        self.assertRejected("Phase 7", NotImplementedError, loss={"objective": "variational"})
        self.assertRejected("unknown loss.objective", loss={"objective": "map"})

    def test_freezing(self):
        self.assertRejected("ignores noise.kind", freeze_flow_at_identity=True, noise=GRID,
                            integrator={"kind": "heun"})
        self.assertRejected("integrator block would be ignored", freeze_flow_at_identity=True,
                            integrator={"kind": "heun"})
        self.assertRejected("freeze_flow_at_identity: true", integrator={"kind": "identity"})

    def test_substeps_need_noise(self):
        self.assertRejected("there is no path", integrator={"kind": "heun", "substeps": 2})

    def test_kernel_grid_needs_its_scales(self):
        self.assertRejected("needs spacing, amplitude",
                            noise={"kind": "kernel_grid", "radius": 0.1},
                            integrator={"kind": "heun"})

    def test_keys_the_kind_does_not_read(self):
        self.assertRejected(r"noise\.amplitude=0\.1 would be ignored", noise={"amplitude": 0.1})
        self.assertRejected(r"integrator\.adjoint=True would be ignored",
                            integrator={"kind": "heun", "adjoint": True})
        self.assertRejected(r"integrator\.stratonovich=False would be ignored",
                            integrator={"kind": "euler", "stratonovich": False})

    def test_antithetic_pairs(self):
        self.assertRejected("must be even", noise={**GRID, "antithetic": True, "mc_samples": 3},
                            integrator={"kind": "heun"})

    def test_ranges(self):
        heun = {"kind": "heun"}
        for noise, integrator, pattern in (
                ({**GRID, "radius": 0.0}, heun, "radius must be > 0"),
                ({**GRID, "amplitude": -1.0}, heun, "amplitude must be > 0"),
                ({**GRID, "spacing": 0}, heun, "spacing must be > 0"),
                ({**GRID, "margin": -0.1}, heun, "margin must be >= 0"),
                ({**GRID, "mc_samples": 0}, heun, "mc_samples must be >= 1"),
                (GRID, {"kind": "heun", "substeps": 0}, "substeps must be >= 1"),
                ({}, {"inverse_iterations": 0}, "inverse_iterations must be >= 1")):
            with self.subTest(pattern=pattern):
                self.assertRejected(pattern, noise=noise, integrator=integrator)

    def test_unknown_names_and_keys(self):
        heun = {"kind": "heun"}
        for noise, integrator, pattern in (
                ({"kind": "grid"}, heun, "unknown noise.kind"),
                ({**GRID, "kernel": "cauchy"}, heun, "unknown noise.kernel"),
                ({**GRID, "amplitudes": "per_point"}, heun, "unknown noise.amplitudes"),
                ({**GRID, "eval_policy": "drift_only"}, heun, "unknown noise.eval_policy"),
                ({**GRID, "sigma": 1.0}, heun, "Unknown noise key"),
                ({}, {"kind": "rk4"}, "unknown integrator.kind"),
                ({}, {"steps": 2}, "Unknown integrator key")):
            with self.subTest(pattern=pattern):
                self.assertRejected(pattern, noise=noise, integrator=integrator)


class NamesMatchTheImplementation(unittest.TestCase):
    """config.py spells the names out to stay importable without torch."""

    def test_names(self):
        self.assertEqual(set(NoiseCfg.KINDS), set(Registry.available("noise")))
        self.assertEqual(set(IntegratorCfg.KINDS) | {"identity"},
                         set(Registry.available("integrator")))
        self.assertEqual(set(NoiseCfg.KERNELS), set(KERNELS))
        self.assertEqual(NoiseCfg.AMPLITUDES, AMPLITUDE_MODES)
        self.assertEqual(set(NoiseCfg.EVAL_POLICIES), set(POLICIES))

    def test_every_option_is_a_constructor_argument(self):
        self.assertEqual(set(IntegratorCfg.OPTIONS), set(IntegratorCfg.KINDS))
        for kind, options in IntegratorCfg.OPTIONS.items():
            with self.subTest(kind=kind):
                accepted = inspect.signature(Registry.resolve("integrator", kind)).parameters
                self.assertLessEqual(set(options), set(accepted))


class Training(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        for name, (a, b) in (("source", (1.0, 0.6)), ("target", (1.2, 0.5))):
            np.save(os.path.join(cls.root, f"{name}.npy"),
                    np.stack([a * np.cos(t), b * np.sin(t)], axis=1))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, name, **overrides):
        return _cfg(source=os.path.join(self.root, "source.npy"),
                    target=os.path.join(self.root, "target.npy"),
                    output_dir=os.path.join(self.root, name),
                    train={"steps": 3, "lr": 1e-2, "seed": 0},
                    loss={"data_name": "l2", "subsample_M": 0}, **overrides)

    def test_the_integrator_block_reaches_training(self):
        stepper, loader, _ = assembly.build(self._cfg("heun", integrator={"kind": "heun"}))
        self.assertIs(type(stepper.flow.integrator), Heun)
        batches = iter(loader)
        for _ in range(3):
            _, loss, _ = stepper.train_step(*next(batches))
            self.assertTrue(math.isfinite(loss))

    def test_noise_is_refused_until_training_samples_paths(self):
        with self.assertRaisesRegex(NotImplementedError, "does not sample"):
            assembly.build(self._cfg("noisy", noise=GRID, integrator={"kind": "heun"}))


if __name__ == "__main__":
    unittest.main()
