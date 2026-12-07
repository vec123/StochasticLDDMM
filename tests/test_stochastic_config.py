"""The noise: and integrator: config blocks, their build functions and their rules.

Training with them is tests/test_stochastic_training.py.

Run from the repository root:

    python -m unittest tests.test_stochastic_config
"""

import dataclasses
import inspect
import json
import os
import unittest

import torch

from src.resnet_lddmm.learning.registry import Registry
from src.resnet_lddmm.resnet_flow import assembly
from src.resnet_lddmm.resnet_flow.cli import load_config
from src.resnet_lddmm.resnet_flow.config import (
    ControlCfg, ExperimentCfg, IntegratorCfg, LossCfg, NoiseCfg,
)
from src.resnet_lddmm.resnet_flow.integrators import (
    Euler, EulerMaruyama, Heun, Identity, ReversibleHeun,
)
from src.resnet_lddmm.resnet_flow.noise_fields import (
    AMPLITUDE_MODES, KERNELS, SPATIAL_MODES, KernelGridNoise, NoNoise, PathSampler, PathSpec,
)
from src.resnet_lddmm.resnet_flow.losses.quotient import QUOTIENTS
from src.resnet_lddmm.resnet_flow.noise_fields.sampler import POLICIES

# The hands setting: 17 x 17 centres over [0, 1]^2 with the default 2·radius margin.
GRID = {"kind": "kernel_grid", "radius": 0.15, "spacing": 0.1, "amplitude": 0.02}
# A valid stochastic_lddmm configuration, as configs/hands/stochastic_lddmm.yaml.
STOCHASTIC_LDDMM = {
    "noise": {**GRID, "amplitudes": "per_centre_matrix", "learn": True, "smoothness": 1.0},
    "integrator": {"kind": "heun"},
    "control": {"kind": "guided"},
    "loss": {"objective": "stochastic_lddmm", "data_name": "gaussian", "sigma": 0.005,
             "subsample_M": 0},
}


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

    def test_shipped_hands_configs(self):
        root = os.path.join(os.path.dirname(__file__), "..", "configs", "hands")
        stochastic = load_config(os.path.join(root, "stochastic_lddmm.yaml"))
        synthetic = load_config(os.path.join(root, "synthetic.yaml"))
        self.assertEqual((stochastic.loss.objective, stochastic.control.kind),
                         ("stochastic_lddmm", "guided"))
        # The hands are aligned, so their likelihood is on shape space.
        self.assertEqual(stochastic.loss.quotient, "none")
        self.assertEqual(stochastic.noise.entropy, 1.0)
        self.assertEqual(stochastic.train.grad_clip, 1000.0)
        # The synthetic check is the real run on other data.
        self.assertEqual(dataclasses.replace(synthetic, source="", target="", output_dir=""),
                         dataclasses.replace(stochastic, source="", target="", output_dir=""))
        drift = load_config(os.path.join(root, "drift.yaml"))
        noise = load_config(os.path.join(root, "noise.yaml"))
        self.assertEqual(drift.noise.kind, "none")
        self.assertEqual(noise.noise.kind, "kernel_grid")
        # Like-for-like: apart from the noise block and where it writes, the same run.
        self.assertEqual(dataclasses.replace(drift, output_dir=""),
                         dataclasses.replace(noise, noise=NoiseCfg(), output_dir=""))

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

    def test_learning_the_noise_needs_the_stochastic_lddmm_objective(self):
        self.assertRejected("needs loss.objective: stochastic_lddmm",
                            noise={**GRID, "learn": True}, integrator={"kind": "heun"})
        cfg = _cfg(**STOCHASTIC_LDDMM)
        self.assertTrue(cfg.noise.learn)
        self.assertEqual(cfg.control.kind, "guided")

    def test_objective(self):
        self.assertRejected("unknown loss.objective", loss={"objective": "map"})
        # The objective's first name, as the config.json of earlier runs spells it,
        # loads as stochastic_lddmm and is dumped under the new name.
        legacy = _cfg(**{**STOCHASTIC_LDDMM,
                         "loss": {**STOCHASTIC_LDDMM["loss"], "objective": "variational"}})
        self.assertEqual(legacy.loss.objective, "stochastic_lddmm")
        self.assertEqual(dataclasses.asdict(legacy)["loss"]["objective"], "stochastic_lddmm")

    def test_stochastic_lddmm_requirements_are_listed_together(self):
        with self.assertRaises(ValueError) as caught:
            _cfg(loss={"objective": "stochastic_lddmm"})
        message = str(caught.exception)
        for need in ("noise.kind other than 'none'", "control.kind: guided",
                     "integrator.kind euler_maruyama or heun", "loss.data_name: gaussian",
                     "loss.subsample_M: 0"):
            self.assertIn(need, message)
        for key, value, need in (
                ("code", {"kind": "auto_decoder"}, "code.kind: none"),
                ("loss", {**STOCHASTIC_LDDMM["loss"], "direction": "bidirectional"},
                 "loss.direction: forward"),
                ("integrator", {"kind": "reversible_heun"}, "euler_maruyama or heun")):
            with self.subTest(key=key):
                self.assertRejected(need, **{**STOCHASTIC_LDDMM, key: value})

    def test_shape_space(self):
        self.assertRejected("unknown loss.quotient", loss={"quotient": "affine"})
        self.assertRejected("data_name: gaussian only",
                            loss={"quotient": "rigid", "data_name": "l2"})
        self.assertRejected("similarity was removed",
                            **{**STOCHASTIC_LDDMM, "loss": {**STOCHASTIC_LDDMM["loss"],
                                                       "quotient": "similarity"}})
        self.assertRejected("set loss.quotient",
                            loss={"data_name": "gaussian", "data_kwargs": {"quotient": "rigid"}})
        cfg = _cfg(**{**STOCHASTIC_LDDMM, "loss": {**STOCHASTIC_LDDMM["loss"], "quotient": "rigid"}})
        self.assertEqual(cfg.loss.quotient, "rigid")
        self.assertEqual(_cfg().loss.quotient, "none")

    def test_entropy(self):
        self.assertRejected("noise.entropy would be ignored",
                            noise={**GRID, "entropy": 1.0}, integrator={"kind": "heun"})
        self.assertRejected("noise.entropy must be >= 0",
                            **{**STOCHASTIC_LDDMM, "noise": {**STOCHASTIC_LDDMM["noise"], "entropy": -1.0}})
        cfg = _cfg(**{**STOCHASTIC_LDDMM, "noise": {**STOCHASTIC_LDDMM["noise"], "entropy": 0.5}})
        self.assertEqual(cfg.noise.entropy, 0.5)

    def test_gradient_clipping(self):
        self.assertIsNone(_cfg().train.grad_clip)
        self.assertEqual(_cfg(train={"grad_clip": 5.0}).train.grad_clip, 5.0)
        for value in (0.0, -1.0):
            with self.subTest(value=value):
                self.assertRejected("train.grad_clip must be positive", train={"grad_clip": value})

    def test_controls(self):
        self.assertRejected("posterior of loss.objective: stochastic_lddmm",
                            control={"kind": "guided"})
        self.assertRejected(r"control\.correction=False would be ignored",
                            **{**STOCHASTIC_LDDMM, "control": {"kind": "open_loop", "correction": False}})
        self.assertRejected(r"control\.refresh_every=5 would be ignored",
                            **{**STOCHASTIC_LDDMM, "control": {"kind": "open_loop", "refresh_every": 5}})
        self.assertRejected(r"refresh_every must be >= 1",
                            **{**STOCHASTIC_LDDMM, "control": {"kind": "guided", "refresh_every": 0}})
        self.assertRejected("unknown control.kind", control={"kind": "bridge"})
        self.assertEqual(_cfg(**{**STOCHASTIC_LDDMM, "control": {"kind": "open_loop"}}).control.kind,
                         "open_loop")

    def test_noise_learning_options(self):
        heun = {"kind": "heun"}
        self.assertRejected("noise.lr would be ignored", noise={**GRID, "lr": 1e-3},
                            integrator=heun)
        self.assertRejected("noise.smoothness would be ignored",
                            **{**STOCHASTIC_LDDMM, "noise": {**STOCHASTIC_LDDMM["noise"],
                                                        "amplitudes": "shared"}})
        cfg = _cfg(**STOCHASTIC_LDDMM)
        self.assertEqual((cfg.noise.amplitudes, cfg.noise.smoothness), ("per_centre_matrix", 1.0))

    def test_code_learning_rate(self):
        self.assertRejected(r"code\.lr=0\.01 would be ignored", code={"lr": 1e-2})
        self.assertRejected(r"code\.lr must be > 0", code={"kind": "auto_decoder", "lr": 0})
        cfg = _cfg(code={"kind": "auto_decoder", "n_z": 4, "lr": "1e-2"},
                   train={"mode": "cohort", "lr": 1e-3})
        self.assertEqual(cfg.code.lr, 1e-2)
        # The codes' own group takes code.lr; the drift keeps train.lr. Without
        # code.lr the codes fall back to train.lr.
        code_source = assembly.build_code_source(cfg.code, num_shapes=3)
        groups = assembly._param_groups(cfg, assembly.build_flow(cfg), code_source, None)
        self.assertEqual([g.get("lr") for g in groups], [None, 1e-2])
        self.assertIs(groups[1]["params"][0], code_source.codes.weight)
        cfg = _cfg(code={"kind": "auto_decoder", "n_z": 4}, train={"mode": "cohort", "lr": 1e-3})
        groups = assembly._param_groups(cfg, assembly.build_flow(cfg),
                                        assembly.build_code_source(cfg.code, num_shapes=3), None)
        self.assertEqual(groups[1]["lr"], 1e-3)

    def test_mixing_channels(self):
        heun = {"kind": "heun"}
        mixing = {**GRID, "amplitudes": "mixing"}
        self.assertRejected("noise.channels is the number", noise=mixing, integrator=heun)
        self.assertRejected("noise.channels is the number", noise={**GRID, "channels": 8},
                            integrator=heun)
        self.assertRejected("must be an integer >= 1", noise={**mixing, "channels": 0},
                            integrator=heun)
        cfg = _cfg(noise={**mixing, "channels": 8}, integrator=heun)
        self.assertEqual(assembly.build_flow(cfg).noise.channels, 8)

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
        self.assertEqual(NoiseCfg.SPATIAL, SPATIAL_MODES)
        self.assertEqual(set(NoiseCfg.EVAL_POLICIES), set(POLICIES))
        self.assertEqual(set(ControlCfg.KINDS) - {"none"}, set(Registry.available("control")))
        self.assertEqual(LossCfg.QUOTIENTS, QUOTIENTS)

    def test_every_option_is_a_constructor_argument(self):
        self.assertEqual(set(IntegratorCfg.OPTIONS), set(IntegratorCfg.KINDS))
        for kind, options in IntegratorCfg.OPTIONS.items():
            with self.subTest(kind=kind):
                accepted = inspect.signature(Registry.resolve("integrator", kind)).parameters
                self.assertLessEqual(set(options), set(accepted))


if __name__ == "__main__":
    unittest.main()
