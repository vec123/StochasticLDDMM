"""Training the stochastic flow: path sampling, Monte Carlo averaging, train/eval policies.

Run from the repository root:

    python -m unittest tests.test_stochastic_training
"""

import contextlib
import glob
import io
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from src.resnet_lddmm.resnet_flow import assembly, compare, runner
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg
from src.resnet_lddmm.resnet_flow.integrators import Heun
from src.resnet_lddmm.resnet_flow.registration.stepper import Registration, _average

GRID = {"kind": "kernel_grid", "radius": 0.15, "spacing": 0.1, "amplitude": 0.05}
HEUN = {"kind": "heun", "substeps": 2}


def ellipse(a, b, n=30, bend=0.0):
    """[n, 2] points on an ellipse, optionally bent."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    points = np.stack([a * np.cos(t), b * np.sin(t)], axis=1)
    points[:, 1] += bend * points[:, 0] ** 2
    return points


class StochasticTraining(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.source = os.path.join(cls.root, "source.npy")
        cls.target = os.path.join(cls.root, "target.npy")
        np.save(cls.source, ellipse(1.0, 0.6))
        np.save(cls.target, ellipse(1.2, 0.5, bend=0.3))
        cls.cohort = os.path.join(cls.root, "cohort")
        os.makedirs(cls.cohort)
        for k, (a, bend) in enumerate(((1.1, 0.1), (0.9, -0.2), (1.0, 0.25))):
            np.save(os.path.join(cls.cohort, f"shape_{k}.npy"), ellipse(a, 0.6, bend=bend))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, name, **overrides):
        d = {"dim": 2, "source": self.source, "target": self.target,
             "output_dir": os.path.join(self.root, "runs", name),
             "field": {"kind": "time_varying", "num_steps": 4, "width": 16},
             "train": {"steps": 3, "lr": 1e-2, "seed": 0, "batch": 3,
                       "save_every": 1, "log_every": 1},
             "loss": {"data_name": "l2", "subsample_M": 0}}
        d.update(overrides)
        return ExperimentCfg.from_dict(d)

    def _noisy(self, name, noise=None, **overrides):
        return self._cfg(name, noise={**GRID, **(noise or {})}, integrator=HEUN, **overrides)

    @staticmethod
    def _train(cfg, steps=3):
        stepper, loader, _ = assembly.build(cfg)
        batches = iter(loader)
        losses = [stepper.train_step(*next(batches))[1] for _ in range(steps)]
        return stepper, losses

    def test_the_integrator_block_reaches_training(self):
        stepper, losses = self._train(self._cfg("heun", integrator={"kind": "heun"}))
        self.assertIs(type(stepper.flow.integrator), Heun)
        self.assertIsNone(stepper.sampler)
        self.assertTrue(all(math.isfinite(loss) for loss in losses))

    def test_noisy_pair_trains(self):
        stepper, losses = self._train(self._noisy("noisy_pair", {"mc_samples": 2,
                                                                  "antithetic": True}))
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        path = stepper.last_phi.path
        self.assertEqual((path.steps, path.resolution, path.batch, path.channels),
                         (4, 2, 1, 578))
        self.assertFalse(path.is_zero)
        # Callbacks see one row per shape, not one per path.
        self.assertEqual(tuple(stepper.last_result.fwd.points.shape), (5, 1, 30, 2))

    def test_zero_path_eval_is_the_drift(self):
        noisy, loader, _ = assembly.build(self._noisy("zero_noisy"))
        drift, _, _ = assembly.build(self._cfg("zero_drift", integrator={"kind": "heun"}))
        for key, value in drift.flow.field.state_dict().items():
            self.assertTrue(torch.equal(noisy.flow.field.state_dict()[key], value))
        batch = next(iter(loader))
        noisy.eval()
        drift.eval()
        pred_noisy, loss_noisy, _ = noisy.eval_step(*batch)
        pred_drift, loss_drift, _ = drift.eval_step(*batch)
        self.assertTrue(noisy.last_phi.path.is_zero)
        self.assertTrue(torch.equal(pred_noisy.points, pred_drift.points))
        self.assertEqual(loss_noisy, loss_drift)
        # Back in training the paths are sampled again, and the map changes.
        noisy.train()
        drift.train()
        self.assertNotEqual(noisy.train_step(*batch)[1], drift.train_step(*batch)[1])

    def test_seeded_runs_repeat(self):
        first = self._train(self._noisy("seed_a"))[1]
        again = self._train(self._noisy("seed_b"))[1]
        other = self._train(self._noisy("seed_c", {"seed": 123}))[1]
        self.assertEqual(first, again)
        self.assertNotEqual(first[0], other[0])

    def test_paths_per_step(self):
        stepper, _, _ = assembly.build(self._noisy("paths", {"mc_samples": 4, "antithetic": True,
                                                              "eval_policy": "sample"}))
        like = torch.zeros(3, 30, 2)
        paths = stepper._paths(like)
        self.assertEqual(len(paths), 4)
        self.assertEqual(paths[0].batch, 3)
        self.assertTrue(torch.equal(paths[1].dw, -paths[0].dw))
        self.assertTrue(torch.equal(paths[3].dw, -paths[2].dw))
        self.assertFalse(torch.equal(paths[2].dw, paths[0].dw))
        # eval_policy "sample": eval draws like training.
        stepper.eval()
        self.assertEqual(len(stepper._paths(like)), 4)

        stepper, _, _ = assembly.build(self._noisy("paths_zero", {"mc_samples": 4}))
        stepper.eval()
        (path,) = stepper._paths(like)
        self.assertTrue(path.is_zero)

    def test_monte_carlo_mean(self):
        t = torch.tensor
        one = {"data": t(1.0), "kinetic": t(2.0), "code_reg": t(5.0), "skipped": None}
        two = {"data": t(3.0), "kinetic": t(4.0), "skipped": None}
        self.assertIs(_average([one]), one)
        self.assertEqual(_average([one, two]), {"data": t(2.0), "kinetic": t(3.0),
                                                "code_reg": t(5.0), "skipped": None})

    def test_monte_carlo_settings_need_a_sampler(self):
        with self.assertRaisesRegex(ValueError, "need a sampler"):
            Registration(*[None] * 6, mc_samples=2)
        with self.assertRaisesRegex(ValueError, "even"):
            Registration(*[None] * 6, sampler=object(), mc_samples=3, antithetic=True)

    def test_noisy_cohort_run_exports_and_compares(self):
        train = {"mode": "cohort", "steps": 3, "lr": 1e-2, "seed": 0, "batch": 3,
                 "save_every": 1, "log_every": 1, "val_every": 2}
        loss = {"data_name": "l2", "subsample_M": 0, "direction": "bidirectional"}
        noisy = self._noisy("cohort_noise", {"mc_samples": 2}, source=self.cohort,
                            train=train, loss=loss)
        drift = self._cfg("cohort_drift", integrator={"kind": "heun"}, source=self.cohort,
                          train=train, loss=loss)
        for cfg in (noisy, drift):
            runner.run(cfg)

        base = os.path.join(noisy.output_dir, "trajectories", "step_2", "world")
        for direction in ("forward", "backward"):
            for shape in range(3):
                with self.subTest(direction=direction, shape=shape):
                    frames = glob.glob(os.path.join(base, direction, f"shape_{shape}", "step_*.vtp"))
                    self.assertEqual(len(frames), 5)

        # val_every: 2 -> eval-mode passes after steps 0 and 2, in both runs, with
        # their trajectories next to the training ones.
        for cfg in (noisy, drift):
            val = compare.load_history(cfg.output_dir, "val")
            self.assertEqual([r["step"] for r in val], [0, 2])
            self.assertEqual(len(compare.series(val, "data")), 2)
            steps = sorted(os.listdir(os.path.join(cfg.output_dir, "val_trajectories")))
            self.assertEqual(steps, ["step_0", "step_2"])
            for space in ("world", "normalized"):
                frames = glob.glob(os.path.join(cfg.output_dir, "val_trajectories", "step_2",
                                                space, "forward", "shape_0", "step_*.vtp"))
                self.assertEqual(len(frames), 5)

        out = os.path.join(self.root, "compare.png")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            compare.main([noisy.output_dir, drift.output_dir, "--out", out])
        self.assertIn("cohort_noise  val", stdout.getvalue())
        self.assertTrue(os.path.getsize(out) > 0)


if __name__ == "__main__":
    unittest.main()
