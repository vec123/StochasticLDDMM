"""device: cpu | cuda -- the model and every batch on the configured device.

    python -m unittest tests.test_device
"""

import dataclasses
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from src.resnet_lddmm.resnet_flow import assembly
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg
from src.resnet_lddmm.resnet_flow.device import resolve_device, to_device
from src.resnet_lddmm.resnet_flow.io import FrameTransform

CUDA = torch.cuda.is_available()


def _cfg(**overrides):
    d = {"dim": 2, "source": "a.npy", "target": "b.npy", "output_dir": "unused",
         "field": {"kind": "time_varying", "num_steps": 4, "width": 16}}
    d.update(overrides)
    return ExperimentCfg.from_dict(d)


class Spelling(unittest.TestCase):

    def test_default_and_forms(self):
        self.assertEqual(_cfg().device, "cpu")
        self.assertEqual(_cfg(device="cuda:0").device, "cuda:0")
        for bad in ("gpu", "cuda:", "CUDA", 0):
            with self.subTest(device=bad), self.assertRaisesRegex(ValueError, "unknown device"):
                _cfg(device=bad)

    def test_cuda_without_cuda_fails_when_built(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA is not available"):
                resolve_device("cuda")
        self.assertEqual(resolve_device("cpu").type, "cpu")

    def test_to_device_keeps_what_is_not_a_tensor(self):
        @dataclasses.dataclass
        class Batch:
            points: torch.Tensor
            faces: list
            fields: dict
            name: str = "b"

        batch = Batch(torch.zeros(1, 3, 2), [torch.zeros(2, 3), None], {"label": np.arange(3)})
        moved = to_device(batch, torch.device("cpu"))
        self.assertIs(moved.fields["label"], batch.fields["label"])
        self.assertIsNone(moved.faces[1])
        self.assertEqual(moved.name, "b")


@unittest.skipUnless(CUDA, "needs CUDA")
class OnCuda(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ellipse = lambda a, bend: np.stack([a * np.cos(t), 0.6 * np.sin(t) + bend * np.cos(t) ** 2], 1)
        cls.cohort = os.path.join(root, "cohort")
        os.makedirs(cls.cohort)
        for k, (a, bend) in enumerate(((1.1, 0.1), (0.9, -0.2), (1.0, 0.25), (1.05, 0.0))):
            np.save(os.path.join(cls.cohort, f"shape_{k}.npy"), ellipse(a, bend))
        cls.template = os.path.join(root, "template.npy")
        np.save(cls.template, ellipse(1.0, 0.0))
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, name, device, stochastic=False):
        d = {"dim": 2, "source": self.cohort, "target": self.template, "device": device,
             "output_dir": os.path.join(self.root, "runs", f"{name}_{device}"),
             "field": {"kind": "time_varying", "num_steps": 3, "width": 16},
             "integrator": {"kind": "heun"},
             "train": {"mode": "cohort", "steps": 2, "batch": 3, "lr": 1e-2, "seed": 0},
             "loss": {"data_name": "gaussian" if stochastic else "l2", "sigma": 0.05,
                      "subsample_M": 0}}
        if stochastic:
            d["noise"] = {"kind": "kernel_grid", "radius": 0.3, "spacing": 0.25,
                          "amplitude": 0.02, "amplitudes": "per_centre_matrix", "learn": True,
                          "smoothness": 0.5, "entropy": 0.5}
            d["control"] = {"kind": "guided"}
            d["loss"]["objective"] = "stochastic_lddmm"
        else:
            d["code"] = {"kind": "auto_decoder", "n_z": 4, "lr": 1e-2}
        return ExperimentCfg.from_dict(d)

    def _two_steps(self, cfg):
        stepper, loader, _ = assembly.build(cfg)
        batches = iter(loader)
        return stepper, [stepper.train_step(*next(batches))[1] for _ in range(2)]

    def test_codes_train_on_cuda_as_on_cpu(self):
        _, cpu = self._two_steps(self._cfg("codes", "cpu"))
        stepper, cuda = self._two_steps(self._cfg("codes", "cuda"))
        for a, b in zip(cpu, cuda):
            self.assertAlmostEqual(a, b, delta=1e-4 * abs(a))
        devices = {p.device.type for group in stepper.optimizer.param_groups for p in group["params"]}
        self.assertEqual(devices, {"cuda"})

    def test_stochastic_lddmm_steps_on_cuda(self):
        stepper, losses = self._two_steps(self._cfg("stochastic", "cuda", stochastic=True))
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertEqual(stepper.flow.noise.log_amplitude.device.type, "cuda")
        # Eval: the drift alone, still on the device.
        stepper.eval()
        _, loss, _ = stepper.eval_step(*next(iter(assembly.build(
            self._cfg("stochastic_eval", "cuda", stochastic=True))[1])))
        self.assertTrue(math.isfinite(loss))

    def test_frame_transform_follows_the_points(self):
        # Built on the CPU with the data, applied by the exporters to device points.
        transform = FrameTransform(center=torch.tensor([1.0, 2.0]), scale=torch.tensor(3.0))
        points = torch.rand(2, 5, 2, device="cuda")
        back = transform.invert(transform.apply(points))
        self.assertEqual(back.device.type, "cuda")
        torch.testing.assert_close(back, points)

    def test_cuda_checkpoint_loads_on_cpu(self):
        stepper, _ = self._two_steps(self._cfg("ckpt", "cuda"))
        path = os.path.join(self.root, "ckpt.pt")
        torch.save(stepper.state_dict(), path)
        cpu_stepper, _, _ = assembly.build(self._cfg("ckpt_load", "cpu"))
        cpu_stepper.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        for p, q in zip(cpu_stepper.flow.parameters(), stepper.flow.parameters()):
            torch.testing.assert_close(p, q.cpu())


if __name__ == "__main__":
    unittest.main()
