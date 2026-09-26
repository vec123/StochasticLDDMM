"""The flow in two dimensions: components, I/O, and end-to-end training.

Run from the repository root:

    python -m unittest tests.test_dim2
"""

import glob
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from src.resnet_lddmm.resnet_flow import runner
from src.resnet_lddmm.resnet_flow.apply.client import DeformationClient
from src.resnet_lddmm.resnet_flow.conditioning.film import ConcatConditioning, FiLMConditioning
from src.resnet_lddmm.resnet_flow.conditioning.position_aware import PositionAware
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg
from src.resnet_lddmm.resnet_flow.diagnostics import triangle_flips
from src.resnet_lddmm.resnet_flow.fields.base import VelocityField
from src.resnet_lddmm.resnet_flow.fields.time_varying import StationaryField, TimeVaryingField
from src.resnet_lddmm.resnet_flow.flow import NeuralODEFlow
from src.resnet_lddmm.resnet_flow.integrators import ForwardEuler, ModifiedEuler
from src.resnet_lddmm.resnet_flow.io import (
    Shape, export_shape, FrameTransform, joint_normalize, load_shape,
)
from src.resnet_lddmm.resnet_flow.losses.data_terms import IsometryLoss
from src.resnet_lddmm.resnet_flow.losses.terms import procrustes_rotation
from src.resnet_lddmm.resnet_flow.trajectory import Trajectory


def ellipse(a, b, n=40, bend=0.0):
    """[n, 2] points on an ellipse, optionally bent."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    points = np.stack([a * np.cos(t), b * np.sin(t)], axis=1)
    points[:, 1] += bend * points[:, 0] ** 2
    return points


class LinearField(VelocityField):
    """v(x) = x @ A^T, a fixed linear field: rotation for skew A, scaling for A = I."""

    def __init__(self, A):
        super().__init__()
        self.spatial_dim = A.shape[0]
        self.register_buffer("A", A)

    def forward(self, x, step=None, code=None):
        return x @ self.A.T


def _linear_flow(A, num_steps=4):
    return NeuralODEFlow(LinearField(A), ForwardEuler(), ModifiedEuler(), num_steps=num_steps)


class Components(unittest.TestCase):

    def test_fields_map_2d_to_2d(self):
        x = torch.rand(2, 7, 2)
        code = torch.rand(2, 4)
        for field in (TimeVaryingField(num_blocks=3, width=8, spatial_dim=2),
                      StationaryField(fa=(8,), df=(8,), spatial_dim=2),
                      TimeVaryingField(num_blocks=3, width=8, spatial_dim=2,
                                       conditioning=ConcatConditioning(n_z=4)),
                      TimeVaryingField(num_blocks=3, width=8, spatial_dim=2,
                                       conditioning=FiLMConditioning(n_z=4, output_dim=2)),
                      TimeVaryingField(num_blocks=3, width=8, spatial_dim=2,
                                       conditioning=PositionAware(n_z=4, channels=5, spatial_dim=2))):
            with self.subTest(field=type(field).__name__):
                self.assertEqual(field.spatial_dim, 2)
                self.assertEqual(field(x, step=0, code=code).shape, (2, 7, 2))

    def test_position_aware_is_bilinear_in_2d(self):
        # At the grid corners the interpolant returns the corner features exactly.
        cond = PositionAware(n_z=3, g=2, channels=4, spatial_dim=2)
        code = torch.rand(1, 3)
        grid = cond.to_grid(code).view(1, 2, 2, 4)
        corners = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        features = cond(corners, code)
        for k, (i, j) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            torch.testing.assert_close(features[0, k], grid[0, i, j])

    def test_isometry_is_zero_for_rotation_and_positive_for_scaling(self):
        points = torch.rand(1, 20, 2)
        iso = IsometryLoss(loss_type="strain", sample_points=20)
        rotation = _linear_flow(torch.tensor([[0.0, -1.0], [1.0, 0.0]])).realize()
        scaling = _linear_flow(torch.eye(2)).realize()
        self.assertLess(iso(rotation(points), rotation).item(), 1e-4)
        # sym(J) = I for the scaling field, so ||sym J||_F^2 = D = 2.
        self.assertAlmostEqual(iso(scaling(points), scaling).item(), 2.0, places=2)

    def test_procrustes_recovers_a_2d_rotation(self):
        theta = 0.7
        R = torch.tensor([[math.cos(theta), -math.sin(theta)],
                          [math.sin(theta), math.cos(theta)]])
        X = torch.rand(1, 30, 2)
        torch.testing.assert_close(procrustes_rotation(X, X @ R)[0], R, atol=1e-5, rtol=0)

    def test_triangle_flips_by_signed_area(self):
        faces = torch.tensor([[0, 1, 2]])
        triangle = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        mirrored = triangle * torch.tensor([-1.0, 1.0])
        points = torch.stack([triangle, mirrored]).unsqueeze(1)          # [2, 1, 3, 2]
        traj = Trajectory(points=points, velocities=points[1:] - points[:1], dt=1.0)
        self.assertEqual(triangle_flips(traj, faces)[:, 0, 0].tolist(), [False, True])


class InputOutput(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_npy_loads_as_a_bare_2d_cloud(self):
        path = os.path.join(self.dir, "shape.npy")
        np.save(path, ellipse(1.0, 0.5))
        shape = load_shape(path, dim=2)
        self.assertEqual(tuple(shape.points.shape), (1, 40, 2))
        self.assertIsNone(shape.faces)

    def test_2d_export_round_trips_through_vtp(self):
        points = torch.tensor(ellipse(1.0, 0.5), dtype=torch.float32)
        path = export_shape(points, None, FrameTransform.identity(),
                            os.path.join(self.dir, "shape.vtp"))
        self.assertEqual(load_shape(path).points.shape[-1], 3)          # VTK is 3D
        torch.testing.assert_close(load_shape(path, dim=2).points[0], points)

    def test_dimension_mismatches_are_errors(self):
        path2 = os.path.join(self.dir, "flat.npy")
        np.save(path2, ellipse(1.0, 0.5))
        with self.assertRaisesRegex(ValueError, "dim=3"):
            load_shape(path2, dim=3)
        path3 = os.path.join(self.dir, "solid.npy")
        np.save(path3, np.random.rand(10, 3))
        with self.assertRaisesRegex(ValueError, "identically zero"):
            load_shape(path3, dim=2)

    def test_joint_normalize_fits_the_2d_box(self):
        shapes = [Shape(points=torch.tensor(ellipse(a, 0.5), dtype=torch.float32)[None],
                        faces=None) for a in (1.0, 2.0)]
        normalized, _ = joint_normalize(shapes, domain=(0, 1))
        stacked = torch.cat([s.points for s in normalized], dim=1)
        self.assertAlmostEqual(stacked.min().item(), 0.0, places=5)
        self.assertAlmostEqual(stacked.max().item(), 1.0, places=5)


class EndToEnd(unittest.TestCase):
    """Training, apply and export in 2D through the public composition path."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        cls.source = os.path.join(root, "source.npy")
        cls.target = os.path.join(root, "target.npy")
        np.save(cls.source, ellipse(1.0, 0.6))
        np.save(cls.target, ellipse(1.2, 0.5, bend=0.3))
        cls.cohort = os.path.join(root, "cohort")
        os.makedirs(cls.cohort)
        for k, (a, bend) in enumerate(((1.1, 0.1), (0.9, -0.2), (1.0, 0.25))):
            np.save(os.path.join(cls.cohort, f"shape_{k}.npy"), ellipse(a, 0.6, bend=bend))
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, name, **overrides):
        cfg = {
            "dim": 2,
            "source": self.source,
            "target": self.target,
            "output_dir": os.path.join(self.root, "runs", name),
            "field": {"kind": "time_varying", "num_steps": 4, "width": 32},
            "train": {"steps": 3, "lr": 1e-2, "seed": 0, "batch": 3,
                      "save_every": 1, "log_every": 1},
        }
        cfg.update(overrides)
        return ExperimentCfg.from_dict(cfg)

    def _train(self, cfg, steps=8):
        stepper, loader, transform = runner.build(cfg)
        batches = iter(loader)
        records = []
        for _ in range(steps):
            pred, loss, breakdown = stepper.train_step(*next(batches))
            records.append({"loss": loss, **breakdown})
        return stepper, transform, pred, records

    def test_pair_forward_trains(self):
        cfg = self._cfg("pair", loss={"subsample_M": 30, "save_full": True,
                                      "isometry_weight": 0.1, "isometry_samples": 10})
        stepper, _, pred, records = self._train(cfg)
        self.assertEqual(tuple(pred.points.shape), (5, 1, 30, 2))
        self.assertEqual(tuple(stepper.last_fwd_traj_full.points.shape), (5, 1, 40, 2))
        self.assertTrue(all(math.isfinite(r["loss"]) for r in records))
        self.assertLess(records[-1]["data"], records[0]["data"])

    def test_pair_bidirectional_stationary(self):
        cfg = self._cfg("bidirectional", field={"kind": "stationary", "num_steps": 3},
                        loss={"direction": "bidirectional", "flow_rotation_penalty_weight": 0.01})
        stepper, _, pred, records = self._train(cfg, steps=3)
        self.assertEqual(stepper.backward_traj.points.shape[-1], 2)
        self.assertIn("flow_rotation_penalty", records[-1])
        self.assertTrue(all(math.isfinite(r["loss"]) for r in records))

    def test_cohort_with_codes(self):
        for method, position_aware in (("film", False), ("concat", True)):
            with self.subTest(method=method, position_aware=position_aware):
                cfg = self._cfg(f"cohort_{method}", source=self.cohort,
                                train={"mode": "cohort", "steps": 3, "lr": 1e-2,
                                       "seed": 0, "batch": 3},
                                code={"kind": "auto_decoder", "n_z": 4,
                                      "conditioning_method": method,
                                      "position_aware": position_aware},
                                loss={"direction": "bidirectional"})
                stepper, _, pred, records = self._train(cfg, steps=3)
                self.assertEqual(tuple(pred.points.shape), (5, 3, 40, 2))
                self.assertTrue(all(math.isfinite(r["loss"]) for r in records))

    def test_apply_chunks_agree(self):
        stepper, transform, _, _ = self._train(self._cfg("apply"), steps=2)
        points = load_shape(self.source, dim=2).points
        whole = DeformationClient(stepper.flow, transform).deform_points(transform.apply(points))
        chunked = DeformationClient(stepper.flow, transform, chunk_size=7).deform_points(
            transform.apply(points))
        self.assertEqual(whole.points.shape[-1], 2)
        torch.testing.assert_close(chunked.points, whole.points, rtol=0, atol=1e-6)

    def test_run_exports_planar_vtp(self):
        cfg = self._cfg("export", loss={"subsample_M": 30, "save_full": True})
        runner.run(cfg)
        frames = sorted(glob.glob(os.path.join(cfg.output_dir, "trajectories", "step_2",
                                               "world", "forward_full", "shape_0", "step_*.vtp")))
        self.assertEqual(len(frames), 5)
        exported = load_shape(frames[-1])
        self.assertEqual(float(exported.points[..., 2].abs().max()), 0.0)
        self.assertEqual(load_shape(frames[-1], dim=2).points.shape[-1], 2)


class ThreeDOnlyIsRejected(unittest.TestCase):

    def _build(self, **overrides):
        cfg = {"dim": 2, "source": "unused.npy", "target": "unused.npy",
               "output_dir": tempfile.mkdtemp()}
        cfg.update(overrides)
        runner.build(ExperimentCfg.from_dict(cfg))

    def test_rejections(self):
        cases = {
            "augmentation": {"augmentation": {"kind": "so3"}},
            "pose": {"use_pose": True, "code": {"kind": "none", "pose": {"kind": "so3"}}},
            "equivariant": {"field": {"kind": "equivariant_stationary"}},
            "landmarks": {"loss": {"landmark_weight": 1.0}},
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, "only available with dim=3"):
                    self._build(**overrides)

    def test_unsupported_dim(self):
        with self.assertRaisesRegex(ValueError, "unsupported dim"):
            ExperimentCfg.from_dict({"dim": 4, "source": "a", "target": "b",
                                     "output_dir": "c"})


if __name__ == "__main__":
    unittest.main()
