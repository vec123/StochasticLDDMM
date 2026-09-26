"""Small end-to-end training scenarios for bit-identical regression checks.

Everything here goes through the PUBLIC composition path -- a config dict,
``runner.build``, ``stepper.train_step``, ``DeformationClient``,
``generate.synthesize`` -- and never through the flow's call signature, so the
same scenarios run unchanged before and after an internal refactor. That is what
lets goldens captured on one commit judge another.

Each scenario covers a distinct set of flow consumers: forward/bidirectional
mapping errors, full-resolution trajectories, isometry, landmark, pose and
equivariance terms, cohort broadcasting with per-shape codes, chunked apply and
generative synthesis.
"""

import csv
import math
import os

import numpy as np
import torch

from src.resnet_lddmm.resnet_flow import assembly
from src.resnet_lddmm.resnet_flow import generate
from src.resnet_lddmm.resnet_flow.apply.client import DeformationClient
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg
from src.vtk.create import create_polydata
from src.vtk.fields import add_point_fields
from src.vtk.io import save_vtp

STEPS = 4


# -- fixtures ---------------------------------------------------------------

def ellipsoid(axes, bend=0.0, n_lat=8, n_lon=12):
    """A closed triangulated ellipsoid, optionally bent along x.

    Returns:
        (points [N, 3] float64, faces [F, 3] int64)
    """
    verts = [(0.0, 0.0, 1.0)]
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        for j in range(n_lon):
            phi = 2 * math.pi * j / n_lon
            verts.append((math.sin(theta) * math.cos(phi),
                          math.sin(theta) * math.sin(phi),
                          math.cos(theta)))
    verts.append((0.0, 0.0, -1.0))
    points = np.asarray(verts) * np.asarray(axes)
    points[:, 2] += bend * points[:, 0] ** 2

    south = len(verts) - 1
    faces = []
    for j in range(n_lon):
        faces.append((0, 1 + j, 1 + (j + 1) % n_lon))
    for r in range(n_lat - 2):
        for j in range(n_lon):
            a = 1 + r * n_lon + j
            b = 1 + r * n_lon + (j + 1) % n_lon
            faces.append((a, a + n_lon, b))
            faces.append((b, a + n_lon, b + n_lon))
    base = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append((south, base + (j + 1) % n_lon, base + j))
    return points, np.asarray(faces, dtype=np.int64)


def _write_mesh(path, points, faces, fields=None):
    polydata = create_polydata(points, faces)
    if fields:
        add_point_fields(polydata, fields)
    save_vtp(polydata, path)


def write_fixtures(root):
    """Write the pair, cohort and landmark inputs under ``root``; return their paths."""
    source_pts, faces = ellipsoid((1.0, 0.8, 0.6))
    target_pts, _ = ellipsoid((1.2, 0.7, 0.5), bend=0.3)

    # Two template landmarks, as heatmaps peaked at the poles.
    poles = {"a": source_pts[0], "b": source_pts[-1]}
    heatmaps = {
        f"heatmap_{label}": np.exp(-np.sum((source_pts - p) ** 2, axis=1) / 0.1)
        for label, p in poles.items()
    }
    paths = {"source": os.path.join(root, "source.vtp"),
             "target": os.path.join(root, "target.vtp"),
             "landmarks": os.path.join(root, "landmarks"),
             "cohort": os.path.join(root, "cohort")}
    _write_mesh(paths["source"], source_pts, faces, heatmaps)
    _write_mesh(paths["target"], target_pts, faces)

    # Two annotators, slightly disagreeing, placing the target's poles.
    os.makedirs(paths["landmarks"], exist_ok=True)
    for k, offset in enumerate((0.0, 0.02)):
        with open(os.path.join(paths["landmarks"], f"annotator_{k}.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["x", "y", "z", "label"])
            writer.writeheader()
            for label, idx in (("a", 0), ("b", -1)):
                x, y, z = target_pts[idx] + offset
                writer.writerow({"x": x, "y": y, "z": z, "label": label})

    os.makedirs(paths["cohort"], exist_ok=True)
    for k, (axes, bend) in enumerate((((1.1, 0.8, 0.6), 0.1),
                                      ((0.9, 0.9, 0.5), -0.2),
                                      ((1.0, 0.7, 0.7), 0.25))):
        pts, _ = ellipsoid(axes, bend=bend)
        _write_mesh(os.path.join(paths["cohort"], f"shape_{k}.vtp"), pts, faces)
    return paths


# -- configs ----------------------------------------------------------------

def _base(paths, out):
    return {
        "source": paths["source"],
        "target": paths["target"],
        "output_dir": out,
        "field": {"kind": "time_varying", "num_steps": 4, "width": 32},
        "train": {"steps": STEPS, "lr": 1e-2, "seed": 0, "batch": 2},
    }


def scenario_configs(paths, out_root):
    """name -> config dict. Fresh dicts per call: from_dict pops nested keys."""
    def out(name):
        return os.path.join(out_root, name)

    configs = {}

    cfg = _base(paths, out("pair_tv_forward"))
    cfg["landmarks"] = paths["landmarks"]
    cfg["loss"] = {"subsample_M": 60, "save_full": True, "isometry_weight": 0.1,
                   "isometry_samples": 16, "landmark_weight": 0.5}
    configs["pair_tv_forward"] = cfg

    cfg = _base(paths, out("pair_stationary_bidirectional"))
    cfg["field"] = {"kind": "stationary", "num_steps": 3}
    cfg["loss"] = {"direction": "bidirectional", "subsample_M": 50, "save_full": True}
    configs["pair_stationary_bidirectional"] = cfg

    cfg = _base(paths, out("pair_pose_pre"))
    cfg["use_pose"] = True
    cfg["pose_application"] = "pre"
    cfg["code"] = {"kind": "none", "pose": {"kind": "so3", "max_angle_deg": 45}}
    cfg["augmentation"] = {"kind": "so3", "seed": 3}
    cfg["loss"] = {"subsample_M": 60, "isometry_weight": 0.1, "isometry_samples": 16,
                   "isometry_detach": False,
                   "equivariant_deformation_weight": 0.1,
                   "flow_rotation_penalty_weight": 0.01}
    configs["pair_pose_pre"] = cfg

    cfg = _base(paths, out("pair_pose_post_equivariance_live"))
    cfg["use_pose"] = True
    cfg["code"] = {"kind": "none", "pose": {"kind": "so3"}}
    cfg["loss"] = {"subsample_M": 60, "save_full": True,
                   "equivariant_deformation_weight": 0.1,
                   "equivariant_deformation_kwargs": {"field_only": False}}
    configs["pair_pose_post_equivariance_live"] = cfg

    cfg = _base(paths, out("cohort_bidirectional"))
    cfg["source"] = paths["cohort"]
    cfg["train"]["mode"] = "cohort"
    cfg["code"] = {"kind": "auto_decoder", "n_z": 8}
    cfg["loss"] = {"direction": "bidirectional", "subsample_M": 50, "save_full": True,
                   "code_reg_weight": 1e-3, "isometry_weight": 0.1,
                   "isometry_samples": 16}
    configs["cohort_bidirectional"] = cfg

    cfg = _base(paths, out("cohort_forward_film"))
    cfg["source"] = paths["cohort"]
    cfg["train"]["mode"] = "cohort"
    cfg["train"]["batch"] = 3
    cfg["code"] = {"kind": "auto_decoder", "n_z": 8, "conditioning_method": "film"}
    cfg["loss"] = {"subsample_M": 50, "save_full": True}
    configs["cohort_forward_film"] = cfg
    return configs


# -- running ----------------------------------------------------------------

def _full_trajectory(stepper, direction):
    """The step's full-resolution trajectory, wherever this commit keeps it."""
    attribute = f"last_{direction}_traj_full"
    traj = getattr(stepper, attribute, None)
    if traj is None:
        traj = getattr(getattr(stepper, "mapping_error", None), attribute, None)
    return None if traj is None else traj.points.detach().clone()


def _state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def run_scenario(name, cfg_dict):
    """Train STEPS steps and return everything a regression should pin down."""
    cfg = ExperimentCfg.from_dict(cfg_dict)
    stepper, loader, transform = assembly.build(cfg)
    batches = iter(loader)

    records = []
    batch = None
    for _ in range(STEPS):
        batch = next(batches)
        pred, loss, breakdown = stepper.train_step(*batch)
        records.append({"loss": loss, **breakdown})

    result = {
        "records": records,
        "pred": pred.points.detach().clone(),
        "velocities": pred.velocities.detach().clone(),
        "backward": (None if stepper.last_result.bwd is None
                     else stepper.last_result.bwd.points.detach().clone()),
        "fwd_full": _full_trajectory(stepper, "fwd"),
        "bwd_full": _full_trajectory(stepper, "bwd"),
        "flow_state": _state(stepper.flow),
        "codes_state": _state(stepper.code_source),
    }

    template = batch[0]
    if name == "pair_tv_forward":
        # Apply, whole and chunked, to the full template with the trained flow.
        whole = DeformationClient(stepper.flow, transform, chunk_size=0)
        chunked = DeformationClient(stepper.flow, transform, chunk_size=50)
        result["apply_whole"] = whole.deform_points(template.points).points.clone()
        result["apply_chunked"] = chunked.deform_points(template.points).points.clone()

    if name == "cohort_bidirectional":
        code = stepper.code_source.codes.weight[:1].detach()
        with torch.no_grad():
            synth = generate.synthesize(stepper.flow, code, template.points)
        result["synthesize"] = synth.points.detach().clone()

    return result


def run_all(tmp_root):
    """Write fixtures under tmp_root and run every scenario; name -> result."""
    paths = write_fixtures(os.path.join(tmp_root, "fixtures"))
    configs = scenario_configs(paths, os.path.join(tmp_root, "runs"))
    return {name: run_scenario(name, cfg) for name, cfg in configs.items()}
