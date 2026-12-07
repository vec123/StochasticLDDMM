"""Trajectory and pose-geometry exporters: what the flow did, as .vtp files."""

import os
import torch
import numpy as np

from src.resnet_lddmm.learning.callbacks.base import Callback
from src.resnet_lddmm.resnet_flow.io import export_trajectory, export_reference_shapes, export_shape, Shape, FrameTransform
from src.resnet_lddmm.resnet_flow.poses import apply_pose


class TrajectoryExporter(Callback):
    """Export predicted trajectories to VTP files for visualization.

    Calls io.export_trajectory() at its cadence to save deformed shapes
    at each integration step, with velocity fields attached.
    Supports selective export in cohort mode via export_shapes and export_strategy.

    Training steps go to trajectories/step_N/, validation passes (train.val_every)
    to val_trajectories/step_N/, with the same layout.
    """

    def __init__(self, every_n_steps=100, export_shapes=0, export_strategy="sequential", rng=None):
        super().__init__(every_n_steps)
        self.transform = None  # Set by runner after build()
        self.export_shapes = export_shapes  # 0 = all shapes
        self.export_strategy = export_strategy  # sequential | random
        self.rng = rng  # torch.Generator for random selection
        self._shape_indices = None  # the batch positions the last training export chose

    def on_step_end(self, ctx, step, metrics, batch, pred):
        """Export trajectory if due, in BOTH coordinate spaces.

        world/       denormalised, comparable with the input meshes
        normalized/  the frame the model actually operates in -- where the pose is
                     defined, so this is the one to read when judging alignment

        The same geometry twice, differing only by the affine frame transform, so a
        discrepancy between the two directories means the transform is wrong rather
        than the model.
        """
        if not self._due(step):
            return
        self._export(ctx, step, batch, pred, "trajectories", choose=True)

    def on_validation_end(self, ctx, step, metrics, batch, pred):
        """Export the validation pass's trajectory to val_trajectories/step_N/.

        No cadence check: ValidationRunner already fires on train.val_every. With
        noise.eval_policy "zero" this is the drift alone; with "sample", the first
        Monte Carlo path, steered by the path control as in training. The stepper's
        last_result is the validation pass's here, so the backward and full
        trajectories are its own too.

        Exports the batch positions the last training export chose, so the two
        directories show the same shapes whenever the batches match (full batch).
        """
        self._export(ctx, step, batch, pred, "val_trajectories",
                     choose=self._shape_indices is None)

    def _export(self, ctx, step, batch, pred, subdir, choose):
        """Write both coordinate spaces under subdir/step_N/.

        Args:
            choose: pick the shapes afresh; otherwise reuse the last training
                export's choice
        """
        # Trajectory is in the prediction (first return value from stepper.train_step)
        if pred is None:
            print(f"[TrajectoryExporter] Step {step}: pred is None, skipping")
            return
        # One choice for both spaces: a random strategy drawing per space would
        # write different shapes to world/ and normalized/.
        if choose:
            self._shape_indices = self._choose(pred.points.shape[1])

        identity = FrameTransform.identity()
        world = self.transform if self.transform is not None else identity
        for space, transform in (("world", world), ("normalized", identity)):
            self._export_space(ctx, step, batch, pred, transform,
                               f"{ctx.log_dir}/{subdir}/step_{step}/{space}",
                               self._shape_indices)

    def _choose(self, num_shapes):
        """Batch positions to export: all, or export_shapes of them by export_strategy."""
        if self.export_shapes == 0:
            return list(range(num_shapes))
        num_to_export = min(self.export_shapes, num_shapes)
        if self.export_strategy == "random":
            return torch.randperm(num_shapes, generator=self.rng)[:num_to_export].tolist()
        return list(range(num_to_export))

    def _export_space(self, ctx, step, batch, pred, transform, base_out_dir, shape_indices):
        """Write one coordinate space's worth of trajectory files.

        Args:
            transform: applied via invert(); pass an identity transform to stay in
                the normalised frame
            base_out_dir: destination for this space
            shape_indices: batch positions to write
        """
        # pred is a Trajectory object (from stepper.train_step or eval_step)
        traj = pred

        # Get batch geometry for faces (optional—point clouds work without faces)
        # template is canonical reference (where flow starts), sample is the augmented input
        template, sample = batch
        template_faces = template.faces if hasattr(template, "faces") and template.faces is not None else None
        sample_faces = sample.faces if hasattr(sample, "faces") and sample.faces is not None else None

        try:
            # A smaller batch than the one the choice was made for: skip what it lacks
            shape_indices = [i for i in shape_indices if i < traj.points.shape[1]]

            # Export forward trajectory for selected shapes
            for shape_idx in shape_indices:
                fwd_dir = f"{base_out_dir}/forward/shape_{shape_idx}"

                # Export template and shape-specific sample to trajectory directory
                try:
                    # Extract template (canonical reference): template.points is [1, N, 3]
                    if isinstance(template.faces, list) and len(template.faces) > 0:
                        template_faces = template.faces[0]
                    elif isinstance(template.faces, list):
                        template_faces = None  # Empty face list
                    else:
                        template_faces = template.faces
                    template_slice = Shape(
                        points=template.points[0:1, :, :],
                        faces=template_faces,
                        weights=template.weights[0:1, :] if hasattr(template, 'weights') and template.weights is not None else None,
                    )
                    # Extract sample for this shape (augmented input): sample.points is [B, M, 3]
                    if isinstance(sample.faces, list) and shape_idx < len(sample.faces):
                        sample_faces = sample.faces[shape_idx]
                    elif isinstance(sample.faces, list):
                        sample_faces = None  # Empty or out-of-range
                    else:
                        sample_faces = sample.faces
                    sample_slice = Shape(
                        points=sample.points[shape_idx:shape_idx+1, :, :],
                        faces=sample_faces,
                        weights=sample.weights[shape_idx:shape_idx+1, :] if hasattr(sample, 'weights') and sample.weights is not None else None,
                    )
                    export_reference_shapes(template_slice, sample_slice, transform, fwd_dir)
                except Exception as e:
                    print(f"[TrajectoryExporter] Reference shape export failed for shape {shape_idx}: {e}")

                # Slice trajectory to single shape: [K+1, 1, N, 3]
                traj_slice = type(traj)(
                    points=traj.points[:, shape_idx:shape_idx+1, :, :],
                    velocities=traj.velocities[:, shape_idx:shape_idx+1, :, :],
                    dt=traj.dt
                )
                # Get template faces (single template for all shapes)
                shape_faces = template_faces[0] if (isinstance(template_faces, list) and len(template_faces) > 0) else template_faces
                print(f"[TrajectoryExporter] Exporting forward trajectory (shape {shape_idx}) to {fwd_dir}")
                export_trajectory(traj_slice, shape_faces, transform, fwd_dir)
            print(f"[TrajectoryExporter] Successfully exported {len(shape_indices)} forward trajectories")

            # Export full forward trajectory if save_full is enabled. The stepper
            # records it from the step's own realization, before the update.
            stepper = ctx.stepper
            traj_full = getattr(stepper, "last_fwd_traj_full", None)
            if traj_full is not None:
                for shape_idx in shape_indices:
                    # Slice full trajectory to single shape: [K+1, 1, N, 3]
                    traj_full_slice = type(traj_full)(
                        points=traj_full.points[:, shape_idx:shape_idx+1, :, :],
                        velocities=traj_full.velocities[:, shape_idx:shape_idx+1, :, :],
                        dt=traj_full.dt
                    )
                    shape_faces = template_faces[0] if (isinstance(template_faces, list) and len(template_faces) > 0) else template_faces
                    fwd_full_dir = f"{base_out_dir}/forward_full/shape_{shape_idx}"
                    print(f"[TrajectoryExporter] Exporting full forward trajectory (shape {shape_idx}) to {fwd_full_dir}")
                    export_trajectory(traj_full_slice, shape_faces, transform, fwd_full_dir)
                print(f"[TrajectoryExporter] Successfully exported {len(shape_indices)} full forward trajectories")

            # Export backward trajectory if bidirectional mode
            result = getattr(stepper, "last_result", None)
            if result is not None and result.bwd is not None:
                bwd_traj = result.bwd
                for shape_idx in shape_indices:
                    bwd_dir = f"{base_out_dir}/backward/shape_{shape_idx}"

                    # For backward, flow goes from sample back to template
                    try:
                        # Extract sample for this shape: sample.points is [B, M, 3]
                        sample_faces = sample.faces[shape_idx] if (isinstance(sample.faces, list) and shape_idx < len(sample.faces)) else sample.faces
                        sample_slice = Shape(
                            points=sample.points[shape_idx:shape_idx+1, :, :],
                            faces=sample_faces,
                            weights=sample.weights[shape_idx:shape_idx+1, :] if hasattr(sample, 'weights') and sample.weights is not None else None,
                        )
                        # Extract template (always a single reference): template.points is [1, N, 3]
                        template_faces = template.faces[0] if (isinstance(template.faces, list) and len(template.faces) > 0) else template.faces
                        template_slice = Shape(
                            points=template.points[0:1, :, :],
                            faces=template_faces,
                            weights=template.weights[0:1, :] if hasattr(template, 'weights') and template.weights is not None else None,
                        )
                        # Labelled by IDENTITY, not by role: template_points.vtp holds
                        # the template in both directories, so a file can be loaded
                        # without checking which one it came from. The flow direction is
                        # already carried by the forward/ vs backward/ directory name.
                        # (This writes reference clouds only; it does not touch the flow,
                        # which still runs template -> sample forward and inverts from the
                        # sample for the backward trajectory.)
                        export_reference_shapes(template_slice, sample_slice, transform, bwd_dir)
                    except Exception as e:
                        print(f"[TrajectoryExporter] Reference shape export failed for backward shape {shape_idx}: {e}")

                    # Slice backward trajectory: [K+1, 1, N, 3]
                    bwd_traj_slice = type(bwd_traj)(
                        points=bwd_traj.points[:, shape_idx:shape_idx+1, :, :],
                        velocities=bwd_traj.velocities[:, shape_idx:shape_idx+1, :, :],
                        dt=bwd_traj.dt
                    )
                    # Get sample faces (sample_faces is a list)
                    smp_faces = sample_faces[shape_idx] if (isinstance(sample_faces, list) and shape_idx < len(sample_faces)) else sample_faces
                    print(f"[TrajectoryExporter] Exporting backward trajectory (shape {shape_idx}) to {bwd_dir}")
                    export_trajectory(bwd_traj_slice, smp_faces, transform, bwd_dir)
                print(f"[TrajectoryExporter] Successfully exported {len(shape_indices)} backward trajectories")

                # Export full backward trajectory if save_full is enabled
                bwd_traj_full = getattr(stepper, "last_bwd_traj_full", None)
                if bwd_traj_full is not None:
                    for shape_idx in shape_indices:
                        # Slice full backward trajectory: [K+1, 1, N, 3]
                        bwd_traj_full_slice = type(bwd_traj_full)(
                            points=bwd_traj_full.points[:, shape_idx:shape_idx+1, :, :],
                            velocities=bwd_traj_full.velocities[:, shape_idx:shape_idx+1, :, :],
                            dt=bwd_traj_full.dt
                        )
                        smp_faces = sample_faces[shape_idx] if (isinstance(sample_faces, list) and shape_idx < len(sample_faces)) else sample_faces
                        bwd_full_dir = f"{base_out_dir}/backward_full/shape_{shape_idx}"
                        print(f"[TrajectoryExporter] Exporting full backward trajectory (shape {shape_idx}) to {bwd_full_dir}")
                        export_trajectory(bwd_traj_full_slice, smp_faces, transform, bwd_full_dir)
                    print(f"[TrajectoryExporter] Successfully exported {len(shape_indices)} full backward trajectories")
        except Exception as e:
            print(f"[TrajectoryExporter] Export failed: {e}")
            import traceback
            traceback.print_exc()


class PoseShapeExporter(Callback):
    """Export the shape before and after the predicted pose, as .vtp.

    PoseLogger records the pose as numbers; this writes the geometry, so the
    alignment can be judged by eye in ParaView rather than inferred from a matrix.

    Per step, per exported shape:

        before.vtp    phi(T)          the deformed template, in the CANONICAL frame,
                                      i.e. before the predicted pose is applied
        after.vtp     phi(T) @ R_hat  the same points with the pose applied -- exactly
                                      what the data term compares against the sample
        target.vtp    the augmented sample, i.e. what `after` should converge onto

    Load all three together and colour by ``point_id`` to follow individual vertices:
    `after` and `target` should coincide when the pose is right, while `before` shows
    how much of the discrepancy was pose rather than deformation.

    Those three are the SUBSAMPLED clouds the loss actually saw -- a fresh random
    ``loss.subsample_M`` points every step, so they carry no connectivity (the
    template's face indices address vertices the draw dropped). With
    ``export_full`` the same three are written again at FULL resolution WITH faces,
    as ``*_full.vtp``, which is what you want to look at rather than a point cloud
    that changes membership every export. See _full_endpoint for when that is
    available without recomputing anything.

    Coordinates are the NORMALIZED frame, not world -- the pose is defined there, and
    mapping back through FrameTransform would fold in a rotation the pose head never
    saw. That is deliberate and differs from TrajectoryExporter, which does export to
    world coordinates.

    Reads the stepper's MappingResult for the step it just finished, so it re-does
    no computation and cannot perturb training: ``fwd`` for phi(T) and ``pose`` for
    the pose that was actually applied (post the requires_grad filter, so this
    shows the real transform, not the predicted one).
    """

    def __init__(self, every_n_steps=100, export_shapes=2, subdir="pose_shapes",
                 export_full=True):
        """Initialize the exporter.

        Args:
            every_n_steps: cadence
            export_shapes: how many shapes of the batch to write (0 = all)
            subdir: directory under ctx.log_dir to write into
            export_full: also write the full-resolution input mesh, with faces,
                before and after the pose. Skipped silently when it would require
                recomputing the flow -- see _full_endpoint.
        """
        super().__init__(every_n_steps)
        self.export_shapes = export_shapes
        self.subdir = subdir
        self.export_full = export_full
        self.transform = None  # Set by runner after build(), as for TrajectoryExporter
        self._warned_no_full = False

    def on_step_end(self, ctx, step, metrics, batch, pred):
        """Write before/after/target for this step, if due."""
        if not self._due(step):
            return

        stepper = ctx.stepper
        mapping_error = getattr(stepper, "mapping_error", None)
        result = getattr(stepper, "last_result", None)
        if mapping_error is None or result is None:
            return

        rotation, translation = result.pose
        if rotation is None and translation is None:
            return  # no pose was applied; before and after would be identical

        from src.vtk.create import create_polydata
        from src.vtk.fields import add_point_field
        from src.vtk.io import save_vtp

        before = result.fwd.end.detach()
        after = apply_pose(before, rotation, translation).detach()
        target = self._target_points(stepper)

        count = before.shape[0] if self.export_shapes == 0 else min(self.export_shapes,
                                                                   before.shape[0])
        identity = FrameTransform.identity()
        world = self.transform if self.transform is not None else identity

        # Both spaces: `normalized` is where the pose is defined and is the one to
        # judge alignment in; `world` is comparable with the input meshes.
        for space, transform in (("normalized", identity), ("world", world)):
            out_dir = os.path.join(ctx.log_dir, self.subdir, f"step_{step}", space)
            os.makedirs(out_dir, exist_ok=True)
            for b in range(count):
                clouds = {"before": before[b], "after": after[b]}
                if target is not None and b < target.shape[0]:
                    clouds["target"] = target[b]
                for name, points in clouds.items():
                    polydata = create_polydata(transform.invert(points), faces=None)
                    ids = np.arange(points.shape[0], dtype=np.float32)
                    polydata = add_point_field(polydata, ids, field_name="point_id")
                    save_vtp(polydata, os.path.join(out_dir, f"shape_{b}_{name}.vtp"),
                             binary=True)

            if self.export_full:
                self._export_full_meshes(stepper, mapping_error, batch, out_dir,
                                         transform, rotation, translation)

        print(f"[PoseShapeExporter] step {step}: wrote before/after/target for "
              f"{count} shape(s) in normalized/ and world/")

    def _export_full_meshes(self, stepper, mapping_error, batch, out_dir, transform,
                            rotation, translation):
        """Write the full-resolution template and sample, with connectivity.

        The subsampled clouds above are a different random subset every export, so
        they cannot be compared across steps and cannot carry faces. These can be
        both: the vertex set is the whole input mesh, so its face indices are valid
        and the same vertex is the same vertex at every step.

        Only shape 0 -- pair mode has one template, and a cohort's full meshes would
        multiply the written volume by the batch for no extra information about the
        pose, which is shared geometry-wide.

        Args:
            out_dir: this space's directory
            transform: the space's FrameTransform, applied via invert()
            rotation, translation: the pose that was actually applied
        """

        template, sample = batch
        before = self._full_endpoint(stepper, mapping_error, template)
        if before is None:
            return

        after = apply_pose(before, rotation, translation).detach()
        meshes = {
            "before_full": (before[0], getattr(template, "faces", None)),
            "after_full": (after[0], getattr(template, "faces", None)),
            "target_full": (sample.points[0], getattr(sample, "faces", None)),
        }
        for name, (points, faces) in meshes.items():
            # export_shape drops connectivity that does not address these exact
            # vertices, so a template whose faces went missing degrades to a cloud
            # rather than writing a mesh out of the wrong indices.
            export_shape(points.detach(), faces, transform,
                         os.path.join(out_dir, f"shape_0_{name}.vtp"), label=name)

    def _full_endpoint(self, stepper, mapping_error, template):
        """phi(T) at FULL resolution, or None when it cannot be had for free.

        Three cases, in order:

        1. ``loss.save_full: true`` already computed it -- use it.
        2. The flow is frozen at the identity, so phi(T_full) IS T_full. Exact and
           costs nothing, which is the rigid-registration case: the pose is then
           the entire model and the full posed mesh is the actual deliverable.
        3. A live flow without save_full. Producing it would mean an extra
           integration of the whole mesh from inside a callback -- real compute,
           silently added to every export. Skipped, with one message saying which
           flag turns it on.

        Also skipped under ``pose_application='pre'`` with a live flow: there the
        pose is applied BEFORE the flow, so the caller's ``apply_pose(phi(T), R)``
        would be applying it a second time. Under a frozen flow the two orders
        coincide, so that case is still exported.
        """
        traj_full = getattr(stepper, "last_fwd_traj_full", None)
        frozen = getattr(getattr(stepper, "flow", None), "frozen", False)

        if getattr(mapping_error, "pose_application", "post") == "pre" and not frozen:
            return None

        if traj_full is not None:
            return traj_full.end.detach()
        if frozen:
            return template.points.detach()

        if not self._warned_no_full:
            self._warned_no_full = True
            print("[PoseShapeExporter] full-resolution meshes need the full "
                  "trajectory; set loss.save_full: true (or freeze the flow) to "
                  "get *_full.vtp alongside the subsampled clouds.")
        return None

    @staticmethod
    def _target_points(stepper):
        """The augmented sample the prediction is compared against, or None.

        Prefers what the mapping error actually used (subsampled, so it lines up
        with `after` point-for-point); falls back to the stepper's augmented sample.
        """
        result = getattr(stepper, "last_result", None)
        if result is not None:
            return result.sample_points.detach()
        sample = getattr(stepper, "augmented_sample", None)
        if sample is not None and getattr(sample, "points", None) is not None:
            return sample.points.detach()
        return None
