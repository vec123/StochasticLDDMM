"""Mapping errors: how far the flowed template lands from the sample.

Unidirectional D(φ(T), S) and bidirectional D(φ(T), S) + D(φ⁻¹(S), T), sharing
the subsample draw and the pose handling. Each call RETURNS a MappingResult --
the loss values plus everything the step's other consumers (configured terms,
isometry, exporters) must reuse -- rather than leaving it behind on the object.

Full-resolution trajectories for export are the stepper's business, not the
loss's -- see registration.full_resolution.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators import Trajectory
from src.resnet_lddmm.resnet_flow.poses import apply_pose


@dataclass(frozen=True)
class MappingResult:
    """One step's mapping error, and the tensors it was computed from.

    ``template_points`` / ``sample_points`` are exactly what was flowed and
    compared against (after subsampling, the cohort broadcast and a "pre" pose):
    a term that re-derived its own subset would lose index correspondence with
    ``fwd`` -- silently, since the shapes would still line up. ``pose`` is the
    EFFECTIVE pose, after the translation filter, so a term can never apply an
    element the data term dropped.
    """

    data: Tensor
    kinetic: Tensor
    fwd: Trajectory
    bwd: Optional[Trajectory]
    template_points: Tensor
    sample_points: Tensor
    pose: Tuple[Optional[Tensor], Optional[Tensor]]
    full_vertices: int          # template vertices before subsampling
    subsampled_vertices: int    # template vertices actually flowed


def _draw_indices(n_points: int, n_subsample: Optional[int], device) -> Optional[Tensor]:
    """Draw the vertex subset for ONE cloud, or None when subsampling does not apply.

    Args:
        n_points: N, the cloud's vertex count
        n_subsample: target count; None/<=0 disables, as does N <= n_subsample
        device: device to allocate the index tensor on

    Returns:
        [n_subsample] index tensor, or None when the cloud passes through whole
    """
    if n_subsample is None or n_subsample <= 0 or n_points <= n_subsample:
        return None
    return torch.randperm(n_points, device=device)[:n_subsample]


def _take_vertices(
    points: Tensor,
    weights: Optional[Tensor],
    idx: Optional[Tensor],
    label: str,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Apply one cloud's index draw to its points and its per-vertex weights.

    One draw per CLOUD, never one per tensor: drawing separately for weights leaves
    every shape valid while pairing each vertex with some other vertex's weight —
    correctly shaped and silently wrong.

    Args:
        points: [B, N, 3] cloud
        weights: [B, N] per-vertex weights (e.g. area), or None
        idx: index draw from _draw_indices, or None to pass through unchanged
        label: cloud name, used in the shape-mismatch message

    Returns:
        (points, weights) restricted to idx. weights is None whenever it was None.
    """
    if idx is None:
        return points, weights

    if weights is not None and weights.shape[1] != points.shape[1]:
        raise ValueError(
            f"{label}: weights has {weights.shape[1]} entries for {points.shape[1]} "
            f"points; they must describe the same vertices to be subsampled together."
        )

    return points[:, idx, :], (None if weights is None else weights[:, idx])


def _take_normals(normals: Optional[Tensor], idx: Optional[Tensor],
                  label: str) -> Optional[Tensor]:
    """One cloud's normals, restricted to the SAME draw its points used.

    Separate from _take_vertices only because normals are [B, N, 3] while weights
    are [B, N]; the invariant is identical and the two MUST be called with the
    same ``idx``. Gathering normals on a different draw than their points leaves
    every shape valid while pairing each point with some other point's normal --
    correctly shaped and silently wrong, exactly the failure _take_vertices
    warns about.

    No re-normalisation here: a subsample selects normals, it does not transform
    them, so a unit input stays unit. The data term unit-lengths defensively
    anyway, for inputs that were never unit to begin with.

    Args:
        normals: [B, N, 3] per-vertex normals, or None
        idx: index draw from _draw_indices, or None to pass through unchanged
        label: cloud name, used in the shape-mismatch message

    Returns:
        [B, K, 3] normals restricted to idx, or None whenever normals was None.

    Raises:
        ValueError: normals does not address the cloud idx was drawn for.
    """
    if normals is None or idx is None:
        return normals

    if normals.shape[1] <= int(idx.max()):
        raise ValueError(
            f"{label}: normals has {normals.shape[1]} entries but the subsample "
            f"draw indexes up to {int(idx.max())}; they must describe the same "
            f"vertices as the points to be subsampled together."
        )

    return normals[:, idx, :]


def _draw_pair_indices(template_points: Tensor, sample_points: Tensor,
                       n_subsample: Optional[int]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """Index draws for the template and sample clouds of one step.

    Equal vertex counts mean the clouds may be in correspondence (the samples are
    deformations of the template), so they SHARE a single draw. That keeps
    index-based consumers valid under subsampling — the l2 data term and the rigid
    alignment pose loss both compare row i to row i. Chamfer is permutation-invariant
    and is unaffected either way.

    Unequal counts cannot be corresponded, so they get independent draws.

    Args:
        template_points: [B, N, 3]
        sample_points: [B, M, 3]
        n_subsample: target vertex count; None/<=0 disables

    Returns:
        (template_idx, sample_idx), either of which may be None
    """
    template_idx = _draw_indices(template_points.shape[1], n_subsample, template_points.device)
    if sample_points.shape[1] == template_points.shape[1]:
        return template_idx, template_idx
    return template_idx, _draw_indices(sample_points.shape[1], n_subsample, sample_points.device)


def _effective_pose(encoder_pose) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """The pose the data term applies: (rotation, translation), either may be None.

    For SO(3)-only training the translation carries no gradient and is dropped, so
    it cannot break the gradient path to the encoder. Reading model semantics off
    an autograd flag is fragile -- whether the pose is SO(3) or SE(3) is the pose
    head's to declare -- but it is the encoder's contract today.
    """
    if encoder_pose is None:
        return None, None
    rotation, translation = encoder_pose
    if translation is not None and not translation.requires_grad:
        translation = None
    return rotation, translation


class _MappingError:
    """What both directions share: the subsample size and its per-step draw."""

    def __init__(self, subsample_n: Optional[int] = None):
        """
        Args:
            subsample_n: if not None, randomly subsample the template and sample to
                this many points each call, before flowing them
        """
        self.subsample_n = subsample_n

    def _draw(self, template, sample):
        return _draw_pair_indices(template.points, sample.points, self.subsample_n)

    def to(self, device):
        """Every tensor held here (the point-weight fields) on ``device``, beside the
        batches it is gathered against."""
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        return self


class UnidirectionalMappingError(_MappingError):
    """Forward-only mapping error: D(φ(T), S) and the forward kinetic energy.

    The flow deforms the (subsampled) template to match the sample. Optionally
    weights either side by a per-vertex precision field (set_point_weight_fields),
    and reads the sample's normals for point-to-plane data terms.
    """

    def __init__(self, subsample_n: Optional[int] = None, pose_application: str = "post"):
        """Initialize mapping error.

        Args:
            subsample_n: if not None, randomly subsample both clouds to this many
                points before the flow and the data term.
            pose_application: WHERE the encoder pose enters, relative to the flow.

                "post" (default, the original behaviour)
                    ``pred = phi(T) @ R``. The flow starts from the canonical
                    template, so the trajectory does not depend on R at all --
                    kinetic energy and the isometry penalty are then EXACTLY
                    constant in R (verified: identical to 6 decimals over a full
                    360-degree sweep, and autograd reports no path). Only the data
                    term can move the pose.

                "pre"
                    ``pred = phi(T @ R)``. The flow starts from the POSED template,
                    so the trajectory -- and therefore kinetic energy and isometry
                    -- become functions of R. This is what makes "the correct pose
                    is the one needing the least non-rigid flow" an objective the
                    pose can actually be trained on: kinetic charges the rigid part
                    of any compensation the flow attempts, isometry charges the
                    non-rigid part.

                    Caveat: the direct coupling relies on the field NOT being
                    equivariant. For an exactly equivariant field
                    phi(T @ R) = phi(T) @ R, so at fixed phi the flow cost is
                    rotation-invariant again and only the (much weaker) envelope
                    effect survives. Use with the MLP fields.
        """
        if pose_application not in ("post", "pre"):
            raise ValueError(
                f"pose_application must be 'post' or 'pre', got {pose_application!r}"
            )
        super().__init__(subsample_n)
        self.pose_application = pose_application
        # Full-mesh per-vertex precision fields (see field_weights.py), gathered
        # at the SAME subsample indices as the points every call and handed to the
        # data term as pred_w/tgt_w. None by default -- only set via
        # set_point_weight_fields, by assembly._add_field_weighted_chamfer.
        self.template_field = None
        self.sample_field = None

    def set_point_weight_fields(self, template_field: Optional[Tensor] = None,
                                sample_field: Optional[Tensor] = None) -> None:
        """Attach per-vertex precision fields for pred_w/tgt_w, resolved once at build time.

        Args:
            template_field: [N_full] non-negative weight, one per TEMPLATE vertex
                (the FULL mesh, before any subsampling), or None for no field.
            sample_field: [M_full] non-negative weight, one per SAMPLE vertex, or None.
        """
        self.template_field = template_field
        self.sample_field = sample_field

    @staticmethod
    def _gather_field(field: Optional[Tensor], idx: Optional[Tensor]) -> Optional[Tensor]:
        """field, restricted to this step's subsample draw, as a [1, K] weight."""
        if field is None:
            return None
        gathered = field if idx is None else field[idx]
        return gathered.unsqueeze(0)

    def __call__(self, phi, data_term, template, sample, encoder_pose=None) -> MappingResult:
        """Compute the unidirectional mapping error.

        Args:
            phi: FlowRealization, the step's deformation
            data_term: DataTerm instance
            template: batch with .points [B,N,D] (canonical reference, where the flow starts)
            sample: batch with .points [B,M,D] (augmented input), optional .weights/.normals
            encoder_pose: optional (rotation [B,3,3], translation [B,3]), either may be None

        Returns:
            MappingResult (bwd is None)
        """
        # One paired draw for both clouds (shared when they are corresponded), so
        # index-based terms stay valid. template_field is gathered at the same draw.
        template_idx, sample_idx = self._draw(template, sample)
        template_points, _ = _take_vertices(template.points, None, template_idx, "template")
        subsampled_vertices = template_points.shape[1]
        pred_w = self._gather_field(self.template_field, template_idx)

        # Broadcast the template to the code batch (cohort: template [1,N,D], code [B,n_z])
        template_points = phi.expand(template_points)

        rotation, translation = _effective_pose(encoder_pose)

        # "pre": the pose moves the template BEFORE the flow, which is what puts the
        # trajectory -- and so kinetic energy and isometry -- downstream of R.
        if self.pose_application == "pre":
            template_points = apply_pose(template_points, rotation, translation)

        fwd = phi(template_points)
        pred = fwd.end

        # "post": the flow output is rotated into the augmented frame for comparison.
        if self.pose_application == "post":
            pred = apply_pose(pred, rotation, translation)

        # Points, weights and normals share one draw, so tgt_w[i] stays the weight
        # OF sample_points[i] and sample_normals[i] stays ITS normal.
        sample_points, sample_weights = _take_vertices(
            sample.points, sample.weights, sample_idx, "sample"
        )
        # None whenever the target carried no 'normal' array. The point-to-plane
        # data term raises on that rather than silently degrading to
        # point-to-point; every other data term ignores the argument.
        sample_normals = _take_normals(getattr(sample, "normals", None), sample_idx, "sample")

        # sample.weights ("area") and self.sample_field (a point-weight field) are
        # independent signals; when both are present they COMBINE multiplicatively.
        sample_field_w = self._gather_field(self.sample_field, sample_idx)
        if sample_field_w is not None:
            tgt_w = sample_field_w if sample_weights is None else sample_weights * sample_field_w
        else:
            tgt_w = sample_weights

        data = data_term(pred, sample_points, pred_w=pred_w, tgt_w=tgt_w,
                         normals=sample_normals)
        return MappingResult(
            data=data, kinetic=fwd.kinetic_energy(), fwd=fwd, bwd=None,
            template_points=template_points, sample_points=sample_points,
            pose=(rotation, translation),
            full_vertices=template.points.shape[1], subsampled_vertices=subsampled_vertices,
        )


class BidirectionalMappingError(_MappingError):
    """Bidirectional mapping error: D(φ(T), S) + D(φ⁻¹(S), T).

    Data term and kinetic energy summed over the forward and the inverse
    trajectory (AD-SVFD Eq. loss function): the template flowed to the sample,
    and the sample flowed back to the template, by the same realization.
    """

    def __call__(self, phi, data_term, template, sample, encoder_pose=None) -> MappingResult:
        """Compute the bidirectional mapping error.

        Args:
            phi: FlowRealization; its inverse maps the sample back
            data_term: DataTerm instance
            template: batch with .points [B,N,D] (canonical reference)
            sample: batch with .points [B,M,D] (augmented input)
            encoder_pose: optional (rotation [B,3,3], translation [B,3]), either may be None

        Returns:
            MappingResult with data = D(φ(T), S) + D(φ⁻¹(S), T) and kinetic
            summed over both trajectories
        """
        # Each cloud gets ONE draw, shared by its points and its weights: both
        # appear as tgt_w below, where entry i must be the weight of point i.
        template_idx, sample_idx = self._draw(template, sample)
        template_points, template_weights = _take_vertices(
            template.points, template.weights, template_idx, "template"
        )
        sample_points, sample_weights = _take_vertices(
            sample.points, sample.weights, sample_idx, "sample"
        )
        compared_sample = sample_points  # what configured terms must reuse
        subsampled_vertices = template_points.shape[1]

        # Broadcast template/sample to the code batch (cohort: one is [1,N,D])
        template_points = phi.expand(template_points)
        sample_points = phi.expand(sample_points)

        fwd = phi(template_points)
        bwd = phi.inverse(sample_points)

        # The pose carries both endpoints into the augmented frame for comparison.
        rotation, translation = _effective_pose(encoder_pose)
        fwd_end = apply_pose(fwd.end, rotation, translation)
        bwd_end = apply_pose(bwd.end, rotation, translation)

        data = (
            data_term(fwd_end, sample_points, tgt_w=sample_weights)
            + data_term(bwd_end, template_points, tgt_w=template_weights)
        )
        return MappingResult(
            data=data, kinetic=fwd.kinetic_energy() + bwd.kinetic_energy(),
            fwd=fwd, bwd=bwd,
            template_points=template_points, sample_points=compared_sample,
            pose=(rotation, translation),
            full_vertices=template.points.shape[1], subsampled_vertices=subsampled_vertices,
        )
