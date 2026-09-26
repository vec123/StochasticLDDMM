"""Full-resolution trajectories of a training step, for export (``loss.save_full``)."""

from typing import Optional, Tuple

import torch

from src.resnet_lddmm.resnet_flow.integrators.trajectory import Trajectory


def full_resolution_trajectories(phi, template, sample, subsample_n: Optional[int],
                                 bidirectional: bool
                                 ) -> Tuple[Optional[Trajectory], Optional[Trajectory]]:
    """The step's map applied to the WHOLE meshes: (forward, backward).

    The loss trains on a random subsample, which cannot carry faces and differs
    every step; exporters want the full meshes instead. Applying the step's own
    realization -- before the optimizer update, from the stepper -- makes the
    exported full mesh exactly the map the subsampled loss saw.

    Export only: computed under no_grad, so it adds no autograd graph over the
    full mesh to the training step.

    The forward trajectory starts from the UNPOSED template even under
    ``pose_application: pre`` -- the historical behaviour, which PoseShapeExporter
    accounts for by skipping the full export in that mode.

    Args:
        phi: FlowRealization of this step
        template: batch with .points [1, N, 3]
        sample: batch with .points [B, M, 3], the (augmented) sample
        subsample_n: the mapping error's subsample count; None/0 means the loss
            already ran at full resolution, so there is nothing extra to compute
        bidirectional: also map the sample back through the inverse

    Returns:
        (forward, backward) trajectories; (None, None) without subsampling, and
        backward None for a forward-only run
    """
    if not subsample_n:
        return None, None
    with torch.no_grad():
        forward = phi(template.points)
        backward = phi.inverse(sample.points) if bidirectional else None
    return forward, backward
