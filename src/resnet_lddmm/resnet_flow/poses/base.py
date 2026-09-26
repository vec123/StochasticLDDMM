"""PoseSource: where a rigid pose comes from.

Split out from ShapeCode because pose and code are orthogonal. A code conditions
the velocity FIELD; a pose transforms GEOMETRY, through apply_pose below.
They live on different manifolds (R^n vs SE(3)), carry different constraints
(``||z||^2`` vs a bound on the rotation angle), and are consumed at different
points in the forward pass -- so a code source HOLDS a pose rather than being one.

That composition is what keeps the config from going combinatorial: any code kind
can carry any pose kind, instead of needing an ``auto_decoder_with_pose`` the
first time someone wants both.
"""

import abc
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


def apply_pose(points: Tensor, rotation: Optional[Tensor],
               translation: Optional[Tensor]) -> Tensor:
    """Apply an SE(3) pose to a batch of points: ``points @ R + t``.

    The ONE definition of the pipeline's pose convention -- ``points @ R``, not
    ``R @ points``. Everything that moves geometry by a pose goes through here
    (the mapping errors, the configured terms, the exporters and apply's client),
    because a handedness that differs between training and inference is invisible
    in the shapes' extents and only shows up as a mirrored result. See
    EncoderCodes.get_pose for why this convention, and not its transpose, is the
    one the encoder is built against.

    einsum rather than SE3_transform: it preserves gradients through the
    rotation, which is the only path the pose head has to train on.

    Args:
        points: [B, N, 3] batched points
        rotation: [B, 3, 3] or None
        translation: [B, 3] or None

    Returns:
        [B, N, 3] transformed points (the input tensor itself when both are None)
    """
    if rotation is not None:
        # 'bij,bjk->bik': for each batch b, [N,3] @ [3,3] = [N,3]
        points = torch.einsum('bij,bjk->bik', points, rotation)
    if translation is not None:
        points = points + translation.unsqueeze(1)  # [B,1,3] + [B,N,3]
    return points


class PoseSource(nn.Module, abc.ABC):
    """Supplies a rigid pose in the pipeline's ``points @ R + t`` convention.

    Implementations decide WHERE the pose comes from -- free parameters optimised
    directly, or (in EncoderCodes' case) a network's prediction. The mapping error
    never knows which.

    ``num_shapes`` mirrors AutoDecoderCodes' embedding table: one pose per shape,
    so a cohort member gets its own. Pair mode is the ``num_shapes == 1`` case.
    """

    @abc.abstractmethod
    def forward(self, shape_ids: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """Produce the pose.

        Args:
            shape_ids: [B] indices of the shapes to pose, or None for all of them
                (which is every shape in pair mode, where there is exactly one)

        Returns:
            (rotation [B, 3, 3], translation [B, 3] or None). Rotation is always
            present; translation is None for a rotation-only pose, which is how
            SO(3) is distinguished from SE(3) downstream.
        """
