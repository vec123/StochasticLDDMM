"""VelocityField ABC: interface for flow network components."""

import abc
from typing import Optional
import torch.nn as nn
from torch import Tensor


class VelocityField(nn.Module, abc.ABC):
    """Maps positions to VELOCITIES.

    Never returns positions, never applies an activation to a position sum —

    ``spatial_dim`` is D, the dimension of the space the field lives in: it takes
    [B, N, D] positions and returns [B, N, D] velocities. Subclasses set it.
    (Distinct from a conditioning's ``dim``, which counts per-point FEATURES.)
    """

    spatial_dim: int = 3

    @abc.abstractmethod
    def forward(
        self, x: Tensor, step: Optional[int] = None, code: Optional[Tensor] = None
    ) -> Tensor:
        """Map positions and optional code to velocity.

        Args:
            x: [B, N, D] point positions, D = spatial_dim
            step: which Euler step is asking (time-varying fields select block l;
                  stationary fields ignore it)
            code: [B, N_z] per-shape code (fields with NoConditioning ignore it)

        Returns:
            [B, N, D] velocity field
        """
