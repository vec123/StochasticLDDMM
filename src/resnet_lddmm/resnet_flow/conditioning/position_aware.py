"""Position-aware conditioning: grid-based features (STEPS T22)."""

from typing import Optional
import torch
import torch.nn as nn
from torch import Tensor

from src.resnet_lddmm.resnet_flow.conditioning.base import Conditioning


class PositionAware(Conditioning):
    """Grid-based conditioning with multilinear interpolation.

    Decodes a global code z into a g^D grid of C-dim feature vectors, then uses
    multilinear interpolation -- bilinear in 2D, trilinear in 3D -- (with smooth
    extrapolation outside [0,1]^D) to produce per-point features based on point
    position.
    """

    # One einsum per spatial dimension: a weight vector per axis contracted with the
    # matching grid axis. Written out rather than built, so each reads as the formula.
    _INTERPOLATION = {
        2: "bni,bnj,bijc->bnc",
        3: "bni,bnj,bnk,bijkc->bnc",
    }

    def __init__(self, n_z: int = 256, g: int = 2, channels: int = 32, spatial_dim: int = 3):
        """Initialize grid-based conditioning.

        Args:
            n_z: code dimension
            g: grid resolution (g^D grid points)
            channels: feature dimension per grid point
            spatial_dim: D, the dimension of the positions (2 or 3)
        """
        super().__init__()
        if spatial_dim not in self._INTERPOLATION:
            raise ValueError(f"PositionAware supports spatial_dim 2 or 3, got {spatial_dim}")
        self.g = g
        self.dim = channels
        self.spatial_dim = spatial_dim
        self.to_grid = nn.Linear(n_z, g**spatial_dim * channels)

    def forward(self, x: Tensor, code: Optional[Tensor]) -> Optional[Tensor]:
        """Interpolate grid features at point locations.

        Args:
            x: [B, N, D] point positions in unit cube [0,1]^D
            code: [B, N_z] per-shape code

        Returns:
            [B, N, channels] per-point features via multilinear interpolation
        """
        if code is None:
            return None

        B, N, _ = x.shape
        g = self.g

        # Decode code to grid: [B, N_z] -> [B, g, ..., g, channels] (D grid axes)
        Z = self.to_grid(code).view(B, *([g] * self.spatial_dim), self.dim)

        # Per-axis linear weights: [B, N, 2] each, one per coordinate.
        # Negative outside [0,1] for smooth extrapolation
        weights = [torch.stack([1 - u, u], -1) for u in x.unbind(-1)]

        # Multilinear interpolation via einsum -> [B, N, C]
        return torch.einsum(self._INTERPOLATION[self.spatial_dim], *weights, Z)
