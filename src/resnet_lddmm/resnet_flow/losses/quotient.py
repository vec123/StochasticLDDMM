"""Shape space: residuals with rigid motions taken out.

Rigidly aligned shapes show no translation or rotation variation, but the model
produces both: a smooth noise field over a shape of its own size moves it largely
as a whole. Scored in raw coordinates, the likelihood charges the noise for
motions the data cannot show. ``loss.quotient`` scores the shape's class instead,
the likelihood on the quotient by the group.

The quotient is linearised at each observed shape S: a residual loses its
components along the group's orbit through S, i.e. it is projected onto the
orthogonal complement of the orbit's tangent space, spanned by

    translation   e_a at every landmark                          D directions
    rotation      (E_ab − E_ba) applied to every S_n − S̄         D(D−1)/2

Exact for translation (its orbit is flat), first order for rotation. Being linear,
the projection keeps the likelihood Gaussian, which the guided control relies on
(controls/guided.py).

There is no scale ("similarity") quotient, on purpose. Removing the target's scale
direction leaves the projection of the model's own centred shape, so the loss is
proportional to the square of the model's size and a model shrunk to a point
scores zero; a drift finds that at once. Normalising the model's size instead
makes the loss scale-invariant, but then the drift's scale is free, and since the
noise has a fixed size in space, shrinking the shape makes the noise relatively
stronger: drift and noise amplitude become interchangeable. Scale has to stay in
the likelihood.
"""

import torch
from torch import Tensor

# Pinned against config.LossCfg.QUOTIENTS by the tests.
QUOTIENTS = ("none", "translation", "rigid")


def orbit_basis(points: Tensor, quotient: str):
    """Orthonormal basis of the orbit's tangent space at each shape.

    A function of the observed shapes only, so it carries no gradient.

    Args:
        points: [B, N, D] the shapes the orbits pass through
        quotient: one of QUOTIENTS

    Returns:
        [B, N·D, k], k = D (translation), + D(D−1)/2 (rigid); None for "none".
        Directions a degenerate shape does not span (e.g. the rotation about the
        line every landmark lies on, in 3D) are zero columns, so they remove nothing.

    Raises:
        ValueError: unknown quotient
    """
    if quotient not in QUOTIENTS:
        raise ValueError(f"quotient must be one of {QUOTIENTS}, got {quotient!r}")
    if quotient == "none":
        return None
    points = points.detach()
    B, N, D = points.shape
    centred = points - points.mean(1, keepdim=True)
    directions = []
    for a in range(D):
        shift = torch.zeros_like(points)
        shift[..., a] = 1.0
        directions.append(shift)
    if quotient == "rigid":
        for a in range(D):
            for b in range(a + 1, D):
                turn = torch.zeros_like(points)
                turn[..., a] = -centred[..., b]
                turn[..., b] = centred[..., a]
                directions.append(turn)
    V = torch.stack([d.reshape(B, N * D) for d in directions], -1)      # [B, N·D, k]
    U, S, _ = torch.linalg.svd(V, full_matrices=False)
    return U * (S > 1e-6 * S[..., :1]).unsqueeze(-2).to(U.dtype)


def project_out(vectors: Tensor, basis) -> Tensor:
    """Vectors on the landmarks minus their components along the basis.

    Args:
        vectors: [..., B, N, D]; leading dims broadcast against the basis, e.g.
            several stacked copies of the batch
        basis: [B, N·D, k] from orbit_basis, or None

    Returns:
        [..., B, N, D]; ``vectors`` itself for None
    """
    if basis is None:
        return vectors
    *lead, N, D = vectors.shape
    flat = vectors.reshape(*lead, N * D, 1)
    return (flat - basis @ (basis.transpose(-1, -2) @ flat)).view(vectors.shape)


def project_matrix(matrix: Tensor, basis) -> Tensor:
    """P M P with P = I − U Uᵀ, for a matrix on the landmarks' coordinates.

    Args:
        matrix: [B, N·D, N·D]
        basis: [B, N·D, k] from orbit_basis, or None

    Returns:
        [B, N·D, N·D]; ``matrix`` itself for None
    """
    if basis is None:
        return matrix
    Ut = basis.transpose(1, 2)
    left = matrix - basis @ (Ut @ matrix)                     # P M
    return left - (left @ basis) @ Ut                         # P M P
