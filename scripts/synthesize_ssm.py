"""Sample a synthetic face cohort from the baby statistical shape model, as point clouds
WITHOUT correspondence, for a chamfer-trained cohort model with known latents.

Each face is the model's mean plus its leading modes with standard-normal coefficients,

    x = mean + sum_{k < K} s_k sqrt(lambda_k) phi_k,    s ~ N(0, I),

and is written not as its mesh but as --points points drawn uniformly over its surface
(triangles by area, uniform barycentric coordinates). No sample point is a vertex, and
the clouds have a different size from the template, so the training's per-step
subsampling never pairs template and target points by index: nothing but the surface
reaches the loss. The truth stays here for evaluation: each face's coefficients s, and
the mean and scaled modes that rebuild its vertices exactly.

Writes:
    <out>/shapes/shape_<k>.npy   [P, 3] surface samples, normalised model units
    <out>/template.vtp           the model's mean mesh, with faces
    <out>/truth.npz              coefficients [n, K], mean [N, 3], basis [K, N, 3]
                                 (sqrt(lambda_k) phi_k), faces, the modes' variance fractions
    <out>/synthetic.meta.json    every parameter

From the repository root:

    python scripts/synthesize_ssm.py ../GMM_morph/src/mat_model/BabyFaceModel.mat \\
        --n 200 --out data/baby_ssm
    python scripts/synthesize_ssm.py ../GMM_morph/src/mat_model/BabyFaceModel.mat \\
        --n 100 --seed 1 --out data/baby_ssm_heldout
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.SSM.model.load import load_mat_ssm, load_mat_triangulation  # noqa: E402
from src.vtk.create import create_polydata  # noqa: E402
from src.vtk.io import save_vtp  # noqa: E402


def surface_samples(vertices, faces, count, rng):
    """``count`` points uniform over the triangle mesh (vertices [N, 3], faces [F, 3])."""
    tri = vertices[faces]                                              # [F, 3, 3]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(faces), size=count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)       # uniform barycentric
    return np.einsum("pc,pcd->pd", weights, tri[pick])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="BabyFaceModel.mat")
    parser.add_argument("--out", default="data/baby_ssm")
    parser.add_argument("--n", type=int, default=200, help="cohort size")
    parser.add_argument("--modes", type=int, default=10, help="K, leading modes sampled")
    parser.add_argument("--points", type=int, default=8000, help="surface samples per face")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    # Unnormalised, then centred and scaled to unit RMS radius here, ONCE. The loader's
    # normalize=True scales the eigenfunctions by s and the eigenvalues by s^2, so a
    # sample sqrt(lambda) phi comes out s^2 times the mean's scale (177x on this model).
    mean, eigenfunctions, eigenvalues, _ = load_mat_ssm(args.model, normalize=False)
    faces = load_mat_triangulation(args.model)
    mean = np.asarray(mean, dtype=np.float64).reshape(-1, 3)
    mean = mean - mean.mean(0)
    scale = 1.0 / np.sqrt((mean ** 2).sum(1).mean())
    mean = mean * scale
    order = np.argsort(eigenvalues)[::-1]
    lam = np.asarray(eigenvalues, dtype=np.float64)[order]
    phi = np.asarray(eigenfunctions, dtype=np.float64)[:, order[:args.modes]]
    K, N = args.modes, len(mean)
    if args.points == N:
        raise ValueError(f"--points equals the template's vertex count {N}: the training's "
                         f"subsampler would then draw the same indices from both")
    basis = scale * (phi * np.sqrt(lam[:K])).T.reshape(K, N, 3)        # sqrt(lambda_k) phi_k
    fractions = lam / lam.sum()
    print(f"model: {N} vertices, {len(faces)} faces, {len(lam)} modes; the leading {K} "
          f"carry {fractions[:K].sum():.1%} of its variance "
          f"(mode 1: {fractions[0]:.1%}, mode {K}: {fractions[K - 1]:.2%})")

    rng = np.random.default_rng(args.seed)
    coefficients = rng.standard_normal((args.n, K))
    os.makedirs(os.path.join(args.out, "shapes"), exist_ok=True)
    rms = []
    for k, s in enumerate(coefficients):
        vertices = mean + np.einsum("k,knd->nd", s, basis)
        rms.append(np.sqrt(((vertices - mean) ** 2).sum(1).mean()))
        points = surface_samples(vertices, faces, args.points, rng).astype(np.float32)
        np.save(os.path.join(args.out, "shapes", f"shape_{k:04d}.npy"), points)

    save_vtp(create_polydata(mean, faces=faces), os.path.join(args.out, "template.vtp"))
    np.savez(os.path.join(args.out, "truth.npz"), coefficients=coefficients.astype(np.float32),
             mean=mean.astype(np.float32), basis=basis.astype(np.float32), faces=faces,
             variance_fraction=fractions[:K], variance_fraction_total=fractions[:K].sum())
    meta = {"dataset": "synthetic, sampled by scripts/synthesize_ssm.py",
            "model": os.path.abspath(args.model), "out": args.out, "n": args.n,
            "modes": K, "points": args.points, "seed": args.seed,
            "vertices": N, "variance_fraction_of_modes": float(fractions[:K].sum()),
            "frame": "mean centred, unit RMS radius; modes scaled by the same factor",
            "scale": float(scale)}
    with open(os.path.join(args.out, "synthetic.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    radius = np.sqrt((mean ** 2).sum(1).mean())
    print(f"{args.n} faces -> {args.out}; RMS vertex distance to the mean "
          f"{np.mean(rms):.4f} (mean {np.min(rms):.4f}..{np.max(rms):.4f}) against a "
          f"face of RMS radius {radius:.3f}")


if __name__ == "__main__":
    main()
