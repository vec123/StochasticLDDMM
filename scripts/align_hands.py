"""Align a landmark cohort by generalised Procrustes analysis, and write its mean as the template.

Each shape is centred, (optionally) scaled to unit centroid size and rotated onto
the running mean; the mean is re-estimated and the loop repeats until it stops
moving. Rotations are proper (no reflections). The result is moved back to the
cohort's average size and position, so aligned coordinates stay in the range the
raw ones had.

    similarity   translation + rotation + scale: removes size, leaving shape only
    rigid        translation + rotation: size differences stay in the data

Writes:
    <out>/shapes/<name>.npy    the aligned shapes (the cohort folder for training)
    <out>/template.npy         the Procrustes mean, in correspondence with them
    <out>/hands.meta.json      the source metadata, with "aligned" filled in

From the repository root:

    python scripts/align_hands.py
    python scripts/align_hands.py --mode rigid --out data/hands_aligned_rigid
"""

import argparse
import glob
import json
import os

import numpy as np


def rotation_onto(x, y):
    """Proper rotation R minimising |x @ R - y| for centred [N, D] x, y (Kabsch)."""
    U, _, Vt = np.linalg.svd(x.T @ y)
    D = np.eye(x.shape[1])
    D[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def procrustes(shapes, scale=True, tol=1e-12, max_iterations=200):
    """Generalised Procrustes alignment of corresponded shapes [S, N, D].

    Returns:
        (aligned [S, N, D], mean [N, D], iterations), centred at the origin; with
        ``scale`` every shape and the mean have unit centroid size.
    """
    X = shapes - shapes.mean(axis=1, keepdims=True)
    if scale:
        X = X / np.linalg.norm(X, axis=(1, 2), keepdims=True)
    # Start from the first shape, so the aligned frame keeps its orientation.
    mean = X[0]
    for iteration in range(1, max_iterations + 1):
        X = np.stack([x @ rotation_onto(x, mean) for x in X])
        new_mean = X.mean(axis=0)
        if scale:
            new_mean = new_mean / np.linalg.norm(new_mean)
        moved = np.linalg.norm(new_mean - mean)
        mean = new_mean
        if moved < tol:
            break
    return X, mean, iteration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", default="data/hands_npy")
    parser.add_argument("--out", default="data/hands_aligned")
    parser.add_argument("--mode", choices=("similarity", "rigid"), default="similarity")
    args = parser.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(args.folder, "*.npy")))
    if not paths:
        parser.error(f"no .npy shapes in {args.folder}")
    shapes = np.stack([np.load(p) for p in paths])
    centroid = shapes.mean(axis=1).mean(axis=0)
    size = np.linalg.norm(shapes - shapes.mean(axis=1, keepdims=True), axis=(1, 2)).mean()

    aligned, mean, iterations = procrustes(shapes, scale=args.mode == "similarity")
    if args.mode == "similarity":
        aligned, mean = aligned * size, mean * size
    aligned, mean = aligned + centroid, mean + centroid

    os.makedirs(os.path.join(args.out, "shapes"), exist_ok=True)
    for path, shape in zip(paths, aligned):
        np.save(os.path.join(args.out, "shapes", os.path.basename(path)), shape.astype(shapes.dtype))
    np.save(os.path.join(args.out, "template.npy"), mean.astype(shapes.dtype))

    meta_path = os.path.join(args.folder, "hands.meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta.update({
        "aligned": f"{args.mode} (generalised Procrustes, {iterations} iterations)",
        "aligned_from": args.folder,
        "template": "template.npy: the Procrustes mean, in correspondence with the shapes",
    })
    with open(os.path.join(args.out, "hands.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    residual = np.sqrt(((aligned - mean) ** 2).sum(-1).mean())
    print(f"{len(paths)} shapes, {args.mode} alignment in {iterations} iterations; "
          f"RMS to the mean {residual:.4g} -> {args.out}")


if __name__ == "__main__":
    main()
