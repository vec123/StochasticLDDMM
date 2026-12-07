"""Plot the hands template and the targets, the targets rigidly aligned to the template.

Rigid = rotation + translation, no scaling: each target is moved onto the template
by orthogonal Procrustes (Kabsch, reflections excluded) on its corresponded
landmarks. The template is drawn solid blue, the targets dotted. ``--align none``
plots the targets as they are, e.g. a cohort already aligned by align_hands.py.

From the repository root:

    python scripts/plot_hands.py
    python scripts/plot_hands.py --folder data/hands_aligned/shapes \\
        --template data/hands_aligned/template.npy --align none \\
        --out outputs/hands/hands_procrustes.png
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.losses.terms import procrustes_rotation  # noqa: E402


def rigid_align(points, onto):
    """``points`` [N, D] rotated and translated onto ``onto`` [N, D], row for row."""
    X = torch.as_tensor(points)[None]
    Y = torch.as_tensor(onto)[None]
    rotation = procrustes_rotation(X, Y)
    aligned = (X - X.mean(dim=1, keepdim=True)) @ rotation + Y.mean(dim=1, keepdim=True)
    return aligned[0].numpy()


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def closed(points):
    return np.vstack([points, points[:1]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", default="data/hands_npy")
    parser.add_argument("--template", default=None,
                        help="template .npy (default: hand_1.npy inside --folder)")
    parser.add_argument("--align", choices=("rigid", "none"), default="rigid")
    parser.add_argument("--out", default="outputs/hands/hands_aligned.png")
    args = parser.parse_args(argv)

    template_path = args.template or os.path.join(args.folder, "hand_1.npy")
    template = np.load(template_path)
    target_paths = sorted(p for p in glob.glob(os.path.join(args.folder, "*.npy"))
                          if os.path.abspath(p) != os.path.abspath(template_path))
    targets = [np.load(p) for p in target_paths]
    aligned = targets if args.align == "none" else [rigid_align(t, template) for t in targets]
    label = "rigidly aligned" if args.align == "rigid" else "as given"

    print(f"{len(targets)} targets, template {template_path}: RMS to the template "
          f"{np.mean([rms(a, template) for a in aligned]):.4g} ({label})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    for i, points in enumerate(aligned):
        ax.plot(*closed(points).T, ":", color="0.35", lw=0.9,
                label=f"targets ({len(aligned)}), {label}" if i == 0 else None)
    ax.plot(*closed(template).T, "-", color="tab:blue", lw=2.2, zorder=3,
            label=f"template ({os.path.splitext(os.path.basename(template_path))[0]})")
    ax.set_aspect("equal")
    ax.legend(loc="best")
    ax.set_title(f"Hands: template and targets ({label})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"plot -> {args.out}")


if __name__ == "__main__":
    main()
