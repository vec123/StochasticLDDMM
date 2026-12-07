"""Plot an auto-decoder run's codes in their first two principal components, with
example hands, next to the hands' own PCA; and measure whether similar hands get
similar codes.

Three panels:
  a  the codes' PC1-PC2 plane; seven example hands drawn around it (the mean hand in
     grey, the example in ink, its deviation from the mean exaggerated)
  b  the hands' landmark-PCA PC1-PC2 plane, the same seven hands numbered
  c  every pair of hands: distance between their codes vs between the hands
     (landmark PCA with as many modes as code dims)
Every point is coloured by the hand's landmark PC1 score, in both planes.

Printed: neighbour overlap (of a hand's 10 nearest hands, how many are among its 10
nearest codes; chance 10/799), Spearman ρ of the pair distances, and the R² of the
hands' PCA scores regressed linearly on the codes. Raw codes and whitened codes,
since the network absorbs any invertible linear map of z: only the whitened
neighbourhoods are free of that gauge.

From the repository root:

    python scripts/plot_latents.py outputs/hands/conditional_800 --checkpoint step_3000
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.config import ExperimentCfg  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#2a78d6", "#f0efec", "#e34948"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])


def pca(X, k):
    """Scores [n, k] and explained-variance fractions [k] of the rows of X."""
    Xc = X - X.mean(0)
    _, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T, (s ** 2 / (s ** 2).sum())[:k]


def knn_overlap(A, B, k=10):
    """Mean fraction of each row's k nearest neighbours in A that are among them in B."""
    def neighbours(X):
        D = torch.cdist(X, X)
        D.fill_diagonal_(float("inf"))
        return D.topk(k, largest=False).indices
    na, nb = neighbours(A), neighbours(B)
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(na, nb)]))


def spearman_pairs(A, B):
    """Spearman ρ between the pairwise distances of the rows of A and of B."""
    iu = torch.triu_indices(len(A), len(A), 1)
    da, db = torch.cdist(A, A)[iu[0], iu[1]], torch.cdist(B, B)[iu[0], iu[1]]
    ra, rb = da.argsort().argsort().double(), db.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1]), da, db


def linear_r2(Z, Y):
    """Variance-weighted R² of Y regressed on [Z, 1]."""
    Zb = torch.cat([Z, torch.ones(len(Z), 1, dtype=Z.dtype)], 1)
    coef = torch.linalg.lstsq(Zb, Y).solution
    return float(1 - (Y - Zb @ coef).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum())


def examples(scores, n_ring=6, radius=1.9):
    """Hands nearest to a ring of points at ``radius`` std in a PC plane, plus the centre."""
    std = scores.std(0)
    angles = np.linspace(0, 2 * np.pi, n_ring, endpoint=False) + np.pi / 2
    targets = [torch.zeros(2, dtype=scores.dtype)] + [
        torch.tensor([np.cos(a), np.sin(a)], dtype=scores.dtype) * radius * std for a in angles]
    picked = []
    for t in targets:
        order = (scores - t).norm(dim=1).argsort()
        picked.append(next(int(i) for i in order if int(i) not in picked))
    return picked


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def closed(points):
    """The outline, closed and turned a quarter clockwise so the fingers point up."""
    upright = np.stack([points[:, 1], -points[:, 0]], 1)
    return np.vstack([upright, upright[:1]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the auto-decoder run's output directory")
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--exaggerate", type=float, default=2.0,
                        help="scale of each example's deviation from the mean hand")
    parser.add_argument("--out", default=None, help="default: <run>/latents.png")
    args = parser.parse_args(argv)

    with open(os.path.join(args.run, "config.json")) as f:
        data = json.load(f)
    data.pop("mode", None)
    cfg = ExperimentCfg.from_dict(data)
    shapes, template, _ = load_cohort(cfg)
    S = torch.cat([s.points for s in shapes]).double()                    # [n, N, D]
    state = torch.load(os.path.join(args.run, "checkpoints", args.checkpoint + ".pt"),
                       map_location="cpu", weights_only=False)
    Z = state["codes"]["codes.weight"].double()                            # [n, n_z]
    n, n_z = Z.shape

    latent, latent_var = pca(Z, n_z)
    hand, hand_var = pca(S.reshape(n, -1), n_z)
    white = latent / latent.std(0)

    rho, d_code, d_hand = spearman_pairs(Z, hand)
    rho_white, _, _ = spearman_pairs(white, hand)
    stats = {
        "knn10_overlap_raw": knn_overlap(Z, hand),
        "knn10_overlap_whitened": knn_overlap(white, hand),
        "knn10_chance": 10 / (n - 1),
        "spearman_pair_distances_raw": rho,
        "spearman_pair_distances_whitened": rho_white,
        f"r2_hand_pca{n_z}_from_codes": linear_r2(Z, hand),
        "r2_hand_pc1_pc2_from_codes": linear_r2(Z, hand[:, :2]),
        "r2_codes_from_hand_pca": linear_r2(hand, Z),
        "latent_var_pc1_pc2": [float(v) for v in latent_var[:2]],
        "hand_var_pc1_pc2": [float(v) for v in hand_var[:2]],
        "corr_latentPC_vs_handPC_first4": torch.corrcoef(
            torch.cat([latent[:, :4], hand[:, :4]], 1).T)[:4, 4:].tolist(),
    }
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:36s} {value:.3f}")
    print("  |corr| latent PC (rows) vs hand PC (cols), first 4:")
    for row in stats["corr_latentPC_vs_handPC_first4"]:
        print("    " + "  ".join(f"{abs(c):.2f}" for c in row))

    picked = examples(latent[:, :2])
    colour = hand[:, 0].numpy()
    lim = float(np.abs(colour).max())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    mean_hand = S.mean(0).numpy()

    fig = plt.figure(figsize=(16, 6.2), facecolor=SURFACE)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.28,
                            left=0.04, right=0.98, top=0.83, bottom=0.1)
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[0, i]) for i in range(3))
    for ax in (ax_a, ax_b, ax_c):
        style(ax)

    # a: the codes' plane, examples drawn around it
    L = latent[:, :2].numpy()
    ax_a.scatter(L[:, 0], L[:, 1], c=colour, cmap=DIVERGING, norm=norm, s=16,
                 edgecolors=SURFACE, linewidths=0.4, zorder=2)
    span = np.abs(L).max(0) * 1.0
    ax_a.set_xlim(-2.1 * span[0], 2.1 * span[0])
    ax_a.set_ylim(-1.8 * span[1], 1.8 * span[1])
    ax_a.set_aspect("auto")
    ax_a.set_xlabel(f"code PC1 ({latent_var[0]:.0%} of code variance)", color=INK_2, fontsize=9)
    ax_a.set_ylabel(f"code PC2 ({latent_var[1]:.0%})", color=INK_2, fontsize=9)
    ax_a.set_title("a   Learned codes of the 800 hands", loc="left", color=INK, fontsize=11)

    # the insets sit on a ring outside the data, in the direction of their hand
    for number, idx in enumerate(picked, start=1):
        p = L[idx]
        if number == 1:                                   # the mean hand: a free corner
            centre = np.array([-1.62, 1.32]) * span
        else:
            direction = p / (np.linalg.norm(p / span) + 1e-12) / span
            centre = direction * span * np.array([1.62, 1.32])
        w, h = 0.78 * span[0], 0.78 * span[1]
        inset = ax_a.inset_axes([centre[0] - w / 2, centre[1] - h / 2, w, h],
                                transform=ax_a.transData)
        inset.set_facecolor(SURFACE)
        for spine in inset.spines.values():
            spine.set_color(AXIS)
            spine.set_linewidth(0.6)
        inset.set_xticks([]), inset.set_yticks([])
        shown = mean_hand + args.exaggerate * (S[idx].numpy() - mean_hand)
        inset.plot(*closed(mean_hand).T, color=AXIS, linewidth=1.0)
        inset.plot(*closed(shown).T, color=INK, linewidth=1.1)
        inset.set_aspect("equal")
        inset.text(0.04, 0.96, str(number), transform=inset.transAxes, va="top",
                   fontsize=9, color=INK, fontweight="bold")
        ax_a.add_patch(ConnectionPatch(p, (0.5, 0.5), "data", "axes fraction", axesA=ax_a,
                                       axesB=inset, color=MUTED, linewidth=0.6, zorder=1))
        ax_a.scatter(*p, s=46, facecolors="none", edgecolors=INK, linewidths=1.1, zorder=3)
    ax_a.text(0.0, -0.11, f"Insets: mean hand (grey) and the example (black), its deviation "
              f"from the mean ×{args.exaggerate:g}.", transform=ax_a.transAxes,
              fontsize=8, color=INK_2)

    # b: the hands' own PCA plane, the same examples numbered
    H = hand[:, :2].numpy()
    ax_b.scatter(H[:, 0], H[:, 1], c=colour, cmap=DIVERGING, norm=norm, s=16,
                 edgecolors=SURFACE, linewidths=0.4, zorder=2)
    for number, idx in enumerate(picked, start=1):
        ax_b.scatter(*H[idx], s=46, facecolors="none", edgecolors=INK, linewidths=1.1, zorder=3)
        ax_b.annotate(str(number), H[idx], xytext=(5, 4), textcoords="offset points",
                      fontsize=9, color=INK, fontweight="bold")
    ax_b.set_xlabel(f"hand PC1 ({hand_var[0]:.0%} of landmark variance)", color=INK_2, fontsize=9)
    ax_b.set_ylabel(f"hand PC2 ({hand_var[1]:.0%})", color=INK_2, fontsize=9)
    ax_b.set_title("b   The same hands, landmark PCA", loc="left", color=INK, fontsize=11)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), ax=ax_b,
                       fraction=0.045, pad=0.02)
    bar.set_label("hand PC1 score (colour in a and b)", color=INK_2, fontsize=8)
    bar.ax.tick_params(colors=MUTED, labelsize=7)
    bar.outline.set_visible(False)

    # c: pair distances
    hb = ax_c.hexbin(d_hand.numpy(), d_code.numpy(), gridsize=45, cmap=SEQUENTIAL,
                     bins="log", mincnt=1, linewidths=0.2, edgecolors=SURFACE)
    ax_c.set_xlabel(f"distance between hands (landmark PCA-{n_z})", color=INK_2, fontsize=9)
    ax_c.set_ylabel("distance between their codes", color=INK_2, fontsize=9)
    ax_c.set_title("c   Every pair of hands", loc="left", color=INK, fontsize=11)
    ax_c.text(0.03, 0.97,
              f"Spearman ρ = {rho:.2f}\n"
              f"10 nearest hands among 10 nearest codes: {stats['knn10_overlap_raw']:.0%}"
              f" (chance {stats['knn10_chance']:.1%})\n"
              f"hand PCA scores from codes, linear R² = {stats[f'r2_hand_pca{n_z}_from_codes']:.2f}",
              transform=ax_c.transAxes, va="top", fontsize=8, color=INK_2)
    cbar = fig.colorbar(hb, ax=ax_c, fraction=0.045, pad=0.02)
    cbar.set_label("pairs per cell", color=INK_2, fontsize=8)
    cbar.ax.tick_params(colors=MUTED, labelsize=7)
    cbar.outline.set_visible(False)

    fig.suptitle("Do similar hands get similar codes?", x=0.04, ha="left", y=0.975,
                 fontsize=14, color=INK)
    fig.text(0.04, 0.905, f"{os.path.basename(os.path.normpath(args.run))}, checkpoint "
             f"{args.checkpoint}: one {n_z}-dim auto-decoder code per hand, deforming the mean hand.",
             fontsize=9, color=INK_2)

    out = args.out or os.path.join(args.run, "latents.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
