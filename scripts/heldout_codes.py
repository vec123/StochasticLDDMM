"""Held-out test of an auto-decoder run: fit codes for NEW shapes with the drift frozen,
and compare the fit against PCA of the training shapes with as many modes as code dims.

The auto-decoder's codes are free parameters, so its training error says nothing about
the model; a new shape's error does. Each held-out shape gets a code fitted by Adam
(cosine-decayed lr) to the same objective as training: the l2 data term over 2σ² plus
the code's L2 prior, scaled to one shape. Two starts per shape, the better kept: the
mean training code, and the code of the training shape nearest in landmark distance.
A refit of training shapes from the mean code checks the optimiser: it should get
back to their training error.

Held-out shapes are normalised with the TRAINING frame, so they are scored in the same
units as the training shapes.

Writes <run>/heldout/heldout.npz (codes, errors, PCA errors) and summary.json.

From the repository root:

    python scripts/synthesize_fitted.py "outputs/hands/variational_mixing copy" \\
        --n 200 --seed 1 --out data/hands_fitted_800_heldout
    python scripts/heldout_codes.py outputs/hands/conditional_800 \\
        data/hands_fitted_800_heldout/shapes --checkpoint step_3000
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.assembly import build_flow, set_default_dtype  # noqa: E402
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.io import load_shape  # noqa: E402


def per_shape_rms(a, b):
    """RMS landmark distance per shape: [B, N, D] -> [B]."""
    return (a - b).pow(2).sum(-1).mean(-1).sqrt()


def fit_codes(flow, template, targets, z0, sigma, prior, steps, lr):
    """Adam on the codes alone: per shape, l2 / 2σ² + prior · |z|²."""
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    for _ in range(steps):
        opt.zero_grad()
        sq = (flow.realize(z)(template).end - targets).pow(2).sum(-1).mean(-1)
        (sq / (2 * sigma ** 2) + prior * z.pow(2).sum(-1)).sum().backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        return z.detach(), per_shape_rms(flow.realize(z)(template).end, targets)


def pca_rms(train, test, k):
    """Per-shape RMS of ``test`` reconstructed from the top k PCA modes of ``train``."""
    mean = train.mean(0)
    X = (train - mean).reshape(len(train), -1).double()
    modes = torch.linalg.svd(X, full_matrices=False)[2][:k]
    Y = (test - mean).reshape(len(test), -1).double()
    recon = (Y @ modes.T) @ modes
    return per_shape_rms(recon.reshape(test.shape), Y.reshape(test.shape)).float()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the auto-decoder run's output directory")
    parser.add_argument("heldout", help="folder of held-out shapes (.npy)")
    parser.add_argument("--checkpoint", default="final", help="checkpoint name in <run>/checkpoints")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--refit", type=int, default=100, help="training shapes to refit")
    args = parser.parse_args(argv)

    with open(os.path.join(args.run, "config.json")) as f:
        data = json.load(f)
    data.pop("mode", None)
    cfg = ExperimentCfg.from_dict(data)
    set_default_dtype(cfg)
    shapes, template, transform = load_cohort(cfg)
    train = torch.cat([s.points for s in shapes])
    T = template.points

    state = torch.load(os.path.join(args.run, "checkpoints", args.checkpoint + ".pt"),
                       map_location="cpu", weights_only=False)
    flow = build_flow(cfg)
    flow.load_state_dict(state["flow"])
    flow.eval().requires_grad_(False)
    Z = state["codes"]["codes.weight"]
    # The training prior per shape: code_reg_weight acts on the whole table every step,
    # while a shape's data term is seen once per (cohort / batch) steps.
    prior = cfg.loss.code_reg_weight * len(Z)
    sigma = cfg.loss.sigma

    paths = sorted(glob.glob(os.path.join(args.heldout, "*.npy")))
    test = torch.cat([transform.apply(load_shape(p, dim=cfg.dim).points) for p in paths]).to(T.dtype)

    with torch.no_grad():
        train_rms = torch.cat([per_shape_rms(flow.realize(Z[i:i + 100])(T).end, train[i:i + 100])
                               for i in range(0, len(Z), 100)])
    nearest = torch.cdist(test.reshape(len(test), -1), train.reshape(len(train), -1)).argmin(1)
    refit_ids = torch.arange(min(args.refit, len(Z)))

    # One batch: held-out from the mean code, held-out from the nearest shape's code,
    # training shapes from the mean code. The codes are independent, so fitting them
    # together is fitting each alone.
    n = len(test)
    z0 = torch.cat([Z.mean(0).expand(n, -1), Z[nearest], Z.mean(0).expand(len(refit_ids), -1)])
    targets = torch.cat([test, test, train[refit_ids]])
    z_fit, rms_fit = fit_codes(flow, T, targets, z0, sigma, prior, args.steps, args.lr)

    from_mean, from_nearest = rms_fit[:n], rms_fit[n:2 * n]
    best = torch.where(from_mean <= from_nearest, 0, 1)
    test_rms = torch.minimum(from_mean, from_nearest)
    test_codes = torch.where(best[:, None] == 0, z_fit[:n], z_fit[n:2 * n])
    refit_rms = rms_fit[2 * n:]

    k = Z.shape[1]
    rows = {
        "train, trained codes": train_rms,
        f"train ({len(refit_ids)}), codes refit from the mean": refit_rms,
        f"train ({len(refit_ids)}), trained codes": train_rms[refit_ids],
        "held-out, codes from the mean": from_mean,
        "held-out, codes from the nearest": from_nearest,
        "held-out, best of the two": test_rms,
        f"held-out, PCA-{k // 2}": pca_rms(train, test, k // 2),
        f"held-out, PCA-{k}": pca_rms(train, test, k),
        f"train, PCA-{k} (in-sample)": pca_rms(train, train, k),
    }
    print(f"{len(train)} training / {n} held-out shapes, checkpoint {args.checkpoint}, "
          f"n_z {k}; RMS landmark distance, normalised units")
    summary = {}
    for name, r in rows.items():
        summary[name] = {"mean": float(r.mean()), "median": float(r.median()),
                         "p95": float(r.quantile(.95))}
        print(f"  {name:42s} mean {r.mean():.4f}  median {r.median():.4f}  p95 {r.quantile(.95):.4f}")
    pca_k = rows[f"held-out, PCA-{k}"]
    print(f"  held-out shapes the model fits better than PCA-{k}: {(test_rms < pca_k).float().mean():.0%}")
    summary["frac_model_beats_pca_k"] = float((test_rms < pca_k).float().mean())

    out = os.path.join(args.run, "heldout")
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "heldout.npz"), codes=test_codes.numpy(), rms=test_rms.numpy(),
             pca_rms=pca_k.numpy(), shapes=test.numpy(), nearest=nearest.numpy(),
             checkpoint=args.checkpoint)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
