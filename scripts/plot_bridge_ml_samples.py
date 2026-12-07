"""Plot trajectories and prior samples from PCA and guided-bridge noise fields."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.assembly import build_flow, set_default_dtype  # noqa: E402
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.fields.base import VelocityField  # noqa: E402
from src.resnet_lddmm.resnet_flow.noise_fields import PathSampler  # noqa: E402


class ZeroDrift(VelocityField):
    def __init__(self, spatial_dim):
        super().__init__()
        self.spatial_dim = spatial_dim

    def forward(self, x, step=None, code=None):
        return torch.zeros_like(x)


def closed(points):
    return np.vstack([points, points[:1]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="outputs/hands/bridge_ml_selected")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--paths", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    out = args.out or os.path.join(args.run, "model_samples.png")
    with open(os.path.join(args.run, "config.json")) as f:
        cfg_data = json.load(f)
    cfg_data.pop("mode", None)
    cfg = ExperimentCfg.from_dict(cfg_data)
    set_default_dtype(cfg)
    device = torch.device(args.device)
    cohort, template_shape, transform = load_cohort(cfg)
    data = torch.stack([shape.points[0] for shape in cohort]).to(device)
    template = template_shape.points.to(device)
    flow = build_flow(cfg).to(device)
    flow.eval()
    flow.field = ZeroDrift(cfg.dim).to(device)

    # Reuse the same base Brownian paths in both columns for a paired comparison.
    n_paths = max(args.paths, args.samples)
    path = PathSampler(args.seed).sample(flow.path_spec(n_paths), dtype=template.dtype,
                                         device=device)
    with torch.no_grad():
        states = {}
        endpoints = {}
        for label, checkpoint in (("PCA initialization", "pca_init.pt"),
                                  ("Guided bridge ML", "best.pt")):
            state = torch.load(os.path.join(args.run, checkpoint), map_location=device,
                               weights_only=False)
            flow.noise.load_state_dict(state["noise"])
            points = flow.realize(None, path)(template).points
            states[label] = transform.invert(points[:, :args.paths]).cpu().numpy()
            endpoint = flow.realize(None, path)(template).end
            # Observation noise is part of the endpoint likelihood used for fitting.
            generator = torch.Generator(device=device).manual_seed(args.seed + 1)
            observed = endpoint[:args.samples] + cfg.loss.sigma * torch.randn(
                endpoint[:args.samples].shape, dtype=endpoint.dtype, device=device,
                generator=generator)
            endpoints[label] = transform.invert(observed).cpu().numpy()
        data_raw = transform.invert(data).cpu().numpy()
        template_raw = transform.invert(template[0]).cpu().numpy()

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(os.path.splitext(out)[0] + ".npz", data=data_raw, template=template_raw,
             pca_trajectories=states["PCA initialization"],
             fitted_trajectories=states["Guided bridge ML"],
             pca_samples=endpoints["PCA initialization"],
             fitted_samples=endpoints["Guided bridge ML"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    times = np.linspace(0, 1, states["PCA initialization"].shape[0])
    inds = np.unique(np.linspace(0, len(times) - 1, min(6, len(times)), dtype=int))
    cmap = plt.get_cmap("viridis")
    for ax, label in zip(axes[0], ("PCA initialization", "Guided bridge ML")):
        for path_id in range(args.paths):
            for idx in inds:
                shape = states[label][idx, path_id]
                ax.plot(*closed(shape).T, color=cmap(times[idx]), lw=1.0, alpha=0.60)
        ax.plot(*closed(template_raw).T, color="black", lw=1.5)
        ax.set_title(f"{label}: {args.paths} prior trajectories")
        ax.set_aspect("equal")
        ax.set_axis_off()
    legend = [Line2D([], [], color=cmap(t), lw=2, label=f"t={t:.1f}")
              for t in times[inds]]
    axes[0, 1].legend(handles=legend, loc="best", frameon=False, fontsize=8)

    for ax, label in zip(axes[1], ("PCA initialization", "Guided bridge ML")):
        for shape in data_raw:
            ax.plot(*closed(shape).T, color="0.55", lw=0.65, alpha=0.28)
        for shape in endpoints[label]:
            ax.plot(*closed(shape).T, color="tab:blue", lw=1.05, alpha=0.70)
        ax.plot(*closed(template_raw).T, color="black", lw=1.5)
        ax.set_title(f"{label}: {args.samples} endpoint samples (blue), cohort (gray)")
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.suptitle("Prior trajectories and endpoint samples from the fitted noise fields")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"plot -> {out}")


if __name__ == "__main__":
    main()
