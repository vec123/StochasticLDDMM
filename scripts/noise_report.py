"""Report what a trained stochastic cohort run learned about how its shapes vary.

    python scripts/noise_report.py outputs/hands/stochastic_lddmm
    python scripts/noise_report.py outputs/hands/synthetic --samples 4000 --step 1000

Rebuilds the run from its config.json and a checkpoint (final.pt by default),
reloads the cohort in the same frame, and compares -- in the data's own (raw)
coordinates, so nothing depends on the grid or the parameterisation:

  map.png        the learned noise, one ellipse per grid centre the landmarks
                 reach: its local covariance A_c, coloured by strength
                 sqrt(tr A_c / D). Next to it the true field, if the cohort is
                 synthetic (truth.npz beside its shapes folder).
  field.png      the learned noise over the whole plane: its local strength, with
                 the coherent sum over centres that map.png leaves out in the
                 mixing mode, and its principal modes as colour fields (see
                 field_figure).
  landmarks.png  per-landmark 2-sigma covariance ellipses around the data mean:
                 the model's predictive (prior samples + observation noise)
                 against the cohort's empirical covariance, and the truth.
  samples.png    the cohort next to the same number of prior samples, the
                 template on top in blue.
  report.json    the numbers below.

Numbers. "tr ratio": total variance, model / reference. "d_AI": the mean over
landmarks of the affine-invariant distance between 2x2 covariances,
sqrt(sum log^2 eig(P^-1 Q)): 0 for equal matrices, and it counts errors in size,
shape AND orientation. For a synthetic cohort, "data vs truth" is the floor: how
far 40 shapes' own empirical covariance is from the truth.

Shape space. A run with loss.quotient was only asked to match what the shapes
look like, so every covariance, the mean-shape gap and samples.png are taken after
the same linearised alignment (translation, and rotation for rigid, removed at the
mean). The truth then needs its full covariance, which scripts/synthesize_cohort.py
writes to truth.npz.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.assembly import build_flow, set_default_dtype  # noqa: E402
from src.resnet_lddmm.resnet_flow.checkpoint import load_checkpoint, resolve_checkpoint  # noqa: E402
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.generate import sample_prior  # noqa: E402
from src.resnet_lddmm.resnet_flow.losses.quotient import (  # noqa: E402
    orbit_basis, project_matrix, project_out,
)
from src.resnet_lddmm.resnet_flow.noise_fields import KernelNoise, make_kernel  # noqa: E402


def load_run(run_dir, step=None):
    """(cfg, flow with the checkpoint's weights, checkpoint path)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        data = json.load(f)
    data.pop("mode", None)
    cfg = ExperimentCfg.from_dict(data)
    set_default_dtype(cfg)
    ref = resolve_checkpoint(os.path.join(run_dir, "checkpoints"), step=step)
    checkpoint = load_checkpoint(ref)
    flow = build_flow(cfg)
    state = dict(checkpoint["flow"])
    state.update({f"noise.{k}": v for k, v in checkpoint.get("noise", {}).items()})
    flow.load_state_dict(state)
    flow.eval()
    return cfg, flow, ref.path


def deviations(points, quotient="none"):
    """[S, N, D] points minus their mean, on the run's shape space (loss.quotient).

    With a quotient, each deviation loses its translation (and, for rigid, rotation)
    components at the mean -- the same linearised alignment the likelihood applies
    -- so model samples and data are compared as the training compared them.
    """
    mean = points.mean(0, keepdim=True)
    basis = orbit_basis(mean, quotient)
    return project_out(points - mean, None if basis is None else basis.expand(len(points), -1, -1))


def covariances(points, quotient="none"):
    """Per-landmark covariance of [S, N, D] points: [N, D, D]."""
    centred = deviations(points, quotient)
    return torch.einsum("snd,sne->nde", centred, centred) / (points.shape[0] - 1)


def landmark_blocks(matrix, N, D):
    """The per-landmark [D, D] diagonal blocks of an [N·D, N·D] matrix: [N, D, D]."""
    return torch.diagonal(matrix.reshape(N, D, N, D), dim1=0, dim2=2).permute(2, 0, 1)


def shape_space_blocks(full, mean, quotient):
    """Per-landmark blocks of P C P for a full [N·D, N·D] covariance C: [N, D, D].

    P removes the quotient's directions at ``mean`` [N, D]; the identity for "none".
    """
    N, D = mean.shape
    basis = orbit_basis(mean[None], quotient)
    full = full[None] if basis is None else project_matrix(full[None], basis)
    return landmark_blocks(full[0], N, D)


def affine_invariant(P, Q):
    """sqrt(sum log^2 eig(P^-1 Q)) per matrix pair, [N]."""
    L = torch.linalg.cholesky(P)
    Linv = torch.linalg.inv(L)
    M = Linv @ Q @ Linv.transpose(-1, -2)
    return torch.linalg.eigvalsh(M).log().pow(2).sum(-1).sqrt()


def compare(model, reference):
    return {"tr ratio": float(torch.diagonal(model, dim1=-2, dim2=-1).sum()
                              / torch.diagonal(reference, dim1=-2, dim2=-1).sum()),
            "d_AI": float(affine_invariant(reference, model).mean())}


def local_noise(noise, points):
    """Σ_l σ_l(x) σ_l(x)ᵀ at each point: the noise covariance per unit time, [N, D, D]."""
    cov = noise.covariance(points[None])[0]                         # [N, N, D, D]
    return torch.diagonal(cov, dim1=0, dim2=1).permute(2, 0, 1)


def truth_field(truth):
    """The synthetic cohort's true noise field, rebuilt from truth.npz."""
    dtype = torch.get_default_dtype()
    A = torch.as_tensor(truth["local_covariance"], dtype=dtype)
    field = KernelNoise(make_kernel("gaussian", float(truth["radius"])),
                        torch.as_tensor(truth["centres"], dtype=dtype), amplitude=1.0,
                        amplitudes="per_centre_matrix")
    L = torch.linalg.cholesky(A)
    with torch.no_grad():
        field.log_amplitude.copy_(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)))
        field.shear.copy_((L[:, 1, 0] / L[:, 1, 1])[:, None])
    return field


def find_truth(cfg, explicit):
    for path in ([explicit] if explicit else
                 [os.path.join(cfg.source, "truth.npz"),
                  os.path.join(os.path.dirname(os.path.normpath(cfg.source)), "truth.npz")]):
        if path and os.path.exists(path):
            return path, np.load(path)
    return None, None


def ellipse(ax, centre, cov, scale, **style):
    from matplotlib.patches import Ellipse
    values, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    width, height = 2 * scale * np.sqrt(np.maximum(values[::-1], 0))
    ax.add_patch(Ellipse(centre, width, height, angle=angle, **style))


def closed(points):
    return np.vstack([points, points[:1]])


def field_figure(noise, transform, template_raw, data_raw, path, modes=5, resolution=180):
    """field.png: the learned noise over the plane, in raw units.

    First panel: the local strength sqrt(tr Σ(x) / D), with Σ(x) = Σ_l σ_l(x)σ_l(x)ᵀ the
    covariance per unit time of a point at x -- in the mixing mode the coherent sum
    over the centres, which the per-centre ellipses of map.png leave out -- and its
    2-sigma ellipses on a coarse grid. Then the principal modes: σ(x) v_k over the
    plane, v_k the channel combinations carrying the most noise variance at the
    template's landmarks (right singular vectors of σ there). Each is one field the
    noise moves the whole plane with; hue is its direction, colour depth grows with
    the square root of its magnitude (so weak and strong regions both show), arrows
    give direction and magnitude linearly, and its sign is arbitrary.

    Colours are scaled to the band the shapes reach (dashed: within 1.5 kernel radii
    of a cohort landmark). Beyond it nothing in the likelihood constrains the field,
    and whatever it grew to there saturates the colours instead of washing out the
    shapes' region.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    ink, muted = "#1f1f1e", "#9a9990"
    strength_ramp = LinearSegmentedColormap.from_list(
        "strength", ["#ffffff", "#cde2fb", "#86b6ef", "#2a78d6", "#104281", "#0d366b"])
    direction_wheel = LinearSegmentedColormap.from_list(
        "direction", ["#2a78d6", "#1baf7a", "#eda100", "#e34948", "#2a78d6"])
    scale, dtype = float(transform.scale), noise.centres.dtype

    points = data_raw.reshape(-1, data_raw.shape[-1])
    pad = 2.0 * noise.kernel.radius * scale
    lo, hi = points.min(0).values - pad, points.max(0).values + pad
    step = float((hi - lo).max()) / resolution
    nx, ny = (int(float(hi[a] - lo[a]) / step) + 1 for a in (0, 1))
    xs = torch.linspace(float(lo[0]), float(hi[0]), nx)
    ys = torch.linspace(float(lo[1]), float(hi[1]), ny)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")                          # [ny, nx]
    grid = torch.stack([gx, gy], -1).reshape(1, -1, 2).to(dtype)
    with torch.no_grad():
        sigma = noise.coefficients(transform.apply(grid))[0] * scale              # [G, 2, J]
        at_landmarks = noise.coefficients(transform.apply(template_raw[None].to(dtype)))[0]
    cov = torch.einsum("gdj,gej->gde", sigma, sigma)
    strength = (torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1) / 2).sqrt().reshape(ny, nx)
    reach = 1.5 * noise.kernel.radius * scale
    band = (torch.cdist(grid[0].double(), points.double()).min(1).values <= reach).reshape(ny, nx)
    inside, outside = strength[band], strength[~band]
    _, singular, rows = torch.linalg.svd(at_landmarks.reshape(-1, sigma.shape[-1]).double(),
                                         full_matrices=False)
    share = singular ** 2 / (singular ** 2).sum()
    k = min(modes, len(singular))
    fields = torch.einsum("gdj,kj->kgd", sigma, rows[:k].to(sigma.dtype))
    fields = fields.reshape(k, ny, nx, 2).double().numpy()

    extent = (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1]))
    coarse = max(1, resolution // 16)
    cy, cx = np.meshgrid(np.arange(coarse // 2, ny, coarse), np.arange(coarse // 2, nx, coarse),
                         indexing="ij")
    outline = closed(template_raw.numpy())
    panels = 1 + k
    cols = min(3, panels)
    nrows = -(-panels // cols)
    aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
    fig, axes = plt.subplots(nrows, cols, figsize=(5.2 * cols, 5.2 * nrows * aspect + 0.6),
                             squeeze=False)

    ax = axes.flat[0]
    top = float(inside.max())
    image = ax.imshow(strength.numpy(), origin="lower", extent=extent, cmap=strength_ramp,
                      norm=PowerNorm(0.5, vmin=0, vmax=top))
    shown = cov.reshape(ny, nx, 2, 2).double().numpy()[cy, cx]
    visible = band.numpy()[cy, cx] & (strength.numpy()[cy, cx] > 0.05 * top)
    biggest = np.sqrt(np.linalg.eigvalsh(shown[visible]).max()) if visible.any() else 1.0
    for y, x, c in zip(cy[visible], cx[visible], shown[visible]):
        ellipse(ax, (float(xs[x]), float(ys[y])), c, 0.4 * coarse * step / biggest,
                fill=False, color=ink, lw=0.6)
    fig.colorbar(image, ax=ax, shrink=0.8, extend="max",
                 label="noise strength sqrt(tr Σ(x) / D), raw units")
    far = f", {float(outside.median()):.2g} beyond" if len(outside) else ""
    ax.set_title(f"local strength\nmedian {float(inside.median()):.2g} in the band{far}",
                 color=ink, fontsize=10)

    angles = np.linspace(-np.pi, np.pi, 181)
    for i in range(k):
        ax = axes.flat[1 + i]
        field = fields[i]
        magnitude = np.linalg.norm(field, axis=-1)
        top = max(float(magnitude[band.numpy()].max()), 1e-12)
        depth = np.sqrt(np.clip(magnitude / top, 0.0, 1.0))
        hue = direction_wheel((np.arctan2(field[..., 1], field[..., 0]) + np.pi) / (2 * np.pi))[..., :3]
        ax.imshow(1.0 - depth[..., None] * (1.0 - hue), origin="lower", extent=extent)
        arrows = band.numpy()[cy, cx] & (magnitude[cy, cx] > 0.02 * top)
        ax.quiver(xs.numpy()[cx][arrows], ys.numpy()[cy][arrows], field[cy, cx, 0][arrows],
                  field[cy, cx, 1][arrows], color=ink, alpha=0.7, angles="xy",
                  scale_units="xy", scale=top / (0.9 * coarse * step), width=0.004)
        ax.set_title(f"mode {i + 1}: {float(share[i]):.0%} of the noise variance at the landmarks",
                     color=ink, fontsize=10)
        if i == 0:
            key = ax.inset_axes([0.78, 0.02, 0.2, 0.2])
            u, v = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 81))
            r = np.sqrt(u ** 2 + v ** 2)
            wheel = 1.0 - np.clip(r, 0, 1)[..., None] * (
                1.0 - direction_wheel((np.arctan2(v, u) + np.pi) / (2 * np.pi))[..., :3])
            wheel[r > 1] = 1.0
            key.imshow(wheel, origin="lower")
            key.set_axis_off()
            key.set_title("direction", fontsize=7, color=muted)
    for ax in axes.flat[:panels]:
        ax.contour(xs.numpy(), ys.numpy(), band.numpy().astype(float), levels=[0.5],
                   colors=muted, linewidths=0.9, linestyles="--")
        ax.plot(*outline.T, "-", color=ink, lw=1.2)
        ax.plot(*template_raw.numpy().T, "o", color=ink, ms=1.8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[panels:]:
        ax.set_axis_off()
    fig.suptitle("learned noise over the plane: template in black, dashed where the shapes reach; "
                 "colours scaled to that band, depth ~ sqrt(magnitude)", color=ink)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the run's output directory")
    parser.add_argument("--step", type=int, default=None,
                        help="checkpoint step (default: the latest / final)")
    parser.add_argument("--samples", type=int, default=2000, help="prior samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--truth", default=None, help="truth.npz (default: found next to the cohort)")
    parser.add_argument("--out", default=None, help="default: <run>/report")
    args = parser.parse_args(argv)

    cfg, flow, checkpoint_path = load_run(args.run, args.step)
    if cfg.train.mode != "cohort":
        parser.error("the report compares a cohort's variation; this run is a pair")
    out = args.out or os.path.join(args.run, "report")
    os.makedirs(out, exist_ok=True)

    with torch.no_grad():
        cohort, template, transform = load_cohort(cfg)
        scale = float(transform.scale)
        raw = lambda points: transform.invert(points)
        data = raw(torch.stack([s.points[0] for s in cohort]))                 # [S, N, D]
        template_raw = raw(template.points[0])
        samples = raw(sample_prior(flow, template.points, args.samples, seed=args.seed))
        stochastic = cfg.loss.objective == "stochastic_lddmm"
        obs_sigma = cfg.loss.sigma * scale if stochastic else 0.0
        # With a quotient every covariance and the mean-shape gap are taken on shape
        # space, as the likelihood saw them (deviations, shape_space_blocks).
        quotient = cfg.loss.quotient
        N, D = data.shape[1:]
        eye = torch.eye(N * D, dtype=data.dtype)

        model_cov = (covariances(samples, quotient)
                     + shape_space_blocks(obs_sigma ** 2 * eye, samples.mean(0), quotient))
        data_cov = covariances(data, quotient)
        mean_gap = project_out((samples.mean(0) - data.mean(0))[None],
                               orbit_basis(data.mean(0)[None], quotient))[0]
        report = {"run": args.run, "checkpoint": str(checkpoint_path),
                  "prior samples": args.samples,
                  "obs_sigma (raw units)": obs_sigma,
                  "shape space (loss.quotient)": quotient,
                  "model vs data": compare(model_cov, data_cov),
                  "mean shape RMS, model vs data": float(mean_gap.pow(2).sum(-1).mean().sqrt())}

        noise = flow.noise
        is_kernel = isinstance(noise, KernelNoise)
        truth_path, truth = find_truth(cfg, args.truth)
        truth_cov = None
        if truth is not None:
            obs = float(truth["obs_sigma"]) ** 2 * eye
            if quotient == "none":
                truth_cov = (torch.as_tensor(truth["landmark_covariance"], dtype=data.dtype)
                             + landmark_blocks(obs, N, D))
            elif "covariance" in truth.files:
                truth_cov = shape_space_blocks(
                    torch.as_tensor(truth["covariance"], dtype=data.dtype) + obs,
                    torch.as_tensor(truth["landmark_mean"], dtype=data.dtype), quotient)
            else:
                print(f"{truth_path} has no full covariance, which shape space needs; "
                      f"regenerate it with scripts/synthesize_cohort.py to compare the "
                      f"landmarks with the truth")
            report["truth"] = truth_path
            if truth_cov is not None:
                report["model vs truth"] = compare(model_cov, truth_cov)
                report["data vs truth (the floor)"] = compare(data_cov, truth_cov)
            if is_kernel and "local_covariance" in truth.files:
                # The noise itself at the template's landmarks, raw units: what the
                # map should recover, whatever the drift did. Only for a true field
                # given per centre (synthesize_cohort.py, not synthesize_fitted.py).
                learned = scale ** 2 * local_noise(noise, template.points[0])
                true = local_noise(truth_field(truth), template_raw)
                report["local noise at the template, model vs truth"] = compare(learned, true)
        if is_kernel:
            strength = (torch.diagonal(noise.local_covariance, dim1=-2, dim2=-1).sum(-1)
                        / noise.spatial_dim).sqrt() * scale
            reached = torch.cdist(noise.centres, template.points[0]).min(1).values \
                <= noise.kernel.radius
            report["learned strength sqrt(tr A / D) near the shapes, raw units"] = {
                "min": float(strength[reached].min()), "max": float(strength[reached].max()),
                "median": float(strength[reached].median())}

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"{key}: " + ", ".join(f"{k} {v:.4g}" for k, v in value.items()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    template_np = template_raw.numpy()

    # -- samples, on the run's shape space: each set aligned to its own mean
    def shown(points):
        return points if quotient == "none" else points.mean(0) + deviations(points, quotient)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True, sharey=True)
    show = min(len(data), args.samples)
    aligned = "" if quotient == "none" else f", {quotient}-aligned"
    for ax, shapes, title in ((axes[0], shown(data), f"cohort ({len(data)}{aligned})"),
                              (axes[1], shown(samples)[:show], f"prior samples ({show}{aligned})")):
        for points in shapes.numpy():
            ax.plot(*closed(points).T, ":", color="0.35", lw=0.9)
        ax.plot(*closed(template_np).T, "-", color="tab:blue", lw=2.2)
        ax.set_aspect("equal")
        ax.set_title(title)
    fig.savefig(os.path.join(out, "samples.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # -- landmarks
    fig, ax = plt.subplots(figsize=(8, 8))
    mean = data.mean(0).numpy()
    ax.plot(*closed(mean).T, "-", color="0.6", lw=1)
    for n, centre in enumerate(mean):
        ellipse(ax, centre, data_cov[n].numpy(), 2.0, fill=False, ls=":", color="k", lw=1.0)
        ellipse(ax, centre, model_cov[n].numpy(), 2.0, fill=False, color="tab:blue", lw=1.2)
        if truth_cov is not None:
            ellipse(ax, centre, truth_cov[n].numpy(), 2.0, fill=False, ls="--", color="tab:green", lw=1.0)
    handles = [plt.Line2D([], [], color="tab:blue", label="model"),
               plt.Line2D([], [], color="k", ls=":", label="data")]
    if truth_cov is not None:
        handles.append(plt.Line2D([], [], color="tab:green", ls="--", label="truth"))
    ax.legend(handles=handles, loc="best")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title("per-landmark covariance, 2-sigma ellipses")
    fig.savefig(os.path.join(out, "landmarks.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # -- map
    if is_kernel:
        fields = [("learned", raw(noise.centres[reached]).numpy(),
                   (scale ** 2 * noise.local_covariance.detach()[reached]).numpy())]
        if truth is not None and "local_covariance" in truth.files:
            centres = torch.as_tensor(truth["centres"], dtype=data.dtype)
            near = torch.cdist(centres, template_raw).min(1).values <= float(truth["radius"])
            fields.append(("truth", centres[near].numpy(), truth["local_covariance"][near.numpy()]))
        strengths = [np.sqrt(np.trace(A, axis1=1, axis2=2) / A.shape[-1]) for _, _, A in fields]
        colour = Normalize(min(s.min() for s in strengths), max(s.max() for s in strengths))
        biggest = max(np.sqrt(np.linalg.eigvalsh(A).max()) for _, _, A in fields)
        spacing = getattr(noise, "spacing", cfg.noise.spacing) * scale
        visual = 0.45 * spacing / biggest
        fig, axes = plt.subplots(1, len(fields), figsize=(7 * len(fields), 7), squeeze=False)
        for ax, (title, centres, A), s in zip(axes[0], fields, strengths):
            for c, cov, value in zip(centres, A, s):
                ellipse(ax, c, cov, visual, color=cm.viridis(colour(value)), alpha=0.85)
            ax.plot(*closed(template_np).T, "-", color="tab:blue", lw=1.8)
            ax.set_aspect("equal")
            ax.autoscale_view()
            ax.set_title(f"{title} noise: local covariance per centre")
        fig.colorbar(cm.ScalarMappable(norm=colour, cmap="viridis"), ax=axes[0].tolist(),
                     label="strength sqrt(tr A / D), raw units", shrink=0.8)
        fig.savefig(os.path.join(out, "map.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        field_figure(noise, transform, template_raw, data, os.path.join(out, "field.png"))

    print(f"report -> {out}")


if __name__ == "__main__":
    main()
