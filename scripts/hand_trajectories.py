"""Generate hand movements -- paths through a Gaussian shape latent space -- observed at given times.

The latent space is PCA of the aligned cohort, whitened: z ~ N(0, I_d), and W z is a
landmark displacement, W = first d principal axes * their std devs. Decoding it
LINEARLY, x = mean + W z, lets fingers pass through each other away from the data
(~12% of frames). The default --decoder flow decodes it DIFFEOMORPHICALLY instead:
W z, smoothed by Gaussian-kernel ridge regression at the mean's landmarks, is a
stationary velocity field

    v_z(y) = sum_i k(y, mean_i) alpha_i(z),   alpha(z) = (K + ridge I)^{-1} W z,

and x is the mean flowed along v_z for unit time (RK4). The flow of a smooth field
is a diffeomorphism, so landmarks never cross; for small z, x ~ mean + W z. As a
last guard on the drawn outline (straight edges between landmarks), a trajectory
with any self-intersecting frame is redrawn; the count is in the meta file.

Each trajectory starts at z_a ~ N(0, scale² I_d)
and moves along the sphere: its direction turns from z_a/|z_a| along a great circle in
a random plane, by an angle drawn uniformly from [--min-angle, --max-angle] degrees,
while its radius goes linearly from |z_a| to that of a second draw. Independent
endpoints would sit ~90 degrees apart (d >= 6) and move little; the angle range sets
how far round the sphere -- how far through hand space -- each trajectory travels, and
--scale how far out from the mean hand it does so. The path stays in the shell where
the latent Gaussian puts its mass, where a straight line would cut through the
low-norm interior (towards the mean hand).

Each trajectory draws its own observation count, between --min-obs and --max-obs, and
includes t = 0 and t = 1. --times equidistant spaces them evenly (equal --min-obs and
--max-obs give every trajectory the same grid); --times random makes them irregular
WITHIN a trajectory too (sorted uniform draws in (0, 1)), and so different times
ACROSS trajectories.

Writes:
    <out>/traj_<k>.npy            the observed shapes, [T_k, N, D]
    <out>/traj_<k>_times.npy      their times, [T_k], in [0, 1]
    <out>/traj_<k>_latent.npy     their latent codes, [T_k, d]
    <out>/latent_model.npz        the decoder: mean [N, D], W [d, N, D], and for the
                                  flow decoder its coefficients [d, N, D] (alpha(z) =
                                  z . coefficients), width and steps
    <out>/trajectories.meta.json  every parameter, the explained variance, and per
                                  trajectory its count and latent radii/angle
    <plots>/traj_<k>.png          the first --plot-count trajectories, one frame per time
    <plots>/times.png             every trajectory's observation times

From the repository root:

    python scripts/hand_trajectories.py
    python scripts/hand_trajectories.py --count 50 --latent-dim 4 --min-obs 3 --max-obs 20
"""

import argparse
import glob
import json
import math
import os

import numpy as np

# Draws per trajectory before giving up on one without a self-intersecting frame.
MAX_DRAWS = 100


def fit_latent_model(shapes, latent_dim):
    """PCA of shapes [S, N, D] -> (mean [N, D], W [d, N, D], explained variance fractions [d])."""
    S, N, D = shapes.shape
    flat = shapes.reshape(S, N * D)
    mean = flat.mean(0)
    _, singular, axes = np.linalg.svd(flat - mean, full_matrices=False)
    variances = singular ** 2 / (S - 1)
    W = axes[:latent_dim] * np.sqrt(variances[:latent_dim])[:, None]
    explained = variances[:latent_dim] / variances.sum()
    return mean.reshape(N, D), W.reshape(latent_dim, N, D), explained


def gauss_kernel(x, centres, width):
    """k(x_n, centre_m) for points x [..., N, D] and centres [M, D] -> [..., N, M]."""
    return np.exp(-((x[..., :, None, :] - centres) ** 2).sum(-1) / (2 * width ** 2))


def flow_coefficients(mean, W, width, ridge):
    """Kernel ridge regression of each mode's displacement at the mean -> [d, N, D]."""
    d, N, D = W.shape
    K = gauss_kernel(mean, mean, width)
    modes = W.transpose(1, 0, 2).reshape(N, d * D)
    return np.linalg.solve(K + ridge * np.eye(N), modes).reshape(N, d, D).transpose(1, 0, 2)


def decode(latent, mean, W, coefficients=None, width=None, steps=None):
    """Latent codes [T, d] -> shapes [T, N, D]: linearly (coefficients None), or the
    mean flowed along each code's velocity field for unit time."""
    if coefficients is None:
        return mean + np.einsum("td,dnk->tnk", latent, W)
    alpha = np.einsum("td,dnk->tnk", latent, coefficients)

    def velocity(x):
        return gauss_kernel(x, mean, width) @ alpha

    x = np.broadcast_to(mean, alpha.shape).copy()
    h = 1.0 / steps
    for _ in range(steps):
        k1 = velocity(x)
        k2 = velocity(x + h / 2 * k1)
        k3 = velocity(x + h / 2 * k2)
        k4 = velocity(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def crosses_itself(points):
    """Whether the closed outline through ``points`` [N, 2] has two non-adjacent edges
    that intersect."""
    a, b = points, np.roll(points, -1, axis=0)

    def side(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                       - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    a1, b1, a2, b2 = a[:, None], b[:, None], a[None], b[None]
    hit = (side(a1, b1, a2) != side(a1, b1, b2)) & (side(a2, b2, a1) != side(a2, b2, b1))
    n = len(points)
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    return bool((hit & (gap > 1) & (gap < n - 1)).any())


def turn_plane(rng, u_a):
    """A random unit vector orthogonal to the unit vector u_a: with u_a, the great circle's plane."""
    v = rng.standard_normal(len(u_a))
    v -= (v @ u_a) * u_a
    return v / np.linalg.norm(v)


def spherical_path(r_a, r_b, u_a, v, angle, times):
    """Turn from direction u_a by ``angle`` (radians) towards v, radius linear r_a -> r_b -> [T, d]."""
    t = times[:, None]
    return ((1 - t) * r_a + t * r_b) * (np.cos(t * angle) * u_a + np.sin(t * angle) * v)


def observation_times(rng, min_obs, max_obs, spacing):
    """A random count of times in [0, 1], t = 0 and t = 1 included: equidistant, or
    (spacing "random") sorted uniform draws between the endpoints."""
    n = int(rng.integers(min_obs, max_obs + 1))
    if spacing == "equidistant":
        return np.linspace(0.0, 1.0, n)
    return np.concatenate([[0.0], np.sort(rng.uniform(0.0, 1.0, n - 2)), [1.0]])


def closed(points):
    return np.vstack([points, points[:1]])


def plot_frames(path, shapes, times, title):
    import matplotlib.pyplot as plt

    n = len(times)
    ncols = min(n, 8)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.8 * nrows),
                             squeeze=False)
    everything = shapes.reshape(-1, shapes.shape[-1])
    lo, hi = everything.min(0), everything.max(0)
    pad = 0.05 * (hi - lo).max()
    colours = plt.cm.viridis(times)
    for k, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if k >= n:
            continue
        ax.plot(*closed(shapes[0]).T, ":", color="0.6", lw=0.8)
        ax.plot(*closed(shapes[-1]).T, "--", color="0.6", lw=0.8)
        ax.plot(*closed(shapes[k]).T, "-", color=colours[k], lw=1.8)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.set_title(f"t = {times[k]:.3f}", fontsize=10)
    fig.suptitle(title + "   (dotted: start, dashed: end)", fontsize=11)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_times(path, all_times):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.25 * len(all_times) + 1.2))
    for k, times in enumerate(all_times):
        ax.plot([0, 1], [k, k], "-", color="0.85", lw=0.8, zorder=1)
        ax.scatter(times, np.full_like(times, k), s=14, c=times, cmap="viridis",
                   vmin=0, vmax=1, zorder=2)
    ax.set_yticks(range(len(all_times)))
    ax.set_yticklabels([f"traj_{k:03d} ({len(t)})" for k, t in enumerate(all_times)],
                       fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("t")
    ax.set_title("Observation times per trajectory (count in brackets)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", default="data/hands_aligned/shapes",
                        help="the cohort the latent model is fitted to")
    parser.add_argument("--out", default="data/hands_trajectories")
    parser.add_argument("--plots", default="outputs/hands/trajectories")
    parser.add_argument("--latent-dim", type=int, default=6)
    parser.add_argument("--decoder", choices=("flow", "linear"), default="flow",
                        help="flow: diffeomorphic; linear: mean + W z, fingers can cross")
    parser.add_argument("--kernel-width", type=float, default=0.08,
                        help="flow decoder: the velocity field's Gaussian kernel width")
    parser.add_argument("--ridge", type=float, default=0.1,
                        help="flow decoder: kernel ridge; larger is smoother, and keeps "
                             "landmarks further apart")
    parser.add_argument("--flow-steps", type=int, default=20, help="flow decoder: RK4 steps")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="latent radius multiplier: endpoints ~ scale * N(0, I)")
    parser.add_argument("--min-angle", type=float, default=180.0,
                        help="smallest great-circle turn, start to end, in degrees")
    parser.add_argument("--max-angle", type=float, default=360.0,
                        help="largest turn; above 180 the path goes further round the "
                             "sphere, 360 returns to the start direction")
    parser.add_argument("--count", type=int, default=20, help="number of trajectories")
    parser.add_argument("--min-obs", type=int, default=20,
                        help="fewest observations per trajectory, endpoints included")
    parser.add_argument("--max-obs", type=int, default=40)
    parser.add_argument("--times", choices=("equidistant", "random"), default="equidistant",
                        help="observation spacing within a trajectory")
    parser.add_argument("--plot-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not 2 <= args.min_obs <= args.max_obs:
        parser.error("need 2 <= --min-obs <= --max-obs (the endpoints count)")
    if not 0 <= args.min_angle <= args.max_angle:
        parser.error("need 0 <= --min-angle <= --max-angle")

    paths = sorted(glob.glob(os.path.join(args.folder, "*.npy")))
    if len(paths) <= args.latent_dim:
        parser.error(f"need more than --latent-dim shapes in {args.folder}, found {len(paths)}")
    mean, W, explained = fit_latent_model(np.stack([np.load(p) for p in paths]),
                                          args.latent_dim)
    print(f"latent model: {len(paths)} shapes, d = {args.latent_dim}, "
          f"{explained.sum():.1%} of the variance")

    import matplotlib
    matplotlib.use("Agg")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.plots, exist_ok=True)
    if args.decoder == "flow":
        coefficients = flow_coefficients(mean, W, args.kernel_width, args.ridge)
        np.savez(os.path.join(args.out, "latent_model.npz"), mean=mean, W=W,
                 coefficients=coefficients, width=args.kernel_width, steps=args.flow_steps)
    else:
        coefficients = None
        np.savez(os.path.join(args.out, "latent_model.npz"), mean=mean, W=W)
    rng = np.random.default_rng(args.seed)

    records, all_times = [], []
    for k in range(args.count):
        for redraws in range(MAX_DRAWS):
            z_a, z_b = args.scale * rng.standard_normal((2, args.latent_dim))
            r_a, r_b = np.linalg.norm(z_a), np.linalg.norm(z_b)
            u_a = z_a / r_a
            v = turn_plane(rng, u_a)
            angle = float(rng.uniform(args.min_angle, args.max_angle))
            times = observation_times(rng, args.min_obs, args.max_obs, args.times)
            latent = spherical_path(r_a, r_b, u_a, v, np.radians(angle), times)
            shapes = decode(latent, mean, W, coefficients, args.kernel_width, args.flow_steps)
            if not any(crosses_itself(s) for s in shapes):
                break
        else:
            raise RuntimeError(f"no trajectory without a self-intersecting frame in "
                               f"{MAX_DRAWS} draws; lower --scale or use --decoder flow")

        name = f"traj_{k:03d}"
        np.save(os.path.join(args.out, f"{name}.npy"), shapes)
        np.save(os.path.join(args.out, f"{name}_times.npy"), times)
        np.save(os.path.join(args.out, f"{name}_latent.npy"), latent)
        records.append({"name": name, "observations": len(times),
                        "radius_start": float(r_a), "radius_end": float(r_b),
                        "angle_deg": angle, "redraws": redraws})
        all_times.append(times)

        if k < args.plot_count:
            plot_frames(os.path.join(args.plots, f"{name}.png"), shapes, times,
                        f"{name}: {len(times)} observations, latent angle {angle:.0f} deg")

    plot_times(os.path.join(args.plots, "times.png"), all_times)
    with open(os.path.join(args.out, "trajectories.meta.json"), "w") as f:
        json.dump({"params": vars(args), "source_files": [os.path.basename(p) for p in paths],
                   "explained_variance": explained.tolist(), "trajectories": records},
                  f, indent=2)
    counts = [len(t) for t in all_times]
    print(f"{args.count} trajectories ({min(counts)}-{max(counts)} observations, "
          f"{sum(r['redraws'] for r in records)} redrawn for a self-intersecting frame) -> "
          f"{args.out}, plots -> {args.plots}")


if __name__ == "__main__":
    main()
