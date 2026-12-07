"""Sample a synthetic landmark cohort from a KNOWN stochastic flow, to check that
stochastic_lddmm training recovers the noise.

The known model has zero drift and Eulerian kernel noise whose local covariance is
set per grid centre (a per_centre_matrix field):

  * WHERE: the noise grows with distance from the template's centroid, by a
    factor 1 + growth at its outermost landmark (for the hands: the fingertips
    and the wrist edge vary most, the middle least);
  * DIRECTION: each centre's noise ellipse is elongated TANGENTIALLY, across the
    direction to the centroid, by the ratio ``anisotropy``.

Each sample is the template flowed along a fresh path, plus N(0, obs_sigma²)
observation noise on every coordinate. Everything is in the template's own (raw)
coordinates. Fit it with configs/hands/synthetic.yaml, then compare with
scripts/noise_report.py, which reads truth.npz from here.

Writes:
    <out>/shapes/shape_<k>.npy   the cohort
    <out>/template.npy           the template it was flowed from
    <out>/truth.npz              the true field (centres, local covariances, radius)
                                 and the model's per-landmark and full [N·D, N·D]
                                 covariance, from --reference samples without
                                 observation noise (the full one lets the report
                                 compare on shape space, loss.quotient)
    <out>/synthetic.meta.json    every parameter

From the repository root:

    python scripts/synthesize_cohort.py
    python scripts/synthesize_cohort.py --growth 2 --anisotropy 3 --out data/hands_synthetic_b
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.fields.base import VelocityField  # noqa: E402
from src.resnet_lddmm.resnet_flow.flow import Flow  # noqa: E402
from src.resnet_lddmm.resnet_flow.generate import sample_prior  # noqa: E402
from src.resnet_lddmm.resnet_flow.integrators import Heun  # noqa: E402
from src.resnet_lddmm.resnet_flow.noise_fields import KernelGridNoise, make_kernel  # noqa: E402


class ZeroDrift(VelocityField):
    """v ≡ 0: the synthetic shapes vary by noise alone."""

    def __init__(self, spatial_dim):
        super().__init__()
        self.spatial_dim = spatial_dim

    def forward(self, x, step=None, code=None):
        return torch.zeros_like(x)


def designed_noise(template, args):
    """The true per_centre_matrix field around the template."""
    lo, hi = float(template.min()), float(template.max())
    noise = KernelGridNoise(make_kernel(args.kernel, args.radius), template.shape[1],
                            args.spacing, domain=(lo, hi), margin=args.margin,
                            amplitude=args.amplitude, amplitudes="per_centre_matrix")
    centre = template.mean(0)
    reach = (template - centre).norm(dim=1).max()
    offset = noise.centres - centre
    distance = offset.norm(dim=1)
    radial = torch.where(distance[:, None] > 0, offset / distance.clamp_min(1e-12)[:, None],
                         torch.tensor([1.0, 0.0]))
    tangential = torch.stack([-radial[:, 1], radial[:, 0]], dim=1)
    scale = args.amplitude * (1.0 + args.growth * (distance / reach).clamp(max=1.0))
    # Same total variance as an isotropic field of this λ; the ratio of the
    # tangential to the radial standard deviation is `anisotropy`.
    shape = (radial[:, :, None] * radial[:, None, :]
             + args.anisotropy ** 2 * tangential[:, :, None] * tangential[:, None, :])
    shape = shape * 2.0 / (1.0 + args.anisotropy ** 2)
    covariance = scale[:, None, None] ** 2 * shape
    L = torch.linalg.cholesky(covariance)
    with torch.no_grad():
        noise.log_amplitude.copy_(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)))
        noise.shear.copy_((L[:, 1, 0] / L[:, 1, 1])[:, None])
    assert torch.allclose(noise.local_covariance, covariance, atol=1e-12)
    return noise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", default="data/hands_aligned/template.npy")
    parser.add_argument("--out", default="data/hands_synthetic")
    parser.add_argument("--n", type=int, default=40, help="cohort size")
    parser.add_argument("--amplitude", type=float, default=0.006,
                        help="λ at the template's centre, raw units")
    parser.add_argument("--growth", type=float, default=1.0,
                        help="λ grows by 1 + growth out to the outermost landmark")
    parser.add_argument("--anisotropy", type=float, default=2.0,
                        help="tangential / radial noise standard deviation")
    parser.add_argument("--kernel", default="gaussian")
    parser.add_argument("--radius", type=float, default=0.15)
    parser.add_argument("--spacing", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--obs-sigma", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=10, help="K")
    parser.add_argument("--substeps", type=int, default=4, help="R")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", type=int, default=5000,
                        help="samples for the true per-landmark covariance")
    args = parser.parse_args(argv)

    torch.set_default_dtype(torch.float64)
    template = torch.as_tensor(np.load(args.template), dtype=torch.float64)
    noise = designed_noise(template, args)
    flow = Flow(ZeroDrift(template.shape[1]), integrator=Heun(), noise=noise,
                num_steps=args.steps, substeps=args.substeps)

    shapes = sample_prior(flow, template[None], args.n, seed=args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    shapes = shapes + args.obs_sigma * torch.randn(shapes.shape, generator=generator)
    reference = sample_prior(flow, template[None], args.reference, seed=args.seed + 2)
    centred = reference - reference.mean(0)
    landmark_covariance = torch.einsum("snd,sne->nde", centred, centred) / (args.reference - 1)
    flat = centred.flatten(1)
    covariance = flat.T @ flat / (args.reference - 1)             # [N·D, N·D]

    os.makedirs(os.path.join(args.out, "shapes"), exist_ok=True)
    width = len(str(args.n))
    for k, shape in enumerate(shapes):
        np.save(os.path.join(args.out, "shapes", f"shape_{k:0{width}d}.npy"), shape.numpy())
    np.save(os.path.join(args.out, "template.npy"), template.numpy())
    np.savez(os.path.join(args.out, "truth.npz"),
             centres=noise.centres.numpy(), local_covariance=noise.local_covariance.numpy(),
             radius=args.radius, obs_sigma=args.obs_sigma,
             landmark_covariance=landmark_covariance.numpy(),
             covariance=covariance.numpy(), landmark_mean=reference.mean(0).numpy())
    with open(os.path.join(args.out, "synthetic.meta.json"), "w") as f:
        json.dump({"dataset": "synthetic, sampled by scripts/synthesize_cohort.py",
                   "template": args.template, "drift": "zero",
                   "noise": "kernel_grid per_centre_matrix, designed (see script)",
                   **{k: v for k, v in vars(args).items() if k != "template"}}, f, indent=2)

    spread = math.sqrt(float((shapes - template).pow(2).sum(-1).mean()))
    print(f"{args.n} shapes -> {args.out}; RMS distance to the template {spread:.4g} "
          f"(lambda {args.amplitude:g} -> {args.amplitude * (1 + args.growth):g}, "
          f"anisotropy {args.anisotropy:g}, sigma_obs {args.obs_sigma:g})")


if __name__ == "__main__":
    main()
