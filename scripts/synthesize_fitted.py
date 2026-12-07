"""Sample a synthetic landmark cohort from the hands' FITTED model, to check that
stochastic_lddmm training recovers a model it can represent.

The fitted model has zero drift and mixing noise (noise.amplitudes: mixing) fitted
by least squares to the cohort's covariance: σ(x) equals the data's principal
loadings of each landmark wherever that landmark goes -- the template, every shape
and the midpoints between them -- with a ridge relative to the kernel Gram's scale.
Flowed with the run's own integrator it reproduces the cohort's landmark covariance
closely (on the hands: 0.9 of the data's variance, d_AI 0.5). Training on shapes
sampled from it should find it again; if it does not, the objective is at fault,
not the model or the data.

Samples are drawn in the run's normalised frame, observation noise N(0, loss.sigma²)
is added there, and the shapes are written back in raw coordinates, so the cohort
loads like the real one. Fit it with the run's config pointed at the new folder,
then compare with scripts/noise_report.py, which reads truth.npz from here.

Writes:
    <out>/shapes/shape_<k>.npy   the cohort
    <out>/template.npy           the template it was flowed from
    <out>/truth.npz              the model's per-landmark and full [N·D, N·D]
                                 covariance and mean, raw units, from --reference
                                 samples without observation noise; obs_sigma (raw);
                                 and the field (mixing, amplitude, in the run's frame)
    <out>/synthetic.meta.json    every parameter

From the repository root:

    python scripts/synthesize_fitted.py outputs/hands/stochastic_lddmm_mixing
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.resnet_lddmm.resnet_flow.assembly import build_flow, set_default_dtype  # noqa: E402
from src.resnet_lddmm.resnet_flow.config import ExperimentCfg  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.generate import sample_prior  # noqa: E402


def fitted_mixing(noise, template, shapes, ridge):
    """The mixing whose σ reproduces the shapes' principal loadings where they go.

    Args:
        noise: the run's KernelGridNoise, amplitudes "mixing"
        template: [1, N, D], shapes: [S, N, D], normalised
        ridge: relative to the mean diagonal of the kernel Gram

    Returns:
        [C, D, J] mixing, for the field's current amplitude λ
    """
    S, N, D = shapes.shape
    J = noise.channels
    centred = (shapes - shapes.mean(0)).reshape(S, -1).double()
    values, vectors = torch.linalg.eigh(centred.T @ centred / (S - 1))
    values, vectors = values.flip(0).clamp(min=0), vectors.flip(1)
    modes = min(S - 1, J)
    loadings = torch.zeros(N * D, J, dtype=torch.float64)
    loadings[:, :modes] = vectors[:, :modes] * values[:modes].sqrt()
    where = torch.cat([template, shapes, 0.5 * (template + shapes)])
    P = where.shape[0]
    with torch.no_grad():
        K = noise._kernel_matrix(where).reshape(P * N, -1).double()      # [P·N, C]
    gram = K.T @ K
    gram = gram + ridge * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=gram.dtype)
    F = torch.linalg.solve(gram, K.T @ loadings.reshape(N, D * J).repeat(P, 1))
    return (F / float(noise.amplitude.flatten()[0])).reshape(-1, D, J)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="a mixing run's output directory (its config.json)")
    parser.add_argument("--out", default="data/hands_fitted_synthetic")
    parser.add_argument("--n", type=int, default=40, help="cohort size")
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", type=int, default=5000,
                        help="samples for the true covariance")
    args = parser.parse_args(argv)

    with open(os.path.join(args.run, "config.json")) as f:
        data = json.load(f)
    data.pop("mode", None)
    cfg = ExperimentCfg.from_dict(data)
    if cfg.noise.amplitudes != "mixing":
        parser.error(f"the run's noise is {cfg.noise.amplitudes!r}; this fits a mixing field")
    set_default_dtype(cfg)
    cohort, template, transform = load_cohort(cfg)
    shapes = torch.stack([s.points[0] for s in cohort])
    flow = build_flow(cfg)
    flow.eval()
    with torch.no_grad():
        for p in flow.field.parameters():                               # zero drift
            p.zero_()
        flow.noise.mixing.copy_(fitted_mixing(flow.noise, template.points, shapes, args.ridge))

        samples = sample_prior(flow, template.points, args.n, seed=args.seed)
        generator = torch.Generator().manual_seed(args.seed + 1)
        samples = samples + cfg.loss.sigma * torch.randn(samples.shape, generator=generator,
                                                         dtype=samples.dtype)
        reference = transform.invert(sample_prior(flow, template.points, args.reference,
                                                  seed=args.seed + 2)).double()
        samples, template_raw = transform.invert(samples), transform.invert(template.points[0])
    centred = reference - reference.mean(0)
    landmark_covariance = torch.einsum("snd,sne->nde", centred, centred) / (args.reference - 1)
    flat = centred.flatten(1)
    covariance = flat.T @ flat / (args.reference - 1)                   # [N·D, N·D]
    obs_sigma = cfg.loss.sigma * float(transform.scale)

    os.makedirs(os.path.join(args.out, "shapes"), exist_ok=True)
    width = len(str(args.n))
    for k, shape in enumerate(samples):
        np.save(os.path.join(args.out, "shapes", f"shape_{k:0{width}d}.npy"), shape.numpy())
    np.save(os.path.join(args.out, "template.npy"), template_raw.numpy())
    np.savez(os.path.join(args.out, "truth.npz"), obs_sigma=obs_sigma,
             landmark_covariance=landmark_covariance.numpy(), covariance=covariance.numpy(),
             landmark_mean=reference.mean(0).numpy(),
             mixing=flow.noise.mixing.detach().numpy(), amplitude=float(flow.noise.amplitude.flatten()[0]))
    with open(os.path.join(args.out, "synthetic.meta.json"), "w") as f:
        json.dump({"dataset": "synthetic, sampled by scripts/synthesize_fitted.py",
                   "run": args.run, "source": cfg.source, "template": cfg.target,
                   "drift": "zero", "noise": "kernel_grid mixing, fitted to the cohort's covariance",
                   "obs_sigma (raw)": obs_sigma, **{k: v for k, v in vars(args).items() if k != "run"}},
                  f, indent=2)

    real = transform.invert(shapes).double()
    real_centred = (real - real.mean(0)).flatten(1)
    ratio = float(covariance.trace() / (real_centred.T @ real_centred / (len(real) - 1)).trace())
    spread = math.sqrt(float((samples - template_raw).pow(2).sum(-1).mean()))
    print(f"{args.n} shapes -> {args.out}; RMS distance to the template {spread:.4g}; "
          f"model variance / the cohort's {ratio:.2f}; sigma_obs {obs_sigma:.4g} (raw)")


if __name__ == "__main__":
    main()
