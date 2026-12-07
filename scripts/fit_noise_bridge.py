"""Fit a compact landmark noise field by guided-bridge Monte Carlo EM.

The E-step draws endpoint-conditioned Brownian paths with the existing Gaussian
guide and corrects them by the exact prior/proposal path-density ratio. The M-step
replays those latent Brownian paths under a candidate noise field and maximises the
Gaussian endpoint observation likelihood. The drift is fixed at zero so it cannot
explain variation that should be attributed to noise.

    python scripts/fit_noise_bridge.py --pca-init
    python scripts/fit_noise_bridge.py --resume outputs/hands/bridge_em/final.pt \\
        --bridges 64 --iterations 10
"""

import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.resnet_lddmm.resnet_flow.assembly import build_flow, set_default_dtype  # noqa: E402
from src.resnet_lddmm.resnet_flow.cli import load_config  # noqa: E402
from src.resnet_lddmm.resnet_flow.controls.guided import GuidedControl  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.fields.base import VelocityField  # noqa: E402
from src.resnet_lddmm.resnet_flow.generate import sample_prior  # noqa: E402
from src.resnet_lddmm.resnet_flow.noise_fields import BrownianPath, PathSampler  # noqa: E402
from synthesize_fitted import fitted_mixing  # noqa: E402


class ZeroDrift(VelocityField):
    """The noise-only model used for this parameter-identification experiment."""

    def __init__(self, spatial_dim):
        super().__init__()
        self.spatial_dim = spatial_dim

    def forward(self, x, step=None, code=None):
        return torch.zeros_like(x)


def bridge_e_step(flow, template, targets, obs_sigma, bridges, seed, quotient="none",
                  shape_batch=4):
    """Importance-sample latent Brownian paths conditional on each observed endpoint."""
    S, N, D = targets.shape
    sampler = PathSampler(seed)
    all_paths = torch.zeros(flow.path_spec(S * bridges).shape, dtype=targets.dtype,
                            device=targets.device)
    log_weights = targets.new_empty((S, bridges))
    for start in range(0, S, shape_batch):
        stop = min(start + shape_batch, S)
        local = stop - start
        B = local * bridges
        local_targets = targets[start:stop].repeat_interleave(bridges, dim=0)
        local_template = template.expand(B, -1, -1)
        ids = torch.arange(local, device=targets.device).repeat_interleave(bridges)
        control = GuidedControl(
            num_shapes=local,
            steps=flow.num_steps,
            channels=flow.noise.channels,
            obs_sigma=obs_sigma,
            correction=False,
            quotient=quotient,
            refresh_every=1,
        ).to(targets.device).bind(flow, None, local_template, local_targets, ids)
        path = sampler.sample(flow.path_spec(B), dtype=targets.dtype, device=targets.device)
        realization = flow.realize(None, path, control=control, record_bridge=True)
        with torch.no_grad():
            endpoint = realization(local_template).end
        effective = torch.zeros_like(path.dw)
        for k, r, dw in realization.dynamics.bridge_increments:
            effective[k, r] = dw.detach()
        all_paths[:, :, start * bridges:stop * bridges] = effective
        log_ratio = torch.stack(realization.dynamics.bridge_log_ratios).sum(0)
        residual = (endpoint - local_targets).reshape(B, -1)
        log_obs = -0.5 * residual.square().sum(-1) / (obs_sigma ** 2)
        log_weights[start:stop] = (log_ratio + log_obs).reshape(local, bridges)
    normalized = torch.softmax(log_weights, dim=1)
    ess = normalized.square().sum(1).reciprocal()
    log_evidence = torch.logsumexp(log_weights, dim=1) - np.log(bridges)
    posterior_paths = BrownianPath(all_paths, grid=flow.path_spec(1).grid)
    return posterior_paths, normalized.detach().reshape(-1), {
        "mean_log_evidence": float(log_evidence.mean()),
        "ess_median": float(ess.median()),
        "ess_min": float(ess.min()),
        "log_weights": log_weights.detach().cpu().numpy(),
    }


def m_step(flow, template, targets, paths, weights, obs_sigma, steps, lr, clip,
           shape_batch=4):
    """Maximise complete-data observation likelihood for the sampled latent paths."""
    bridges = paths.batch // targets.shape[0]
    parameters = [p for p in flow.noise.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=lr)
    weights = weights.to(targets)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        weighted_ll = 0.0
        for start in range(0, targets.shape[0], shape_batch):
            stop = min(start + shape_batch, targets.shape[0])
            local = stop - start
            B = local * bridges
            local_targets = targets[start:stop].repeat_interleave(bridges, dim=0)
            local_template = template.expand(B, -1, -1)
            local_paths = BrownianPath(paths.dw[:, :, start * bridges:stop * bridges],
                                       grid=paths.grid)
            endpoint = flow.realize(None, local_paths)(local_template).end
            residual = (endpoint - local_targets).reshape(B, -1)
            log_likelihood = -0.5 * residual.square().sum(-1) / (obs_sigma ** 2)
            local_weights = weights[start * bridges:stop * bridges]
            loss = -(local_weights * log_likelihood).sum() / targets.shape[0]
            loss.backward()
            weighted_ll -= float(loss.detach())
        torch.nn.utils.clip_grad_norm_(parameters, clip)
        optimizer.step()
        history.append(weighted_ll)
    return history


def covariance_report(data, samples):
    """Trace and data-PC variance ratios for endpoint sample diagnostics."""
    X = (data - data.mean(0)).reshape(len(data), -1).double()
    Y = (samples - samples.mean(0)).reshape(len(samples), -1).double()
    Cx = X.T @ X / max(len(X) - 1, 1)
    Cy = Y.T @ Y / max(len(Y) - 1, 1)
    values, vectors = torch.linalg.eigh(Cx)
    values, vectors = values.flip(0), vectors.flip(1)
    ratios = torch.einsum("ik,ij,jk->k", vectors, Cy, vectors) / values.clamp_min(1e-12)
    return {
        "trace_ratio": float(Cy.trace() / Cx.trace()),
        "data_pc_variance_ratios": ratios[:10].cpu().tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/hands/bridge_em.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--iterations", type=int, default=8, help="outer EM iterations")
    parser.add_argument("--bridges", type=int, default=8, help="paths per observed hand")
    parser.add_argument("--mstep-steps", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=100.0)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shape-batch", type=int, default=4,
                        help="hands per bridge/M-step minibatch")
    parser.add_argument("--resume", default=None, help="bridge-EM checkpoint to continue")
    parser.add_argument("--pca-init", action="store_true",
                        help="warm-start mixing coefficients from empirical PCA loadings")
    parser.add_argument("--init-only", action="store_true",
                        help="evaluate and sample the initial field without running bridge EM")
    parser.add_argument("--ridge", type=float, default=1e-4,
                        help="relative ridge for the optional PCA warm start")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if (args.iterations < 1 and not args.init_only) or args.bridges < 2 or args.mstep_steps < 1:
        parser.error("iterations and mstep-steps must be positive; bridges must be >= 2")

    cfg = load_config(args.config)
    out = args.out or cfg.output_dir
    cfg.output_dir = out
    set_default_dtype(cfg)
    device = torch.device(args.device)
    cohort, template_shape, transform = load_cohort(cfg)
    data = torch.stack([shape.points[0] for shape in cohort]).to(device)
    template = template_shape.points.to(device)
    flow = build_flow(cfg).to(device)
    flow.eval()
    flow.field = ZeroDrift(cfg.dim).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        flow.noise.load_state_dict(state["noise"])
    elif args.pca_init:
        if not flow.noise.is_mixing:
            parser.error("--pca-init requires noise.amplitudes: mixing")
        with torch.no_grad():
            flow.noise.mixing.copy_(fitted_mixing(flow.noise, template, data, args.ridge))
    # Fix the global scale in mixing mode; otherwise it is exchangeable with the
    # norm of the learned channel coefficients.
    if flow.noise.is_mixing:
        flow.noise.log_amplitude.requires_grad_(False)

    noise_parameters = [p for p in flow.noise.parameters() if p.requires_grad]
    if not noise_parameters:
        raise ValueError("bridge EM needs noise.learn: true")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    history = []
    initialization = "PCA loading warm start" if args.pca_init else "random"
    if args.resume:
        resume_dir = os.path.dirname(os.path.abspath(args.resume))
        history_path = os.path.join(resume_dir, "history.json")
        report_path = os.path.join(resume_dir, "report.json")
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
        if os.path.exists(report_path):
            with open(report_path) as f:
                initialization = json.load(f).get("initialization", "continued checkpoint")
        else:
            initialization = "continued checkpoint"
    first_iteration = len(history)
    for local_iteration in range(0 if args.init_only else args.iterations):
        iteration = first_iteration + local_iteration
        paths, weights, e_stats = bridge_e_step(
            flow, template, data, cfg.loss.sigma, args.bridges,
            args.seed + iteration, cfg.loss.quotient, args.shape_batch)
        m_values = m_step(flow, template, data, paths, weights, cfg.loss.sigma,
                          args.mstep_steps, args.lr, args.clip, args.shape_batch)
        row = {"iteration": iteration, **{k: v for k, v in e_stats.items()
                                            if k != "log_weights"},
               "m_step_log_likelihood_start": m_values[0],
               "m_step_log_likelihood_end": m_values[-1]}
        history.append(row)
        print(f"EM {iteration + 1:02d}/{first_iteration + args.iterations}: "
              f"log evidence {row['mean_log_evidence']:.3f}, "
              f"bridge ESS median/min {row['ess_median']:.2f}/{row['ess_min']:.2f}, "
              f"M-step ll {m_values[0]:.3f} -> {m_values[-1]:.3f}")
        torch.save({"noise": flow.noise.state_dict(), "iteration": iteration,
                    "config": cfg.as_dict() if hasattr(cfg, "as_dict") else None},
                   os.path.join(out, f"step_{iteration + 1:03d}.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    with torch.no_grad():
        latent = sample_prior(flow, template, args.eval_samples, seed=args.seed + 10000)
        observed = latent + cfg.loss.sigma * torch.randn(
            latent.shape, dtype=latent.dtype, device=latent.device,
            generator=torch.Generator(device=latent.device).manual_seed(args.seed + 10001))
        raw_samples = transform.invert(observed).cpu().numpy()
        raw_data = transform.invert(data).cpu().numpy()
        raw_template = transform.invert(template[0]).cpu().numpy()
    report = covariance_report(data, observed)
    report.update({"bridge_iterations": len(history), "last_run_iterations": 0 if args.init_only else args.iterations,
                   "bridges_per_shape": args.bridges,
                   "mstep_steps": args.mstep_steps, "noise_centres": flow.noise.num_centres,
                   "brownian_channels": flow.noise.channels,
                   "initialization": initialization,
                   "init_only": args.init_only,
                   "pca_ridge": args.ridge if args.pca_init else None,
                   "shape_batch": args.shape_batch,
                   "mean_log_evidence": history[-1]["mean_log_evidence"] if history else None,
                   "bridge_ess_median": history[-1]["ess_median"] if history else None})
    os.makedirs(os.path.join(out, "shapes"), exist_ok=True)
    width = len(str(min(len(raw_samples), 40)))
    for i, shape in enumerate(raw_samples[:40]):
        np.save(os.path.join(out, "shapes", f"shape_{i:0{width}d}.npy"), shape)
    np.save(os.path.join(out, "template.npy"), raw_template)
    np.savez(os.path.join(out, "samples.npz"), samples=raw_samples,
             data=raw_data, template=raw_template)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    torch.save({"noise": flow.noise.state_dict(), "config": dataclasses.asdict(cfg)},
               os.path.join(out, "final.pt"))
    print(f"endpoint variance ratio {report['trace_ratio']:.3f}; "
          f"data-PC ratios {np.round(report['data_pc_variance_ratios'], 2)}")
    print(f"bridge EM artifacts -> {out}")


if __name__ == "__main__":
    main()
