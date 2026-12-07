"""Maximum-likelihood fitting of a mixing noise field by guided bridge sampling.

The likelihood for each observed endpoint is estimated with importance sampling
under a parameter-dependent guided bridge. PCA initialization is optional and is
used for the hand cohort experiments.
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
from src.resnet_lddmm.resnet_flow.noise_fields import PathSampler  # noqa: E402
from synthesize_fitted import fitted_mixing  # noqa: E402


class ZeroDrift(VelocityField):
    def __init__(self, spatial_dim):
        super().__init__()
        self.spatial_dim = spatial_dim

    def forward(self, x, step=None, code=None):
        return torch.zeros_like(x)


def bridge_log_likelihood(flow, template, targets, obs_sigma, bridges, seed,
                          quotient="none", shape_batch=2):
    """Return the pathwise importance estimate of each endpoint log likelihood."""
    scores, ess_values = [], []
    sampler = PathSampler(seed)
    for start in range(0, len(targets), shape_batch):
        stop = min(start + shape_batch, len(targets))
        local = stop - start
        batch = local * bridges
        y = targets[start:stop].repeat_interleave(bridges, dim=0)
        x0 = template.expand(batch, -1, -1)
        ids = torch.arange(local, device=targets.device).repeat_interleave(bridges)
        guide = GuidedControl(local, flow.num_steps, flow.noise.channels, obs_sigma,
                              correction=False, quotient=quotient).to(targets.device)
        guide = guide.bind(flow, None, x0, y, ids)
        base_path = sampler.sample(flow.path_spec(batch), dtype=targets.dtype,
                                   device=targets.device)
        realization = flow.realize(None, base_path, control=guide, record_bridge=True)
        endpoint = realization(x0).end
        log_ratio = torch.stack(realization.dynamics.bridge_log_ratios).sum(0)
        residual = (endpoint - y).reshape(batch, -1)
        log_obs = -0.5 * residual.square().sum(-1) / obs_sigma**2
        log_w = (log_ratio + log_obs).reshape(local, bridges)
        scores.append(torch.logsumexp(log_w, dim=1) - np.log(bridges))
        w = torch.softmax(log_w.detach(), dim=1)
        ess_values.append(w.square().sum(1).reciprocal())
    return torch.cat(scores), torch.cat(ess_values)


def evaluate(flow, template, targets, cfg, bridges, seed, quotient, repeats=3):
    estimates, esses = [], []
    for r in range(repeats):
        with torch.no_grad():
            ll, ess = bridge_log_likelihood(
                flow, template, targets, cfg.loss.sigma, bridges, seed + r,
                quotient, shape_batch=2)
        estimates.append(ll.cpu())
        esses.append(ess.cpu())
    matrix = torch.stack(estimates)
    return {
        "mean_log_likelihood": float(matrix.mean()),
        "mc_se_across_repeats": float(matrix.mean(1).std(unbiased=True) / repeats**0.5),
        "bridge_ess_median": float(torch.cat(esses).median()),
        "bridge_ess_min": float(torch.cat(esses).min()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/hands/bridge_em.yaml")
    p.add_argument("--out", default="outputs/hands/bridge_ml")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--bridges", type=int, default=32)
    p.add_argument("--eval-bridges", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--shape-batch", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--eval-repeats", type=int, default=3)
    p.add_argument("--compare-checkpoint", default=None,
                   help="evaluate PCA initialization against this fitted noise state and exit")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    cfg.output_dir = args.out
    set_default_dtype(cfg)
    device = torch.device(args.device)
    cohort, template_shape, _ = load_cohort(cfg)
    data = torch.stack([shape.points[0] for shape in cohort]).to(device)
    template = template_shape.points.to(device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    perm = torch.randperm(len(data), generator=gen, device=device)
    n_train = max(2, int(round(0.6 * len(data))))
    n_val = max(2, int(round(0.2 * len(data))))
    train, val, test = (data[perm[:n_train]], data[perm[n_train:n_train + n_val]],
                        data[perm[n_train + n_val:]])

    flow = build_flow(cfg).to(device)
    flow.eval()
    flow.field = ZeroDrift(cfg.dim).to(device)
    if not flow.noise.is_mixing or not flow.noise.learn:
        p.error("this experiment requires a learnable mixing noise field")
    with torch.no_grad():
        flow.noise.mixing.copy_(fitted_mixing(flow.noise, template, train, args.ridge))
    flow.noise.log_amplitude.requires_grad_(False)
    parameters = [flow.noise.mixing]
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    history = []

    initial_val = evaluate(flow, template, val, cfg, args.eval_bridges,
                           args.seed + 50000, cfg.loss.quotient, args.eval_repeats)
    # Save the PCA-only field before optimization for an exact reproducible baseline.
    torch.save({"noise": flow.noise.state_dict()}, os.path.join(args.out, "pca_init.pt"))
    if args.compare_checkpoint:
        initial_test = evaluate(flow, template, test, cfg, args.eval_bridges,
                                args.seed + 60000, cfg.loss.quotient, args.eval_repeats)
        fitted = torch.load(args.compare_checkpoint, map_location=device, weights_only=False)
        flow.noise.load_state_dict(fitted["noise"])
        fitted_test = evaluate(flow, template, test, cfg, args.eval_bridges,
                               args.seed + 60000, cfg.loss.quotient, args.eval_repeats)
        print(json.dumps({"pca_initialization_test": initial_test,
                          "fitted_field_test": fitted_test}, indent=2))
        return
    best = initial_val["mean_log_likelihood"]
    best_state = {k: v.detach().clone() for k, v in flow.noise.state_dict().items()}
    best_iteration = 0
    for it in range(args.iterations):
        optimizer.zero_grad(set_to_none=True)
        ll, ess = bridge_log_likelihood(
            flow, template, train, cfg.loss.sigma, args.bridges,
            args.seed + it, cfg.loss.quotient, shape_batch=args.shape_batch)
        loss = -ll.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 100.0)
        optimizer.step()
        row = {"iteration": it + 1, "train_log_likelihood": float(ll.detach().mean()),
               "bridge_ess_median": float(ess.detach().median()),
               "bridge_ess_min": float(ess.detach().min())}
        history.append(row)
        if (it + 1) % 5 == 0 or it + 1 == args.iterations:
            val_score = evaluate(flow, template, val, cfg, args.eval_bridges,
                                 args.seed + 50000, cfg.loss.quotient, args.eval_repeats)
            row["validation"] = val_score
            print(f"ML {it + 1:02d}/{args.iterations}: train {row['train_log_likelihood']:.3f}, "
                  f"val {val_score['mean_log_likelihood']:.3f} +/- "
                  f"{val_score['mc_se_across_repeats']:.3f}, "
                  f"ESS {row['bridge_ess_median']:.1f}/{row['bridge_ess_min']:.1f}")
            if val_score["mean_log_likelihood"] > best:
                best = val_score["mean_log_likelihood"]
                best_iteration = it + 1
                best_state = {k: v.detach().clone() for k, v in flow.noise.state_dict().items()}
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    if best_state is not None:
        flow.noise.load_state_dict(best_state)
    final_val = evaluate(flow, template, val, cfg, args.eval_bridges,
                         args.seed + 50000, cfg.loss.quotient, args.eval_repeats)
    initial_test = evaluate(flow, template, test, cfg, args.eval_bridges,
                            args.seed + 60000, cfg.loss.quotient, args.eval_repeats)
    final_test = evaluate(flow, template, test, cfg, args.eval_bridges,
                          args.seed + 60000, cfg.loss.quotient, args.eval_repeats)
    report = {"method": "guided bridge importance-sampling maximum likelihood",
              "initialization": "PCA loadings on training split",
              "train_shapes": len(train), "validation_shapes": len(val),
              "test_shapes": len(test),
              "initial_validation": initial_val, "final_validation": final_val,
              "initial_test": initial_test, "final_test": final_test,
              "selected_iteration": best_iteration,
              "iterations": args.iterations, "bridges": args.bridges,
              "eval_bridges": args.eval_bridges, "learning_rate": args.lr,
              "seed": args.seed, "ridge": args.ridge}
    torch.save({"noise": flow.noise.state_dict()}, os.path.join(args.out, "best.pt"))
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"validation log likelihood: {initial_val['mean_log_likelihood']:.3f} -> "
          f"{final_val['mean_log_likelihood']:.3f}; test: "
          f"{initial_test['mean_log_likelihood']:.3f} -> "
          f"{final_test['mean_log_likelihood']:.3f}; saved {args.out}")


if __name__ == "__main__":
    main()
