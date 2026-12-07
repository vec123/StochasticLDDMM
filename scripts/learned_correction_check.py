"""Does a better posterior change which noise model the ELBO prefers?

On the real hands the bound prefers the trained mixing model (0.3 of the data's
variance) over the fitted one (0.9, scripts/synthesize_fitted.py) by about 20 nats
per shape. Either the guided posterior approximates the fitted model's paths much
worse -- the bound's gap, which a better posterior closes -- or maximum likelihood
with this model really prefers the narrow one, and no better posterior gives the
covariance match.

For each model, frozen, this scores the bound with the guide alone, then trains a
closed-loop correction on top of it and scores again on the same paths. The
correction is a network u_φ(t, x − x̄_t, (S − x̄₁) − (x − x̄_t)) added to the guide's
rate (the increments keep the guide's narrowed spread), zero at the start, shared
by all shapes. If the fitted model then scores better than the trained one, the gap
was the approximation's and a learned correction is the fix.

Both models share the run's noise grid and integrator; the fitted one has the drift
off. Takes about 6 minutes per model on the CPU at the defaults.

From the repository root:

    python scripts/learned_correction_check.py
    python scripts/learned_correction_check.py outputs/hands/variational_mixing_kinetic5e7 --steps 800
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from noise_report import load_run  # noqa: E402
from synthesize_fitted import fitted_mixing  # noqa: E402
from src.resnet_lddmm.resnet_flow.controls.guided import GuidedControl  # noqa: E402
from src.resnet_lddmm.resnet_flow.data import load_cohort  # noqa: E402
from src.resnet_lddmm.resnet_flow.integrators.dynamics import Steering  # noqa: E402
from src.resnet_lddmm.resnet_flow.noise_fields.sampler import PathSampler  # noqa: E402


class Correction(nn.Module):
    """u_φ(t, stray, residual) -> [B, J], zero at the start."""

    def __init__(self, coordinates, channels, feature_scale, output_scale, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1 + 2 * coordinates, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.feature_scale, self.output_scale = feature_scale, output_scale

    def forward(self, t, stray, residual):
        x = torch.cat([torch.full_like(stray[:, :1], t),
                       self.feature_scale * stray, self.feature_scale * residual], -1)
        return self.output_scale * self.net(x)


class Posterior:
    """The committed guide, plus an optional correction on its rate."""

    def __init__(self, flow, template, targets, obs_sigma):
        self.flow, self.template, self.targets = flow, template, targets
        B, N, D = targets.shape
        self.guide = GuidedControl(B, flow.num_steps, flow.noise.channels, obs_sigma,
                                   correction=False)
        with torch.no_grad():
            self.reference = flow.realize(None)(template[:1]).points
        self.goal = (targets - self.reference[-1]).reshape(B, N * D)

    def control(self, net=None, rates=None):
        flow, B = self.flow, self.targets.shape[0]
        K, grid, reference = flow.num_steps, flow.path_spec(B), self.reference
        base = self.guide.bind(flow, None, self.template, self.targets, torch.arange(B))

        def control(k, r, here):
            steering = base(k, r, here)
            if rates is not None:
                rates.append(steering.rate.detach().pow(2).mean())
            if net is None:
                return steering
            s = grid.start(k, r)
            stray = (here.points - (reference[k] + s * (reference[k + 1] - reference[k])))
            stray = stray.reshape(B, -1)
            correction = net((k + s) / K, stray, self.goal - stray)
            return Steering(steering.rate + correction, steering.spread)

        return control

    def negative_elbo(self, control, seed, obs_sigma):
        """−ELBO per shape for one path per shape, [B] (without the likelihood's constant)."""
        B = self.targets.shape[0]
        path = PathSampler(seed).sample(self.flow.path_spec(B))
        trajectory = self.flow.realize(None, path, control=control)(self.template)
        data = (trajectory.end - self.targets).pow(2).sum((-1, -2)) / (2 * obs_sigma ** 2)
        return data + trajectory.control_energy


def score(posterior, net, seeds, obs_sigma):
    with torch.no_grad():
        values = [posterior.negative_elbo(posterior.control(net), seed, obs_sigma).mean()
                  for seed in seeds]
    return float(torch.stack(values).mean())


def check(name, flow, template, targets, args, obs_sigma):
    posterior = Posterior(flow, template, targets, obs_sigma)
    evaluation = range(1000, 1000 + args.eval_paths)
    rates = []
    with torch.no_grad():
        posterior.negative_elbo(posterior.control(rates=rates), 0, obs_sigma)
    before = score(posterior, None, evaluation, obs_sigma)
    print(f"[{name}] guide alone: {before:.1f}", flush=True)

    torch.manual_seed(args.seed)
    N, D = targets.shape[1:]
    net = Correction(N * D, flow.noise.channels, float(1.0 / posterior.goal.std()),
                     float(torch.stack(rates).mean().sqrt()))
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    start, recent = time.time(), []
    for step in range(args.steps):
        control = posterior.control(net)
        loss = torch.stack([posterior.negative_elbo(control, 10_000 + args.paths * step + m,
                                                    obs_sigma).mean()
                            for m in range(args.paths)]).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 100.0)
        optimizer.step()
        recent = (recent + [float(loss)])[-25:]
        if step % 25 == 0 or step == args.steps - 1:
            print(f"  [{name}] step {step:4d}: {sum(recent) / len(recent):.1f} "
                  f"({(time.time() - start) / (step + 1):.2f} s/step)", flush=True)
    after = score(posterior, net, evaluation, obs_sigma)
    print(f"[{name}] guide + learned correction: {after:.1f} (was {before:.1f})", flush=True)
    return {"guide alone": before, "guide + learned correction": after}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", nargs="?", default="outputs/hands/variational_mixing_kinetic5e7",
                        help="a trained mixing run")
    parser.add_argument("--step", type=int, default=None, help="its checkpoint (default: latest)")
    parser.add_argument("--steps", type=int, default=400, help="training steps of the correction")
    parser.add_argument("--paths", type=int, default=2, help="paths per shape per step")
    parser.add_argument("--eval-paths", type=int, default=16, help="paths per shape to score")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ridge", type=float, default=1e-4, help="of the fitted model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/hands/learned_correction_check.json")
    args = parser.parse_args(argv)

    cfg, flow, checkpoint = load_run(args.run, args.step)
    if cfg.noise.amplitudes != "mixing":
        parser.error(f"the run's noise is {cfg.noise.amplitudes!r}; the fitted model is a mixing field")
    for p in flow.parameters():
        p.requires_grad_(False)
    cohort, template, _ = load_cohort(cfg)
    targets = torch.stack([s.points[0] for s in cohort])
    template = template.points.expand(len(targets), -1, -1)
    obs_sigma = cfg.loss.sigma

    results = {"run": args.run, "checkpoint": str(checkpoint), "steps": args.steps,
               "paths": args.paths, "eval paths": args.eval_paths,
               "trained": check("trained", flow, template, targets, args, obs_sigma)}
    with torch.no_grad():
        for p in flow.field.parameters():
            p.zero_()
        flow.noise.mixing.copy_(fitted_mixing(flow.noise, template[:1], targets, args.ridge))
    results["fitted, drift off"] = check("fitted", flow, template, targets, args, obs_sigma)

    before = results["fitted, drift off"]["guide alone"] - results["trained"]["guide alone"]
    after = (results["fitted, drift off"]["guide + learned correction"]
             - results["trained"]["guide + learned correction"])
    results["fitted minus trained"] = {"guide alone": before, "guide + learned correction": after}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n-ELBO per shape (nats, lower is better)      trained   fitted   fitted - trained")
    for key in ("guide alone", "guide + learned correction"):
        print(f"  {key:40s} {results['trained'][key]:7.1f}  {results['fitted, drift off'][key]:7.1f}"
              f"  {results['fitted minus trained'][key]:+9.1f}")
    print(f"-> {args.out}")
    if not math.isfinite(after):
        return
    print("The fitted model now scores better: the gap was the approximation's." if after < 0 else
          "The trained model still scores better: see how far the difference moved.")


if __name__ == "__main__":
    main()
