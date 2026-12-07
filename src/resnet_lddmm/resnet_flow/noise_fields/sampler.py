"""PathSampler: where Brownian paths come from.

Owns its own torch.Generator, so the noise is a separate random stream: switching
noise on does not shift the subsample, augmentation or initialisation draws that
share the global RNG, and a deterministic and a stochastic run stay comparable
draw for draw everywhere else.

Not an nn.Module and not part of a flow: the stepper owns it, the way it owns the
subsample draw. Its train/eval switch decides whether eval sees noise at all.
"""

import torch

from src.resnet_lddmm.resnet_flow.noise_fields.path import BrownianPath, PathSpec

# "sample": fresh N(0, dt/R) increments; "zero": the zero path, i.e. the drift alone.
POLICIES = ("sample", "zero")


class PathSampler:
    """Draws BrownianPaths from a private generator, per a train/eval policy.

    Paths are drawn on the CPU and then moved, so a seed gives the same path on
    every device.
    """

    def __init__(self, seed=None, *, train_policy: str = "sample", eval_policy: str = "zero"):
        """
        Args:
            seed: int for a reproducible stream, None for a fresh nondeterministic one
            train_policy: one of POLICIES, used in train()
            eval_policy: one of POLICIES, used in eval(); "zero" makes eval metrics
                the drift's, comparable across evaluations
        """
        for name, policy in (("train_policy", train_policy), ("eval_policy", eval_policy)):
            if policy not in POLICIES:
                raise ValueError(f"{name} must be one of {POLICIES}, got {policy!r}")
        self.train_policy = train_policy
        self.eval_policy = eval_policy
        self.training = True

        self.generator = torch.Generator()
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(int(seed))

    @property
    def policy(self) -> str:
        return self.train_policy if self.training else self.eval_policy

    def train(self, mode: bool = True) -> "PathSampler":
        self.training = bool(mode)
        return self

    def eval(self) -> "PathSampler":
        return self.train(False)

    def sample(self, spec: PathSpec, dtype=None, device=None) -> BrownianPath:
        """One path per shape, under the current policy.

        Args:
            spec: the flow's PathSpec for this batch
            dtype: defaults to torch's default dtype
            device: where the path is used; drawn on the CPU regardless

        Returns:
            BrownianPath with dw [K, R, B, J]
        """
        dtype = dtype or torch.get_default_dtype()
        if self.policy == "zero" or spec.channels == 0:
            return BrownianPath.zeros(spec, dtype=dtype, device=device)
        dw = torch.randn(spec.shape, generator=self.generator, dtype=dtype)
        if spec.grid is None:
            dw = dw * spec.increment_variance ** 0.5
        else:
            # Each increment scaled by its own substep; 0 where a block has no substep r.
            dw = dw * spec.variances(dtype).sqrt()[:, :, None, None]
        return BrownianPath(dw.to(device) if device is not None else dw, grid=spec.grid)

    # -- checkpointing ------------------------------------------------------

    def state_dict(self) -> dict:
        """The generator state, so a resumed run continues the same stream."""
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: dict):
        self.generator.set_state(state["generator"])
