"""OpenLoopControl: a free control u_i(t) per shape, piecewise constant per drift block."""

import torch
import torch.nn as nn

from src.resnet_lddmm.resnet_flow.controls.base import PathControl, copies


class OpenLoopControl(PathControl):
    """A table u[i, k] ∈ R^J: shape i's control during drift block k.

    Open loop: u does not see where the points are, so it can only SHIFT the noise.
    The posterior then keeps the prior's full spread around a moved mean, the
    likelihood charges that spread as misfit, and the noise amplitude is estimated
    too small -- in the linear-Gaussian limit λ² = σ_obs·|r| − σ_obs² instead of
    r² − σ_obs², and λ = 0 if σ_obs is learned as well. It is the baseline, and the
    learned correction inside GuidedControl.

    Zero-initialised: every shape starts at the prior.
    """

    def __init__(self, num_shapes: int, steps: int, channels: int):
        """
        Args:
            num_shapes: cohort size
            steps: K, drift blocks
            channels: J, the noise field's Brownian channels
        """
        super().__init__()
        self.table = nn.Parameter(torch.zeros(num_shapes, steps, channels))

    def bind(self, flow, code, template, targets, shape_ids):
        table = self.table[shape_ids]                              # [B, K, J]
        B = table.shape[0]

        def control(k, r, here):
            m = copies(here.points, B)
            return table[:, k] if m == 1 else table[:, k].repeat(m, 1)

        return control

    def extra_repr(self) -> str:
        n, K, J = self.table.shape
        return f"shapes={n}, steps={K}, channels={J}"
