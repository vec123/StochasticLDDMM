"""PathControl ABC: how a variational posterior steers each shape's Brownian path."""

import abc
from typing import Callable, Union

import torch.nn as nn
from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators.dynamics import Steering
from src.resnet_lddmm.resnet_flow.noise_fields import NoiseAt

# u(k, r, here) -> [B, J]: the control rate of substep r of drift block k, with
# here = noise.at(q) the noise field at the substep's start points q (here.points);
# or a Steering, the rate with the increment's narrowed spread.
Control = Callable[[int, int, NoiseAt], Union[Tensor, Steering]]


class PathControl(nn.Module, abc.ABC):
    """One control per cohort shape, bound to a training batch each step.

    Its parameters are part of the model like codes are: trained with the
    variational objective, checkpointed as the "controls" part.
    """

    @abc.abstractmethod
    def bind(self, flow, code, template: Tensor, targets: Tensor, shape_ids: Tensor) -> Control:
        """The control of one batch, for flow.realize(..., control=...).

        The control also steers m copies of the batch stacked along it -- points
        [m·B, N, D], copy after copy, as the stepper flows its m Monte Carlo paths
        in one pass -- and then returns [m·B, J].

        Args:
            flow: the Flow being trained
            code: its code for this batch (None for an unconditioned drift)
            template: [B, N, D] the template, broadcast to the batch
            targets: [B, N, D] the batch's shapes, in correspondence with it
            shape_ids: [B] the shapes' cohort indices

        Returns:
            u(k, r, here) -> [B, J], or [m·B, J] for m stacked copies; or a
            Steering of those rows
        """


def copies(points: Tensor, batch: int) -> int:
    """m, the stacked copies of a batch of ``batch`` shapes that ``points`` holds."""
    rows = points.shape[0]
    if rows % batch:
        raise ValueError(f"the control was bound to {batch} shapes but steers {rows} rows, "
                         f"which is not a whole number of copies of them")
    return rows // batch
