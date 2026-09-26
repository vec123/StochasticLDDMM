"""FlowRealization: one step's deformation, a flow bound to its code."""

from typing import Optional

from torch import Tensor

from src.resnet_lddmm.integrators.trajectory import Trajectory


class FlowRealization:
    """The deformation of ONE training step: a flow bound to the code it runs with.

    Everything that deforms points during a step -- the mapping error (forward and
    inverse), the landmark and equivariance terms, the full-resolution export, the
    apply chunks -- applies THIS object instead of reassembling ``(flow, code)``
    itself. "Every consumer applies the same map" then holds by construction
    rather than by each call site passing the right code, which is also what will
    let the stochastic flow share one Brownian path across all of them.

    Not an nn.Module: it owns no parameters, only references. The flow's
    parameters stay live, so gradients reach them through every application.

    Build one with ``flow.realize(code)``; this is the only way a flow is applied.
    """

    def __init__(self, flow, code: Optional[Tensor] = None):
        """Bind a flow to a code.

        Args:
            flow: a Flow (NeuralODEFlow or IdentityFlowWrapper)
            code: [B, n_z] per-shape code, or None for an unconditioned field
        """
        self.flow = flow
        self.code = code

    @property
    def field(self):
        """The velocity field this realization integrates."""
        return self.flow.field

    @property
    def batch(self) -> Optional[int]:
        """Shapes this realization deforms at once; None when any batch is accepted."""
        return None if self.code is None else self.code.shape[0]

    def expand(self, points: Tensor) -> Tensor:
        """Broadcast a single cloud across this realization's batch.

        A cohort flows one template [1, N, D] under B codes; this is the one place
        that broadcast is defined. Returns ``points`` itself when no broadcast is
        needed.

        Args:
            points: [1, N, D] or [B, N, D]

        Returns:
            [B, N, D] (a view when broadcast)

        Raises:
            ValueError: points carry a batch that is neither 1 nor this batch
        """
        batch = self.batch
        if batch is None or points.shape[0] == batch:
            return points
        if points.shape[0] == 1:
            return points.expand(batch, -1, -1)
        raise ValueError(
            f"points carry a batch of {points.shape[0]} but this realization "
            f"deforms {batch} shapes; pass one cloud to broadcast, or {batch}."
        )

    def __call__(self, points: Tensor) -> Trajectory:
        """Deform points forward: phi(points).

        Args:
            points: [1, N, D] or [B, N, D]

        Returns:
            Trajectory with points [K+1, B, N, D]
        """
        return self.flow._integrate(self.expand(points), self.code)

    def inverse(self, points: Tensor) -> Trajectory:
        """Deform points backward: phi^-1(points).

        Args:
            points: [1, N, D] or [B, N, D]

        Returns:
            Trajectory with points [K+1, B, N, D]
        """
        return self.flow._integrate_inverse(self.expand(points), self.code)

    def detached(self) -> "FlowRealization":
        """The same map with its code cut out of the graph.

        Gradient still reaches the flow's parameters; it no longer reaches whatever
        produced the code (an encoder, a code table).
        """
        return FlowRealization(self.flow, None if self.code is None else self.code.detach())
