"""FlowRealization: one step's deformation, a flow bound to its code and path."""

from typing import Optional

from torch import Tensor

from src.resnet_lddmm.resnet_flow.integrators import Dynamics, Trajectory


class FlowRealization:
    """The deformation of ONE training step: a flow bound to its code and noise path.

    Everything that deforms points during a step -- the mapping error (forward and
    inverse), the landmark and equivariance terms, the full-resolution export, the
    apply chunks -- applies THIS object instead of reassembling ``(flow, code,
    path)`` itself. "Every consumer applies the same map" then holds by
    construction rather than by each call site passing the right code and noise.

    Holds the Dynamics the integrator solves (drift + code, noise + path). Not an
    nn.Module: it owns no parameters, only references, so gradients reach the
    flow's parameters through every application.

    Build one with ``flow.realize(code, path)``; this is the only way a flow is
    applied.
    """

    def __init__(self, flow, code: Optional[Tensor] = None, path=None, control=None,
                 record_bridge: bool = False):
        """Bind a flow to a code, a path and (for a posterior) a path control.

        Args:
            flow: a Flow
            code: [B, n_z] per-shape code, or None for an unconditioned field
            path: BrownianPath [K, R, B, J], or None for the drift alone
            control: u(k, r, here) -> [B, J] steering the path (see Dynamics), or None
            record_bridge: retain the effective Brownian increments and proposal/prior
                log-density ratios for likelihood-based bridge inference
        """
        self.flow = flow
        self.dynamics = Dynamics(flow.field, flow.num_steps, code=code,
                                 noise=flow.noise, path=path, control=control,
                                 record_bridge=record_bridge)

    @property
    def code(self) -> Optional[Tensor]:
        return self.dynamics.code

    @property
    def path(self):
        return self.dynamics.path

    @property
    def field(self):
        """The drift field this realization integrates."""
        return self.dynamics.field

    @property
    def batch(self) -> Optional[int]:
        """Shapes this realization deforms at once; None when any batch is accepted."""
        if self.code is not None:
            return self.code.shape[0]
        return None if self.path is None else self.path.batch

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
        return self.flow.integrator.forward(self.expand(points), self.dynamics)

    def inverse(self, points: Tensor) -> Trajectory:
        """Deform points backward: phi^-1(points), on the same path.

        Args:
            points: [1, N, D] or [B, N, D]

        Returns:
            Trajectory with points [K+1, B, N, D]
        """
        return self.flow.integrator.inverse(self.expand(points), self.dynamics)

    def detached(self) -> "FlowRealization":
        """The same map with its code and path cut out of the graph.

        Gradient still reaches the flow's parameters; it no longer reaches whatever
        produced the code (an encoder, a code table) or the path (a control).
        """
        return FlowRealization(
            self.flow,
            None if self.code is None else self.code.detach(),
            None if self.path is None else self.path.detach(),
            self.dynamics.control,
        )

    def drift_only(self) -> "FlowRealization":
        """The same code with no noise: the drift's own map, deterministic."""
        return FlowRealization(self.flow, self.code)
