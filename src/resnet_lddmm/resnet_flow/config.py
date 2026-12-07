from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field, fields as dataclass_fields, replace as dataclass_replace
from typing import Optional, List

from src.core.config import reject_unknown_keys

# Where joint_normalize places the shapes -- equivalently, where the ORIGIN sits
# relative to them. Not cosmetic: SO3Augmentation and the encoder pose are both
# applied as ``points @ R``, i.e. about the ORIGIN, so this decides whether a
# rotation is a spin or an orbit.
#
#   "box"    [0,1]^3, centroid at (0.5,0.5,0.5), 0.87 from the origin. A rotation
#            ORBITS the shape further than its own diameter, which gives chamfer a
#            strong pose signal (measured: 64x contrast vs 9x). But a rotation-only
#            pose can then only reach targets whose centroid stays on that sphere,
#            so samples that arrive already rotated in place are NOT reachable.
#   "origin" [-0.5,0.5]^3, centroid at the origin. A rotation is a spin in place, so
#            pre-rotated samples are reachable and the pose head's translation (an
#            absolute centroid) composes correctly. Weaker chamfer signal.
CENTERING_DOMAINS = {"box": (0.0, 1.0), "origin": (-0.5, 0.5)}

# Floating-point precision for the whole run. Named here, resolved to a torch dtype in
# the runner, so this module stays importable without torch.
#
# Nothing in the pipeline hardcodes precision -- every tensor derives its dtype from
# the data (``dtype=q0.dtype``, ``dtype=points.dtype``, ...) -- so this one key
# propagates everywhere by itself.
#
#   "float32"  the default, and what every result before this key was produced with.
#   "float64"  ~2x slower on CPU and considerably worse on GPU. Worth it as a
#              DIAGNOSTIC: the pose vectors are the residual of a first moment that
#              nearly cancels (measured ~1% of the per-node norms), and cancellation
#              is exactly where float32 loses relative precision -- 7 significant
#              digits in, ~5 left in the quantity actually used.
DTYPES = ("float32", "float64")

# Spatial dimension of the shapes, and therefore of the flow: points, velocities and
# the fields' input/output all live in R^dim. Named here because the flow is built
# from the config BEFORE any shape is loaded (and apply rebuilds it the same way),
# so the architecture cannot be inferred from the data.
#
#   3  the default: surfaces and point clouds in space.
#   2  planar shapes, e.g. landmark outlines stored as .npy [N, 2]. The pieces that
#      are genuinely 3D -- SO(3)/SE(3) poses and augmentation, the e3nn field and
#      encoder, Slicer landmark CSVs -- are rejected at build time rather than left
#      to fail on a shape mismatch.
DIMS = (2, 3)


@dataclass
class FieldCfg:
    kind: str = "time_varying"              # time_varying | stationary | equivariant_stationary
    num_steps: int = 10                     # K — configured in ONE place
    width: int = 512                        # block width (ignored by stationary/equivariant_stationary)
    activation: str = "relu"
    fa: tuple = (64, 64, 64)                # stationary: FA-NN layer widths
    df: tuple = (256, 256, 256, 256, 256)   # DF-NN layer widths
    fourier_n_e: int = 3
    # Equivariant stationary field (only if kind == "equivariant_stationary")
    hidden_irreps: str = "4x0e + 2x1o"      # intermediate irreps representation (single-layer fallback)
    gate_hidden_dim: int = 64               # hidden dim for gating network in SelfInteraction
    use_tensor_product_self: bool = True    # use SelfInteraction (V⊗V+gating) vs simple Linear
    layers: Optional[List[dict]] = dataclass_field(default=None)  # layer stack config for depth
    # Equivariant contextual field (only if kind == "equivariant_contextual")
    context_irreps: str = "32x0e + 16x1o"   # features after message passing aggregation
    sh_lmax: int = 2                        # spherical harmonics lmax for bipartite convolution
    # Simple equivariant contextual field (only if kind == "equivariant_contextual_simple")
    hidden_dim: int = 128                   # hidden dimension in MLP layers
    n_layers: int = 3                       # number of MLP layers


def _check_choice(value, choices, what: str) -> None:
    if value not in choices:
        raise ValueError(f"unknown {what} {value!r}; expected one of {list(choices)}")


def _reject_inapplicable(cfg, keys, prefix: str, why: str) -> None:
    """Fail on any of ``keys`` set away from its default: a value the run would ignore.

    By value, not by presence, so a dumped config.json -- dataclasses.asdict writes
    every key, applicable or not -- loads back unchanged.
    """
    defaults = {f.name: f.default for f in dataclass_fields(cfg)}
    changed = [k for k in keys if getattr(cfg, k) != defaults[k]]
    if changed:
        settings = ", ".join(f"{prefix}.{k}={getattr(cfg, k)!r}" for k in changed)
        raise ValueError(f"{settings} would be ignored: {why}.")


@dataclass
class NoiseCfg:
    """The Eulerian noise of the stochastic flow, and how training draws its paths.

        dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_l σ_l(φ_t(x)) ∘ dW_t^l

    ``kind: none`` (the default) is the deterministic flow, exactly what runs without
    this block. ``kind: kernel_grid`` puts a radial kernel on every node of a regular
    grid over the centering domain, one field per node and axis
    (noise_fields.KernelGridNoise), so J = C·D Brownian channels.

    Every key but ``kind`` belongs to kernel_grid; under ``kind: none``, setting one
    away from its default is an error, since nothing would read it.

    Attributes:
        kernel: radial profile, one of KERNELS
        radius: kernel scale ρ (k = 1 − r²/(2ρ²) + ...), normalised units. Required.
        spacing: grid spacing, normalised units. Required. At most about the radius,
            or the pointwise noise variance ripples between nodes.
        margin: how far the grid extends past the domain on every side. The variance
            falls off at the grid's edge, and its gradient enters the Stratonovich
            drift as a spurious inward pull; the margin keeps that edge away from
            the data. None: 2·radius (see grid_margin).
        amplitude: initial λ > 0, the noise scale. Required.
        amplitudes: how many amplitudes there are, one of AMPLITUDES: one shared λ,
            one per axis, one per centre (WHERE the shapes vary), one per centre
            and axis (anisotropy along the coordinate axes only), or a full
            factor per centre, "per_centre_matrix" (where AND in which direction:
            each centre's noise is an ellipse of any orientation). Those give every
            centre its own channels, so landmarks further apart than a few radii
            vary independently; "mixing" has ``channels`` channels shared by all
            centres, each a smooth field over the whole grid, so distant landmarks
            can vary together
        channels: J, the number of shared channels of amplitudes: mixing, at least
            cfg.dim; required by it and by nothing else. Keep it near the number of
            landmark coordinates N·D: the guided control assumes the noise reaches
            every residual direction, and on the hands (N·D = 112) J = 16 made it
            overshoot and training diverge from step 0, while J = 64 trained
        learn: train the amplitudes. Needs loss.objective: stochastic_lddmm -- no term of
            the expected loss rewards noise, so under it λ is only ever driven to 0.
        lr: learning rate of the amplitudes; None: train.lr. Needs learn.
        smoothness: weight of a neighbour prior on per-centre amplitudes,
            Σ |θ_c − θ_c'|² over adjacent grid nodes (KernelGridNoise.smoothness).
            It lets nodes the data do not reach follow their neighbours. Needs
            learn and a per-centre mode; 0 = off.
        entropy: weight of the entropy loss −∫_Ω log det σ(x)σ(x)ᵀ dx, which
            rewards noise (KernelNoise.entropy). Ω is the band within one kernel
            radius of the shapes' landmarks: where no shape goes nothing opposes the
            term, and the noise there would grow without bound. Needs learn; 0 = off.
        seed: the path sampler's private seed, and the seed of the mixing mode's
            initial M. None: fall back to train.seed.
        mc_samples: M, paths drawn per shape and step; the data term averages them
        antithetic: draw the M paths as (W, −W) pairs; needs an even M
        eval_policy: what eval() sees, one of EVAL_POLICIES: "zero" is the drift
            alone (comparable across evaluations), "sample" a fresh path
    """

    kind: str = "none"                      # none | kernel_grid
    kernel: str = "gaussian"
    radius: Optional[float] = None
    spacing: Optional[float] = None
    margin: Optional[float] = None
    amplitude: Optional[float] = None
    amplitudes: str = "shared"
    channels: Optional[int] = None
    learn: bool = False
    lr: Optional[float] = None
    smoothness: float = 0.0
    entropy: float = 0.0
    seed: Optional[int] = None
    mc_samples: int = 1
    antithetic: bool = False
    eval_policy: str = "zero"

    # Config names only, so this module stays importable without torch. Each is
    # pinned to its implementation (the "noise" registry, noise_fields.KERNELS,
    # AMPLITUDE_MODES, sampler.POLICIES) by tests/test_stochastic_config.py.
    KINDS = ("none", "kernel_grid")
    KERNELS = ("gaussian", "matern32", "matern52", "cubic_bspline")
    AMPLITUDES = ("shared", "per_direction", "per_centre", "per_channel", "per_centre_matrix",
                  "mixing")
    SPATIAL = ("per_centre", "per_channel", "per_centre_matrix", "mixing")
    EVAL_POLICIES = ("zero", "sample")

    @classmethod
    def from_dict(cls, d: dict) -> "NoiseCfg":
        reject_unknown_keys(d, {f.name for f in dataclass_fields(cls)}, what="noise")
        return cls(**d)

    def __post_init__(self):
        _check_choice(self.kind, self.KINDS, "noise.kind")
        if self.kind == "none":
            _reject_inapplicable(self, [f.name for f in dataclass_fields(self) if f.name != "kind"],
                                 "noise", "noise.kind is 'none', so there is no noise field "
                                 "and no path to draw; set noise.kind: kernel_grid, or "
                                 "remove the block's other keys")
            return

        _check_choice(self.kernel, self.KERNELS, "noise.kernel")
        _check_choice(self.amplitudes, self.AMPLITUDES, "noise.amplitudes")
        _check_choice(self.eval_policy, self.EVAL_POLICIES, "noise.eval_policy")
        missing = [k for k in ("radius", "spacing", "amplitude") if getattr(self, k) is None]
        if missing:
            raise ValueError(
                f"noise.kind={self.kind!r} needs {', '.join(missing)}: the kernel's "
                f"length scale (radius), the grid spacing (at most about the radius) "
                f"and the initial noise scale lambda (amplitude), all in normalised units."
            )
        # float() because YAML reads 1e-2 (no dot) as a string.
        for key in ("radius", "spacing", "amplitude"):
            setattr(self, key, float(getattr(self, key)))
            if not getattr(self, key) > 0:
                raise ValueError(f"noise.{key} must be > 0, got {getattr(self, key)}")
        if self.margin is not None:
            self.margin = float(self.margin)
            if self.margin < 0:
                raise ValueError(f"noise.margin must be >= 0, got {self.margin}")
        if (self.amplitudes == "mixing") != (self.channels is not None):
            raise ValueError(
                f"noise.channels is the number of shared channels of amplitudes: mixing, "
                f"and belongs to it alone; got channels={self.channels!r} with "
                f"amplitudes={self.amplitudes!r}"
            )
        if self.channels is not None and not (isinstance(self.channels, int)
                                              and self.channels >= 1):
            raise ValueError(f"noise.channels must be an integer >= 1, got {self.channels!r}")
        if self.mc_samples < 1:
            raise ValueError(f"noise.mc_samples must be >= 1, got {self.mc_samples}")
        if self.lr is not None:
            self.lr = float(self.lr)
            if not self.lr > 0:
                raise ValueError(f"noise.lr must be > 0, got {self.lr}")
            if not self.learn:
                raise ValueError("noise.lr would be ignored: the amplitudes are fixed "
                                 "unless noise.learn is true")
        self.smoothness = float(self.smoothness)
        if self.smoothness < 0:
            raise ValueError(f"noise.smoothness must be >= 0, got {self.smoothness}")
        if self.smoothness and not (self.learn and self.amplitudes in self.SPATIAL):
            raise ValueError(
                f"noise.smoothness would be ignored: it acts on amplitudes learned per "
                f"centre (noise.learn: true, amplitudes one of {list(self.SPATIAL)}), "
                f"not on learn={self.learn}, amplitudes={self.amplitudes!r}"
            )
        self.entropy = float(self.entropy)
        if self.entropy < 0:
            raise ValueError(f"noise.entropy must be >= 0, got {self.entropy}")
        if self.entropy and not self.learn:
            raise ValueError("noise.entropy would be ignored: it acts on the amplitudes, "
                             "which are fixed unless noise.learn is true")
        if self.antithetic and self.mc_samples % 2:
            raise ValueError(
                f"noise.antithetic draws the paths as (W, -W) pairs, so mc_samples "
                f"must be even; got {self.mc_samples}."
            )

    @property
    def grid_margin(self) -> float:
        """The margin the grid is built with: ``margin``, or 2·radius when unset."""
        return 2.0 * self.radius if self.margin is None else self.margin


@dataclass
class IntegratorCfg:
    """How the flow's SDE is discretised, forwards and inversely (resnet_flow.integrators).

    Attributes:
        kind: one of KINDS. euler is the deterministic ResNet step, exactly the flow
            without this block; euler_maruyama, heun (the stochastic trapezoid) and
            reversible_heun (torchsde) also apply noise. Freezing the flow is
            ``freeze_flow_at_identity: true``, not a kind.
        substeps: R, Brownian increments per drift block; the stepping schemes take
            one substep of dt/R per increment. It refines the noise only: without
            noise there is no path, and the drift steps once per block.
        last_substeps: the last drift block's increments instead of R, halving
            towards t = 1: 1/2, 1/4, ..., 2^-(n-1), 2^-(n-1) of the block. 0 (the
            default): R equal ones, like every block. For a guided posterior: the
            noise of a substep lands on the shape unsteered when no substep is left
            to correct it, so the error sits in the last substep, about
            h_last·tr(σσᵀ)/(2σ_obs²) per shape, and it drives the learned noise down.
            8 makes h_last dt/128 for about 7 extra substeps; uniform R would need
            128 per block. euler_maruyama and heun only.
        inverse_iterations: euler, euler_maruyama -- fixed-point iterations of each
            inverse substep; 2 is the predictor-corrector the flow always had.
        stratonovich: euler_maruyama -- add the Itô correction, so it solves the
            same Stratonovich model as every other kind; false solves the Itô SDE.
        adjoint: reversible_heun -- backpropagate with torchsde's reversible adjoint
            (memory O(K) instead of O(K·R)).
    """

    kind: str = "euler"                     # euler | euler_maruyama | heun | reversible_heun
    substeps: int = 1
    last_substeps: int = 0                  # 0 = the last block like the others
    inverse_iterations: int = 2
    stratonovich: bool = True
    adjoint: bool = False

    KINDS = ("euler", "euler_maruyama", "heun", "reversible_heun")
    # The constructor options each kind reads. Any other option set away from its
    # default would be ignored, and is rejected.
    OPTIONS = {"euler": ("inverse_iterations",),
               "euler_maruyama": ("inverse_iterations", "stratonovich"),
               "heun": (),
               "reversible_heun": ("adjoint",)}

    @classmethod
    def from_dict(cls, d: dict) -> "IntegratorCfg":
        reject_unknown_keys(d, {f.name for f in dataclass_fields(cls)}, what="integrator")
        return cls(**d)

    def __post_init__(self):
        if self.kind == "identity":
            raise ValueError(
                "integrator.kind='identity' is spelled freeze_flow_at_identity: true, "
                "which also checks that a pose is left to train."
            )
        _check_choice(self.kind, self.KINDS, "integrator.kind")
        if self.substeps < 1:
            raise ValueError(f"integrator.substeps must be >= 1, got {self.substeps}")
        if self.last_substeps < 0:
            raise ValueError(
                f"integrator.last_substeps must be >= 0 (0 = like the other blocks), "
                f"got {self.last_substeps}"
            )
        if self.last_substeps and self.kind not in ("euler_maruyama", "heun"):
            raise ValueError(
                f"integrator.last_substeps grades the last block's substeps, which "
                f"only euler_maruyama and heun step; integrator.kind={self.kind!r} "
                f"would ignore it"
            )
        if self.inverse_iterations < 1:
            raise ValueError(
                f"integrator.inverse_iterations must be >= 1, got {self.inverse_iterations}"
            )
        reads = self.OPTIONS[self.kind]
        _reject_inapplicable(
            self, [k for k in ("inverse_iterations", "stratonovich", "adjoint") if k not in reads],
            "integrator", f"integrator.kind={self.kind!r} takes "
                          f"{', '.join(reads) or 'no option'} besides substeps",
        )

    @property
    def options(self) -> dict:
        """This kind's constructor kwargs."""
        return {k: getattr(self, k) for k in self.OPTIONS[self.kind]}


@dataclass
class ControlCfg:
    """The path posterior: how each shape's noise path is steered (controls/).

    Only read under loss.objective: stochastic_lddmm, which needs a kind other than none.

    Attributes:
        kind: one of KINDS. "guided" steers from where the points are towards the
            shape (a closed-loop control), plus a learned per-shape correction; the
            recommended kind. "open_loop" is the correction alone: it cannot narrow
            a shape's posterior, so it estimates the noise amplitude too small.
        correction: guided only -- add the learned per-shape open-loop table
        lr: learning rate of the control parameters; None: train.lr
        refresh_every: guided only -- recompute the guide's drift path every this
            many training steps instead of every step. It carries no gradient and is
            an approximation already, so a path a few steps old still gives a valid
            bound; 1 = every step.
    """

    kind: str = "none"                      # none | open_loop | guided
    correction: bool = True
    lr: Optional[float] = None
    refresh_every: int = 1

    KINDS = ("none", "open_loop", "guided")

    @classmethod
    def from_dict(cls, d: dict) -> "ControlCfg":
        reject_unknown_keys(d, {f.name for f in dataclass_fields(cls)}, what="control")
        return cls(**d)

    def __post_init__(self):
        _check_choice(self.kind, self.KINDS, "control.kind")
        if self.kind == "none":
            _reject_inapplicable(self, ("correction", "lr", "refresh_every"), "control",
                                 "control.kind is 'none'")
            return
        if self.kind != "guided":
            _reject_inapplicable(self, ("correction", "refresh_every"), "control",
                                 f"control.kind={self.kind!r} has no guide")
        if self.refresh_every < 1:
            raise ValueError(f"control.refresh_every must be >= 1, got {self.refresh_every}")
        if self.lr is not None:
            self.lr = float(self.lr)
            if not self.lr > 0:
                raise ValueError(f"control.lr must be > 0, got {self.lr}")


@dataclass
class PoseCfg:
    """A rigid pose learned alongside (or instead of) the flow — see poses/.

    Orthogonal to CodeCfg.kind: any code source can carry any pose. Rigid-only
    registration is ``code: {kind: none, pose: {kind: se3}}`` with
    ``freeze_flow_at_identity: true``; pose plus deformation is the same pose block
    on ``kind: auto_decoder``.

    Bounds confine the fit to the basin around the identity, which is what makes a
    rigid chamfer fit well posed when the two shapes are known to start roughly
    aligned -- chamfer on its own does not reliably prefer the correct alignment
    over a large flip. Both are enforced by a smooth radial squash that is the
    identity near zero and never produces a dead gradient (poses.free.bound_norm).
    """

    kind: str = "none"                      # none | so3 | se3
    max_angle_deg: Optional[float] = None   # largest rotation in degrees; None = unbounded
    # Largest translation, in NORMALISED units -- joint_normalize fits the pair into
    # a domain of width 1, so 0.1 is a tenth of its bounding box. "se3" only.
    max_translation: Optional[float] = None

    KINDS = ("none", "so3", "se3")

    @classmethod
    def from_dict(cls, d: dict) -> "PoseCfg":
        reject_unknown_keys(d, {"kind", "max_angle_deg", "max_translation"},
                            what="code.pose")
        kind = d.get("kind", "none")
        if kind not in cls.KINDS:
            raise ValueError(
                f"unknown pose kind {kind!r}; expected one of {list(cls.KINDS)}"
            )
        cfg = cls(kind=kind,
                  max_angle_deg=d.get("max_angle_deg"),
                  max_translation=d.get("max_translation"))
        # A translation bound under a rotation-only pose would be accepted and then
        # ignored, which reads as "bounded" in the config and is not.
        if cfg.max_translation is not None and kind != "se3":
            raise ValueError(
                f"max_translation is meaningless for pose kind {kind!r}, which has "
                f"no translation. Use kind: se3, or drop max_translation."
            )
        return cfg


@dataclass
class CodeCfg:
    kind: str = "none"                      # none | auto_decoder | encoder
    n_z: int = 256
    position_aware: bool = False            # use grid interpolation (True) or broadcast (False)?
    conditioning_method: str = "concat"     # concat | film — how to apply features to velocity
    grid: int = 2                           # g — grid resolution (only if position_aware=True)
    grid_channels: int = 32                 # C — grid-head output per corner (only if position_aware=True)
    # Learning rate of the code source's parameters (the code table or the encoder, and
    # a pose it carries); None: train.lr. An auto-decoder's codes see a gradient only
    # when their shape is in the batch, so they can take a larger step than the drift.
    lr: Optional[float] = None

    # Encoder-specific config (only used if kind == "encoder")
    encoder_config: Optional[EncoderConfig] = dataclass_field(default=None)
    graph_spec: Optional[GraphSpec] = dataclass_field(default=None)

    # The rigid pose this code source carries, if any. Orthogonal to `kind`.
    pose: PoseCfg = dataclass_field(default_factory=PoseCfg)

    def __post_init__(self):
        if self.lr is None:
            return
        if self.kind == "none" and self.pose.kind == "none":
            raise ValueError(f"code.lr={self.lr!r} would be ignored: code.kind and "
                             f"code.pose.kind are 'none', so nothing is learned there.")
        self.lr = float(self.lr)
        if not self.lr > 0:
            raise ValueError(f"code.lr must be > 0, got {self.lr}")


@dataclass
class ChamferSideCfg:
    """One direction of a field-weighted chamfer term (data_name: field_weighted_chamfer).

    Generalises "one shared source_to_target_weight/target_to_source_weight plus
    one shared loss.sigma" into one independent (weight, base_sigma) PER
    DIRECTION, optionally modulated by a per-vertex precision field.

    weight and base_sigma are read by the data term itself (FieldWeightedCDData):
    data weight for this direction = weight / (2 * base_sigma**2), exactly the
    same "data weight = 1/(2*sigma**2)" convention loss.sigma already uses
    elsewhere in this file, just local to one direction instead of shared.

    field_name/field_source are deliberately NOT read by the data term -- turning
    a field name into an actual per-vertex tensor needs the run's normalised
    shapes, which do not exist yet when Registry.create builds the data term (see
    LossCfg.data_kwargs). They are resolved once, later, at build time (see
    losses.field_weights.resolve_point_weight_field and assembly._add_field_weighted_chamfer),
    into a tensor that reaches the data term the same way any other per-point
    weight already does: as pred_w/tgt_w, supplied by UnidirectionalMappingError
    on every call.

    Attributes:
        weight: how much this direction counts in the combined data loss (same
            role as source_to_target_weight/target_to_source_weight elsewhere).
        base_sigma: this direction's own noise scale, in the same normalised
            length units as loss.sigma.
        field_name: name of a point field to read. None (the default) means a
            CONSTANT field: every point in this direction is weighted equally,
            which is today's plain chamfer with a local sigma. Otherwise
            interpreted according to field_transform below.
        field_source: path to the .vtp the field lives on. None (the default)
            reads it from the run's own source/target shape -- whichever one
            this direction is indexed by (source_to_target reads the SOURCE's
            fields, target_to_source reads the TARGET's). If given, the file
            must describe the SAME vertices, in the same order, as that shape.
        field_transform: how to turn the named field into a per-vertex
            precision MULTIPLIER (dimensionless -- it scales base_sigma's
            precision up/down, it does not replace it):
              None (default) -- the field IS the multiplier already, used as-is.
              "gaussian_distance" -- the field is a DISTANCE (e.g. to the
                nearest landmark: small near it, large far away); converted via
                weight = exp(-0.5 * (distance / field_scale)**2), turning a
                "close to X" measurement into a "how much X matters here"
                weight, which a raw distance is not -- used directly it would
                emphasise points FAR from X, exactly backwards.
        field_scale: required when field_transform is set. Same units as the
            named field's own values (e.g. a landmark-distance field's
            world-frame length) -- no FrameTransform conversion needed, since
            it only ever appears as a RATIO against the field's own values.
    """
    weight: float = 1.0
    base_sigma: float = 0.1
    field_name: Optional[str] = None
    field_source: Optional[str] = None
    field_transform: Optional[str] = None
    field_scale: Optional[float] = None

    TRANSFORMS = ("gaussian_distance",)

    @classmethod
    def from_dict(cls, d: dict) -> "ChamferSideCfg":
        reject_unknown_keys(d, {"weight", "base_sigma", "field_name", "field_source",
                                "field_transform", "field_scale"},
                            what="chamfer side")
        weight = float(d.get("weight", 1.0))
        base_sigma = float(d.get("base_sigma", 0.1))
        if weight < 0:
            raise ValueError(f"chamfer side weight must be >= 0, got {weight}")
        if base_sigma <= 0:
            raise ValueError(f"chamfer side base_sigma must be > 0, got {base_sigma}")

        field_transform = d.get("field_transform")
        field_scale = d.get("field_scale")
        if field_transform is not None:
            if field_transform not in cls.TRANSFORMS:
                raise ValueError(f"unknown field_transform {field_transform!r}; "
                                 f"expected one of {cls.TRANSFORMS} or null")
            if field_scale is None:
                raise ValueError(
                    f"field_transform={field_transform!r} needs a field_scale "
                    f"(same units as the named field's own values); pass one, "
                    f"or drop field_transform to use the field as-is."
                )
            field_scale = float(field_scale)
            if field_scale <= 0:
                raise ValueError(f"field_scale must be > 0, got {field_scale}")

        return cls(weight=weight, base_sigma=base_sigma,
                   field_name=d.get("field_name"), field_source=d.get("field_source"),
                   field_transform=field_transform, field_scale=field_scale)


@dataclass
class LossCfg:
    data_name: str = "chamfer"              # chamfer | weighted_chamfer | field_weighted_chamfer | field_weighted_point2plane_chamfer | pcd | ncd | l2 | sinkhorn | emd | none
    # Constructor kwargs for the data term, passed straight to Registry.create.
    # The chamfer family (chamfer/weighted_chamfer/pcd/ncd) takes per-direction
    # weights -- source_to_target_weight, target_to_source_weight, both 1.0 by
    # default, named for the `source:`/`target:` shapes above. Setting
    # source_to_target_weight to 0.0 makes the term ONE-SIDED, which is what a
    # PARTIAL target needs: "every source point lies on the target surface" is
    # false when most of the source was never scanned, and minimising it
    # collapses the source into the retained patches. See TwoSidedDataTerm.
    #
    # The same chamfer family also takes an optional ROBUST kernel, quadratic
    # below robust_breakpoint and one of {linear, truncated, exponential} above it
    # -- e.g. {robust_kernel: linear, robust_breakpoint: 0.05, robust_slope: 0.0}
    # caps a far correspondence's pull instead of letting it grow without bound.
    # robust_breakpoint is in the same normalised length units as sigma below.
    # See data_terms.ROBUST_KINDS / _robust_penalty for exactly what each kind does.
    #
    # data_name: field_weighted_chamfer and field_weighted_point2plane_chamfer take
    # a DIFFERENT shape: two ChamferSideCfg
    # dicts, {source_to_target: {...}, target_to_source: {...}}, each with its own
    # weight/base_sigma/field_name/field_source instead of one shared
    # source_to_target_weight/target_to_source_weight plus the one shared sigma
    # below (which this data term ignores -- see ChamferSideCfg and
    # FieldWeightedCDData for what each key does, and runner.build for how
    # field_name/field_source get resolved once the shapes are loaded).
    #
    # data_name: none takes NO kwargs -- it is the explicit "no chamfer term at
    # all" opt-out, always zero/no-gradient, for runs where loss.landmark_weight
    # (or another non-chamfer term) is meant to be the only positional
    # supervision. See data_terms.NullData.
    data_kwargs: dict = dataclass_field(default_factory=dict)
    direction: str = "forward"              # forward | bidirectional
    sigma: float = 0.1                      # data weight = 1/(2σ²), named per D4
    kinetic_weight: float = 1.0
    code_reg_weight: float = 0.0
    weight_decay: float = 0.0               # Θ only — see Phase 6
    isometry_weight: float = 0.0            # disabled by default
    equivariant_deformation_weight: float = 0.0   # ||phi(g.T) - g.phi(T)||^2; 0 = not computed
    equivariant_deformation_kwargs: dict = dataclass_field(default_factory=dict)  # field_only, translation
    pose_supervision_weight: float = 0.0          # ||R_hat - R_aug||_F^2 against the drawn element; 0 = not computed
    pose_supervision_kwargs: dict = dataclass_field(default_factory=dict)        # translation
    flow_rotation_penalty_weight: float = 0.0     # ||R_flow - I||_F^2; fixes the pose/deformation gauge
    flow_rotation_penalty_kwargs: dict = dataclass_field(default_factory=dict)
    landmark_weight: float = 0.0            # 0 = disabled, matches isometry_weight
    # Kwargs for landmarks.build_landmark_term_kwargs (sigma_floor, heatmap_prefix,
    # label_weights, hard_precision) -- NOT constructor kwargs for the module
    # itself (unlike the other *_kwargs fields above), because LandmarkGuidanceLoss's
    # constructor takes already resolved tensors, not raw floats. See assembly._add_field_weighted_chamfer.
    # label_weights: {label: weight} is BOTH the inclusion filter and a SOFT,
    # Mahalanobis-style multiplier on top of that label's annotator-agreement
    # -derived precision -- e.g. {n: 3.0, sn: 0.5} leans harder on the
    # nasion, eases off subnasale. A label the target annotated but that is
    # missing here, or given weight <= 0, is dropped before the template is
    # ever asked to resolve it -- the escape hatch for a label some subjects
    # annotate that a given template has no heatmap_<label> for. Omitted
    # entirely (None): every annotated label is used, uniformly weighted 1.0.
    # hard_precision: {label: precision} REPLACES that label's precision
    # outright (std and label_weights both discarded for it) -- the strict
    # option, for when a landmark's fit must be enforced hard rather than
    # softly weighted. A label can be in label_weights or hard_precision, never
    # both. See build_landmark_term_kwargs for exactly what "hard" can and
    # can't mean for a quadratic penalty under gradient descent.
    landmark_kwargs: dict = dataclass_field(default_factory=dict)
    isometry_type: str = "strain"           # or "det" / "orthogonal"
    isometry_samples: int = 64              # points per step for isometry (64 = ~5x speedup)
    # True keeps the isometry term a pure FIELD regularizer (the trajectory it reads
    # is detached). Set False with pose_application="pre" so the term can also reach
    # the pose -- otherwise the trajectory depends on R but the gradient still cannot
    # get there. Costs backprop through the integration chain.
    isometry_detach: bool = True
    subsample_M: float = 2000               # subsample source to N points before flow. int (absolute) or 0<x<1 (fraction); 0 = disabled
    save_full: bool = False                 # when subsampling: also compute and export full trajectory
    # Open-ended extra terms, resolved through the "loss_term" Registry category.
    # Each entry: {kind: <registry name>, weight: float, name: <metric key>, kwargs: {}}
    # Adding a loss is an entry here plus a registry line -- never a stepper edit.
    terms: List[dict] = dataclass_field(default_factory=list)
    # What training minimises over the noise. "expected": E_W[loss] over Brownian
    # paths, which is the plain loss for a deterministic flow. "stochastic_lddmm":
    # the stochastic LDDMM cohort model, which identifies the spatially correlated
    # noise field -- minus its ELBO per shape: the Gaussian likelihood of the shape
    # under its controlled path (data_name: gaussian, sigma = σ_obs) plus the KL of
    # that control (control_kl), the only objective that can learn the noise
    # amplitudes. See ExperimentCfg.validate for what it requires.
    objective: str = "expected"             # expected | stochastic_lddmm
    # Score shapes on shape space: before the data term the residual loses its
    # components along the group's orbit through the target -- translation, or
    # rigid (+ rotation); see losses/quotient.py. For rigidly aligned shapes: they
    # cannot show those motions, but the model's noise makes them, and a
    # raw-coordinate likelihood would charge the noise for it. Linearised at the
    # target: exact for translation, first order for rotation. No scale quotient:
    # it makes a model shrunk to a point fit perfectly (quotient.py). data_name:
    # gaussian only; the guided control uses the same projection.
    quotient: str = "none"                  # none | translation | rigid

    OBJECTIVES = ("expected", "stochastic_lddmm")
    QUOTIENTS = ("none", "translation", "rigid")
    # The objective's first name. Still read, so the config.json of an earlier run
    # loads; it means stochastic_lddmm and is stored as that.
    LEGACY_OBJECTIVES = {"variational": "stochastic_lddmm"}

    def __post_init__(self):
        self.objective = self.LEGACY_OBJECTIVES.get(self.objective, self.objective)

    def resolve_subsample_count(self, n_source: int) -> int:
        """Resolve subsample_M to absolute point count given source size.

        Args:
            n_source: number of source points

        Returns:
            Absolute number of points to subsample to (or 0 if disabled)
        """
        if self.subsample_M == 0:
            return 0
        if self.subsample_M >= 1:
            return int(self.subsample_M)
        # Treat as fraction
        return max(1, int(self.subsample_M * n_source))

@dataclass
class AugmentationCfg:
    """Configuration for source shape augmentation (random group transformations)."""
    kind: str = "none"                      # none | so3 | se3
    seed: Optional[int] = None              # Random seed for reproducibility
    translation_scale: float = 0.2          # Only for SE3: bounds on uniform translation


@dataclass
class InitCfg:
    """Start this run from a checkpoint instead of from fresh weights.

    Two orthogonal knobs rather than a resume/warm-start mode, because the two
    intents differ only in how they set them:

      * RESUME -- the same config, continued. Restore everything and keep
        counting: ``init: {checkpoint: outputs/prev/checkpoints}``, the defaults.
      * WARM START -- a DIFFERENT config (other loss weights, other target)
        initialised from a learned deformation. ``parts: [flow]`` leaves the
        optimizer fresh, and ``continue_step_count: false`` starts the new run's
        exports at step 0. ``parts: [flow]`` is also how a deterministic run
        warm-starts a noisy one: the drift loads, the noise keeps its config.

    Restoring is strict: ``load_state_dict`` fails naming the mismatched
    parameters when the config no longer describes the checkpoint, so a changed
    ``field.width`` is an error rather than a partially-loaded model.

    Attributes:
        checkpoint: a ``.pt`` file, or a run's ``checkpoints/`` directory -- see
            checkpoint.resolve_checkpoint for how each is resolved.
        step: pin an exact step within a checkpoints DIRECTORY. Meaningless
            alongside a ``.pt`` path, which already names one.
        parts: which pieces of the checkpoint to restore, out of PARTS. None (the
            default) restores every part the checkpoint carries; a part named here
            that the checkpoint lacks is an error.
        continue_step_count: carry on from the checkpoint's step rather than
            restarting at 0. On by default so a resumed run's checkpoints and
            exports do not overwrite the ones it resumed from. ``train.steps``
            means "run this many MORE steps" either way.
    """

    # The keys CheckpointWriter puts in the file, which are exactly the keys the
    # steppers' state_dict/load_state_dict speak. Validated here so a typo'd part
    # fails at config load rather than silently restoring nothing. "flow" is the
    # drift (the flow without its noise field), "noise" the noise field's λ,
    # "controls" the path controls, "sampler" the path generator.
    PARTS = ("flow", "noise", "codes", "controls", "optimizer", "sampler")

    checkpoint: str
    step: Optional[int] = None
    parts: Optional[tuple] = None
    continue_step_count: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "InitCfg":
        reject_unknown_keys(d, {"checkpoint", "step", "parts", "continue_step_count"},
                            what="init")
        if "checkpoint" not in d:
            raise ValueError(
                "init needs a 'checkpoint': a .pt file, or a run's checkpoints/ "
                "directory. Drop the whole init block to train from scratch."
            )

        parts = d.get("parts")
        if parts is None:
            return cls(checkpoint=d["checkpoint"], step=d.get("step"),
                       continue_step_count=bool(d.get("continue_step_count", True)))
        if isinstance(parts, str):          # `parts: flow` -> ("flow",), not 4 chars
            parts = [parts]
        parts = tuple(parts)
        unknown = [p for p in parts if p not in cls.PARTS]
        if unknown:
            raise ValueError(
                f"unknown init.parts {unknown}; expected a subset of {list(cls.PARTS)}"
            )
        if not parts:
            raise ValueError(
                "init.parts is empty, so the checkpoint would be read and nothing "
                "restored. Drop the init block instead."
            )

        return cls(checkpoint=d["checkpoint"],
                   step=d.get("step"),
                   parts=parts,
                   continue_step_count=bool(d.get("continue_step_count", True)))


@dataclass
class TrainCfg:
    mode: str = "pair"                      # pair | cohort
    steps: int = 2000
    batch: int = 8
    lr: float = 1e-4
    seed: Optional[int] = None
    log_every: int = 50
    save_every: int = 500
    # 0 = off. Otherwise the loss in eval mode on the training batches every
    # val_every steps, to loss_logs/val_history.jsonl, and its trajectories to
    # val_trajectories/step_N/ -- with noise and noise.eval_policy "zero", the
    # drift alone.
    val_every: int = 0
    export_shapes: int = 0                  # 0 = all shapes (pair: always 1, cohort: min(batch_size, cohort_size))
    export_strategy: str = "sequential"     # sequential | random
    # Clip the gradient's global norm -- every trained parameter together -- to
    # this before each optimizer step; None = off. The norm before clipping is
    # logged as diag/grad_norm (loss_logs/, "diagnostics"). A guard against one bad
    # step throwing the model away: set it above the norms a healthy run logs, so
    # it acts on spikes only.
    grad_clip: Optional[float] = None


@dataclass
class ExperimentCfg:
    source: str                             # pair: two paths; cohort: folder + template
    target: str
    output_dir: str
    # Folder of per-annotator landmark CSVs (Slicer fiducial export: x,y,z,label,
    # ...) in the same world frame as source/target. None = no landmark guidance;
    # only read when loss.landmark_weight > 0. See landmarks.py.
    landmarks: Optional[str] = None
    field: FieldCfg = dataclass_field(default_factory=FieldCfg)
    noise: NoiseCfg = dataclass_field(default_factory=NoiseCfg)
    integrator: IntegratorCfg = dataclass_field(default_factory=IntegratorCfg)
    control: ControlCfg = dataclass_field(default_factory=ControlCfg)
    code: CodeCfg = dataclass_field(default_factory=CodeCfg)
    loss: LossCfg = dataclass_field(default_factory=LossCfg)
    augmentation: AugmentationCfg = dataclass_field(default_factory=AugmentationCfg)
    train: TrainCfg = dataclass_field(default_factory=TrainCfg)
    # Where the run's weights come from. None -- the default -- is a fresh model.
    init: Optional[InitCfg] = dataclass_field(default=None)
    centering: str = "box"                  # box | origin — see CENTERING_DOMAINS
    dtype: str = "float32"                  # float32 | float64 — see DTYPES
    # Where the run computes: cpu | cuda | cuda:N. The model and every batch go there;
    # data loading and the random generators stay on the CPU (see device.py). Checked
    # for spelling here and for availability when the run is built.
    device: str = "cpu"
    dim: int = 3                            # 2 | 3 — spatial dimension, see DIMS
    # Apply the code source's learned pose to the flow output (unidirectional only).
    # Named `use_pose` in configs; `use_encoder_pose` is the original spelling and
    # stays valid, because the pose does not have to come from an encoder -- the
    # so3/se3 code sources carry one as free parameters. Both names set this field.
    use_encoder_pose: bool = False
    freeze_flow_at_identity: bool = False   # If True, skip flow computation; encoder learns pose only
    # Where the pose enters relative to the flow. "post" (pred = phi(T) @ R) leaves the
    # trajectory independent of R, so kinetic and isometry are EXACTLY constant in the
    # pose and only the data term can train it. "pre" (pred = phi(T @ R)) puts the
    # trajectory downstream of R, which is what makes "the correct pose needs the least
    # non-rigid flow" trainable. See UnidirectionalMappingError.
    pose_application: str = "post"          # post | pre

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentCfg":
        """Create ExperimentCfg from dict, erroring on unknown keys.

        Handles nested config for encoder_config and graph_spec.
        """
        reject_unknown_keys(d, {
            "source", "target", "output_dir", "landmarks", "field", "noise", "integrator",
            "control", "code", "loss", "augmentation", "train", "init", "centering", "dtype",
            "device", "dim", "use_pose", "use_encoder_pose", "freeze_flow_at_identity",
            "pose_application",
        })

        # Two spellings of one flag. Conflicting values are a mistake worth naming
        # rather than resolving by precedence -- there is no reading of the config
        # under which the author meant both.
        use_pose = d.get("use_pose")
        use_encoder_pose = d.get("use_encoder_pose")
        if use_pose is not None and use_encoder_pose is not None \
                and bool(use_pose) != bool(use_encoder_pose):
            raise ValueError(
                f"use_pose={use_pose} contradicts use_encoder_pose={use_encoder_pose}; "
                f"they are the same flag. Keep one (use_pose is the current name)."
            )
        use_pose = bool(use_pose if use_pose is not None else (use_encoder_pose or False))

        field_cfg = FieldCfg(**d.get("field", {})) if "field" in d else FieldCfg()
        noise_cfg = NoiseCfg.from_dict(d.get("noise") or {})
        integrator_cfg = IntegratorCfg.from_dict(d.get("integrator") or {})
        control_cfg = ControlCfg.from_dict(d.get("control") or {})
        loss_cfg = LossCfg(**d.get("loss", {})) if "loss" in d else LossCfg()
        augmentation_cfg = AugmentationCfg(**d.get("augmentation", {})) if "augmentation" in d else AugmentationCfg()
        train_cfg = TrainCfg(**d.get("train", {})) if "train" in d else TrainCfg()
        init_cfg = InitCfg.from_dict(d["init"]) if d.get("init") else None

        centering = d.get("centering", "box")
        if centering not in CENTERING_DOMAINS:
            raise ValueError(
                f"unknown centering {centering!r}; expected one of "
                f"{sorted(CENTERING_DOMAINS)}"
            )

        dtype = d.get("dtype", "float32")
        if dtype not in DTYPES:
            raise ValueError(
                f"unknown dtype {dtype!r}; expected one of {list(DTYPES)}"
            )

        device = d.get("device", "cpu")
        if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(:\d+)?", device):
            raise ValueError(f"unknown device {device!r}; expected cpu, cuda or cuda:N")

        dim = d.get("dim", 3)
        if dim not in DIMS:
            raise ValueError(
                f"unsupported dim {dim!r}; expected one of {list(DIMS)}"
            )

        pose_application = d.get("pose_application", "post")
        if pose_application not in ("post", "pre"):
            raise ValueError(
                f"unknown pose_application {pose_application!r}; expected 'post' or 'pre'"
            )

        # Handle code config with special parsing for encoder_config and graph_spec
        code_dict = d.get("code", {})
        code_cfg = _parse_code_config(code_dict)

        cfg = cls(
            source=d["source"],
            target=d["target"],
            output_dir=d["output_dir"],
            landmarks=d.get("landmarks"),
            field=field_cfg,
            noise=noise_cfg,
            integrator=integrator_cfg,
            control=control_cfg,
            code=code_cfg,
            loss=loss_cfg,
            augmentation=augmentation_cfg,
            train=train_cfg,
            init=init_cfg,
            centering=centering,
            dtype=dtype,
            device=device,
            dim=dim,
            use_encoder_pose=use_pose,
            freeze_flow_at_identity=d.get("freeze_flow_at_identity", False),
            pose_application=pose_application,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """The rules between noise, integrator, freezing and objective.

        Rules inside one block live in that block (NoiseCfg, IntegratorCfg). Called
        by from_dict and again by assembly.build, so a config built directly is
        checked too. The older cross-field rules (dim, pose, freezing) are still
        assembly._validate_dim, _validate_pose_config and build.

        Raises:
            ValueError: naming the inconsistency
        """
        noisy = self.noise.kind != "none"
        _check_choice(self.loss.objective, LossCfg.OBJECTIVES, "loss.objective")
        if self.loss.quotient == "similarity":
            raise ValueError(
                "loss.quotient: similarity was removed: projecting out the target's "
                "scale direction makes the loss proportional to the model's size, so "
                "a drift that shrinks the shape to a point fits perfectly. Use none "
                "or rigid, with shapes whose sizes are kept."
            )
        _check_choice(self.loss.quotient, LossCfg.QUOTIENTS, "loss.quotient")

        if self.train.grad_clip is not None and not self.train.grad_clip > 0:
            raise ValueError(f"train.grad_clip must be positive, or null for no clipping; "
                             f"got {self.train.grad_clip}")
        if self.loss.quotient != "none" and self.loss.data_name != "gaussian":
            raise ValueError(
                f"loss.quotient={self.loss.quotient!r} scores the landmark residual on "
                f"shape space, which is defined for data_name: gaussian only (not "
                f"{self.loss.data_name!r})."
            )
        if "quotient" in self.loss.data_kwargs:
            raise ValueError("set loss.quotient, not loss.data_kwargs.quotient: the "
                             "guided control reads it too")

        if self.freeze_flow_at_identity and noisy:
            raise ValueError(
                f"freeze_flow_at_identity holds the flow at the identity map, which "
                f"ignores noise.kind={self.noise.kind!r}. Set noise.kind: none."
            )
        if self.freeze_flow_at_identity and self.integrator != IntegratorCfg():
            raise ValueError(
                "freeze_flow_at_identity replaces the integrator with the identity map, "
                "so the integrator block would be ignored. Remove it."
            )
        if noisy and self.integrator.kind == "euler":
            raise ValueError(
                f"integrator.kind='euler' is the deterministic ResNet step and cannot "
                f"apply noise.kind={self.noise.kind!r}. Use euler_maruyama, heun or "
                f"reversible_heun (heun and reversible_heun solve the Stratonovich "
                f"model directly; euler_maruyama adds the Itô correction to do so)."
            )
        if not noisy and self.integrator.substeps != 1:
            raise ValueError(
                f"integrator.substeps={self.integrator.substeps} splits each drift block "
                f"into Brownian increments, but noise.kind is 'none': there is no path, "
                f"and the drift steps once per block regardless. Set substeps: 1."
            )
        if not noisy and self.integrator.last_substeps:
            raise ValueError(
                f"integrator.last_substeps={self.integrator.last_substeps} splits the "
                f"last drift block into Brownian increments, but noise.kind is 'none': "
                f"there is no path. Remove it."
            )
        if self.noise.learn and self.loss.objective != "stochastic_lddmm":
            raise ValueError(
                f"noise.learn=true needs loss.objective: stochastic_lddmm. Under "
                f"objective {self.loss.objective!r} no term rewards noise, so training "
                f"only ever drives lambda to 0. Set noise.learn: false to fit the drift "
                f"under a fixed lambda."
            )
        if self.loss.objective != "stochastic_lddmm":
            if self.control.kind != "none":
                raise ValueError(
                    f"control.kind={self.control.kind!r} is the posterior of "
                    f"loss.objective: stochastic_lddmm, and would be ignored under "
                    f"{self.loss.objective!r}. Set the objective, or control.kind: none."
                )
            return

        # loss.objective: stochastic_lddmm. Each requirement is what keeps the ELBO an
        # ELBO, or keeps the noise identifiable; all failures are reported together.
        needs = []
        if not noisy:
            needs.append("noise.kind other than 'none': the noise is what the "
                         "posterior steers")
        if self.control.kind == "none":
            needs.append("control.kind: guided (or open_loop): the per-shape posterior")
        if self.integrator.kind not in ("euler_maruyama", "heun"):
            needs.append(f"integrator.kind euler_maruyama or heun, the schemes that "
                         f"apply path controls (not {self.integrator.kind!r})")
        if self.code.kind != "none":
            needs.append(f"code.kind: none (not {self.code.kind!r}): a per-shape code "
                         f"explains each shape for free, the KL never sees it, and the "
                         f"noise amplitude collapses to 0")
        if self.loss.data_name != "gaussian":
            needs.append(f"loss.data_name: gaussian (not {self.loss.data_name!r}): the "
                         f"likelihood, summed over the landmarks, with sigma = the observation noise")
        if self.loss.direction != "forward":
            needs.append("loss.direction: forward: the posterior maps template to shape")
        if self.loss.subsample_M != 0:
            needs.append("loss.subsample_M: 0: the likelihood needs every landmark")
        if self.augmentation.kind != "none" or self.use_encoder_pose \
                or self.code.pose.kind != "none":
            needs.append("no augmentation and no pose: the shapes must be aligned "
                         "beforehand (scripts/align_hands.py)")
        if needs:
            raise ValueError("loss.objective='stochastic_lddmm' needs:\n  - "
                             + "\n  - ".join(needs))


def _parse_code_config(code_dict: dict) -> CodeCfg:
    """Parse code config, handling nested encoder_config and graph_spec.

    Separates encoder/graph config from base code config and creates
    EncoderConfig/GraphSpec objects when kind == "encoder".

    Note: EncoderConfig/GraphSpec are only imported when needed (lazy import),
    so basic config parsing doesn't require e3nn/torch_geometric.
    """
    # Extract nested configs before passing to CodeCfg
    encoder_cfg_dict = code_dict.pop("encoder_config", {})
    graph_cfg_dict = code_dict.pop("graph_spec", {})
    pose_cfg = PoseCfg.from_dict(code_dict.pop("pose", {}))

    # Parse encoder_config if provided and kind is encoder
    encoder_cfg = None
    if code_dict.get("kind") == "encoder":
        from src.spec import EncoderConfig, EncoderLayerConfig
        declares_latent_dim = "latent_dim" in encoder_cfg_dict
        if encoder_cfg_dict:
            # Parse layer configs
            layers_data = encoder_cfg_dict.pop("layers", [])
            layers = [EncoderLayerConfig(**layer) for layer in layers_data]
            encoder_cfg = EncoderConfig(layers=layers, **encoder_cfg_dict)
        else:
            # Use default EncoderConfig
            encoder_cfg = EncoderConfig()

        # n_z SEEDS latent_dim when encoder_config did not name one. Without this,
        # `code: {kind: encoder, n_z: 256}` trains a 5-dim code -- EncoderConfig's
        # default -- discarding the one dimension the config actually stated, and
        # saying so only in a printed warning. Via replace() rather than by editing
        # the dict before construction, because EncoderConfig.layers must stay
        # non-empty and defaults to a list this function would otherwise have to
        # rebuild. When BOTH are given the rule below is unchanged: the encoder wins.
        if not declares_latent_dim and "n_z" in code_dict:
            encoder_cfg = dataclass_replace(encoder_cfg, latent_dim=code_dict["n_z"])

        # Validate n_z matches encoder's latent_dim
        config_n_z = code_dict.get("n_z", 256)
        encoder_latent_dim = encoder_cfg.latent_dim
        if config_n_z != encoder_latent_dim:
            print(f"WARNING: code.n_z={config_n_z} does not match encoder_config.latent_dim={encoder_latent_dim}")
            print(f"         Using encoder_config.latent_dim={encoder_latent_dim} (encoder determines code dimension)")
            code_dict["n_z"] = encoder_latent_dim

    # Parse graph_spec if provided and kind is encoder
    graph_spec = None
    if code_dict.get("kind") == "encoder":
        from src.spec import GraphSpec
        graph_spec = GraphSpec(**graph_cfg_dict) if graph_cfg_dict else GraphSpec()

    return CodeCfg(encoder_config=encoder_cfg, graph_spec=graph_spec, pose=pose_cfg,
                   **code_dict)
