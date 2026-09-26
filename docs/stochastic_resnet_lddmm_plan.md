# Stochastic ResNet-LDDMM: architecture and implementation plan

Status (2026-09-26, branch `phase1-realization`): Phase 1 done; Phase 2 done (the
noise primitives, `resnet_flow/noise_fields/`); integrators done and wired into the
flow (`resnet_flow/integrators/`, Phase 3 note), noise not yet trained with; Phase 6
done (the flow is dimension-agnostic). The package layout now follows
[architecture_plan.md](architecture_plan.md), which supersedes §3 below. Phase 0: git and golden regression tests done; the
`jacobian_determinants` fix is still open.
Scope: add Eulerian (Kunita / Holm) noise to the existing neural-network flow.
Out of scope: momentum (q, p) dynamics and stochastic EPDiff shooting. The drift stays
the existing `VelocityField` network, one ResNet block per time step.

---

## 1. Target model

```
dφ_t(x) = v_θ(t, φ_t(x); z) dt + Σ_{l=1..J} σ_l(φ_t(x)) ∘ dW_t^l
```

| Symbol | What it is | Where it lives |
|---|---|---|
| `v_θ` | drift: the existing `VelocityField` (time-varying ResNet blocks, stationary, e3nn) | unchanged |
| `σ_l` | smooth spatial noise fields, e.g. `λ_l · k(‖x − δ_l‖)` on a grid of centres | new `NoiseField` |
| `W` | J-dim Brownian motion, **one per shape per sample, shared by every point** | new `BrownianPath` |
| `∘` | Stratonovich: chain rule holds; the inverse map is the same SDE run backwards on the same path | integrator |

Why Eulerian noise (a field, same `dW` everywhere) and not per-point noise: per-point
noise tears the surface (Kunita paper, axiom 2). A shared field keeps every sample a
diffeomorphism and makes subsampled and full-resolution flows agree on common points,
which keeps `loss.subsample_M` valid.

### Discretisation (Lie splitting per time step k, `dt = 1/K`)

Forward, for `k = 0..K-1`:

```
q ← q + dt · v_k(q)                         # drift: the existing ResNet block, untouched
for r in 0..R-1:                            # R Brownian increments per drift step
    q ← Exp_S( Σ_l σ_l · ΔW_{k,r}^l )(q)    # flow of the frozen noise field for unit time
```

`Exp_S` is S Heun substeps of the frozen field `X(x) = Σ_l σ_l(x) ΔW^l`:

```
for s in 0..S-1:
    X1 = X(q) / S
    X2 = X(q + X1) / S
    q  = q + ½ (X1 + X2)
```

Inverse, for `k = K-1..0` (same path, increments negated, reverse order):

```
for r in R-1..0:
    q ← Exp_S( −Σ_l σ_l · ΔW_{k,r}^l )(q)   # exact inverse of the frozen flow up to substep error
q ← ModifiedEuler drift inverse (unchanged)
```

Why this scheme:

- **The drift step is the ResNet block, unchanged.** Kinetic energy, isometry and every
  field consumer see exactly what they see today.
- **Stratonovich for free.** Heun on the frozen field gives `x + X + ½(X·∇)X + O(|X|³)`,
  whose mean is the Stratonovich correction `½ Σ_l (σ_l·∇)σ_l dt`. A single Euler
  substep would silently give the Itô model instead.
- **Folding is controllable.** Each substep is a small smooth displacement. `S`
  (substeps) and `R` (increments per drift step) are the knobs, because noise moves
  points by about √dt per step, not dt.
- **Derivative-free.** `∂σ` is only needed for tests and diagnostics.
- **Grounded in the theory folder.** This is the Castell–Gaines / Exp-EM idea (step by
  flowing a frozen field) applied to the diffeomorphism group.
- **Exact deterministic regression.** With no noise the noise step returns `q`
  untouched, so deterministic runs stay bit-identical.

Why `R` exists: for `TimeVaryingField`, K is the number of network blocks, so you can't
refine time by raising K. Convergence tests and folding control therefore refine the
noise (R, S), not the drift.

---

## 2. Key design decision: how flow calls see the noise

Requirement: within one training step, every application of the deformation (forward,
inverse, full-resolution recompute, landmark term, equivariance term, apply chunks) must
use the **same code and the same Brownian path**.

| Option | How | Verdict |
|---|---|---|
| A. Stateful flow | `flow.resample(B)`; later calls reuse it | **Rejected.** Hidden temporal coupling. Stale noise leaks into eval, `infer` and apply. Batch mismatches fail far from their cause. |
| B. `noise=` kwarg | `flow(points, code, path)` at every site | Works, but threads two things through ~14 sites. Nothing stops a site from passing a fresh path, and pairing forward with inverse stays a convention. |
| **C. Realisation object** | `phi = flow.realize(code, path)`; then `phi(points)`, `phi.inverse(points)` | **Recommended.** |
| D. Noise inside the field or block | field returns `v·dt + σΔW` | **Rejected.** The field's contract is a velocity. Noise scales with √dt, not dt. It would break kinetic energy, `IsometryLoss` (the Jacobian would include noise) and everything that calls the field directly. |

On naming it "step": don't. `step` already means the Euler index (`field(x, step=k)`)
and the training iteration (`train_step`). The per-training-step object is one
*realisation* of the random map, so call it `FlowRealization` / `realize`.

Why C:

1. **It is the maths.** `φ^ω_z` is one sample of a random diffeomorphism, and points are
   acted on by it.
2. **"Same noise" becomes structural, not a convention.**
3. **It also binds the code.** That removes an existing hazard documented in
   `IsometryLoss` and `EquivariantDeformationLoss`: the code "must be the SAME code the
   trajectory was integrated with".
4. **Deterministic is just a realisation with a zero path.** Consumers need no branches.
5. **The wrong thing becomes impossible.** After migration, `NeuralODEFlow.forward` and
   `inverse` raise and point to `realize`, so no call site can bypass the path.

---

## 3. Target module layout

As built, the noise is its own package next to `resnet_lddmm`, with no imports from
`resnet_flow`; the flow will import it, never the other way round.

```
src/noise_fields/
  kernels.py        radial kernels k(r) and ∇k: gaussian, cubic_bspline, matern32, matern52,
                    all normalised to k = 1 − r²/(2ρ²) + o(r²) so ρ means the same for each
  base.py           NoiseField ABC (displacement; coefficients, ito_correction, variance,
                    covariance for tests and diagnostics)
  none.py           NoNoise (J = 0), null object
  grid.py           KernelNoise (any centres), KernelGridNoise (grid centres), grid_centres
  path.py           PathSpec, BrownianPath
  sampler.py        PathSampler (own torch.Generator, train/eval policies)
  steps.py          NoiseStep ABC, FrozenFieldFlow; CorrectedEuler (test oracle only)
  driver.py         NoiseDriver (noise field + path + step), NullDriver, make_driver
src/resnet_lddmm/resnet_flow/
  realization.py    FlowRealization
  flow.py           NeuralODEFlow gains `noise`, `noise_step`, `path_spec()`, `realize()`
  integrators.py    ForwardEuler / ModifiedEuler take a driver
  trajectory.py     + noise_displacements, + path (both optional)
  controls/         (Phase 7) ControlSource ABC, AutoDecoderControls, EncoderControls
```

### Interfaces (sketch)

```python
class NoiseField(nn.Module, ABC):
    channels: int                                  # J
    def displacement(self, x, dw) -> Tensor: ...   # x [B,N,D], dw [B,J] -> Σ_l σ_l(x) dw_l  [B,N,D]
    def coefficients(self, x) -> Tensor: ...       # [B,N,D,J]; diagnostics/tests only
    def ito_correction(self, x) -> Tensor: ...     # ½ Σ_l (σ_l·∇)σ_l; diagnostics/tests only
```

`KernelGridNoise`:

- **Centres.** C centres on a regular grid over `CENTERING_DOMAINS[cfg.centering]` plus
  a margin. Stored as a non-persistent buffer, rebuilt from config, so checkpoints only
  carry amplitudes.
- **Channels.** Per-centre, per-direction channels, so `J = C·D`.
- **Evaluation.** `displacement = K(x, δ)[B,N,C] @ (λ ⊙ dw.view(B,C,D))`, costing
  O(N·C) per evaluation.
- **Amplitudes.** `amplitudes: shared | per_direction | per_centre` (stochlandyn's
  `reduced_parameters`), log-parameterised.
- **Dimension-generic.** D is read from `x`.

```python
@dataclass(frozen=True)
class PathSpec:
    steps: int        # K (drift steps)
    resolution: int   # R (increments per drift step)
    batch: int        # B
    channels: int     # J
    dt: float         # 1/K

@dataclass(frozen=True)
class BrownianPath:
    dw: Tensor        # [K, R, B, J], each entry ~ N(0, dt/R)
    is_zero: bool     # fast identity path
    # zeros(spec), increment(k, r) -> [B,J], shifted(h) (Phase 7), repeat(M),
    # antithetic(), detach(), to(device, dtype)

class PathSampler:                     # not an nn.Module; owned by the stepper
    def __init__(self, seed, train_policy="sample", eval_policy="zero"): ...
    def sample(self, spec) -> BrownianPath: ...
    def train(self): ...
    def eval(self): ...

class NoiseStep(ABC):
    def forward(self, noise, q, dw) -> Tensor: ...
    def inverse(self, noise, q, dw) -> Tensor: ...

class NoiseDriver:                     # built by the realisation; integrators only see this
    def advance(self, q, k) -> Tensor: ...  # all R increments of drift step k
    def retreat(self, q, k) -> Tensor: ...  # reverse order, negated increments
# NullDriver.advance / retreat return q unchanged (no arithmetic)

class FlowRealization:
    flow, code, path
    def __call__(self, points) -> Trajectory: ...     # expands points to path batch
    def inverse(self, points) -> Trajectory: ...
    field, batch                                       # properties
    def drift_only(self) -> "FlowRealization": ...     # same code, zero path
    def detached(self) -> "FlowRealization": ...       # detached code and path
    def repeat(self, m) -> "FlowRealization": ...      # B -> B·M (code repeat_interleave, path repeat)
```

The integrator loop becomes (forward):

```python
for k in range(K):
    v = field(q, step=k, code=code)
    q = q + dt * v                      # unchanged ResNet block
    q_next = driver.advance(q, k)       # identity for NullDriver
    record(v, q_next - q)
    q = q_next
```

`Trajectory` gains `noise_displacements: Optional[Tensor] = None` ([K,B,N,D]) and
`path: Optional[BrownianPath] = None`. The defaults keep the existing positional
constructions working. `kinetic_energy()` stays on the **drift** velocities: noise is
not a control, and finite-differenced positions would blow up like 1/dt.

---

## 4. Call-site migration (Phase 1)

| Site | Now | After |
|---|---|---|
| [mapping_error.py:316](../src/resnet_lddmm/resnet_flow/losses/mapping_error.py#L316), [:332](../src/resnet_lddmm/resnet_flow/losses/mapping_error.py#L332) (unidirectional + `save_full`) | `flow(template_points, code)` | `phi(template_points)`; the `save_full` recompute moves to the stepper (see below) |
| [mapping_error.py:572-573](../src/resnet_lddmm/resnet_flow/losses/mapping_error.py#L572), [:587-588](../src/resnet_lddmm/resnet_flow/losses/mapping_error.py#L587) (bidirectional) | `flow(...)`, `flow.inverse(...)` | `phi(...)`, `phi.inverse(...)`; the `save_full` pair moves to the stepper |
| [terms.py:433](../src/resnet_lddmm/resnet_flow/losses/terms.py#L433) landmark | `ctx.flow(points, ctx.code)` | `ctx.phi(points)` |
| [terms.py:356](../src/resnet_lddmm/resnet_flow/losses/terms.py#L356), [:363](../src/resnet_lddmm/resnet_flow/losses/terms.py#L363) equivariance | `ctx.flow(..., code)` | `ctx.phi.detached()` when `field_only`; `.drift_only()` from Phase 4 |
| [pair.py:109](../src/resnet_lddmm/resnet_flow/registration/pair.py#L109), [cohort.py:105](../src/resnet_lddmm/resnet_flow/registration/cohort.py#L105) isometry | `iso_loss(traj, flow.field, code)` | `iso_loss(traj, phi)` |
| [cohort.py:361-397](../src/resnet_lddmm/resnet_flow/registration/cohort.py#L361) `infer` | `self.flow(..., z_new)` | delete (unused; see below) |
| [generate.py:70](../src/resnet_lddmm/resnet_flow/generate.py#L70) `synthesize` | `flow.inverse(T, code)` | `flow.realize(code, path).inverse(T)` |
| [client.py:213](../src/resnet_lddmm/resnet_flow/apply/client.py#L213) apply chunks | two branches, `self.flow(part, self.code)` per chunk | one chunk loop over one `phi` |
| [client.py:223](../src/resnet_lddmm/resnet_flow/apply/client.py#L223), [:259](../src/resnet_lddmm/resnet_flow/apply/client.py#L259), [:268](../src/resnet_lddmm/resnet_flow/apply/client.py#L268), [flow.py:121](../src/resnet_lddmm/resnet_flow/flow.py#L121) | positional `Trajectory(...)` | `dataclasses.replace` / keyword construction |
| `LossContext` | `flow`, `code` | adds `phi`; `code` via `phi.code`; `flow` kept for module access |

The mapping error signature becomes `(phi, data_term, template, sample, encoder_pose)`.
The stepper builds `phi`. Broadcasting the template from `[1,N,D]` to the batch moves
into the realisation.

### Is the call-site count itself a flaw?

Partly. Many consumers of one map is normal: the template, the inverse of the sample,
landmarks, the posed template and apply chunks are genuinely different point sets.

The flaw is the **API shape**. Every site receives the ingredients `(flow, code)` and
reassembles the map itself, so "same code (later: same noise)" is re-established by
convention each time. The symptoms are already visible:

- the batch-broadcast check is copied 6 times in `mapping_error.py`;
- comments in `IsometryLoss` and `EquivariantDeformationLoss` warn about using the
  wrong code.

The realisation fixes the API shape. Separately, several sites are **real duplication or
misplaced responsibility** and should disappear rather than migrate:

| Sites | Problem | Action |
|---|---|---|
| `cohort.infer` (4 calls) | No caller anywhere. Its inline loss has already diverged from training: unweighted data term, `mean(z²)` instead of `code_source.penalty()`, no subsampling, no configured terms. | Delete. If needed later, rebuild on the stepper's own value computation with a code override. |
| `save_full` recomputes in both mapping errors (3 calls) | An export concern inside a loss object; read only by `TrajectoryExporter` ([callbacks.py:136](../src/resnet_lddmm/resnet_flow/callbacks.py#L136), [:197](../src/resnet_lddmm/resnet_flow/callbacks.py#L197), [:1390](../src/resnet_lddmm/resnet_flow/callbacks.py#L1390)) | The stepper records them from the step's own `phi`, under `no_grad`, before the optimizer update ([full_resolution.py](../src/resnet_lddmm/resnet_flow/registration/full_resolution.py)); exporters read `stepper.last_fwd_traj_full` / `last_bwd_traj_full`. Recomputing in a callback would use post-update weights and silently change what is exported. |
| `client._integrate` (2 calls) | Separate unchunked and chunked branches | One loop over chunks with one `phi` (a single chunk when unchunked). |

After this, about 8 genuine consumers remain, each applying the *same* map to a
different point set.

---

## 5. Phases

Every phase has an exit criterion. Phases 1 and 3 must leave deterministic results
**bit-identical**.

### Phase 0: safety net

1. Put the project under version control (it is not a git repository today) and commit
   the current state.
2. Set up a pytest harness with tiny fixtures in float64 with a fixed seed: a synthetic
   pair (e.g. a 300-point ellipsoid and a bent ellipsoid) and a 3-shape cohort.
3. Record golden outputs:
   - forward and inverse trajectories for `time_varying` and `stationary` fields;
   - the loss breakdown after 20 training steps for pair mode (unidirectional,
     bidirectional, landmarks, pose pre and post) and for cohort mode.
4. Replace the stub in [diagnostics.py](../src/resnet_lddmm/resnet_flow/diagnostics.py)
   `jacobian_determinants`. It currently returns the identity for every point, so
   `diag/det_min` is always 1, and `DiagnosticsCallback` swallows exceptions. Compute
   the real determinant with 3 JVPs per point through the flow. It's needed to measure
   folding once noise exists.

**Exit:** goldens recorded; a meaningful `det_min` on a deterministic run.

### Phase 1: `FlowRealization` (deterministic, no behaviour change)

1. Add `realization.py` with `__call__`, `inverse`, `field`, `code`, `batch` and
   `detached()`.
2. Add `NeuralODEFlow.realize(code)`; `IdentityFlowWrapper.realize` returns an identity
   realisation.
3. Remove, rather than migrate, the sites in §4 "Is the call-site count itself a flaw?":
   - delete the unused `cohort.infer`;
   - move the full-resolution recompute out of the mapping errors into the stepper
     (`registration/full_resolution.py`, under `no_grad`); exporters read it from the
     stepper, which also exposes `last_phi`;
   - collapse `client._integrate` into one chunk loop.
4. Migrate the remaining call sites in §4. `LossContext` carries `phi`; `IsometryLoss`
   reads `phi.field` and `phi.code`. The 6 copies of the batch broadcast go into `phi`.
5. Once nothing uses them, make `NeuralODEFlow.forward` and `inverse` raise with a
   pointer to `realize`.

**Exit:** goldens bit-identical.

### Phase 2: noise primitives (standalone, no integration yet)

**Done**, in `resnet_flow/noise_fields/` (§3), with the Phase 3 drivers included since they
depend only on the noise side. Beyond the sketch: a `per_channel` amplitude mode
(stochlandyn's unreduced λ), `KernelNoise` for arbitrary centres, and
`BrownianPath.coarsened` / `cat` for convergence tests and antithetic pairs. Kernels
take distances from a direct (non-matmul) `cdist`, so gradients are 0, not NaN, on a
centre. Tested in `tests/test_noise_fields.py` (40 tests, including all five below).
The original sketch follows.

1. `kernels.py`: gaussian, cubic B-spline, Matérn 3/2 and 5/2, each with a radial
   derivative. All C².
2. `NoiseField` ABC, `NoNoise`, `KernelGridNoise`.
3. `BrownianPath` and `PathSpec`.
4. `PathSampler` with its own `torch.Generator`. The separate stream means turning
   noise on does not change the subsample or augmentation draws, which keeps A/B
   comparisons clean.
5. `NoiseStep`, `FrozenFieldFlow` (Heun substeps), and `CorrectedEuler` as a test
   oracle.

Tests:

- **Covariance.** Empirical `Cov(σ(x_i)ΔW, σ(x_j)ΔW) ≈ Σ_l σ_l(x_i) σ_l(x_j)ᵀ · dt`,
  the IPMI paper's "Lagrangian noise" formula.
- **Stationarity.** Pointwise variance `Σ_l |σ_l(x)|²` is flat over the domain within a
  tolerance (needs spacing ≲ radius). The Itô correction equals `∇(variance)/(4D)` for
  this grid, so it should be ≈0 inside the domain.
- **Stratonovich.** Over many draws, `E[FrozenFieldFlow displacement] ≈ ito_correction(x) · dt`,
  while a single Euler substep gives ≈0 (Itô). This test proves the scheme is Stratonovich.
- **Inverse.** `inverse(forward(x)) − x → 0` as S grows.
- **Sampler.** Reproducible from a seed; does not touch the global RNG.

**Exit:** all primitives tested in isolation.

### Phase 3: stochastic integration

**Integrators done; wiring open.** Instead of the Lie splitting of §1, the package
`resnet_flow/integrators/` has four unsplit schemes on one `Dynamics` (drift
network + code, noise field + path): `Euler` (bit-identical to `ForwardEuler` /
`ModifiedEuler`), `EulerMaruyama` (with the Itô correction, so it solves the same
Stratonovich model), `Heun`, and `ReversibleHeun` via torchsde (one solve per drift
block so steps never straddle two ResNet blocks; optional reversible adjoint).
`Trajectory` moved into the package. Since `refactor` the flow is
`Flow(field, integrator, noise)` and `realize(code, path)` builds the `Dynamics`; the
old `resnet_flow/integrators.py` and the noise-side `FrozenFieldFlow` / `NoiseDriver`
are gone. Open: stepper-owned `PathSampler`, config blocks (Phase 4). Tested in
`tests/test_integrators.py`.

1. Add `NoiseDriver` and `NullDriver` (§3). (Done with Phase 2.)
2. `ForwardEuler` and `ModifiedEuler` accept a driver. Forward: drift step, then
   `advance`. Inverse: `retreat`, then the unchanged drift inverse.
3. Extend `Trajectory` with `noise_displacements` and `path`.
4. `NeuralODEFlow` holds `noise` (default `NoNoise`) and `noise_step`.
   `path_spec(batch)` returns `PathSpec(K, R, batch, J)`, and `realize(code, path)`
   validates the path against it.

Tests:

- `NoNoise` gives bit-identical goldens, and so does `KernelGridNoise` with a zero path.
- **Subsample consistency:** `phi(X)[:, idx] ≈ phi(X[:, idx])` up to float round-off
  (non-contextual fields). It is not bitwise: BLAS picks kernels by matrix size, which
  shows up as ~3e-8 in float32 even for the deterministic flow today.
- **Chunk invariance** in apply.
- **Inverse residual:** forward→inverse residual as a function of S and R.
- **Strong convergence:** refine R against a fine reference built from the same
  Brownian path (coarse increments are sums of fine ones). Expect order ≈0.5.
- **Folding:** flips and `det_min` as functions of λ/radius and S.

**Exit:** a stochastic realisation passes all tests; deterministic behaviour unchanged.

### Phase 4: training with an expected loss

Objective: `E_W[ D(φ^W · T, S) / (2σ²) ] + kinetic`, estimated by Monte Carlo.

1. **Config.** **Done**, as built in §6: `noise:` and `integrator:` blocks,
   `loss.objective`, `assembly.build_noise` / `build_integrator`, and the rules in
   `NoiseCfg` / `IntegratorCfg` / `ExperimentCfg.validate()`. Tested in
   `tests/test_stochastic_config.py`. The sampler is built with item 2.
2. **Stepper.** Steppers own a `PathSampler`. In `_values`:
   `path = sampler.sample(flow.path_spec(B·M))`, then `phi = flow.realize(code⊗M, path)`.
   `stepper.train()` / `eval()` switch the sampler's policy (four-method protocol).
3. **Monte Carlo.** Support `mc_samples: M` and `antithetic` pairs. Repeat the sample
   points and weights to `B·M` explicitly; the data term averages over M.
4. **Term policy.**
   - Equivariance and flow-rotation terms use `phi.drift_only()`: they fix gauge and
     equivariance of the drift, and noise only adds variance to them.
   - The landmark term uses `phi`: landmarks move with the same random diffeomorphism.
   - Isometry is unchanged: it takes the drift's Jacobian along the trajectory.
5. **Parameters.**
   - Split the optimiser groups: drift params from `flow.field` (with weight decay),
     noise params from `flow.noise` (own lr, no weight decay). Today's
     `flow.parameters()` group would silently decay λ.
   - Validation: `noise.learn: true` with this objective is an error. Nothing in the
     objective rewards noise, so λ is driven to 0. Learning λ needs Phase 7.
6. **Checkpoints.**
   - `stepper.state_dict()` gets a separate `"noise"` part (flow state minus `noise.*`,
     plus `noise.state_dict()`), and `InitCfg.PARTS` gains `"noise"`.
   - Warm start with `parts: [flow]` from a deterministic checkpoint leaves the noise
     at its initial value.
   - Apply loads both parts. If a checkpoint has no `"noise"` part, the config must say
     `noise.kind: none`; otherwise fail with a clear message.
   - If `"noise"` is explicitly requested but missing, that is an error.
7. **Validation rules.**
   - `freeze_flow_at_identity` implies `noise.kind: none`.
   - `pose_application: pre` with noise gives a warning: the posed template may leave
     the grid, where the noise vanishes.
8. **Callbacks.**
   - Log λ statistics, the per-step ratio of noise to drift displacement, `det_min` and
     flips.
   - `TrajectoryExporter` writes a `noise_displacement` point field alongside
     `velocity`.

**Experiment:** warm start from a trained deterministic pair; sweep λ, radius and S;
check folding and data-term degradation.

**Exit:** a stable stochastic pair run with no flips at the chosen settings.

### Phase 5: inference and uncertainty outputs

1. Add `noise: {mode: off|sample, samples: M, seed}` to `ApplyCfg`. The client builds one
   realisation per sample, and all chunks share it.
2. Outputs:
   - the drift-only deformation, as today;
   - the ensemble mean;
   - per-vertex standard deviation (square root of the covariance trace) as a point
     field, which is the uncertainty map;
   - optionally, per-sample VTPs.

   The manifest records the seed.
3. `generate.py`: sample shapes from the prior (fresh paths, zero control). This
   replaces the Gaussian-on-codes sampler.
4. `cohort.infer` runs on a realisation (noise off by default).

**Exit:** `apply` produces reproducible ensembles and an uncertainty field.

### Phase 6: dimension and landmark data (for validation on the hands data)

**Done.** As built: a top-level `dim: 2 | 3` config key (default 3), threaded into
the fields (`spatial_dim`), FiLM and position-aware conditioning, the isometry
Jacobian, Procrustes, point-to-plane, joint normalisation and triangle flips. `.npy`
point arrays load directly (pair and cohort); VTK export writes 2D shapes at z = 0,
and `load_shape(..., dim=2)` reads such a file back. Poses, augmentation, the e3nn
field and encoder, and landmark CSVs are rejected at build time for `dim: 2`. Tested
in `tests/test_dim2.py`; a 40-hand cohort (56 landmarks, `l2` data term) trains.
The original sketch follows.

1. Add `field.dim` (default 3) for `time_varying` and `stationary`; the literal 3s are
   at [blocks.py:17](../src/resnet_lddmm/resnet_flow/fields/blocks.py#L17) and
   [time_varying.py:26](../src/resnet_lddmm/resnet_flow/fields/time_varying.py#L26)
   plus the stationary MLP. Equivariant fields validate `dim == 3`.
2. Add a loader for landmark cohorts in correspondence (`.npy` files of shape [N, D])
   that builds cohort batches; use the `l2` data term.
3. Relax the hard `shape[-1] == 3` checks where the code is D-generic. Export 2D results
   as plots or CSV instead of VTP.

**Exit:** deterministic cohort registration of `data/hands_npy` (40 shapes × 56 landmarks, 2D).

### Phase 7: variational cohort model (learns the noise)

**Model.**

- The prior is the drift `v_θ` plus noise `σ_λ`. The drift is unconditioned: it carries
  the population's mean deformation of the template.
- The posterior for shape i is the same flow, with its Brownian path shifted by an
  open-loop control `h_i ∈ ℝ^{K×J}`: `ΔW_k ← ΔW_k + h_{i,k} · dt`.
- Girsanov gives `KL_i = ½ Σ_k ‖h_{i,k}‖² dt`.
- `ELBO_i = E_W[ log p(S_i | φ^{W+h_i}_1 · T) ] − KL_i`.

The integrators do not change: a control is just a shifted path.

1. `ControlSource` ABC and `AutoDecoderControls` (a zero-initialised table
   `[num_shapes, K, J]`), reusing the `AutoDecoderCodes` machinery.
2. The realisation accepts a control and uses `path.shifted(h)`.
3. A `control_kl` loss term. Its weight is fixed at 1 for a proper ELBO.
4. **Observation model (decision needed).** The data term must be a Gaussian
   log-likelihood: a sum over points (not the current mean), rescaled by `N_full/N_sub`
   under subsampling, with σ_obs fixed or learnable. With today's mean reduction, the
   balance between KL and data depends on the number of points.
5. **Validation rules.**
   - `objective: variational` requires `code.kind: none` for the drift. Otherwise
     per-shape variation leaks into the conditioned drift, which the KL doesn't charge,
     and λ collapses to 0.
   - `direction: forward`.
   - `control.kind` must not be `none`.
   - `noise.learn` is allowed.
6. **Validation.** First, sample a synthetic cohort from a known (v, λ) and check that λ
   is recovered (the papers' own test). Then fit the hands data: inspect the estimated λ
   and compare prior samples with the data.
7. **Amortised controls.** An encoder head predicts h (`EncoderCodes` with `n_z = K·J`).
   Registering a new shape means optimising h with the KL (a MAP estimate), which
   replaces `cohort.infer`'s code optimisation.

**Exit:** λ recovered on synthetic data; a fitted model of the hands data.

### Phase 8: later / optional

- `NoiseField.act(g)`: rotate the centres and directions, giving pathwise-equivariant
  noise, so `EquivariantDeformationLoss` can use the stochastic `phi` with e3nn fields.
- A learnable template: estimate the cohort mean shape jointly, as the papers do with q0.
- Closed-loop controls `h(t, φ_t)`; learning the noise radius; a learned smooth neural
  noise field (C² activations).
- Compact-support B-spline sparsity for large meshes; `torch.utils.checkpoint` around
  noise steps if memory binds.
- Reversible Heun / Brownian Interval (Kidger et al.) only if K grows well beyond ~10.

---

## 6. Config sketch

As built in `config.py` (`NoiseCfg`, `IntegratorCfg`, `LossCfg.objective`). Under
`noise.kind: none`, or for an integrator kind that doesn't read it, a key set away
from its default is an error.

```yaml
noise:
  kind: none              # none | kernel_grid
  kernel: gaussian        # gaussian | matern32 | matern52 | cubic_bspline
  radius: 0.15            # kernel scale ρ, normalised units (required)
  spacing: 0.1            # centre spacing; keep <= ~radius for a stationary variance (required)
  margin: null            # grid extends this far past the centering domain; null = 2·radius
  amplitude: 0.02         # initial λ (required)
  amplitudes: shared      # shared | per_direction | per_centre | per_channel
  learn: false            # true only with loss.objective: variational (Phase 7)
  seed: null              # path sampler seed; null = train.seed
  mc_samples: 1
  antithetic: false       # (W, −W) pairs; needs an even mc_samples
  eval_policy: zero       # zero (the drift alone) | sample

integrator:
  kind: euler             # euler | euler_maruyama | heun | reversible_heun; euler takes no noise
  substeps: 1             # R: Brownian increments per drift block; > 1 needs noise
  inverse_iterations: 2   # euler, euler_maruyama
  stratonovich: true      # euler_maruyama
  adjoint: false          # reversible_heun

loss:
  objective: expected     # expected (Phase 4) | variational (Phase 7, not implemented)

control:                  # Phase 7
  kind: none              # none | auto_decoder | encoder
```

---

## 7. Risks

| Risk | Detail | Mitigation |
|---|---|---|
| Memory | Backprop stores `[B,N,C]` kernel matrices for `2·S·R·K` evaluations. N = 2000, C ≈ 800 gives ~6 MB each, ~250 MB at S = 2, K = 10. | Coarser spacing, compact kernels, checkpointing |
| Folding | Noise displacement scales with √dt | S, R, radius, λ; monitor `det_min` and flips |
| Drift at the grid boundary | The Itô correction is proportional to the gradient of the noise variance, which is non-zero where the grid ends | Margin; stationarity test |
| Gradient variance | One Monte Carlo sample per step | Antithetic pairs, `mc_samples` |
| Eval comparability | Sampled eval metrics are noisy | `eval_policy: drift_only`. Note that drift-only is not the mean trajectory. |
| Silent API bypass | A new call site uses the flow directly | `NeuralODEFlow.forward` / `inverse` raise after Phase 1 |

---

## 8. Decisions needing an owner's call

1. **Checkpoints:** a separate `"noise"` part (recommended) or non-strict loading.
2. **Eval default:** `drift_only` (recommended) or sampled.
3. **Observation model for Phase 7** (§5, Phase 7 item 4): sum vs mean reduction,
   subsample rescaling, whether σ_obs is learnable.
4. **Ordering:** whether Phase 6 (2D hands) comes before Phase 7, or Phase 7 is first
   validated on 3D synthetic cohorts only.
