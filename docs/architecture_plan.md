# resnet_flow architecture review: fitting in the noise fields and integrators

Status (2026-09-26, branch `phase1-realization`): R0, R1 and R2 done in the
`refactor` commit, together with three splits from later phases: `runner.py` into
`assembly.py` / `data.py` / `runner.py` (R3), the `callbacks/` package and
`losses/regularizers.py` (R5). Unlike this proposal, `noise_fields/` and `integrators/`
now live INSIDE `resnet_flow/`. Still open:
- R3: moving the older cross-field rules (dim, pose, freezing) from `assembly.py`
  into `ExperimentCfg.validate()`. Done: `NoiseCfg`, `IntegratorCfg`,
  `loss.objective`, `build_noise` / `build_integrator`, and `validate()` with the
  stochastic rules. R lives in `integrator.substeps` (§5.1);
- R4: done are the stepper-owned `PathSampler`, train/eval policies and Monte Carlo
  (a loop over paths, not the B·M `expand` of §3, so callbacks keep one row per
  shape), the noise and control optimizer groups, and the checkpoint parts
  `flow | noise | codes | controls | optimizer | sampler` (`init.parts` defaults to
  every part the checkpoint carries). Open: `drift_only()` for the equivariance terms
  (the method exists; the 3D terms do not use it yet);
- R2 is complete: the `shape_ids` fix landed with a re-captured `cohort_bidirectional`
  golden;
- R5: the `jacobian_determinants` fix and the noise diagnostics.

Companion to [stochastic_resnet_lddmm_plan.md](stochastic_resnet_lddmm_plan.md). This plan
replaces its §3 module layout and changes the order of its Phases 3–5.

---

## 1. Verdict

**Yes, restructure, but only at the seams, and in phases.**

The mathematical layer is in good shape:
- the drift network in `fields/` and `conditioning/`;
- the noise side in `src/noise_fields/`;
- the time-stepping in `src/resnet_lddmm/integrators/`;
- `FlowRealization` as the single way a flow is applied.

What needs to change is where these parts meet the training code, because that's where
the stochastic features (sampler, Monte Carlo, policies, checkpoints) have to land:

1. **`NeuralODEFlow` / `FlowRealization` duplicate `Dynamics`.** The flow reassembles
   `(field, code)` for the old integrators through `_integrate(q, code)`. `Dynamics`
   already *is* "drift + code + noise + path".
2. **Two steppers that are ~90% the same.** `registration/pair.py` and `cohort.py` differ
   in a type name and a few lines. Every stochastic feature would have to be written twice.
3. **The mapping error talks through side channels.** The stepper reads back
   `last_fwd_traj`, `last_bwd_traj`, `last_template_points`, `last_sample_points`,
   `last_effective_pose` and `subsample_n`. Monte Carlo samples and paths would add more.
4. **Monoliths that each new feature grows further:**
   - `runner.py` (1088 lines: assembly, validation, data loading, run, a callback);
   - `callbacks.py` (1423 lines, 11 callbacks);
   - `losses/data_terms.py` (1243 lines, including the flow regulariser `IsometryLoss`).
5. **Dead or superseded code:**
   - `adaptation/` (imports missing modules) and `conditioning/factory.py` (unused);
   - `callbacks_encoder_pose.py` (imported nowhere);
   - the `set_template` hooks in `pair.py` and `apply/client.py` (no field implements it);
   - runner branches for three unregistered equivariant fields;
   - the old `resnet_flow/integrators.py`;
   - `noise_fields/steps.py` and `driver.py`, superseded by the unsplit schemes.

Don't do it as one big-bang rename. Folder names and the Registry pattern stay. Each
phase below keeps the goldens bit-identical, except where a bug fix is deliberately
re-captured.

---

## 2. What stays as it is

| Part | Why it stays |
|---|---|
| `fields/`, `conditioning/`, `codes/`, `poses/`, `augmentation/` | Clean ABC + registry pattern; noise does not touch them. |
| `FlowRealization` as the only way to apply a flow | Phase 1 paid for this; consumers won't change again. |
| `noise_fields/` and `integrators/` as their own packages (now inside `resnet_flow/`) | The dependency direction `flow → integrators → noise_fields` has no cycles. |
| `apply/` (client / runner / config / cli) | Right split. It only needs a noise mode (plan Phase 5). |
| Registry + `registrations.py` | Stays; gains `noise` and `integrator` categories. |

---

## 3. Target structure

```
src/resnet_lddmm/resnet_flow/
  noise_fields/        σ fields, kernels, paths, sampler (steps.py, driver.py removed)
  integrators/         Dynamics, Euler / EM / Heun / ReversibleHeun / Identity, Trajectory
                       (torchsde imported lazily, so importing Trajectory does not need it)
  flow.py              Flow: field + noise + integrator + K, R;  path_spec(B);  realize(code, path)
  realization.py       FlowRealization: a Dynamics + an integrator (+ expand, detached, drift_only)
  fields/ conditioning/ codes/ poses/ augmentation/     unchanged
  losses/
    data_terms.py      point-set distances only
    regularizers.py    kinetic, IsometryLoss (moved), later control_kl
    mapping_error.py   returns a MappingResult instead of storing last_* attributes
    terms.py           LossContext terms (unchanged interface)
    field_weights.py   per-vertex weights for the field-weighted chamfer (moved)
  registration/
    stepper.py         ONE Registration stepper (pair and cohort), owns the PathSampler
    full_resolution.py
  assembly.py          build_field / build_noise / build_integrator / build_flow / build(...)
  data.py              load_pair / load_cohort / loaders
  runner.py            run(): assembly + callbacks + orchestrator, nothing else
  config.py            + NoiseCfg, IntegratorCfg; ExperimentCfg.validate() owns ALL cross-field rules
  callbacks/           export.py, diagnostics.py, logging.py, gradients.py, pose.py, encoder.py
  apply/ generate.py io.py diagnostics.py landmarks.py checkpoint.py
```

### Key interfaces

```python
class Flow(nn.Module):                      # replaces Flow ABC + NeuralODEFlow
    field: VelocityField                    # drift
    noise: NoiseField = NoNoise()           # σ; parameters only when learned
    integrator: Integrator = Euler()        # one object: forward + inverse
    steps: int                              # K; checked against a time-varying field's num_blocks
    substeps: int = 1                       # R
    def path_spec(self, batch) -> PathSpec
    def realize(self, code=None, path=None) -> FlowRealization

class FlowRealization:
    dynamics: Dynamics; integrator: Integrator
    code, path, field, batch                # properties, read off the dynamics
    def __call__(points) / inverse(points) -> Trajectory
    def expand(points)                      # [b,N,D] -> this batch: 1 -> B, and B -> B·M (repeat_interleave)
    def detached() / drift_only()           # drift_only: same code, zero path (equivariance terms)

@dataclass(frozen=True)
class MappingResult:                        # what the mapping error RETURNS
    data: Tensor; kinetic: Tensor
    fwd: Trajectory; bwd: Optional[Trajectory]
    template_points: Tensor; sample_points: Tensor; pose: tuple
```

Two details matter here:

- **Monte Carlo falls out of `expand`.** The stepper draws a path for B·M and realises
  with `code.repeat_interleave(M)`. The mapping error already sends the template and the
  sample through `phi.expand`, so both reach batch B·M. The data term's batch mean is then
  the Monte Carlo average, with no Monte Carlo code in the loss.
- **Pose-only mode becomes an `Identity` integrator**, not a wrapper module. This removes
  the `wrapped_flow.` state-dict prefix hack in `IdentityFlowWrapper`, and a pose-only
  checkpoint has the same keys as any other. See decision §5.2.

---

## 4. Migration phases

Every phase ends with the full suite green. Goldens stay bit-identical unless a phase
says otherwise.

### R0: remove dead and superseded code

- Delete:
  - `adaptation/`, `conditioning/factory.py` (plus its export), `callbacks_encoder_pose.py`;
  - the `set_template` hooks (`pair.py`, `client._field_is_contextual`);
  - the runner branches for the unregistered equivariant fields;
  - `UnidirectionalMappingError.pose_call_counter`.
- Delete `noise_fields/steps.py` and `driver.py` together with their tests. Stratonovich
  correctness is already covered in `test_integrators`: Itô EM levels off, Stratonovich
  EM converges.
- Make the `ReversibleHeun` import in `integrators/__init__.py` lazy, so torchsde is
  only needed to use it.
- Merge the two `apply_pose` copies (`mapping_error.py`, `terms.py`) into one.

**Exit:** suite green, goldens bit-identical.

### R1: flow = field + noise + integrator

- `Flow` as in §3. `realize(code, path=None)` builds a `Dynamics` (a `None` path is
  deterministic).
- Delete `resnet_flow/integrators.py` and the `_integrate` / `_integrate_inverse`
  indirection.
- `build_flow` uses `Euler()`. It already matches `ForwardEuler` / `ModifiedEuler`
  bit for bit, so no result changes.
- Replace `IdentityFlowWrapper` with an `Identity` integrator.
- Add `Trajectory.noise_displacements()` as a derived method
  (`points[k+1] − points[k] ∓ dt·velocities[k]`), not a stored field.

**Exit:** goldens bit-identical; `test_realization` adapted (identity via integrator).

### R2: one stepper and a result-returning mapping error

- The mapping errors return a `MappingResult`; all `last_*` attributes go.
  `LossContext` is built from the result.
- Merge `PairRegistration` / `CohortRegistration` into `registration/stepper.py`.
  - What differs becomes data: the batch type (with or without `shape_ids`) and the
    optimizer groups.
  - `debug_gradients` moves to the existing `GradientLogger`.
- Fix the `CohortBatchLoader` `shape_ids` bug (it must return the selected indices).
  This is required before Phase 7, where per-shape controls are looked up by shape id.
  - The `cohort_bidirectional` golden runs `batch: 2` on a larger cohort, so the bug is
    live in it. Re-capture that one golden in its own commit, with the reason.

**Exit:** all other goldens bit-identical; one re-captured golden, explained.

### R3: config and assembly

- Add `NoiseCfg` (the plan's §6 fields) and `IntegratorCfg`:

  ```yaml
  integrator: {kind: euler, substeps: 1, adjoint: false, inverse_iterations: 2, stratonovich: true}
  ```

  Registry categories `noise` and `integrator`.
- `ExperimentCfg.validate()` owns every cross-field rule: today's `_validate_dim`,
  `_validate_pose_config` and the pose/freeze checks inside `build()`, plus the new ones:
  - `euler` + noise is an error;
  - `freeze_flow_at_identity` + noise is an error;
  - `noise.learn` requires `objective: stochastic_lddmm`.
- Split `runner.py` into `assembly.py`, `data.py` and `runner.py`. The noise grid takes
  its domain from `centering` and `dim`.

**Exit:** goldens bit-identical; configs without the new blocks behave exactly as before.

### R4: stochastic training (was plan Phase 4)

- The stepper owns a `PathSampler`.
  - `train()` / `eval()` switch its policy.
  - `mc_samples` and `antithetic` work through `expand`.
- Optimizer groups: drift (with weight decay), noise (own lr, no decay), codes.
- Checkpoint parts become `flow | noise | codes | optimizer | sampler`. A deterministic
  checkpoint warm-starts a stochastic run with `parts: [flow]`.
- Equivariance and flow-rotation terms use `phi.drift_only()`.

**Exit:** as plan Phase 4.

### R5: callbacks and losses split, noise diagnostics

- `callbacks.py` becomes the `callbacks/` package; `VerboseCallback` moves in there
  from runner.
- `IsometryLoss` / `FlowTerm` move to `losses/regularizers.py` (update the registry
  paths).
- Replace the `jacobian_determinants` stub with real Jacobian-vector products through
  the realization.
- New diagnostics:
  - λ statistics;
  - the noise-to-drift displacement ratio, from `noise_displacements()`;
  - `det_min` and triangle flips.

**Exit:** goldens bit-identical; meaningful `det_min`.

Plan Phases 5 (apply ensembles) and 7 (stochastic LDDMM cohort) then build on R4 unchanged.

---

## 5. Decisions needed

1. **Where does R live?** Recommended: `integrator.substeps`, since it is part of the
   time discretisation, not of σ. The alternative is `noise.resolution` as in the old
   plan §6.
2. **Pose-only checkpoints.** The `Identity` integrator changes their keys (no
   `wrapped_flow.` prefix). Recommended: a one-line key migration on load, so old
   checkpoints keep working.
3. **Checkpoint noise part.** Recommended: a separate `noise` part (old plan §8.1),
   because warm starts from deterministic runs then need no strict-loading exceptions.
4. **Should R1–R3 go before any stochastic training?** Recommended: yes. R4 written
   against today's two steppers and side channels would be written twice and then
   rewritten.
