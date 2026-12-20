# Anti-Reward-Hacking & Formal Verification Audit

This audit inspects `rua-skydive` across four vectors: formal specification soundness (`everystate`), runtime-to-spec conformance, sandbox & eval integrity, and benchmark honesty.

## 1. Exhaustive `everystate` Model Checking
- **Baseline config (`specs/RuaCoordinator.cfg`)**: `everystate v0.4.13` exhaustively explored **505,238 generated / 106,558 distinct states** (depth 25, queue 0). All 8 safety invariants, 3 temporal liveness properties, and deadlock freedom passed.
- **Expanded bounds audit** (`MaxEpoch=4, MaxRevision=3, MaxCells=4, MaxJobs=5, MaxSeq=4`): `everystate` exhaustively explored **13,528,438 generated / 2,446,582 distinct states** (depth 32, queue 0) with zero violations.
- **Mutation & non-vacuity check (`specs/check_model.py`)**: All 12 deliberate single-transition regressions (`TypeOK`, `NoStaleCellExecution`, `SingleActiveJob`, `RevisionMonotonicity`, `SeqMonotonicity`, `WorkspaceSafety`, `StopDominance`, `FaultContainment`, `RunnerDrains`, `PlannerDrains`, `RecoveryEnds`, `Deadlock`) were detected with their exact expected exit codes and invariant names.

## 2. Adversarial Trace Conformance Audit
- Verified `check_everystate()` does **not** weaken safety limits (`Z_FLOOR = 8`, `MAX_SPEED = 200`) when specializing finite exploration domains (`Max*`, `Heights`, `Speeds`) for runtime replay.
- Directly bypassed Python's `validate_trace()` and fed three mutated JSONL traces to `everystate conform`:
  1. `z_mm = 7` (`Z_FLOOR` violation) → rejected (`exit=20`, mismatch on `Target(7, 1)`).
  2. `speed = 201` (`MAX_SPEED` violation) → rejected (`exit=20`, mismatch on `Target(92, 201)`).
  3. `seq = 99` (`SeqMonotonicity` skip) → rejected (`exit=20`, mismatch on `seq`).
- All **7/7** voice-to-action eval scenarios (**1,531 total trace events**) conformed to `specs/RuaCoordinator.tla` via `everystate conform` with `ignored == 0`.

## 3. Code-to-Spec & Sandbox Audit Findings
- **Conservative numeric abstraction**: `Runner._motion` logs `floor(z_mm)` and `ceil(speed)` to the discrete trace—sound over-approximations of `z >= Z_FLOOR` and `speed <= MAX_SPEED`.
- **Real bug caught by voice eval (fixed)**: In `LocalPlanner.plan`, leftmost-first regex alternation `(?:point|point at|point to)` caused `"point at the red cube"` to leave `"at the red cube"` unmatched, and leading `"now"` filler blocked `"now point at whoever is speaking"`. Fixed by ordering multi-word verbs first and stripping `"now"` filler; verified by 7/7 eval pass.
- **Sandbox integrity**: `sandbox.py` executes zero Python bytecode (`eval`/`exec` never called); only statically typed calls on `arm` and `scene` are dispatched. All new expressive primitives (`point_at`, `wave_at`, `nudge`, `locate_person`, `list_people`, `active_speaker`) pass through the exact same AST type-checker, IK solver, trajectory safety verifier, and cooperative preemption checkpoints.
- **Honest verification boundaries**:
  - Formal proofs cover the discrete coordinator/interlock/revision/sequence state machine and sampled 100 Hz TCP setpoints.
  - Continuous physical link-body self-collision, real servo backlash, and physical grasp slip on hardware are **not** formally proved by the TLA+ model.
  - `Quiescent` stuttering is restricted to fully drained boundary states (`epoch = MaxEpoch`, `revision = MaxRevision`, `issued = MaxCells`, `phase = "idle"`, `pending = {}`, `active = {}`) and cannot mask deadlocks in active, stopped, faulted, or recovering states.

## 4. Benchmark Anti-Cheat Rules
- `benchmarks/bench_hotpath.py` constructs fresh `LocalSim` and `RuaCoordinator` instances per iteration, executes full `c.execute(source)` across all 9,680 targets, checks endpoint FK error `<= 0.08 mm`, exact tick count, `seq`, `phase == "idle"`, and `Hold` trace action.
- Any optimization pass must preserve:
  1. Zero memoization/caching of IK or trajectory outputs by pixel `(u, v)`.
  2. Full verification on novel, unseen randomized `(u, v)` targets in addition to `PIXELS`.
  3. Exact safety invariants (`Z_FLOOR`, `MAX_SPEED`, joint limits, velocity/acceleration limits) and full `everystate conform` pass.
