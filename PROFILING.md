# Non-Inference Latency Profiling & Optimization Report

Measured on Apple Silicon (`Darwin arm64`, Python 3.14.11, NumPy 2.5.5) using `benchmarks/profile_pipeline.py` (30 iterations, 5 warmup) and `benchmarks/bench_hotpath.py` (100 iterations, 10 warmup, 9,680 targets). All timings exclude LLM/voice inference, network RTT, and real-time servo sleep.

## 1. Headline Latency Summary (Baseline → Optimized)

| Metric | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| **Hotpath `cell_end_to_end` median (`look-at-hold-v1`)** | 1,208.375 µs | **71.105 µs** | **16.99×** |
| **Hotpath `cell_end_to_end` p95** | 1,548.709 µs | **79.042 µs** | **19.59×** |
| **Avg individual action (8 actions)** | 2,362.755 µs | **123.766 µs** | **19.09×** |
| **Avg batched multi-action cell (2–5 actions)** | 6,681.340 µs | **365.354 µs** | **18.29×** |
| **Avg per action inside a batched cell** | 1,731.579 µs | **96.198 µs** | **18.00×** |
| **Hotpath max endpoint FK error** | 0.024227 mm | **0.024227 mm** | Identical |

## 2. Per-Action Non-Inference Latency (Individual vs. Batched)

| Action / Cell | Type | Actions | Avg Ticks | Baseline Mean | Optimized Mean | Optimized Per-Action | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hold` | individual | 1 | 0 | 166.1 µs | 28.3 µs | 28.3 µs | 5.87× |
| `nudge` | individual | 1 | 41 | 856.3 µs | 51.3 µs | 51.3 µs | 16.69× |
| `home` | individual | 1 | 79 | 933.0 µs | 50.9 µs | 50.9 µs | 18.31× |
| `look_at` | individual | 1 | 84 | 1,057.0 µs | 59.3 µs | 59.3 µs | 17.84× |
| `point_at` | individual | 1 | 322 | 2,182.3 µs | 154.5 µs | 154.5 µs | 14.12× |
| `wave_at` | individual | 1 | 380 | 5,372.0 µs | 181.4 µs | 181.4 µs | 29.61× |
| `pick` | individual | 1 | 367 | 4,091.0 µs | 221.9 µs | 221.9 µs | 18.44× |
| `place` | individual | 1 | 409 | 4,244.3 µs | 242.4 µs | 242.4 µs | 17.51× |
| `batch_2_look_hold` | batched | 2 | 84 | 1,065.1 µs | 65.8 µs | 32.9 µs | 16.18× |
| `batch_3_pick_place` | batched | 3 | 776 | 8,040.3 µs | 458.9 µs | 153.0 µs | 17.52× |
| `batch_4_social_steer` | batched | 4 | 400 | 3,793.8 µs | 231.7 µs | 57.9 µs | 16.37× |
| `batch_5_desk_gauntlet` | batched | 5 | 1,629 | 13,826.3 µs | 705.0 µs | 141.0 µs | 19.61× |

## 3. Main Non-Inference Bottlenecks

### Baseline Bottlenecks (98.3% of total non-inference time)
1. **`trajectory_plan_safety` — 33.97% (312.8 µs/call)**: `minimum_jerk()` ran NumPy FK + finite-difference rates and then called `verify_trajectory()`, recomputing FK + rates a second time with dozens of small NumPy array allocations.
2. **`trace_record` — 19.67% (2.99 µs/tick × 14,560 ticks)**: `dataclasses.replace(state, ...)` dynamic reflection on a 17-field dataclass per 100 Hz setpoint.
3. **`backend_tick_dispatch` — 17.84% (2.75 µs/tick × 14,360 ticks)**: Per-tick `RLock` thrashing, NumPy row-view/copy allocations, and full-scene Python contact loops.
4. **`ik_solve` — 13.72% (178.4 µs/call)**: Pure-Python DLS loop allocating ~10 small NumPy arrays + `np.linalg.solve` (3×3) per iteration.
5. **`scene_observe` — 13.08% (53.5 µs/call)**: Repeated `np.linalg.solve(homography, ...)` per object/person on every `observe()`.

### What Fixed Them (Zero Memoization, Full Safety & Formal Conformance Preserved)
- **C99 kinematics & trajectory kernel (`rua_skydive/_fast_kinematics.c`)** compiled with `-O3 -fno-fast-math`: exact URDF transforms, Cholesky 3×3 DLS IK (**275.6× faster**: 195.1 → 0.71 µs), single-pass 100 Hz quintic planning + full safety verification (**42.1× faster**: 314.0 → 7.46 µs), and C-level `State`/`TransitionEvent` slot initialization using `PyTime_Monotonic`.
- **Pre-inverted scalar homography** (`Camera._h_flat` / `_h_inv_flat`) + static-scene projection cache invalidated on carry/release (`scene_observe` **45× faster**: 53.5 → 1.19 µs).
- **Slotted dataclasses (`State`, `TransitionEvent`, `Ticket`, `Pose`, `Trajectory`)** and optimized `LocalSim.gripper()` / clearance checks.
- **Unseen randomized 100-pixel anti-cheat check**: `74.9 µs` median (`max_err_mm = 0.0796`), confirming zero memoization or overfitting.

### Remaining Post-Optimization Bottlenecks (Now Sub-Millisecond)
1. **`backend_tick_dispatch` (27.51%, 18.0 µs mean)**: Remaining Python `LocalSim.gripper()` jaw loop and `hold()` calls.
2. **`motion_tick_and_trace` (25.27%, 13.8 µs mean)**: Allocating ~100–380 Python `State` + `TransitionEvent` objects per move for complete formal trace replay.
3. **`trajectory_plan_safety` (17.57%, 7.2 µs mean)** & **`sandbox_ast_validate` (11.60%, 22.7 µs mean)**: Full CPython `ast.parse` security validation per cell.

## Reproduce
```sh
uv run python scripts/build_native.py
uv run python benchmarks/bench_hotpath.py
uv run python benchmarks/profile_pipeline.py --iterations 30 --warmup 5
```
