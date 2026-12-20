# Verification record

This record covers the first rua-skydive baseline on an Apple M5 Pro virtual machine running Darwin arm64 with uv 0.13.15. All robot motion in these checks used simulation. Physical grasp stability, calibration and human safety remain unverified.

## Tests and packaging

- `uv run pytest` passed all 153 tests. Repeating with `uv run --python VERSION --isolated --locked pytest` passed on Python 3.11.18, 3.12.16, 3.13.18 and 3.14.11.
- `uv run --with pytest-cov pytest --cov=rua_skydive --cov-report=term -q` measured 92% line coverage.
- `uv lock --check`, `uv run ruff check .` and `uv run ruff format --check .` passed. The type check below covers the runtime, benchmark and both SDK helpers.
- `uv build` produces a wheel with the model and configuration, and a source distribution with tests, simulator examples and the benchmark.

```sh
uv run --python 3.14 --extra voice --extra sdk --with ty ty check \
  rua_skydive benchmarks examples/mujoco_sim/prepare_sim.py examples/mujoco_sim/verify_sim.py
```

The GPT-Live and Terra transport tests used simulated WebSocket and HTTP peers. This machine had no OpenAI API key and PortAudio reported no devices. A live microphone session, paid inference and a physical laptop camera were outside the verified paths. The single-view request test covers a named laptop camera with synthetic JPEG input.

## Formal results

Everystate 0.3.1 and TLC 2026.12.16.022133 each generated 505,238 states, found 106,558 distinct states, reached depth 25 and emptied the queue. Both completed with the eight state invariants, three temporal properties and deadlock checking enabled. The mutation harness detected each of the 12 deliberate regressions. These results apply to the [bounded configuration](specs/RuaCoordinator.cfg).

The Python validator and Everystate matched all 1,382 observations from the seven-turn local demo, all 186 observations from the three-turn MuJoCo test and all 47 observations from an interrupted motion and return home. No observations were ignored. See the [reproduction commands](specs/README.md).

## Upstream integration

The [simulator guide](examples/mujoco_sim/README.md) pins the RUA checkout and gives the exact commands. The server ran with the upstream MuJoCo plant and software rendering. The overview and wrist cameras each returned a decodable 640×480 JPEG. The arm moved, held and returned home. The separate interruption test also closed and reopened the empty gripper. The official SDK validated seven job submissions, 43 interactive inputs and a stop command in the final run. That run measured 55.84 ms from calling `voice()` during motion to confirmed recovery. This single loopback observation gives no upper bound on stopping time.

The published `hebbian-rua==0.3.0` SDK imported on Python 3.14. The same wheel raised a missing `NativeInteractiveJob` attribute on 3.12 and 3.13 here. The core client speaks HTTP and does not import that SDK.

## Hot path

`uv run python benchmarks/bench_hotpath.py` produced [baseline.json](benchmarks/baseline.json) using Python 3.14.11 and NumPy 2.5.5. Ten warmup cells preceded 100 timed cells. Each five-cell cycle dispatched 84, 79, 112, 117 and 92 targets. The 9,680 measured targets had a maximum endpoint error of 0.024227 mm. The simulated 100 Hz clock advances without sleeping.

| Probe | Median (µs) | p95 (µs) |
| --- | ---: | ---: |
| Pixel grounding | 6.083 | 8.041 |
| Damped IK | 195.104 | 276.375 |
| Trajectory with safety checks | 314.042 | 388.625 |
| Independent safety recheck | 109.334 | 132.333 |
| AST validation | 29.312 | 42.250 |
| Complete cell with dispatch and trace | 1,208.375 | 1,548.709 |

The probes overlap. Compare complete cells on the same machine with the same workload and numerical checks. The benchmark excludes audio, cloud, network and servo waiting time.

## Created files

- **Project**  [.gitignore](.gitignore), [README.md](README.md), [VERIFICATION.md](VERIFICATION.md), [pyproject.toml](pyproject.toml), [uv.lock](uv.lock)
- **Runtime**  [rua_skydive/__init__.py](rua_skydive/__init__.py), [rua_skydive/__main__.py](rua_skydive/__main__.py), [rua_skydive/backends/__init__.py](rua_skydive/backends/__init__.py), [rua_skydive/backends/base.py](rua_skydive/backends/base.py), [rua_skydive/backends/hebbian_rua.py](rua_skydive/backends/hebbian_rua.py), [rua_skydive/backends/local_sim.py](rua_skydive/backends/local_sim.py), [rua_skydive/coordinator.py](rua_skydive/coordinator.py), [rua_skydive/kinematics.py](rua_skydive/kinematics.py), [rua_skydive/live_bridge.py](rua_skydive/live_bridge.py), [rua_skydive/sandbox.py](rua_skydive/sandbox.py), [rua_skydive/trace_check.py](rua_skydive/trace_check.py)
- **Model**  [specs/README.md](specs/README.md), [specs/RuaCoordinator.cfg](specs/RuaCoordinator.cfg), [specs/RuaCoordinator.tla](specs/RuaCoordinator.tla), [specs/check_model.py](specs/check_model.py)
- **MuJoCo**  [examples/mujoco_sim/README.md](examples/mujoco_sim/README.md), [examples/mujoco_sim/controllers/generation](examples/mujoco_sim/controllers/generation), [examples/mujoco_sim/controllers/main.json](examples/mujoco_sim/controllers/main.json), [examples/mujoco_sim/headless_macos.py](examples/mujoco_sim/headless_macos.py), [examples/mujoco_sim/prepare_sim.py](examples/mujoco_sim/prepare_sim.py), [examples/mujoco_sim/server.json](examples/mujoco_sim/server.json), [examples/mujoco_sim/single.toml](examples/mujoco_sim/single.toml), [examples/mujoco_sim/verify_sim.py](examples/mujoco_sim/verify_sim.py)
- **Tests**  [tests/test_cli.py](tests/test_cli.py), [tests/test_coordinator.py](tests/test_coordinator.py), [tests/test_hebbian_rua.py](tests/test_hebbian_rua.py), [tests/test_kinematics.py](tests/test_kinematics.py), [tests/test_live_bridge.py](tests/test_live_bridge.py), [tests/test_sandbox.py](tests/test_sandbox.py), [tests/test_scenarios.py](tests/test_scenarios.py), [tests/test_trace.py](tests/test_trace.py)
- **Benchmark**  [benchmarks/baseline.json](benchmarks/baseline.json), [benchmarks/bench_hotpath.py](benchmarks/bench_hotpath.py)
