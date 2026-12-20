# rua-skydive

Speak to an SO-101 agent, or give it transcripts one turn at a time. The planner produces a small Python cell in normalized image coordinates. A local interpreter checks the entire cell before the coordinator gives it an arm reservation. The default demo uses a deterministic tabletop simulator and needs no key, camera, audio device or robot.

## Run it

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or newer.

```sh
uv sync --locked
uv run rua-skydive --trace demo.jsonl
uv run rua-trace demo.jsonl --complete
uv run pytest
uv run python benchmarks/bench_hotpath.py
```

The default run lists the scene, picks up the red cube, checks contact, places it on the right, slides the green puck to the center, presses the yellow button and returns home. Each transcript in one invocation shares the same table and gripper.

```sh
uv run rua-skydive 'pick up the blue cube' 'are you holding anything?' \
  'place it at (0.34, 0.76)' 'go home'
```

A single offline utterance can also contain `pick up the red cube and then put it on the right`. The local grammar recognizes exact object names, unambiguous names such as `red`, normalized coordinate pairs, and left, center or right. Unknown commands fail before admission.

## Live voice and Code Mode

Set `OPENAI_API_KEY` in your environment. The CLI uses the network only when you ask for `--cloud`, `--live`, or a RUA connection with `--mujoco`.

```sh
uv run rua-skydive --cloud --effort none 'look at the blue cube'
uv run --extra voice rua-skydive --live --effort low --trace live.jsonl
```

Use headphones and a microphone and speaker that support mono 24 kHz PCM16. Some systems require PortAudio separately. Ctrl-C ends the session. Cloud planning sends the transcript, short task history, object positions, gripper state and selected JPEG views to OpenAI. Live mode also streams microphone audio. The local simulator advances in real time during a microphone session.

[GPT-Live client delegation](https://developers.openai.com/api/docs/guides/live-delegation) sends transcript fragments and a separate delegation ID. The bridge collects fragments and runs the delegated work off the audio loop. It sends the matching result with `session.commentary.append`. A new speech onset can revoke the previous lease before the transcript arrives. The simple local RMS detector is sensitive to background noise. Pass `barge_rms=None` to `LiveBridge.stream` to rely on transcripts, or integrate a separate voice detector through `ClientSession.barge_in`.

[GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) receives a Responses request with `reasoning.effort` set to `none` or `low`. Code Mode here means Terra returns restricted Python text and this package interprets it locally. The planner has no direct motor or network primitive. The Python `LiveBridge` chooses Terra when a key is present. Use `offline=True` to force the deterministic planner.

```python
from rua_skydive import RuaCoordinator
from rua_skydive.live_bridge import LiveBridge

coordinator = RuaCoordinator()
bridge = LiveBridge(coordinator, offline=True)
bridge.turn("pick up the red cube")
print(bridge.turn("are you holding anything?").result)
bridge.turn("place it on the right")
```

### Cell interface

Pixels are pairs `(u, v)` in the closed unit square. The origin is the upper left of the overview. The first coordinate increases rightward and the second downward. The wrist view provides context only.

```python
source = scene.locate("blue cube")
if not arm.has_object():
    arm.pick(source)
arm.verify_state(holding=True)
arm.place((0.34, 0.76))
arm.verify_state(holding=False)
```

| Call | Effect |
| --- | --- |
| `scene.list_objects()`, `scene.locate(name)` | Read visible names or a normalized table point |
| `arm.pick(uv)`, `arm.place(uv)` | Approach, check jaw contact, lift or release |
| `arm.slide(source, destination)` | Grasp and move near table height through short waypoints |
| `arm.press(uv)`, `arm.look_at(uv)` | Descend and retract, or position the tool above a point |
| `arm.hold()`, `arm.home()` | Hold the current pose, or return home preserving jaw opening |
| `arm.has_object()`, `arm.verify_state(holding=True)` | Read contact, or check it and return feedback. The argument is optional |

The interpreter permits direct whitelisted calls, simple local assignments, literal pairs, strings, booleans, `not` and `if/else`. Each cell is limited to 4,096 characters, 180 AST nodes and 16 calls. Imports, unrestricted attributes, loops, dynamic calls, subscripts, comprehensions, definitions, arbitrary arithmetic and builtins are unavailable. No untrusted code is passed to Python execution functions. Only trusted application code should hold a coordinator, backend or runner reference.

## Concurrency and safety

For an asynchronous planner, capture a ticket **before** invoking the model. Never assign a returning cell the most recent epoch.

```python
epoch = coordinator.voice()
ticket = coordinator.issue(epoch)
try:
    # A second voice() in another thread can interrupt planning or motion.
    coordinator.run_cell(ticket, "arm.look_at((0.5, 0.5))")
finally:
    coordinator.discard(ticket)
```

- Every voice turn advances the epoch. Newer planning requests supersede older ones even within a turn. Tickets are single use and bound to the issuing coordinator.
- A barge-in sets the cancellation event and revokes the runner before waiting for the backend brake. It rearms only after confirmed recovery. A draining runner keeps the execution lock. An explicit stop or fault stays latched across voice turns until trusted code calls `recover()`. A failed brake or recovery leaves the fault latched.
- The local revision counts interlocks. The separate observed RUA arm revision goes into `expected_revisions`. Every interactive reservation starts with a first input sequence of 1. Targets and holds advance it. Finish is unnumbered. A gripper source job closes the previous interactive stream and opens a fresh one.
- Kinematics use millimeters, radians and seconds, world +X forward, +Y left and +Z up. The [SO-101 soft-gripper URDF](https://github.com/Hebbian-Robotics/so101/blob/dfd1deb6ba3b7d46221fa8da1982f84b1ecddbaa/setup/assets/robot/so101/robot-soft-gripper-camera.urdf) supplies joint origins, axes, limits and nominal closed-jaw tool center. Five joints position and orient the tool. The sixth opens the jaw. Position IK retains roll and jaw angle.
- Requests below 8 mm are clamped upward. Every sampled pose must stay above the floor and within a 425 mm sphere centered at the base. The 100 Hz quintic path is time-scaled and checked for joint travel, 1.25 rad/s, 4 rad/s², 200 mm/s and 800 mm/s² limits. These are conservative application settings. A caller can tighten them through `Workspace`.
- The local plant models contact, load, lifting, button presses and two synthetic views. It assumes a flat table and quasistatic grasps. It maintains the grasp offset and checks the carried object's circular footprint against the other objects at every setpoint. RUA checks measured feedback and retains its own controller limits. The planner's 100 Hz sampling does not guarantee a 100 Hz network or servo rate. The upstream SO-101 profile runs its controller at 50 Hz.

**Hardware boundary.** This is a simulator-tested prototype. Workspace checks cover sampled tool-center commands, not swept-body collisions, finger clearance, load safety or human detection. The real adapter reports short-close contact evidence and cannot confirm a secure physical grasp. Test calibration, tracking and clearances independently under supervision. Keep an independent stop available. The adapter never powers motors, clears a hardware fault or approves recovery. See [Hebbian's control model](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/docs/control-model.md).

## Use Hebbian RUA

See the [tested MuJoCo setup](examples/mujoco_sim/README.md). The package uses the RUA 0.3 HTTP contract directly on Python 3.11+. The simulator setup and verification helpers use the optional `sdk` extra with Python 3.14 to avoid a wheel import error observed on Python 3.12 and 3.13.

A calibrated laptop camera can supply the overview through a named [RUA camera](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/docs/cameras.md). Match at least four well-spaced normalized image landmarks to measured table XY coordinates in millimeters. Check additional held-out points before any motion. Recalibrate when the camera, crop or mounting changes. The example below assumes a configured, origin-mounted soft-gripper arm and a camera registered as `laptop`. It only creates the bridge.

```python
from rua_skydive import Camera, RuaCoordinator
from rua_skydive.backends.hebbian_rua import HebbianRua
from rua_skydive.live_bridge import LiveBridge


def connect_camera(server, measured_uv, measured_xy_mm):
    camera = Camera.from_table_points(measured_uv, measured_xy_mm)
    with HebbianRua(server, camera=camera) as backend:
        bridge = LiveBridge(RuaCoordinator(backend), overview_camera="laptop", wrist_camera=None)
        # Use the bridge within this context.
        print(bridge.coordinator.state.phase)
```

For depth sensors supply normalized `intrinsics` and a rigid `camera_to_world` transform with translation in mm. Use `camera.unproject((u, v), depth_mm=...)` with positive optical-axis depth. The table homography assumes points on a single plane. Real named-object lookup requires an `objects` callback returning a mapping of names to pixels. Terra can also select pixels directly from the overview.

## Verification and baseline

```sh
uv run pytest
uv run --python 3.11 --isolated --locked pytest
uv run ruff check .
everystate -json specs/RuaCoordinator.tla
uv run rua-skydive --trace demo.jsonl
uv run rua-trace demo.jsonl --complete --everystate everystate
uv run python benchmarks/bench_hotpath.py > next.json
```

[Everystate](https://github.com/injaneity/everystate/tree/c1544c8dc536fb3460badab96db354f1165700ed) and Java TLC are optional external tools. See [the model and replay notes](specs/README.md) for bounds, fairness, trace checking and mutation tests.

See the [verification record](VERIFICATION.md) for the tested environment, upstream simulator results and file list. The [saved timing baseline](benchmarks/baseline.json) includes every stage and the workload parameters.

The [benchmark](benchmarks/bench_hotpath.py) uses five fixed image points from HOME, 10 warmup cells and 100 timed cells. It reports microseconds for grounding, damped IK, trajectory generation with safety, an independent safety recheck, AST validation and complete execution. The last metric includes validation, dispatch, simulated motion, hold, completion and trace logging. The probes overlap. Compare `cell_end_to_end` directly, using the same Python, NumPy, machine, sample counts and maximum endpoint error. Simulated time advances without sleeping. The result excludes network, audio and real servo waits.
