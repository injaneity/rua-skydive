# Run the Hebbian MuJoCo plant

These files target [RUA revision e355e7e](https://github.com/Hebbian-Robotics/rua/tree/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11), SDK 0.3.0 and the single-arm soft-gripper fixture. That server expects controller records under a configuration directory. Its bundled example still puts controllers in the server file, which that revision rejects. The files here use the [controller store format](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/docs/controller-configuration.md).

**Simulator only.** The example serves one isolated virtual arm on loopback port 18792 and the media companion on 18781. The upstream fixture has a table, an arm and two camera views. It has no movable colored objects. Use the local demo for tabletop manipulation.

## Prepare

From the root of this project set two paths. Use a new directory for the upstream checkout. In each additional terminal set the same paths and socket directory.

```sh
export SKYDIVE="$PWD"
export RUA="$HOME/rua-sim-0.3"
export RUA_WORK="$(mktemp -d /tmp/ruas.XXXXXXXX)"
echo "$RUA_WORK"
git clone https://github.com/Hebbian-Robotics/rua.git "$RUA"
cd "$RUA"
git checkout --detach e355e7e63ba29861c4d5cf6b7386dd0fd6083b11
uv run --locked rua-dev setup
cargo build --locked -p hebbian-rua-server
CC=clang CXX=clang++ cargo build --locked -p livekit-cameras
```

Use the platform-specific [native build prerequisites](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/docs/install-from-source.md). This example uses the Apple Clang command. Linux needs the appropriate Clang 21 command and a working MuJoCo rendering backend such as OSMesa. A missing `protoc` on macOS can be supplied by `protoc-wheel-0` in a separate Python environment with its bin directory on PATH.

## Start the three processes

In the first terminal run the server. Use a fresh, short work path for each instance. Keep the same path for the plant.

```sh
cd "$RUA"
export RUA_WORKSPACE_DATABASE="$RUA_WORK/workspaces.sqlite3"
target/debug/hebbian-rua-server serve --local-only-no-remote-cameras \
  --http-address 127.0.0.1:18792 --simulator-connect-seconds 180 \
  --config "$SKYDIVE/examples/mujoco_sim/server.json" \
  --configuration-directory "$SKYDIVE/examples/mujoco_sim" \
  --work-directory "$RUA_WORK" --trace-directory "$RUA_WORK/traces" \
  --recordings-directory "$RUA_WORK/recordings"
```

Wait for `Simulator plant sockets are ready`. In the second terminal run the [upstream plant](https://github.com/Hebbian-Robotics/rua/blob/e355e7e63ba29861c4d5cf6b7386dd0fd6083b11/examples/mujoco_sim/run.py).

```sh
cd "$RUA"
uv run --locked python examples/mujoco_sim/run.py --socket-directory "$RUA_WORK"
```

On a headless Mac where CGL reports an invalid CoreGraphics connection, use the following alternate command in that terminal. The wrapper selects Apple's software OpenGL renderer for this process and invokes the unchanged upstream script.

```sh
uv run --locked python "$SKYDIVE/examples/mujoco_sim/headless_macos.py" --socket-directory "$RUA_WORK"
```

In the third terminal, wait for `feedback_fresh` in the robot listing and check that only the simulator is present. The unpowered plant can settle against the table. The setup helper checks the simulator profile, enables it through the SDK, moves to the home joints using the server planner, and opens the gripper. Run only against this isolated simulator.

Use Python 3.14 for the two SDK helpers. On this Apple Silicon host, the published `hebbian-rua==0.3.0` wheel raised `AttributeError` for `NativeInteractiveJob` during import on 3.12 and 3.13. The isolated commands below leave the main runtime environment intact.

```sh
cd "$SKYDIVE"
curl -fsS http://127.0.0.1:18792/v1/robots
uv run --python 3.14 --isolated --extra sdk python examples/mujoco_sim/prepare_sim.py
uv run rua-skydive --mujoco 'look at (0.55, 0.67)' 'hold' 'home' --trace sim.jsonl
uv run rua-trace sim.jsonl --complete
uv run --python 3.14 --isolated --extra sdk python examples/mujoco_sim/verify_sim.py --trace interruption.jsonl
uv run rua-trace interruption.jsonl --complete --everystate everystate
```

The verification helper exercises both cameras, gripper job handoff, a mid-motion barge-in and a fresh home command. It validates real motion POSTs against the SDK schemas. The last replay command requires Everystate.

For a microphone session add `--mujoco` to the live CLI example in the project README. For a camera check, run the following from the project root.

```sh
uv run python - <<'PY'
from io import BytesIO
from PIL import Image
from rua_skydive.backends.hebbian_rua import HebbianRua

with HebbianRua() as arm:
    for name in ("sim_overview", "sim_wrist"):
        with Image.open(BytesIO(arm.snapshot(name))) as image:
            print(name, image.format, image.size)
            image.verify()
PY
```

The first software-rendered image may take longer than the server's forwarding timeout. The adapter retries a camera HTTP 504 once. It never replays a motion POST after a timeout. Close the client, then stop the plant and server with Ctrl-C. If the simulated plant disconnects, restart both processes before further motion.

## Wire contract

The adapter discovers the only robot at `GET /v1/robots`, or uses an explicit robot ID. Under `/v1/robots/{id}`, it reads the server instance and arm state, opens a nonrecording session and keeps the ownership stream open. A borrowed `connection_id` stays owned by its caller.

- `POST /job-runs` carries a UUID request ID, server instance, purpose, observed `expected_revisions` map and interactive program.
- `POST /job-runs/{id}/input` carries `kind` and numbered `sequence` for targets and holds. The first sequence is 1. Pose coordinates are meters with an XYZW quaternion. The terminal payload is `{"kind":"finish"}`. The client waits for a completed run.
- Gripper input uses a source job with a normalized gripper opening between interactive jobs. Every replacement interactive reservation starts a fresh sequence.
- `POST /commands` sends an immediate stop without a stale-revision guard, followed by operation-completion confirmation. Recovery checks the observed hold and interlocks. An operator owns any needed hardware fault clearance or recovery approval.
- `GET /cameras/sim_overview` and `GET /cameras/sim_wrist` return JPEGs. The supplied calibration uses the simulator's 640×480 overview camera, 45° vertical field of view, azimuth 135°, elevation −25° and distance 750 mm.
