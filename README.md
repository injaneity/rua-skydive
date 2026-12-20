# rua-skydive — Lean SO-101 Live Voice + Code Mode

Full-screen wrist-camera web UI for talking directly to an **SO-101 6-DOF robot arm** (Feetech STS3215 servos over USB serial + `SHUNCCM` UVC wrist camera):

- **Voice + vision:** `/ws/media` carries 16 kHz PCM and change-gated wrist JPEGs during the session. Moonshine Tiny Streaming EN transcribes on the Mac. The UI shows live subtitles separately from action feedback. Microphone audio stays local; text, telemetry and selected wrist frames go to OpenAI.
- **Code Mode:** `gpt-6.2-astra` uses `ultrafast`, low reasoning effort and `store: false` over a persistent Responses WebSocket with HTTP fallback. The first tool call is required. A transport retry resends model input, not a robot command.
- **Hardware:** `robot_controller.py` talks to the Feetech bus (`/dev/cu.usbmodem*` at 1 Mbps) with joint limits and voltage monitoring. Recognized stop, cancel, freeze and park signal cancellation without waiting for the coder. Physical parking takes time and ends with torque readback.

## Run without an arm

Use **[the simulator on port 8788](http://127.0.0.1:8788/)** for local development.
The simulator keeps GPT-Live and GPT-6.2-Sol separate from the hardware app’s Moonshine input.
It has its own MuJoCo controller and a browser-rendered wrist camera.
Every skill runs fixed Python code in [sim/skills.py](sim/skills.py).
The simulator never starts a JavaScript REPL, opens a serial port or writes
a hardware run journal. Node supplies the viewer dependencies. Each server
process has one scene shared by its tabs. Start another process with a different
port for an independent scene.

**Windows** — Install Python 3.11+ (tested with 3.12) and Node 22+ with npm.
Double-click **Start-Simulator.cmd** from this folder and leave the console open.
The launcher prepares dependencies and verifies the model. Open
<http://127.0.0.1:8788/> in Chrome or Edge with WebGL 2. Ctrl+C stops the server.

**Cross-platform setup** — From this checkout with uv and npm installed, run

~~~sh
npm ci --ignore-scripts
uv sync --extra sim --no-install-package moonshine-voice
uv run --no-sync python -m sim.assets
uv run --no-sync python -m sim.server
~~~

The first setup needs the internet. The asset helper downloads the pinned
Hebbian SO-101 model into the ignored .sim-assets folder, checking all SHA-256
hashes against [the manifest](sim/assets.toml). Model files stay out of source
control. See the downloaded LICENSE.txt and SOFT_GRIPPER_NOTICE.txt for the
stock and optional mesh sources and their different licensing terms.

### What to try

- Click **Run** to look left 30° and wave twice. Click the wave chip,
  change **Cycles** to 3 and click **Run edits**. Only the wave runs.
  **Run** replays the full sequence. **Edit sequence** also lets you add,
  remove and reorder steps. These controls work offline.
- With voice enabled, say “Look left twenty degrees, then wave once.”
  Follow up with “Change the wave to two cycles.”
- **Wave**, **Look left**, or drag any joint slider. Drag the scene to orbit,
  scroll to zoom, or switch between Orbit, Top and Wrist. Tool coordinates use
  millimeters. Joint feedback uses virtual servo ticks.
- **Reset scene** → **Grasp test** → **Open jaw**. This preset targets the
  green block at its reset location. It uses measured joint waypoints and
  frictional contact. MuJoCo measures the height change. If the block moved,
  reset before repeating. With voice enabled, try “Pick up the green cube and hold it.”
- **Stop & park** or Escape interrupts the current command and returns the arm
  to its supported rest pose. Reset restores all three blocks.
- With API access, type “look 25 degrees to the left” or press **Start talking**
  and say “lift the arm and wave once.” Only microphone access is requested.
  GPT sees the simulated wrist image even when you view the scene from above.
  **End** releases the mic. Audio, simulated frames and state can be sent to
  OpenAI and incur API charges. Keep the server on trusted loopback only.

Use OPENAI_API_KEY or OPENAI_API_KEY_FILE for GPT. The simulator also accepts
OPEN_API_KEY. Without credentials, manual controls remain available. To explicitly
skip all GPT connections, add **--offline** to the simulator command. To override
the simulator port use **--port 8791**. The simulation API is under **/sim**,
including GET /sim/api/robot/state and POST /sim/api/cook, /sim/api/skills
and /sim/api/stop. These paths do not exist on the physical server.

### How preset execution works

GPT-Live handles speech. Only a completed handoff can start a voice command.
[Reviewed preset aliases](sim/shortcuts.py) expand at startup. An exact
match after case, whitespace and final-period normalization selects an existing
sequence. New phrasing goes to Sol for one structured selection. Sol can
return parameters, edits, a replay or a clarification. There is no code tool.
Only complete, validated selections can move the virtual arm.

The UI shows the selection source and server dispatch time. This excludes
speech recognition, handoff, network time to the browser and motion duration.
The source is **direct** for manual controls, **preset** for an exact alias and
**GPT** for a new selection. Each scene remembers its last successful motion
sequence in memory until reset or park. Inspection leaves it intact.

GET `/sim/api/skills` returns the ten skills, defaults, units, bounds and
previous sequence. Submit one of these JSON bodies to POST `/sim/api/skills`
with `Content-Type: application/json`. Step numbers in updates start at 1.

| Action | Body |
|---|---|
| Run two presets | `{"steps":[{"op":"look","pan":30},{"op":"wave","cycles":2}]}` |
| Change and run only step 2 | `{"updates":[[2,"cycles",3]]}` |
| Replay the updated pair | `{"repeat":true}` |

Combine up to six steps and nine seconds of programmed moves, excluding
automatic lift. Look uses absolute degrees, positive left and up. Gripper
opening ranges from 0 (closed) to 1 (open). The remaining presets are
wave, nod, scan, sleep, joint, ready, pick and state. An invalid step
rejects the whole plan before motion. Stop always takes priority.

The model uses a fixed 2 ms physics step and a virtual support when parked.
Servo offsets, gravity compensation, camera optics and contacts are approximations.
Electrical telemetry is unavailable. The green-cube calibration and block centers
are simulator-only data. A successful pickup is not evidence that the same
trajectory will work on hardware. Do not replay simulated ticks on a real arm.

### Test the simulator

After the model and npm setup, the first command runs local integration tests.
The second uses an installed Google Chrome in headless mode. Both run in
isolation without API credentials, a physical camera or a serial device.

~~~sh
uv sync --extra sim --extra test --no-install-package moonshine-voice
uv run --no-sync python -m pytest -q
uv run --no-sync python -m pytest -q tests/browser_sim.py
~~~

## Physical arm quick start

Requires Python 3.11+, `uv`, Node.js 22+, and `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE` pointing to a local key file:

```bash
uv run python moonshine_voice_input.py
uv run python live_robot_server.py
```

The first command downloads and verifies the pinned model under `~/.cache/so101` (override with `SO101_MODEL_CACHE`). The server verifies the cached files before accepting connections. No speech model download runs during a session.

Open **http://127.0.0.1:8787** (override with `LIVE_ROBOT_PORT`), allow camera and mic access, and click **Start Talking**. Reload the page after restarting the server. Keep the server on loopback and restrict access to trusted local clients: the REPL executes code with access to a physical arm.

End the voice session before using `/api/cook` or `/api/repl`. To check telemetry without enabling motion, use the read-only guard. It accepts only `return await robot.state();`. The response includes measured `llm_ms`, `repl_ms`, and `total_ms`.

```bash
curl -fsS http://127.0.0.1:8787/api/cook -H 'Content-Type: application/json' \
  -d '{"wait":true,"read_only":true,"prompt":"Read joint state and report the minimum voltage."}'
```

## Motion safety

Start with the arm supported in its resting pose. Set `SO101_PORT` if more than one USB serial device is attached. Leave clearance for automatic return to rest. A recognized correction can interrupt work; noise alone does not. Speech can be misheard, including stop words. Use **Park** or `POST /api/stop` rather than relying on voice. Session loss, shutdown and 60 powered idle seconds also request parking. STOP does not wait for model inference or JS. It cannot recall a packet already sent or stop inertia. A wrist image is not a collision sensor.

Parking blocks new work until the shoulder is below 1400 ticks and all six torque registers read zero. Low voltage, inconsistent torque or a bus error triggers best-effort disable on every servo and inhibits motion. A failed readback is **not** proof of power off. Secure the arm, check power and the bus, then retry STOP. This is not a hardware emergency stop.

Run `everystate specs/LiveRobot.tla` for the bounded concurrency model. It assumes scheduled tasks progress and I/O terminates. It does not verify physical motion, recognition accuracy, hostile clients or hardware failure recovery. Each JS cell has its own context; await `robot.sleep()` instead of scheduling callbacks. The Node VM is not a security boundary.

## Run history and camera alignment

The server saves transcripts, model requests and replies, JS results, joint readings and selected wrist JPEGs in `runs/YYYYMMDD-HHMMSS_<session_id>/`. These private records are ignored by Git and remain on disk until removed. See [run analysis](RUN_ANALYSIS.md) for the event schema, direction probes and camera calibration. The default roll reference (2079 ticks) is a model estimate, not an optical measurement of your installation.

## Files

- `live_robot_server.py` — aiohttp server and Astra Code Mode bridge
- `moonshine_voice_input.py`, `audio-worklet.js` — local speech recognition, media transport and voice interruption
- `js_repl.mjs` — persistent Node.js VM REPL exposing the async `robot.*` API
- `run_log.py` — local event journal and wrist-frame selection
- `robot_controller.py` — thread-safe SO-101 Feetech STS3215 serial controller with hardware safety & auto-park
- `index.html` — minimal full-screen wrist-camera + voice UI (`SHUNCCM` auto-select at `640×480 @ 15fps`)
- `probe_so101.py` — read-only, exclusive USB probe; stop the daemon before probing
- `wave_so101.py`, `pump_so101.py` — motion demos through the running daemon, with automatic park and the same speed limits as the UI
