# rua-skydive · SO-101 teleoperation and voice control

Full-screen voice control for an **SO-101 6-DOF robot arm** (Feetech STS3215 servos over USB serial) with wrist and laptop camera views:

- **Voice + vision:** `/ws/media` carries 16 kHz PCM and change-gated JPEGs during the session. `injaneity/cohere-transcribe-2.0-nano-sg` runs on Apple Silicon via MLX. Live subtitles update from partial decodes, then finalize after 220 ms of quiet plus inference. Microphone audio stays local; text, telemetry and selected frames from the active camera go to OpenAI.
- **Code Mode:** `gpt-6.2-astra` uses `ultrafast`, low reasoning effort and `store: false` over a persistent Responses WebSocket with HTTP fallback. The first tool call is required. A transport retry resends model input, not a robot command.
- **Hardware:** `robot_controller.py` talks to the Feetech bus (`/dev/cu.usbmodem*` at 1 Mbps) with joint limits and voltage monitoring. Recognized stop, cancel, freeze and park signal cancellation without waiting for the coder. Physical parking takes time and ends with torque readback.

## Direct 3D control

Run `uv run python live_robot_server.py` once, then open **http://127.0.0.1:8787/sim**. No API key or model call is needed for direct control. The existing voice UI stays at `/`. Only one controller can own the arm at a time. Close the simulation tab before starting a voice session or using the command endpoints.

Follow-me view pairs a 3D arm with the laptop camera. Without a connected arm, controls move only the simulation. Connecting a supported, resting arm replaces the preview pose with encoder readings and clears preview inputs. **A movement key can enable torque and lift the arm.** Keep the workspace clear. The joint tracks and canvas gestures for moving the arm are disabled while parked or lifting. Use `P` or `Esc` to park and verify the status before handling the arm. During a fault or reconnect, those keys explicitly request a park and safety check through `/api/stop`.

| Input | Effect |
| --- | --- |
| `W` / `S`, `A` / `D`, `Q` / `E` | Forward / back, left / right, down / up |
| `Shift` + movement key | Take a larger step on a single tap |
| Click or drag a joint track | Move one joint toward an absolute target. The arrow shows the requested value during travel. |
| Left-drag anywhere on the canvas, `Shift` + drag | Move the tool in the view plane, move in depth |
| Right-drag | Rotate the view without moving the arm |
| Up / down, left / right arrows | Wrist pitch, roll |
| `Z` / `X`, space, wheel | Close / open, swap jaw target, adjust jaw |
| `M` | Switch between Follow-me and camera-only views |
| `U`, `R`, `P` / `Esc` | Elevate, return to ready, park and release torque |

The 50 mm grid and dashed line show the nominal tool position. Reach is horizontal distance from the base origin. Height is relative to that origin, not a measured tabletop. The display follows commanded positions while powered and encoder readings while parked. Confirm actual clearance in the camera. The 42 mm tool-point floor for manual motion does not detect collisions, including contact by the jaws or camera. The lift and park sequences use separate waypoints.

The status latency measures the host serial write, not motor response or video delay. New commands wake the idle loop; continuous motion targets 60 Hz, and unpowered tracking targets 25 Hz. The faster profile requires a lifted arm and at least 4.8 V on the last power check. A confirmed reading below 4.2 V triggers a fault. Sampling cannot guarantee a voltage floor under load. A six-servo SyncWrite occupies 56 bytes. At 1 Mbps with 8N1 framing, transmission alone takes 0.56 ms.

`static/arm.bin` contains transformed and simplified [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/a758567c3978dfeefe282ede0500085a48fe8f78) meshes, including the fixed and moving jaws, in [Hebbian Robotics](https://github.com/Hebbian-Robotics/so101/tree/dfd1deb6ba3b7d46221fa8da1982f84b1ecddbaa/setup/assets/robot/so101) link frames. The grip pads, joint caps and wrist camera are procedural approximations. See the [stock mesh license](static/SO-101-LICENSE.txt) and [Three.js r170 license](static/THREE-LICENSE.txt).

## Voice setup

Requires Python 3.11+, `uv`, Node.js 22+, and `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE` pointing to a local key file:

```bash
uv run python cohere_nano_sg.py
uv run python live_robot_server.py
```

The first command downloads and verifies the pinned model under `~/.cache/so101` (override with `SO101_MODEL_CACHE`). The server verifies and warms the model before accepting connections. The default `ASR_BACKEND=cohere` uses greedy decoding with a 48-token cap. For Moonshine Tiny Streaming EN, run `uv run python moonshine_voice_input.py` instead of the first command and set `ASR_BACKEND=moonshine` before starting the server. Never start two servers on one arm.

Open **http://127.0.0.1:8787** (override with `LIVE_ROBOT_PORT`), allow camera and mic access, and click **Start Talking**. Reload the page after restarting the server. Keep the server on loopback and restrict access to trusted local clients: the REPL executes code with access to a physical arm.

The camera button shows the current view. The page prefers `SHUNCCM` and can use the built-in laptop camera. Click the button to switch. During a session the model can also call `await robot.useCamera("laptop")` to follow the user or `await robot.useCamera("wrist")` to search from the gripper. Returning `{needs_step: true}` requests another observation. A switch clears prior-view frames from the selection buffer. Each new model observation requires a current image less than 150 ms old, with at most one earlier frame from that view.

The server checks incoming audio for delays over 200 ms independently of inference. It collects up to six seconds of speech and lets one pending decode replace an older partial. It never silently replaces a pending final from the same session and control epoch. Park, mute, gaps and disconnects invalidate outstanding results.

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

The server saves transcripts, model requests and replies, JS results, joint readings and selected wrist or laptop JPEGs in `runs/YYYYMMDD-HHMMSS_<session_id>/`. These private records are ignored by Git and remain on disk until removed. See [run analysis](RUN_ANALYSIS.md) for the event schema, direction probes and camera calibration. The default roll reference (2079 ticks) is a model estimate, not an optical measurement of your installation.

## Files

- `live_robot_server.py` — aiohttp server and Astra Code Mode bridge
- `cohere_nano_sg.py` — pinned Cohere Nano SG weights, partial and final recognition
- `moonshine_voice_input.py`, `audio-worklet.js` — media transport, interruption and optional Moonshine recognition
- `js_repl.mjs` — persistent Node.js VM REPL exposing the async `robot.*` API
- `run_log.py` — local event journal and camera-specific frame selection
- `robot_controller.py` — thread-safe SO-101 Feetech STS3215 serial controller with hardware safety & auto-park
- `index.html` — full-screen camera and voice UI (prefers `SHUNCCM` at `640×480 @ 15fps`)
- `probe_so101.py` — read-only, exclusive USB probe; stop the daemon before probing
- `wave_so101.py`, `pump_so101.py` — motion demos through the running daemon, with automatic park and the same speed limits as the UI
