# rua-skydive — Lean SO-101 Live Voice + Code Mode

Full-screen voice control for an **SO-101 6-DOF robot arm** (Feetech STS3215 servos over USB serial) with wrist and laptop camera views:

- **Voice + vision:** `/ws/media` carries 16 kHz PCM and change-gated JPEGs during the session. `injaneity/cohere-transcribe-2.0-nano-sg` runs on Apple Silicon via MLX. Live subtitles update from partial decodes, then finalize after 220 ms of quiet plus inference. Microphone audio stays local; text, telemetry and selected frames from the active camera go to OpenAI.
- **Code Mode:** `gpt-6.2-astra` uses `ultrafast`, low reasoning effort and `store: false` over a persistent Responses WebSocket with HTTP fallback. The first tool call is required. A transport retry resends model input, not a robot command.
- **Hardware:** `robot_controller.py` talks to the Feetech bus (`/dev/cu.usbmodem*` at 1 Mbps) with joint limits and voltage monitoring. Recognized stop, cancel, freeze and park signal cancellation without waiting for the coder. Physical parking takes time and ends with torque readback.

## Quick Start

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
