# rua-skydive — Lean SO-101 Live Voice + Code Mode

Full-screen wrist-camera web UI for talking directly to an **SO-101 6-DOF robot arm** (Feetech STS3215 servos over USB serial + `SHUNCCM` UVC wrist camera):

- **Voice + Vision frontend:** OpenAI **GPT-Live-1.2** over browser WebRTC (H.264 wrist camera + echo-cancelled full-duplex mic/speaker) with sideband WebSocket (`/v1/live/sessions/{id}/attach`).
- **Code Mode backend:** `gpt-6.2-sol` uses `ultrafast`, low reasoning effort and `store: false` over a persistent Responses WebSocket with HTTP fallback. The Node.js REPL returns results directly to Live. Only errors or explicit requests for another step need a follow-up turn.
- **Direct hardware controller:** `robot_controller.py` talks to the SO-101 Feetech bus (`/dev/cu.usbmodem*` at 1 Mbps) with EEPROM joint-limit clamping and voltage monitoring. New speech cancels pending work. Stop, cancel, freeze and park signal cancellation without waiting for the model. Physical parking takes time and ends with torque readback.

## Quick Start

Requires Python 3.11+, `uv`, Node.js 22+, and `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE` pointing to a local key file:

```bash
export OPENAI_API_KEY_FILE="$HOME/.config/openai/api-key"
uv run python live_robot_server.py
```

Open **http://127.0.0.1:8787** (override with `LIVE_ROBOT_PORT`), allow camera and mic access, and click **Start Talking**. Reload the page after restarting the server. Keep the server on loopback and restrict access to trusted local clients: the REPL executes code with access to a physical arm.

To check telemetry without enabling motion, use the read-only guard. It accepts only `return await robot.state();`. The response includes measured `llm_ms`, `repl_ms`, and `total_ms`.

```bash
curl -fsS http://127.0.0.1:8787/api/cook -H 'Content-Type: application/json' \
  -d '{"wait":true,"read_only":true,"prompt":"Read joint state and report the minimum voltage."}'
```

## Files

- `live_robot_server.py` — aiohttp WebRTC/sideband server + GPT-Live-1.2 → GPT-6.2-Sol Ultrafast Code Mode bridge
- `js_repl.mjs` — persistent Node.js VM REPL exposing the async `robot.*` API
- `robot_controller.py` — thread-safe SO-101 Feetech STS3215 serial controller with hardware safety & auto-park
- `index.html` — minimal full-screen wrist-camera + voice UI (`SHUNCCM` auto-select at `640×480 @ 15fps`)
- `probe_so101.py`, `wave_so101.py`, `pump_so101.py` — standalone CLI utilities for probing and testing the arm
