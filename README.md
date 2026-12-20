# rua-skydive — Lean SO-101 Live Voice + Code Mode

Full-screen wrist-camera web UI for talking directly to an **SO-101 6-DOF robot arm** (Feetech STS3215 servos over USB serial + `SHUNCCM` UVC wrist camera):

- **Voice + Vision frontend:** OpenAI **GPT-Live-1.2** over browser WebRTC (H.264 wrist camera + echo-cancelled full-duplex mic/speaker) with sideband WebSocket (`/v1/live/sessions/{id}/attach`).
- **Code Mode backend:** Delegates physical actions to **`gpt-6.2-sol`** (`service_tier="ultrafast"`) executing async JavaScript live inside a persistent **Node.js v22 REPL** (`js_repl.mjs`).
- **Direct hardware controller:** `robot_controller.py` talks directly to the SO-101 Feetech bus (`/dev/cu.usbmodem*` at 1 Mbps) with automatic EEPROM joint-limit clamping, voltage monitoring, epoch-based barge-in preemption, instant zero-LLM stop/park reflex, and clean auto-park on shutdown.

## Quick Start

Requires Python 3.11+, `uv`, Node.js 22+, and an `OPENAI_API_KEY`:

```bash
export OPENAI_API_KEY="sk-..."
uv run python live_robot_server.py
```

Then open **http://127.0.0.1:8765** (override port with `LIVE_ROBOT_PORT=8787`), allow camera + mic access, and click **Start Talking**.

## Files

- `live_robot_server.py` — aiohttp WebRTC/sideband server + GPT-Live-1.2 → GPT-6.2-Sol Ultrafast Code Mode bridge
- `js_repl.mjs` — persistent Node.js VM REPL exposing the async `robot.*` API
- `robot_controller.py` — thread-safe SO-101 Feetech STS3215 serial controller with hardware safety & auto-park
- `index.html` — minimal full-screen wrist-camera + voice UI (`SHUNCCM` auto-select at `640×480 @ 15fps`)
- `probe_so101.py`, `wave_so101.py`, `pump_so101.py` — standalone CLI utilities for probing and testing the arm
