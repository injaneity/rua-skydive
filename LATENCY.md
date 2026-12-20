# SO-101 Code Mode latency | 2026-12-20

The largest measured saving before dispatch came from changing the coder and keeping the connection open. With a 480px JPEG, median request-to-completion fell from **3,272 ms** on cold `gpt-5.4` Chat HTTP to **1,022 ms** on warm `gpt-6.2-sol` Responses WebSocket (`ultrafast`, `low`). That's 3.20× as fast, or 68.8% less waiting. Compared with **warm** Chat HTTP the difference is 957 ms (1.94×). These are differences of sample medians, not a guaranteed speech-to-motion speedup.

```diff
- cold Chat HTTP: 3,272 ms to tool; 6,291 ms through summary
+ warm Responses WS: 1,022 ms to tool; 1,986 ms through summary
+ one tool turn: keep the 1,022 ms call, report the local result without waiting for a summary
```

## API measurements

Five matched, synthetic robot prompts per row. All figures are medians in ms. First = first nonempty tool argument delta (text delta for direct JS). Ready = argument or text done, or Chat finish reason. Total = terminal stream, including usage. No generated script ran. Summary totals are medians of the **paired sums**, using a simulated successful tool result and the same JPEG again; no motion delay was inserted.

| Model | Transport / tier | Input | First | Ready | Total | With summary |
|---|---|---|---:|---:|---:|---:|
| gpt-5.4 | cold HTTP/1.1 | JPEG | 2,131 | 3,268 | 3,272 | 6,291 |
| gpt-5.4 | warm HTTP/1.1 | JPEG | 1,233 | 1,979 | 1,979 | 3,827 |
| gpt-5.4 | warm HTTP/1.1 | text | 1,293 | 2,062 | 2,080 | |
| gpt-6.2-sol | warm HTTP/2 default | JPEG | 1,445 | 1,832 | 1,840 | |
| gpt-6.2-sol | warm HTTP/2 fast | JPEG | 1,281 | 1,918 | 1,937 | |
| gpt-6.2-sol | cold HTTP/2 ultrafast | JPEG | 2,440 | 3,106 | 3,119 | |
| gpt-6.2-sol | warm HTTP/2 ultrafast | JPEG | 1,390 | 1,700 | 1,702 | |
| gpt-6.2-sol | warm HTTP/2 ultrafast | text | 964 | 1,328 | 1,489 | |
| gpt-6.2-sol | warm WS ultrafast | JPEG | 821 | 1,016 | 1,022 | 1,986 |
| gpt-6.2-sol | warm WS ultrafast | text | 919 | 1,336 | 1,390 | |
| gpt-6.2-sol | warm WS ultrafast, direct JS | JPEG | 1,180 | 1,282 | 1,306 | |

- The API rejected `reasoning.effort=none` with HTTP 400 `unsupported_value`. `low` completed on every requested Sol tier. Returned tiers were checked. All first turns used `store:false`; the WS summary used the same socket's `previous_response_id`.
- Opening the WebSocket took **2,235 ms once**, excluded from warm calls. Preconnect before speech. Cold HTTP/2 TCP + TLS took 534 ms median, versus 398 ms for cold HTTP/1.1. Don't attribute the entire cold/warm difference to the handshake. With the same model and tier the warm WS beat warm HTTP/2 in all five image pairs (680 ms difference of medians, 720 ms median paired saving). WS calls ranged from 850 to 1,704 ms; HTTP/2 from 1,274 to 4,722 ms.
- Skipping the second WS turn saved a median **1,058 ms** per matched prompt (818 to 3,427 ms). It improves time to feedback, not time to the first command. Direct JS was slower than one structured `run_js` call in four of five pairs. Preserve the tool envelope and validate execution before reporting success.
- JPEG minus text, median **paired** delta: +293 ms on ultrafast HTTP/2, −369 ms on WS, −46 ms on warm Chat. Signs vary; this does not show that images accelerate inference. Output lengths and cache hits varied. The textured 480×360 quality-72 JPEG was 33,971 bytes, not a private camera capture. The UI's 900 ms frame cadence affects freshness; it is not a synchronous 900 ms wait.
- Five observations per case are exploratory, not a tail-latency guarantee. Ten intended warm Chat samples opened new connections and are marked `excluded`. After draining SSE to EOF, the two Chat rows were repeated as a separate block with zero measured setup on all ten calls. The JSON preserves both blocks. Other cases were interleaved in a seeded order. No rate or cost projection.

## What the live logs establish

The log snapshots end at line 637 of `task-210.log` and line 1,392 of `task-237.log`. The latter was growing. They predate this benchmark and don't establish deployment of any particular coder. Use the last nonempty input transcript end within four seconds before a delegation, without reusing input across delegations. Look for the first thinking mark and the first strictly later commentary in the same delegation window. No commentary-to-delegation IDs were present, so this is temporal association. A missing mark does not prove a lock rejection.

| Log | Sessions / delegations | Input → delegation | Delegation → thinking | Thinking → commentary | Complete input → commentary |
|---|---:|---:|---:|---:|---:|
| task-210 | 2 / 11 | 100 ms (4) | 600 ms (11) | 1,400 ms (5) | 0 complete chains |
| task-237 | 3 / 47 | 200 ms (28) | 600 ms (34) | 3,400 ms (34) | 4,000 ms (20) |

The columns use all available pairs, not a sum of medians. `task-210` had eight `missing_required_parameter` errors; `task-237` had one `context_injection_incomplete`. The 20 complete chains in `task-237` had a 7,000 ms p95. Median offsets from the last transcript end:

```mermaid
flowchart LR
  A[Transcript end · 0 s] --> B[Delegation · 0.2 s] --> C[Thinking · 0.8 s] --> D[Commentary · 4.0 s]
```

These events use 200 ms media-time buckets. They are not acoustic speech-end, first servo movement or audible speech. Thinking can overlap generation. Don't add this timeline to the separate API benchmark.

## Local controls and safety

- Twelve warm read-only pairs on `127.0.0.1:8787` measured **7.343 ms** for `GET /api/robot/state` and **14.665 ms** for `POST /api/repl` with `return await robot.state();` (7 ms inside Node including the internal state read). The sampled handler refreshed state again. One state snapshot reads position, voltage and temperature for each of six motors. These are nested costs, not three additive stages.
- Median pair total was **21.944 ms**. Adding it to the warm WS median gives a **1,043.579 ms** read-path estimate, 97.9% inference plus network. The local and remote legs ran separately. A later server version may reuse telemetry. This excludes voice transport, physical choreography and playback.
- At a 40 ms tick, a synthetic stop scheduled 10 ms into the wait woke `Event.wait` in **0.050 ms** median from the actual signal, versus **32.305 ms** for `sleep` (12 samples each). Uninterrupted overshoot was 4.026 vs 4.585 ms. Normal moves already use event waits. This is local wakeup, not physical stopping time.
- The concurrently edited server source snapshots the epoch at dispatch and checks it after inference and before evaluation. Cell IDs fence late internal calls. No independent pose revision check was visible. If other writers can change pose within one epoch, capture `(epoch, revision)` with the input snapshot and reject a mismatch atomically before dispatch. This is a correctness measure, not a measured speedup.
- For all six joints at 1 Mbaud, 8N1, assuming six-byte ACKs: six position writes and replies are 90 serial bytes vs 26 for one modeled `SyncWrite` broadcast; six extended writes are 120 vs 56. Both save **0.64 ms of ideal wire time per six-joint update**. USB scheduling, turnaround and missing per-joint ACKs change the tradeoff. No writes were benchmarked; this cannot speed up telemetry reads.

## Reproduce

Set `OPENAI_API_KEY_FILE` to the authorized file path, not its contents. Use a fresh output name. Without `--api` no paid requests run; without `--local` there are no hardware requests. Only use `--local` on an idle server: the older manual route clears cancellation and activity checks cannot eliminate every race. The script never opens the serial device, restarts the server, or executes model output.

```sh
uv run --with 'httpx[http2]' --with websockets --with pillow profile_latency.py \
  "$LOG_DIR/task-210.log" "$LOG_DIR/task-237.log" --local --api --trials 5 --output latency-repeat.json
```
