# SO-101 run analysis · 20 December 2026

## What stopped?

The first Live session in `server.log` (lines 5–444, code at `3a4a915`) recorded **10 successful and 16 unsuccessful turns**. The successful telemetry checks on lines 3–4 preceded that session. `ok=False` meant that the code path did not report a successful result. It did **not** count physical stops.

| Failed turns | Evidence | What the old implementation could do |
|---:|---|---|
| 8 | `tier=ultrafast`, `transport=ws`, `repl_ms=0.0` at 52, 103, 133, 160, 181, 213, 281, 300 | A model response arrived. A text answer, invalid tool arguments, or interruption before JS completion could leave `ok=False`. These are not evidence of network loss. |
| 2 | No tier or transport at 327, 337. New connections took 1,643.9 and 1,917.5 ms at 336, 342. | Cancelling an in-flight request dropped the socket before reporting metadata. A network failure was also possible, but no failed WS attempt was printed. |
| 6 | JS time above zero: four 2-step turns at 84, 262, 323, 387, one 5-step at 250 and one 4-step at 416 | A failed cell prompted another model turn with tools disabled. `needs_step` could reuse a frame up to ten seconds old. A text-only follow-up still counted as failure. The limit was **five**, not four; reaching step five alone does not prove exhaustion. |

Another 13 of 14 turns failed between lines 445 and 826 (8 with WS metadata and no measured JS, 5 without metadata). These slices end at session closures; the file kept growing. `error.log` was empty, and neither a completed park nor a voltage fault appeared in those slices. The logs omitted words, generated code, errors, and images. They cannot identify the trigger for any individual failure.

The original `_input_delta` could interrupt on **any nonempty transcript fragment** while busy. A transcribed filler or speaker echo could therefore cancel motion; raw noise without transcription did not. Data channel and sideband both carried events. Deduplication did not establish their order, and a late event could invalidate a newer epoch. The old log cannot prove which happened.

```mermaid
flowchart LR
    A[Speech or typed request] --> B{Decision}
    B -->|stop| P[Revoke ticket and park]
    B -->|ignored| I[Log reason]
    B -->|accepted| C[Code Mode + recent frames]
    C -->|unsafe or indeterminate| T[Read state without movement]
    C -->|one valid call| D[Fresh cell ticket]
    D --> E[Serial command and readback]
    E -->|explicit needs_step| F[Wait for new capture]
    F --> C
    E -->|failed| G[Report error without replay]
```

## Testing the SDK hypothesis

The prompt contained a method list, but did not pin down the viewpoint, tick direction, whether `look` was relative, or the camera's roll reference. The old `wave` intentionally alternated roll between 2350 and 1750, and `look` retained any existing roll. The model could mistake the apparent movement of the scene for the required pointing direction.

I sent seven matching requests to `gpt-6.2-sol` (`ultrafast`, `low`, synthetic raised pose: pan 2280, wrist flex 1750, roll 2250). Each probe was independent, with no camera feed or hardware access. The table shows first responses, not a success-rate estimate. The new JS ran through Node and a simulated controller, never through a real serial device.

| Request | Old response | Typed SDK and simulated result |
|---|---|---|
| Right 10° | Pan −114 | `turnRight(10)` → 2394 |
| Left 10° | Pan +114 | `turnLeft(10)` → 2166 |
| To my right, facing you | Pan +114 | `turnLeft(10)` → 2166 |
| Up 10° | Flex −114 | `lookUp(10)` → 1636 |
| Down 10° | Flex +114 | `lookDown(10)` → 1864 |
| Level camera | Roll 2047 | `levelCamera()` → roll 2079 only |
| Nod once | Raw joint motion | `nod()` → flex 1864 then 1750 |

All seven new responses selected and executed the expected helper on the first call. The old prompt reproduced horizontal inversion. It did **not** consistently invert vertical motion. There is a separate, deterministic vertical bug: from 1750, absolute `look(0, 10)` targets 1933, which pitches **down** and resets pan. A relative 10° up targets 1636. Reversing every flex sign would break correct cases.

## Post-restart checks

At `e2dfeee`, local Moonshine Tiny replaced Live, and `gpt-6.2-astra` replaced Sol. I repeated the same seven independent requests with the shorter deployed instructions, `ultrafast` and `low`. **7/7 first calls were correct, with zero clarifications or refusals.** The probes allowed optional tool use to expose refusals; production requires the first tool call. Each reply selected the same helper as the typed SDK column. Node replay against simulated servos reproduced the seven results and 14 after-frame links (one per SDK action and one per turn). These tests isolate language and signed motion, not speech recognition or image interpretation.

The restarted daemon's read-only check at 13:50 SGT produced 13 ordered JSONL events, from `run.start` to `run.end`. Astra called only `return await robot.state();` over one WebSocket turn. Six positions were logged, the arm was lowered with torque off, and the minimum voltage was 5.1 V. The request took 1,553.2 ms. The journal recorded `frame.unavailable` because this check had no camera session.

## Geometry and limits of verification

`archive/rua-skydive-v1:rua_skydive/kinematics.py` (`6c948dd`) and Hebbian's [SO-101 model](https://github.com/Hebbian-Robotics/so101/tree/dfd1deb6ba3b7d46221fa8da1982f84b1ecddbaa/models/soft-gripper-camera) use a nominal base frame with +X forward, +Y left and +Z up. With positive encoder signs and zero offsets, 4096 ticks span 360°. At the ready pose, increasing pan by 10° takes tip Y from +0.71 to −55.34 mm and increasing wrist flex by 10° takes tip Z from 289.55 to 260.41 mm. Thus **right increases pan; up decreases flex**. An observer facing the arm has the opposite horizontal perspective. In an upright, unmirrored view, aiming right makes stationary scenery slide left.

The camera bracket follows wrist roll. Projecting the nominal board's horizontal axis into the base frame gives a vertical component of −0.0479 at 2047; adding 32 ticks reduces it to +0.0004 at ready. **2079 is a nominal ready-pose setpoint, not a measured SHUNCCM calibration.** It holds roll steady, not the optical horizon in every arm configuration. The board model cannot prove sensor orientation, mirroring, or per-arm offsets. No original wrist frames or installed calibration were available. Check the mounted camera against a level landmark and the arm's calibration before relying on these directions. `SO101_LEVEL_ROLL` (ticks), `SO101_RIGHT_SIGN` and `SO101_UP_SIGN` (±1) configure the controller; the journal records their values at startup.

## Changes and evidence for the next run

- `robot_controller.py` and `js_repl.mjs` add named relative aiming, roll-only leveling and a bounded nod. Relative targets use current encoder reads, preserve the other aiming axis, and reject out-of-range targets. Absolute `look`, ready and wave now use the same roll reference. Parking still restores the captured rest pose.
- `moonshine_voice_input.py` uses one media socket. A recognized stop requests parking immediately. A command or direction can preempt work, but an arbitrary fragment no longer does. Only validated final text starts a turn. Speech recognition can still mishear a word. See `voice.partial`, `voice.skip`, `voice.reflex` and `session.delegation.created` for the decisions.
- `live_robot_server.py` used a typed SDK for the Sol comparison (`5620847`). The shorter Astra prompt keeps the named helpers and examples, and directs uncertain motion to a state read. Failed JS is never resent for repair. Extra steps require an explicit request and a genuinely later capture. One ticket per cell, duplicate-call rejection, stale-epoch checks and the bus fault latch still apply.
- Keepalive already existed. Pings now use a 15 s interval and 10 s timeout. Each planning call has a bounded retry budget with one WS reconnect and stateless HTTP fallback. Reconnection replays **model context**, never hardware commands. A cancelled socket is discarded to prevent its late reply from reaching a new cell.
- `run_log.py` creates `runs/YYYYMMDD-HHMMSS_<session_id>/events.jsonl` and `frames/<captured_ms>.jpg` beside the server. Sessions and standalone requests are separate. Timestamps are Unix seconds (`ts`) and capture milliseconds. `seq` orders records. `turn`, `cell_id`, `call` and `for_seq` link model, JS, SDK and frame records. Check `preempt` and `park.request` for the triggering reason and words; inspect `model.request`, `model.response`, `repl.result` and `delegation.result` for prompt, raw answer, stdout, returned values, errors and timing.
- Before events point to the latest available JPEG. `frame.after` links the first later capture to its result, or `frame.unavailable` explains the gap. `frame.keyframe` samples about every two seconds during capture. Frames are not re-encoded. Prompt images use local filenames instead of repeating base64. The three distinct recent frames in memory carry capture times and last known positions. A new visual request selects the newest frame under 150 ms old and at most one earlier context frame, both at low detail.
- The writer runs off the motion path. These logs contain private transcripts, prompts, images and poses. They are ignored by Git, not served over HTTP, and stay on disk until removed. No raw microphone stream, API authorization headers or SDP are part of the journal. A logging failure is reported locally and must not delay STOP.
