---
name: verify-live-robot
description: Check SO-101 cancellation, session ownership, planner retries, serial access, faults and parking after changes to voice, JS or the controller.
---

Last matched to `c462352d38596936a954534307afe5e46a6bc7f3`. Compare changes since that commit in `live_robot_server.py`, `robot_controller.py`, `js_repl.mjs` and `index.html` before trusting the model.

Run `everystate specs/LiveRobot.tla` (0.3.1; install with `npm install -g everystate@0.3.1`). Read every result with `/statechart` using `specs/view.mjs`. The reference run has 286 states, seven invariants, four temporal checks and no deadlock.

- `_delegate`, `handle_client_event`, `_end_session`: one representative delegation ID, including duplicates across reconnects. `Manual` includes a fresh local client. A closed session cannot retain an active job.
- `ResponsesWSClient.create_response`, `run_code_mode`: WS, one retry and HTTP terminate or yield a cell. A bounded chain of up to five steps is collapsed to one. `Unlock` releases `cook_lock` independently of parking.
- `_run_cell`, `_preempt`, `evaluate`, `handle_internal_robot`, `command`, `_exchange`: compare current vs expired epoch, JS ID and worker ticket. `bus` is the controller lock. Cancellation linearizes with each write under `_tx`; an executor worker can outlive its caller.
- `_request_park`, `stop_and_park`, `_fail`, `_release`: parking owns its ticket. Only verified rest with all torque off is parked. `TryAll` abstracts remaining disable attempts after a fault. Unknown power inhibits motion until an explicit successful STOP.

Assume fair worker scheduling and bounded I/O, not servo compliance, cable integrity, hard timing, speech accuracy or a hostile client. For each failure replay its actions with fake serial and mocked network, never on hardware. If the code disagrees, fix drift before interpreting results. As a negative control, omit the ticket check before `_ser.write` in a scratch copy and cancel after the first enable reply: further enables must fail the mock. Removing `ticket = "current"` from `Write` must break `Fenced`. Restore both and rerun. Advance the sync commit only after comparing each affected transition and rechecking.
