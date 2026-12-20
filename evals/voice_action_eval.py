"""Voice (GPT-Live 1.2) -> Action evaluation suite for rua-skydive.

Evaluates pointing, waving at people, active-speaker recognition + switching,
mid-motion interruptibility (barge-in & stop dominance), and multi-turn live
steering through the real ClientSession -> LiveBridge -> RuaCoordinator ->
sandbox -> LocalSim pipeline, with formal trace conformance on every scenario.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rua_skydive.backends.local_sim import LocalSim, default_people
from rua_skydive.coordinator import Interlocked, RuaCoordinator
from rua_skydive.kinematics import forward_kinematics
from rua_skydive.live_bridge import ClientSession, LiveBridge, TerraPlanner
from rua_skydive.trace_check import check_everystate, validate_trace

DEFAULT_SPEC = Path(__file__).resolve().parents[1] / "specs" / "RuaCoordinator.tla"


@dataclass(frozen=True)
class EvalCaseResult:
    name: str
    category: str
    passed: bool
    metrics: dict[str, object]
    trace_events: int
    everystate_conforms: bool
    error: str | None = None


class PacedSim(LocalSim):
    """LocalSim wrapper that notifies when motion begins and paces ticks slightly
    so mid-flight interruption tests genuinely interrupt an active trajectory."""

    def __init__(self, *args, tick_sleep_s: float = 0.0008, **kwargs):
        super().__init__(*args, **kwargs)
        self._tick_sleep_s = tick_sleep_s
        self.started_moving = threading.Event()
        self.interrupt_at_tick = 12

    def target(self, lease, seq, joints, xyz) -> None:
        super().target(lease, seq, joints, xyz)
        if self.ticks >= self.interrupt_at_tick:
            self.started_moving.set()
        if self._tick_sleep_s > 0:
            lease.cancelled.wait(self._tick_sleep_s)


def _count_reversals(values: list[float], min_delta: float = 1.5) -> int:
    reversals = 0
    direction = 0
    anchor = values[0]
    for value in values[1:]:
        diff = value - anchor
        if abs(diff) < min_delta:
            continue
        new_dir = 1 if diff > 0 else -1
        if direction != 0 and new_dir != direction:
            reversals += 1
        direction = new_dir
        anchor = value
    return reversals


async def _drive_voice_turn(
    session: ClientSession,
    fragments: list[str],
    *,
    speaker: str | None = None,
    delegation_id: str,
    base_ms: int,
) -> int:
    ms = base_ms
    for part in fragments:
        event: dict[str, object] = {
            "type": "session.input_transcript.delta",
            "delta": part,
            "start_ms": ms,
            "end_ms": ms + 40,
        }
        if speaker is not None:
            event["speaker"] = speaker
        await session.handle(event)
        ms += 50
    await session.handle(
        {
            "type": "session.delegation.created",
            "offset_ms": ms + 10,
            "delegation": {"type": "delegation", "id": delegation_id, "target": "client"},
        }
    )
    await session.drain()
    return ms + 100


def _verify_trace(
    coordinator: RuaCoordinator, *, everystate_bin: str | None, require_complete: bool = True
) -> tuple[int, bool]:
    trace = coordinator.trace
    validate_trace(trace, require_complete=require_complete)
    if everystate_bin is None:
        return len(trace), False
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = Path(tmp) / "eval_trace.jsonl"
        coordinator.write_trace(trace_path)
        verdict = check_everystate(trace_path, DEFAULT_SPEC, executable=everystate_bin)
        return len(trace), verdict["status"] == "conforms"


def _make_bridge(
    sim: LocalSim, *, live: bool, api_key: str | None
) -> tuple[RuaCoordinator, LiveBridge]:
    coordinator = RuaCoordinator(sim)
    if live:
        if not api_key:
            raise ValueError("--live requires OPENAI_API_KEY")
        bridge = LiveBridge(coordinator, planner=TerraPlanner(api_key, reasoning_effort="low"))
    else:
        bridge = LiveBridge(coordinator, offline=True)
    return coordinator, bridge


def _case_point_at_object(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = LocalSim(people=default_people(), active_speaker="alice", record_tcp=True)
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)
    asyncio.run(
        _drive_voice_turn(
            session,
            ["Point ", "at the ", "red cube"],
            speaker="alice",
            delegation_id="d1",
            base_ms=0,
        )
    )
    tcp = forward_kinematics(sim.observe().joints)
    target = sim.objects["red cube"]
    xy_err = math.hypot(float(tcp[0]) - target.x_mm, float(tcp[1]) - target.y_mm)
    jaw = float(sim.observe().joints[5])
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = xy_err <= 2.0 and float(tcp[2]) >= 120.0 and jaw <= 0.1 and bool(sent)
    return EvalCaseResult(
        name="point_at_object",
        category="pointing",
        passed=passed,
        metrics={
            "xy_error_mm": round(xy_err, 4),
            "tcp_z_mm": round(float(tcp[2]), 2),
            "jaw_rad": round(jaw, 3),
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_point_at_person(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = LocalSim(people=default_people(), active_speaker="bob", record_tcp=True)
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)
    asyncio.run(
        _drive_voice_turn(
            session, ["Point ", "at Alice"], speaker="bob", delegation_id="d2", base_ms=0
        )
    )
    tcp = forward_kinematics(sim.observe().joints)
    alice = sim.people["alice"]
    xy_err = math.hypot(float(tcp[0]) - alice.x_mm, float(tcp[1]) - alice.y_mm)
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = xy_err <= 2.0 and float(tcp[2]) >= 120.0 and bool(sent)
    return EvalCaseResult(
        name="point_at_person",
        category="pointing",
        passed=passed,
        metrics={"xy_error_mm": round(xy_err, 4), "tcp_z_mm": round(float(tcp[2]), 2)},
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_wave_at_person(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = LocalSim(people=default_people(), active_speaker="alice", record_tcp=True)
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)
    asyncio.run(
        _drive_voice_turn(
            session, ["Wave ", "at Bob"], speaker="alice", delegation_id="d3", base_ms=0
        )
    )
    wave_points = [pt for pt in sim.tcp_history if pt[2] >= 135.0]
    ys = [pt[1] for pt in wave_points]
    reversals = _count_reversals(ys) if len(ys) >= 4 else 0
    amplitude = (max(ys) - min(ys)) if ys else 0.0
    tcp = forward_kinematics(sim.observe().joints)
    bob = sim.people["bob"]
    xy_err = math.hypot(float(tcp[0]) - bob.x_mm, float(tcp[1]) - bob.y_mm)
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = reversals >= 2 and amplitude >= 30.0 and xy_err <= 3.0 and bool(sent)
    return EvalCaseResult(
        name="wave_at_person",
        category="waving",
        passed=passed,
        metrics={
            "wave_samples": len(wave_points),
            "lateral_reversals": reversals,
            "sweep_amplitude_mm": round(amplitude, 2),
            "final_xy_error_mm": round(xy_err, 4),
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_recognize_speaker_and_switch(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = LocalSim(people=default_people(), active_speaker="alice", record_tcp=True)
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)

    async def scenario() -> tuple[dict, tuple[float, float, float], tuple[float, float, float]]:
        ms = await _drive_voice_turn(
            session, ["Who is ", "talking?"], speaker="alice", delegation_id="spk1", base_ms=0
        )
        first_reply = sent[-1]
        ms = await _drive_voice_turn(
            session,
            ["Wave at ", "who's talking"],
            speaker="alice",
            delegation_id="spk2",
            base_ms=ms,
        )
        alice_tcp = tuple(float(v) for v in forward_kinematics(sim.observe().joints))
        await _drive_voice_turn(
            session,
            ["Now point at ", "whoever is speaking"],
            speaker="bob",
            delegation_id="spk3",
            base_ms=ms,
        )
        bob_tcp = tuple(float(v) for v in forward_kinematics(sim.observe().joints))
        return first_reply, alice_tcp, bob_tcp

    first_reply, alice_tcp, bob_tcp = asyncio.run(scenario())
    alice = sim.people["alice"]
    bob = sim.people["bob"]
    alice_err = math.hypot(alice_tcp[0] - alice.x_mm, alice_tcp[1] - alice.y_mm)
    bob_err = math.hypot(bob_tcp[0] - bob.x_mm, bob_tcp[1] - bob.y_mm)
    recognized_alice = "alice" in first_reply.get("content", "").lower()
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = (
        recognized_alice
        and alice_err <= 3.0
        and bob_err <= 3.0
        and abs(alice_tcp[1] - bob_tcp[1]) >= 100.0
    )
    return EvalCaseResult(
        name="recognize_speaker_and_switch",
        category="speaker_recognition",
        passed=passed,
        metrics={
            "recognized_alice": recognized_alice,
            "alice_xy_err_mm": round(alice_err, 4),
            "bob_xy_err_mm": round(bob_err, 4),
            "speaker_switch_dy_mm": round(abs(alice_tcp[1] - bob_tcp[1]), 2),
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_interrupt_mid_wave_and_retarget(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    # Measure full un-interrupted wave tick count first on an identical fresh sim.
    ref_sim = LocalSim(people=default_people(), active_speaker="alice")
    ref_c, ref_bridge = _make_bridge(ref_sim, live=live, api_key=api_key)
    ref_bridge.turn("Wave at Alice")
    full_wave_ticks = ref_sim.ticks

    sim = PacedSim(
        people=default_people(), active_speaker="alice", record_tcp=True, tick_sleep_s=0.001
    )
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)

    async def scenario() -> tuple[int, float]:
        # Start waving at Alice.
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "Wave at Alice",
                "speaker": "alice",
                "start_ms": 0,
                "end_ms": 50,
            }
        )
        await session.handle(
            {
                "type": "session.delegation.created",
                "offset_ms": 60,
                "delegation": {"type": "delegation", "id": "int1", "target": "client"},
            }
        )
        # Wait until motion is genuinely underway.
        await asyncio.to_thread(sim.started_moving.wait, 2.0)
        ticks_before_barge = sim.ticks
        t0 = time.perf_counter_ns()
        # Barge in mid-wave and retarget to Bob.
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "Wait, point at ",
                "speaker": "bob",
                "start_ms": 100,
                "end_ms": 140,
            }
        )
        cancel_us = (time.perf_counter_ns() - t0) / 1000.0
        ticks_after_barge = sim.ticks
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "Bob instead",
                "speaker": "bob",
                "start_ms": 150,
                "end_ms": 190,
            }
        )
        await session.handle(
            {
                "type": "session.delegation.created",
                "offset_ms": 200,
                "delegation": {"type": "delegation", "id": "int2", "target": "client"},
            }
        )
        await session.drain()
        return max(ticks_before_barge, ticks_after_barge), cancel_us

    aborted_ticks, cancel_us = asyncio.run(scenario())
    tcp = forward_kinematics(sim.observe().joints)
    bob = sim.people["bob"]
    bob_err = math.hypot(float(tcp[0]) - bob.x_mm, float(tcp[1]) - bob.y_mm)
    actions = [ev.action for ev in c.trace]
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = (
        aborted_ticks < full_wave_ticks
        and "Barge" in actions
        and bob_err <= 2.0
        and c.state.phase == "idle"
    )
    return EvalCaseResult(
        name="interrupt_mid_wave_and_retarget",
        category="interruptibility",
        passed=passed,
        metrics={
            "full_wave_ticks": full_wave_ticks,
            "ticks_at_barge": aborted_ticks,
            "barge_cancel_us": round(cancel_us, 1),
            "final_bob_xy_err_mm": round(bob_err, 4),
            "saw_barge_transition": "Barge" in actions,
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_interrupt_explicit_stop(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = PacedSim(
        people=default_people(), active_speaker="alice", record_tcp=True, tick_sleep_s=0.001
    )
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)

    async def scenario() -> float:
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "Wave at Bob",
                "speaker": "alice",
                "start_ms": 0,
                "end_ms": 40,
            }
        )
        await session.handle(
            {
                "type": "session.delegation.created",
                "offset_ms": 50,
                "delegation": {"type": "delegation", "id": "stp1", "target": "client"},
            }
        )
        await asyncio.to_thread(sim.started_moving.wait, 2.0)
        t0 = time.perf_counter_ns()
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "st",
                "speaker": "alice",
                "start_ms": 80,
                "end_ms": 100,
            }
        )
        await session.handle(
            {
                "type": "session.input_transcript.delta",
                "delta": "op now",
                "speaker": "alice",
                "start_ms": 110,
                "end_ms": 130,
            }
        )
        stop_us = (time.perf_counter_ns() - t0) / 1000.0
        await session.handle(
            {
                "type": "session.delegation.created",
                "offset_ms": 140,
                "delegation": {"type": "delegation", "id": "stp2", "target": "client"},
            }
        )
        await session.drain()
        return stop_us

    stop_us = asyncio.run(scenario())
    latched = c.state.stop_latch and c.state.phase == "stopped"
    blocked_after_stop = False
    try:
        bridge.turn("Point at Alice")
    except Interlocked:
        blocked_after_stop = True
    c.recover()
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = latched and blocked_after_stop and c.state.phase == "idle"
    return EvalCaseResult(
        name="interrupt_explicit_stop",
        category="interruptibility",
        passed=passed,
        metrics={
            "stop_propagation_us": round(stop_us, 1),
            "latched_stopped": latched,
            "blocked_until_recover": blocked_after_stop,
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


def _case_live_steering(
    live: bool, api_key: str | None, everystate_bin: str | None
) -> EvalCaseResult:
    sim = LocalSim(people=default_people(), active_speaker="alice", record_tcp=True)
    c, bridge = _make_bridge(sim, live=live, api_key=api_key)
    sent: list[dict] = []

    async def send(ev: dict) -> None:
        sent.append(ev)

    session = ClientSession(bridge, send)

    async def scenario() -> list[np.ndarray]:
        poses = []
        ms = 0
        for idx, utterance in enumerate(
            (
                "Point at the red cube",
                "a little left",
                "a bit higher",
                "slightly right",
                "hold right there",
            )
        ):
            ms = await _drive_voice_turn(
                session, [utterance], speaker="alice", delegation_id=f"steer{idx}", base_ms=ms
            )
            poses.append(forward_kinematics(sim.observe().joints).copy())
        return poses

    poses = asyncio.run(scenario())
    dy_left = float(poses[1][1] - poses[0][1])
    dz_up = float(poses[2][2] - poses[1][2])
    dy_right = float(poses[3][1] - poses[2][1])
    hold_drift = float(np.linalg.norm(poses[4] - poses[3]))
    n_events, conforms = _verify_trace(c, everystate_bin=everystate_bin)
    passed = (
        dy_left >= 15.0
        and dz_up >= 15.0
        and dy_right <= -15.0
        and hold_drift <= 0.1
        and c.trace[-2].action == "Hold"
    )
    return EvalCaseResult(
        name="live_multi_turn_steering",
        category="steerability",
        passed=passed,
        metrics={
            "dy_left_mm": round(dy_left, 2),
            "dz_up_mm": round(dz_up, 2),
            "dy_right_mm": round(dy_right, 2),
            "hold_drift_mm": round(hold_drift, 4),
        },
        trace_events=n_events,
        everystate_conforms=conforms,
    )


CASES: tuple[Callable[[bool, str | None, str | None], EvalCaseResult], ...] = (
    _case_point_at_object,
    _case_point_at_person,
    _case_wave_at_person,
    _case_recognize_speaker_and_switch,
    _case_interrupt_mid_wave_and_retarget,
    _case_interrupt_explicit_stop,
    _case_live_steering,
)


def run_eval(
    *, live: bool = False, api_key: str | None = None, everystate_bin: str | None = None
) -> dict:
    if everystate_bin is None:
        everystate_bin = shutil.which("everystate") or (
            str(Path.home() / ".cargo" / "bin" / "everystate")
            if (Path.home() / ".cargo" / "bin" / "everystate").is_file()
            else None
        )
    results: list[EvalCaseResult] = []
    for case in CASES:
        try:
            results.append(case(live, api_key, everystate_bin))
        except Exception as exc:
            results.append(
                EvalCaseResult(
                    name=case.__name__,
                    category="error",
                    passed=False,
                    metrics={},
                    trace_events=0,
                    everystate_conforms=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    passed_count = sum(1 for r in results if r.passed)
    conformed_count = sum(1 for r in results if r.everystate_conforms)
    return {
        "mode": "live" if live else "offline_gpt_live_protocol",
        "everystate_binary": everystate_bin,
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "pass_rate": round(passed_count / len(results), 4),
            "everystate_conformed": conformed_count,
            "total_trace_events": sum(r.trace_events for r in results),
        },
        "cases": [asdict(r) for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use live OpenAI TerraPlanner API")
    parser.add_argument("--everystate", default=None, help="Path to everystate binary")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output file")
    args = parser.parse_args()
    import os

    report = run_eval(
        live=args.live,
        api_key=os.environ.get("OPENAI_API_KEY"),
        everystate_bin=args.everystate,
    )
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["summary"]["passed"] != report["summary"]["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
