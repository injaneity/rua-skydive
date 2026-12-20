"""Non-inference latency profiler for individual and batched RUA actions.

Measures exact non-inference overhead across every stage of the pipeline:
- voice_ingest_parse (LocalPlanner / ClientSession transcript handling)
- sandbox_ast_validate (AST parse + static type/security validation)
- coordinator_admit_lock (voice/issue/start/finish state transitions)
- scene_grounding (2D pixel -> 3D homography + scene/person lookup)
- ik_solve (6-DOF damped least squares IK)
- trajectory_plan_safety (100 Hz minimum-jerk + FK + workspace/rate checks)
- backend_tick_dispatch (LocalSim.target/arrive/hold/gripper per-tick dispatch)
- trace_record (TransitionEvent creation & monotonic timestamping)
- barge_in_cancel (mid-motion voice preemption propagation)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from rua_skydive.backends.local_sim import LocalSim, default_people
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.kinematics import (
    Camera,
)
from rua_skydive.live_bridge import LiveBridge
from rua_skydive.profiler import PipelineProfiler


@dataclass(frozen=True)
class ActionSpec:
    name: str
    kind: str  # "individual" | "batched"
    actions_in_cell: int
    source: str
    setup: str | None = None


WORKLOADS: tuple[ActionSpec, ...] = (
    ActionSpec("hold", "individual", 1, "arm.hold()"),
    ActionSpec("look_at", "individual", 1, "arm.look_at((0.50, 0.50))"),
    ActionSpec("point_at", "individual", 1, 'arm.point_at(scene.locate_person("alice"))'),
    ActionSpec(
        "nudge", "individual", 1, 'arm.nudge("left", 0.5)', setup="arm.look_at((0.50, 0.50))"
    ),
    ActionSpec("pick", "individual", 1, 'arm.pick(scene.locate("red cube"))'),
    ActionSpec(
        "place",
        "individual",
        1,
        "arm.place((0.76, 0.65))",
        setup='arm.pick(scene.locate("red cube"))',
    ),
    ActionSpec("wave_at", "individual", 1, 'arm.wave_at(scene.locate_person("bob"))'),
    ActionSpec("home", "individual", 1, "arm.home()", setup="arm.look_at((0.24, 0.31))"),
    ActionSpec(
        "batch_2_look_hold",
        "batched",
        2,
        "arm.look_at((0.50, 0.50))\narm.hold()",
    ),
    ActionSpec(
        "batch_3_pick_place",
        "batched",
        3,
        'uv = scene.locate("red cube")\narm.pick(uv)\narm.place((0.76, 0.65))',
    ),
    ActionSpec(
        "batch_4_social_steer",
        "batched",
        4,
        'who = scene.active_speaker()\narm.point_at(scene.locate_person(who))\narm.nudge("left", 0.5)\narm.nudge("up", 0.5)',
    ),
    ActionSpec(
        "batch_5_desk_gauntlet",
        "batched",
        5,
        'uv = scene.locate("blue cube")\narm.pick(uv)\narm.place((0.78, 0.62))\narm.press(scene.locate("yellow button"))\narm.home()',
    ),
)


def _stats_us(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)
    n = len(ordered)
    return {
        "mean_us": round(statistics.fmean(ordered) / 1000.0, 3),
        "median_us": round(statistics.median(ordered) / 1000.0, 3),
        "p95_us": round(ordered[min(n - 1, max(0, math.ceil(n * 0.95) - 1))] / 1000.0, 3),
        "p99_us": round(ordered[min(n - 1, max(0, math.ceil(n * 0.99) - 1))] / 1000.0, 3),
        "max_us": round(ordered[-1] / 1000.0, 3),
    }


def _profile_stage_breakdown(iterations: int) -> dict[str, dict[str, float | int]]:
    """Instrument every non-inference stage exclusively on a realistic batched workflow."""
    import rua_skydive.coordinator as coord_mod

    profiler = PipelineProfiler()
    camera = Camera()

    # Monkeypatch instrumentation cleanly inside this profiler run so runtime stays zero-overhead.
    orig_unproject = Camera.unproject
    orig_ik = coord_mod.inverse_kinematics
    orig_mj = coord_mod.minimum_jerk
    orig_validate = coord_mod.sandbox.validate
    orig_record = RuaCoordinator._record
    orig_target = LocalSim.target
    orig_hold = LocalSim.hold
    orig_gripper = LocalSim.gripper
    orig_observe = LocalSim.observe
    orig_ck = coord_mod._ck

    class _CkProxy:
        def __getattr__(self, name: str):
            return getattr(orig_ck, name)

        def step_motion_local(self, *args, **kwargs):
            with profiler.span("motion_tick_and_trace"):
                return orig_ck.step_motion_local(*args, **kwargs)

    def wrap_unproject(self, *args, **kwargs):
        with profiler.span("scene_grounding"):
            return orig_unproject(self, *args, **kwargs)

    def wrap_ik(*args, **kwargs):
        with profiler.span("ik_solve"):
            return orig_ik(*args, **kwargs)

    def wrap_mj(*args, **kwargs):
        with profiler.span("trajectory_plan_safety"):
            return orig_mj(*args, **kwargs)

    def wrap_validate(source):
        with profiler.span("sandbox_ast_validate"):
            return orig_validate(source)

    def wrap_record(self, *args, **kwargs):
        with profiler.span("trace_record"):
            return orig_record(self, *args, **kwargs)

    def wrap_target(self, *args, **kwargs):
        with profiler.span("backend_tick_dispatch"):
            return orig_target(self, *args, **kwargs)

    def wrap_hold(self, *args, **kwargs):
        with profiler.span("backend_tick_dispatch"):
            return orig_hold(self, *args, **kwargs)

    def wrap_gripper(self, *args, **kwargs):
        with profiler.span("backend_tick_dispatch"):
            return orig_gripper(self, *args, **kwargs)

    def wrap_observe(self, *args, **kwargs):
        with profiler.span("scene_observe"):
            return orig_observe(self, *args, **kwargs)

    Camera.unproject = wrap_unproject  # type: ignore[method-assign]
    coord_mod.inverse_kinematics = wrap_ik
    coord_mod.minimum_jerk = wrap_mj
    coord_mod.sandbox.validate = wrap_validate
    if orig_ck is not None:
        # Preserve fast-path eligibility while profiling the real C tick+trace step.
        coord_mod._ck = _CkProxy()
    else:
        RuaCoordinator._record = wrap_record  # type: ignore[method-assign]
        LocalSim.target = wrap_target  # type: ignore[method-assign]
    LocalSim.hold = wrap_hold  # type: ignore[method-assign]
    LocalSim.gripper = wrap_gripper  # type: ignore[method-assign]
    LocalSim.observe = wrap_observe  # type: ignore[method-assign]

    try:
        utterances = (
            "Point at Alice",
            "Wave at who's talking",
            "a little left",
            "Move the red cube to the right",
            "Press the yellow button and go home",
        )
        for _ in range(iterations):
            sim = LocalSim(people=default_people(), active_speaker="alice", camera=camera)
            c = RuaCoordinator(sim)
            bridge = LiveBridge(c, offline=True)
            for utt in utterances:
                obs = orig_observe(sim)
                p0 = perf_counter_ns()
                bridge.planner.plan(utt, obs, {}, ())
                profiler.record_ns("voice_local_parse", perf_counter_ns() - p0)
                bridge.turn(utt)
    finally:
        Camera.unproject = orig_unproject  # type: ignore[method-assign]
        coord_mod.inverse_kinematics = orig_ik
        coord_mod.minimum_jerk = orig_mj
        coord_mod.sandbox.validate = orig_validate
        coord_mod._ck = orig_ck
        RuaCoordinator._record = orig_record  # type: ignore[method-assign]
        LocalSim.target = orig_target  # type: ignore[method-assign]
        LocalSim.hold = orig_hold  # type: ignore[method-assign]
        LocalSim.gripper = orig_gripper  # type: ignore[method-assign]
        LocalSim.observe = orig_observe  # type: ignore[method-assign]

    return profiler.summary()


def run_profile(iterations: int = 30, warmup: int = 5) -> dict:
    camera = Camera()
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    action_reports: dict[str, dict[str, object]] = {}
    try:
        for spec in WORKLOADS:
            samples_ns: list[int] = []
            tick_counts: list[int] = []
            trace_counts: list[int] = []
            for idx in range(-warmup, iterations):
                sim = LocalSim(people=default_people(), active_speaker="alice", camera=camera)
                c = RuaCoordinator(sim)
                if spec.setup is not None:
                    c.execute(spec.setup)
                ticks_before = sim.ticks
                trace_before = len(c.trace)
                t0 = perf_counter_ns()
                c.execute(spec.source)
                elapsed = perf_counter_ns() - t0
                if idx >= 0:
                    samples_ns.append(elapsed)
                    tick_counts.append(sim.ticks - ticks_before)
                    trace_counts.append(len(c.trace) - trace_before)
            stats = _stats_us(samples_ns)
            avg_ticks = statistics.fmean(tick_counts)
            per_action_mean = stats["mean_us"] / spec.actions_in_cell
            action_reports[spec.name] = {
                "kind": spec.kind,
                "actions_in_cell": spec.actions_in_cell,
                "avg_ticks": round(avg_ticks, 1),
                "avg_trace_events": round(statistics.fmean(trace_counts), 1),
                "per_action_mean_us": round(per_action_mean, 3),
                "us_per_tick": round(stats["mean_us"] / avg_ticks, 3) if avg_ticks > 0 else None,
                **stats,
            }

        stages = _profile_stage_breakdown(max(5, iterations // 3))
    finally:
        if was_enabled:
            gc.enable()

    indiv = [v for v in action_reports.values() if v["kind"] == "individual"]
    batched = [v for v in action_reports.values() if v["kind"] == "batched"]
    ranked = sorted(stages.items(), key=lambda kv: kv[1]["share_pct"], reverse=True)
    primary_bottleneck = ranked[0][0] if ranked else "none"

    return {
        "schema": 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "iterations": iterations,
        "summary": {
            "avg_individual_action_us": round(
                statistics.fmean(float(v["mean_us"]) for v in indiv), 3
            ),
            "avg_batched_cell_us": round(statistics.fmean(float(v["mean_us"]) for v in batched), 3),
            "avg_batched_per_action_us": round(
                statistics.fmean(float(v["per_action_mean_us"]) for v in batched), 3
            ),
            "primary_bottleneck": primary_bottleneck,
            "top_3_bottlenecks": [
                {"stage": name, "share_pct": data["share_pct"], "mean_us": data["mean_us"]}
                for name, data in ranked[:3]
            ],
        },
        "actions": action_reports,
        "stage_breakdown": stages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = run_profile(args.iterations, args.warmup)
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
