"""Fixed CPU workload for comparing changes to the real pixel-to-arm path."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
from collections import defaultdict
from time import perf_counter_ns

import numpy as np

from rua_skydive.backends.local_sim import LocalSim
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.kinematics import (
    HOME,
    HZ,
    Camera,
    forward_kinematics,
    inverse_kinematics,
    minimum_jerk,
    verify_trajectory,
)
from rua_skydive.sandbox import Arm, validate

# Fixed order, fixed initial joint state, no cloud, camera, sleep or randomness.
PIXELS = ((0.50, 0.50), (0.24, 0.31), (0.79, 0.68), (0.35, 0.90), (0.86, 0.16))


def summarize(samples: list[int]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        key: round(ns / 1000, 3)
        for key, ns in {
            "min": ordered[0],
            "median": statistics.median(ordered),
            "mean": statistics.fmean(ordered),
            "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
            "max": ordered[-1],
        }.items()
    }


def run(iterations: int = 100, warmup: int = 10) -> dict:
    if iterations <= 0 or warmup < 0 or iterations % len(PIXELS):
        raise ValueError("use a positive multiple of five iterations and nonnegative warmup")
    timings = defaultdict(list)
    counts = []
    errors = []
    camera = Camera()
    gc.collect()
    previously_enabled = gc.isenabled()
    gc.disable()
    try:
        for iteration in range(-warmup, iterations):
            uv = PIXELS[iteration % len(PIXELS)]
            source = f"arm.look_at({uv})\narm.hold()"
            # These independent probes overlap. Never add them to estimate
            # elapsed time. The final timed call is the actual complete path.
            t0 = perf_counter_ns()
            xyz = camera.unproject(uv, Arm.CLEARANCE)
            t1 = perf_counter_ns()
            goal = inverse_kinematics(xyz, HOME)
            t2 = perf_counter_ns()
            curve = minimum_jerk(HOME, goal)
            t3 = perf_counter_ns()
            verify_trajectory(curve.joints)
            t4 = perf_counter_ns()
            validate(source)
            t5 = perf_counter_ns()

            sim = LocalSim(camera=camera)
            c = RuaCoordinator(sim)
            t6 = perf_counter_ns()
            c.execute(source)
            t7 = perf_counter_ns()
            error = float(np.linalg.norm(forward_kinematics(sim.observe().joints) - xyz))
            if (
                error > 0.08
                or sim.ticks != len(curve.joints) - 1
                or c.state.phase != "idle"
                or c.state.seq != sim.ticks + 1
                or c.trace[-2].action != "Hold"
            ):
                raise RuntimeError("benchmark dispatch did not complete the reference motion")
            if iteration >= 0:
                timings["grounding"].append(t1 - t0)
                timings["ik"].append(t2 - t1)
                timings["trajectory_with_safety"].append(t3 - t2)
                timings["safety_recheck"].append(t4 - t3)
                timings["ast_validation"].append(t5 - t4)
                timings["cell_end_to_end"].append(t7 - t6)
                counts.append(sim.ticks)
                errors.append(error)
    finally:
        if previously_enabled:
            gc.enable()
    return {
        "schema": 1,
        "workload": "look-at-hold-v1",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "iterations": iterations,
        "warmup": warmup,
        "hz": HZ,
        "pixels": PIXELS,
        "samples_per_cycle": counts[: len(PIXELS)],
        "total_targets": sum(counts),
        "max_final_error_mm": round(max(errors), 6),
        "timings_us": {key: summarize(samples) for key, samples in timings.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(run(args.iterations, args.warmup), indent=2))
