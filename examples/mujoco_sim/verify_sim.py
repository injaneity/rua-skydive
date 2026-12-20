"""Exercise the prepared loopback fixture and check actual HTTP bodies against the SDK."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import httpx
from hebbian_rua.client.contract.server_api import (
    CommandSubmissionRequest,
    JobInput,
    SubmitJobRunRequest,
)
from PIL import Image

from rua_skydive import Preempted, RuaCoordinator
from rua_skydive.backends.base import Lease
from rua_skydive.backends.hebbian_rua import HebbianRua
from rua_skydive.kinematics import minimum_jerk
from rua_skydive.trace_check import validate_trace

ORIGIN = "http://127.0.0.1:18792"


class CheckedTransport(httpx.HTTPTransport):
    def __init__(self):
        super().__init__(trust_env=False)
        self.counts = Counter()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            for suffix, model in (
                ("/input", JobInput),
                ("/job-runs", SubmitJobRunRequest),
                ("/commands", CommandSubmissionRequest),
            ):
                if request.url.path.endswith(suffix):
                    model.model_validate_json(request.content)
                    self.counts[suffix] += 1
        return super().handle_request(request)


def verify(path: Path) -> None:
    with httpx.Client(base_url=ORIGIN, trust_env=False) as client:
        robots = client.get("/v1/robots").raise_for_status().json()
        if len(robots) != 1:
            raise RuntimeError("expected one isolated simulator")
        robot = robots[0]["id"]
        state = client.get(f"/v1/robots/{robot}/state").raise_for_status().json()
        if state["robot"] != "so101-skydive-simulator":
            raise RuntimeError("refusing to test any other profile")
    transport = CheckedTransport()
    with HebbianRua(ORIGIN, robot_id=robot, transport=transport) as arm:
        for view in ("sim_overview", "sim_wrist"):
            with Image.open(BytesIO(arm.snapshot(view))) as image:
                image.load()
                if image.size != (640, 480) or image.format != "JPEG":
                    raise RuntimeError(f"unexpected image from {view}")
        # The stock fixture has no objects. Exercise the jaw directly so that
        # closing in empty space is never treated as a successful pick.
        lease = Lease(1, arm.observe().revision)
        arm.start(lease)
        for angle in (0.0, 1.5):
            arm.hold(lease, 1)
            start = arm.observe().joints
            goal = start.copy()
            goal[5] = angle
            arm.gripper(lease, minimum_jerk(start, goal))
            if abs(arm.observe().joints[5] - angle) > 0.04:
                raise RuntimeError("jaw did not reach the target")
        arm.finish(lease)
        coordinator = RuaCoordinator(arm)
        point = arm.camera.project((205, -65, 0))
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(coordinator.execute, f"arm.look_at({point})")
            deadline = time.monotonic() + 4
            while not task.done() and coordinator.state.seq < 12 and time.monotonic() < deadline:
                time.sleep(0.002)
            if coordinator.state.phase != "moving":
                raise RuntimeError("expected an in-flight motion")
            before = time.perf_counter()
            coordinator.voice()
            elapsed_ms = 1000 * (time.perf_counter() - before)
            try:
                task.result(timeout=4)
            except Preempted:
                pass
            else:
                raise RuntimeError("interrupted runner did not exit")
        coordinator.execute("arm.home()")
        coordinator.write_trace(path)
        validate_trace(coordinator.trace, require_complete=True)
        print(
            json.dumps(
                {
                    "observations": len(coordinator.trace),
                    "sdk_validated_posts": dict(transport.counts),
                    "barge_in_through_recovery_ms": round(elapsed_ms, 3),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("interruption.jsonl"))
    verify(parser.parse_args().trace)
