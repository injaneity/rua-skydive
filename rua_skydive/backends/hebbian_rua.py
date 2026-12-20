"""Synchronous RUA 0.3 HTTP client for one origin-mounted SO-101.

Ownership is a RUA session connection, not a TCP connection. Interactive jobs
carry poses only. A jaw move closes that stream, runs a source job, then
reserves a new interactive stream. The coordinator still owns the same cell.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np

from ..kinematics import (
    DEFAULT_WORKSPACE,
    JOINT_NAMES,
    Camera,
    Pixel,
    Trajectory,
    Vector,
    forward_pose,
)
from .base import BackendError, Lease, Observation, Preempted


def mujoco_overview() -> Camera:
    """Projection of examples/mujoco_sim/scene.py's single-arm free camera."""
    az, el = math.radians(135), math.radians(-25)
    forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    right = np.array([math.sin(az), -math.cos(az), 0])
    optical = np.column_stack((right, np.cross(forward, right), forward))
    eye = np.array([150, 0, 100]) - 750 * forward
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = optical, eye
    fy = 0.5 / math.tan(math.radians(45 / 2))
    k = np.array([[fy * 480 / 640, 0, 0.5], [0, fy, 0.5], [0, 0, 1]])
    plane = k @ optical.T @ np.column_stack((np.eye(3)[:, :2], -eye))
    return Camera(np.linalg.inv(plane), k, transform)


def _quaternion(rotation: Vector) -> list[float]:
    """Unit [x,y,z,w] for a proper rotation, including half-turns."""
    # The eigenvector of the largest eigenvalue of this symmetric matrix
    # gives the quaternion without division by a near-zero trace.
    a, b, c = rotation
    k = np.array(
        [
            [a[0] - b[1] - c[2], b[0] + a[1], c[0] + a[2], c[1] - b[2]],
            [b[0] + a[1], b[1] - a[0] - c[2], c[1] + b[2], a[2] - c[0]],
            [c[0] + a[2], c[1] + b[2], c[2] - a[0] - b[1], b[0] - a[1]],
            [c[1] - b[2], a[2] - c[0], b[0] - a[1], a[0] + b[1] + c[2]],
        ]
    )
    q = np.linalg.eigh(k)[1][:, -1]
    return (q if q[3] >= 0 else -q).tolist()


class HebbianRua:
    """Connect explicitly. This class never enables torque or clears an interlock."""

    realtime = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18792",
        *,
        arm: str = "arm",
        robot_id: str | None = None,
        token: str | None = None,
        connection_id: str | None = None,
        camera: Camera | None = None,
        objects: Callable[[], dict[str, Pixel]] | None = None,
        transport: httpx.BaseTransport | None = None,
        record: bool = False,
    ):
        headers = {"X-Rua-Client-Version": "0.3.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(
            base_url=base_url, headers=headers, transport=transport, timeout=3.0, trust_env=False
        )
        self.arm = arm
        self.robot_id = robot_id
        self.camera = camera or mujoco_overview()
        self._default_calibration = camera is None
        self._objects = objects
        self._record = record
        self._borrowed = connection_id is not None
        self._connection = connection_id
        self._prefix = ""
        self._instance = ""
        self._closed = threading.Event()
        self._live = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._lease: Lease | None = None
        self._job: str | None = None
        self._seq = 0
        self._contact_angle: float | None = None

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {"X-Rua-Connection": self._connection} if self._connection else {}
        response = self._http.request(method, self._prefix + path, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    def _post(self, path: str, body: dict) -> Any:
        return self._request("POST", path, json=body).json()

    def __enter__(self) -> HebbianRua:
        try:
            if self.robot_id is None:
                robots = self._request("GET", "/v1/robots").json()
                if len(robots) != 1:
                    raise BackendError("select one robot_id explicitly")
                self.robot_id = robots[0]["id"]
            self._prefix = "/v1/robots/" + quote(self.robot_id, safe="")
            self._instance = self._request("GET", "/instance").json()["id"]
            if not self._borrowed:
                reply = self._post(
                    "/session/connect", {"client": "rua-skydive", "record": self._record}
                )
                self._connection = reply["connection_id"]
                self._thread = threading.Thread(target=self._keep_connected, daemon=True)
                self._thread.start()
                if not self._live.wait(3):
                    raise BackendError("RUA connection stream did not open")
            return self
        except BaseException:
            self.close()
            raise

    def _keep_connected(self) -> None:
        path = f"{self._prefix}/session/connections/{quote(str(self._connection), safe='')}/live"
        while not self._closed.is_set():
            try:
                with self._http.stream("GET", path, timeout=httpx.Timeout(3, read=20)) as response:
                    if response.status_code == 410:
                        return
                    response.raise_for_status()
                    self._live.set()
                    for _ in response.iter_bytes():
                        if self._closed.is_set():
                            return
            except httpx.HTTPError:
                if self._closed.is_set():
                    return
            finally:
                self._live.clear()
            self._closed.wait(0.1)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            if self._lease is not None:
                self.stop()
        finally:
            try:
                if self._connection and not self._borrowed:
                    self._post("/session/disconnect", {"connection_id": self._connection})
            finally:
                self._http.close()
                if self._thread is not None:
                    self._thread.join(timeout=1)

    def __exit__(self, *_: object) -> None:
        self.close()

    def _arm_state(self) -> dict:
        data = self._request("GET", "/state").json()
        if self._default_calibration and data["robot"] not in {
            "so101-skydive-simulator",
            "so101-mujoco",
        }:
            raise BackendError("supply a calibrated Camera for this robot")
        if data["joint_names"] != list(JOINT_NAMES[:5]):
            raise BackendError("unexpected SO-101 joint order")
        arm = next((a for a in data["arms"] if a["arm"] == self.arm), None)
        if arm is None or arm["base_pose"] is not None:
            raise BackendError("expected one selected origin-mounted arm")
        if arm["interlocks"] or arm["fault"] or arm["active_trip"]:
            raise BackendError("arm fault, trip or interlock requires operator attention")
        if arm["mode"] not in {"holding", "moving"}:
            raise BackendError(f"arm is {arm['mode']}, operator must enable it")
        stamp = arm["sampled_unix_nano"]
        if not stamp or abs(time.time_ns() - int(stamp)) > 1_000_000_000:
            raise BackendError("stale feedback or unsynchronized server clock")
        if type(arm["revision"]) is not int or arm["revision"] < 0:
            raise BackendError("missing arm revision")
        return arm

    def observe(self) -> Observation:
        arm = self._arm_state()
        opening = arm["gripper_opening"]
        if opening is None or not -0.02 <= opening <= 1.02:
            raise BackendError("unavailable or inconsistent gripper feedback")
        # Sensor readings can slightly exceed the calibrated endpoints.
        q = np.array([*arm["measured_joints"], 1.5 * min(1.0, max(0.0, opening))])
        DEFAULT_WORKSPACE.check_joints(q)
        if arm["tool"] is None:
            raise BackendError("missing tool feedback")
        actual = np.asarray(arm["tool"]["position"]) * 1000
        DEFAULT_WORKSPACE.check_positions(actual)
        if actual.shape != (3,) or not np.allclose(forward_pose(q).position, actual, atol=1.0):
            raise BackendError("reported TCP disagrees with configured SO-101 geometry")
        # Once the measured aperture no longer matches the obstruction, a
        # later open jaw cannot resurrect stale evidence of a previous grasp.
        if self._contact_angle is not None and (
            q[5] <= 0.03 or abs(q[5] - self._contact_angle) > 0.08
        ):
            self._contact_angle = None
        return Observation(
            arm["revision"],
            q,
            self._contact_angle is not None,
            None,
            self._objects() if self._objects else {},
        )

    def _ensure_owned(self) -> None:
        if (
            self._closed.is_set()
            or not self._connection
            or (not self._borrowed and not self._live.is_set())
        ):
            raise BackendError("RUA ownership stream unavailable")

    def _submit(self, lease: Lease, program: dict, purpose: str) -> str:
        lease.checkpoint()
        self._ensure_owned()
        run = self._post(
            "/job-runs",
            {
                "request_id": str(uuid.uuid4()),
                "server_instance_id": self._instance,
                "purpose": purpose,
                "expected_revisions": {self.arm: lease.expected_revision},
                "program": program,
            },
        )
        if not isinstance(run, str) or not run:
            raise BackendError("unexpected RUA job identifier")
        with self._lock:
            if self._lease is lease and not lease.cancelled.is_set():
                self._job = run
                self._seq = 0
                return run
        # A delayed admission cannot survive an earlier stop.
        self._request("POST", f"/job-runs/{quote(run, safe='')}/cancel")
        raise Preempted("cancelled during admission")

    def start(self, lease: Lease) -> None:
        with self._lock:
            lease.checkpoint()
            if self._lease is not None:
                raise BackendError("already reserved")
            self._lease = lease
        self._interactive(lease)

    def _interactive(self, lease: Lease) -> None:
        self._submit(
            lease,
            {
                "kind": "interactive",
                "arm": self.arm,
                "max_joint_speed": lease.workspace.joint_speed,
            },
            "Skydive cell",
        )

    def _input(self, lease: Lease, kind: str, seq: int | None = None, **values: Any) -> str:
        with self._lock:
            lease.checkpoint()
            if kind == "target":
                self._ensure_owned()
            run = self._job
            if self._lease is not lease or run is None:
                raise BackendError("no active job")
            if seq is not None:
                if type(seq) is not int or seq != self._seq + 1 or seq > 2**32 - 1:
                    raise BackendError("out-of-order sequence")
                values["sequence"] = seq
                self._seq = seq
        body = {"kind": kind, **values}
        lease.checkpoint()
        if self._post(f"/job-runs/{quote(run, safe='')}/input", body) != run:
            raise BackendError("RUA replied for a different job")
        lease.checkpoint()
        return run

    def target(self, lease: Lease, seq: int, joints: Vector, xyz: Vector) -> None:
        lease.workspace.check_positions(xyz)
        lease.workspace.check_joints(joints)
        pose = forward_pose(joints)
        if not np.allclose(pose.position, xyz, atol=1e-6):
            raise BackendError("target and joints disagree")
        self._input(
            lease,
            "target",
            seq,
            target={
                "position": (xyz / 1000).tolist(),
                "orientation": {"kind": "quaternion", "quaternion": _quaternion(pose.rotation)},
            },
        )

    def arrive(self, lease: Lease, xyz: Vector) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            lease.checkpoint()
            state = self._arm_state()
            if state["revision"] != lease.expected_revision or not state["tool"]:
                raise BackendError("arm changed or tool feedback missing")
            actual = np.asarray(state["tool"]["position"]) * 1000
            lease.workspace.check_positions(actual)
            velocities = np.asarray(state["measured_joint_velocities"])
            if (
                np.linalg.norm(actual - xyz) <= 6
                and velocities.shape == (5,)
                and np.max(np.abs(velocities)) <= 0.12
            ):
                return
            lease.cancelled.wait(0.02)
        raise BackendError("RUA admitted a target but the tool did not settle within 6 mm")

    def hold(self, lease: Lease, seq: int) -> None:
        self._input(lease, "hold", seq)

    def _wait(self, lease: Lease, run: str) -> dict:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            lease.checkpoint()
            record = self._request("GET", f"/job-runs/{quote(run, safe='')}").json()
            if record["id"] != run:
                raise BackendError("wrong completion record")
            phase = record["phase"]["state"]
            if phase == "completed":
                return record
            if phase in {"canceled", "stopped"}:
                raise BackendError(f"job ended {phase}")
            lease.cancelled.wait(0.025)
        raise BackendError("completion timeout")

    def finish(self, lease: Lease) -> None:
        self._wait(lease, self._input(lease, "finish"))
        with self._lock:
            lease.checkpoint()
            self._lease = self._job = None

    def gripper(self, lease: Lease, trajectory: Trajectory) -> None:
        self._wait(lease, self._input(lease, "finish"))
        self._contact_angle = None
        opening = float(trajectory.joints[-1, 5] / 1.5)
        op = {
            "kind": "gripper",
            "gripper_opening": opening,
            "max_joint_speed": lease.workspace.joint_speed,
        }
        program = {"kind": "source", "job": {"steps": [{"arms": {self.arm: op}}]}}
        record = self._wait(lease, self._submit(lease, program, "Skydive gripper"))
        completion = record["steps"][-1][0]["record"]["phase"]["completion"]
        result = completion["gripper"]
        if completion["outcome"] != "completed" or not result:
            raise BackendError("missing jaw completion evidence")
        # A short close is evidence of contact, never a force measurement.
        if (
            opening == 0
            and result["kind"] == "stopped_short"
            and 0.03 < result["measured_angle_radians"] < 1.47
        ):
            self._contact_angle = result["measured_angle_radians"]
        if opening == 1 and result["kind"] != "reached":
            raise BackendError("jaw failed to open")
        self._interactive(lease)

    def stop(self) -> None:
        with self._lock:
            if self._lease:
                self._lease.cancelled.set()
            self._lease = self._job = None
        operation = str(uuid.uuid4())
        # Stop must remain available even when the old revision is stale.
        result = self._post(
            "/commands",
            {
                "arm": self.arm,
                "operation_id": operation,
                "server_instance_id": self._instance,
                "command": {"kind": "stop"},
            },
        )
        if result["status"] != "accepted":
            raise BackendError(f"stop refused: {result.get('detail')}")
        completion = self._post(f"/operations/{operation}/completion", {"id": self._instance})
        if not completion or not any(
            entry["arm"] == self.arm
            and entry["record"]["phase"].get("completion", {}).get("outcome") == "completed"
            for entry in completion["records"]
        ):
            raise BackendError("stop could not be confirmed")

    def recover(self) -> None:
        # Actual clear_fault/approve_recovery and torque enable are operator actions.
        self._ensure_owned()
        if self._arm_state()["mode"] != "holding":
            raise BackendError("wait for a confirmed hold before rearming")
        self.observe()

    def snapshot(self, name: str = "sim_overview") -> bytes:
        if not name or not name.isascii() or not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError("invalid camera name")
        for attempt in range(2):
            try:
                response = self._request("GET", f"/cameras/{name}")
                break
            except httpx.HTTPStatusError as exc:
                if attempt or exc.response.status_code != 504:
                    raise
        jpeg = response.content
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise BackendError("camera did not return a JPEG")
        return jpeg
