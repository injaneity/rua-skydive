import json
import time
import uuid
from threading import Event

import httpx
import numpy as np
import pytest

from rua_skydive.backends.base import BackendError, Lease, Preempted
from rua_skydive.backends.hebbian_rua import HebbianRua
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.kinematics import HOME, JOINT_NAMES, Workspace, forward_kinematics, minimum_jerk

BASE = "/v1/robots/r1"
CONNECTION = "8b6c8897-ea4c-4ba4-a956-79175922d80f"


class Server:
    def __init__(self):
        self.calls = []
        self.jobs = []
        self.mode = "holding"
        self.interlocks = []
        self.revision = 11
        self.opening = 1.0
        self.camera_attempts = 0
        self.terminal = "completed"
        self.control_status = "accepted"
        self.run_id = None
        self.on_submit = None

    def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, path, body))
        assert request.headers["X-Rua-Client-Version"] == "0.3.0"
        assert request.headers["Authorization"] == "Bearer test-token"
        if path == "/v1/robots":
            return httpx.Response(200, json=[{"id": "r1"}])
        assert path.startswith(BASE)
        path = path.removeprefix(BASE)
        if path == "/instance":
            return httpx.Response(200, json={"id": "srv"})
        if path == "/session/connect":
            assert body == {"client": "rua-skydive", "record": False}
            return httpx.Response(200, json={"connection_id": CONNECTION})
        if path == f"/session/connections/{CONNECTION}/live":
            return httpx.Response(200, stream=SessionStream(self.disconnected))
        assert request.headers["X-Rua-Connection"] == CONNECTION
        if path == "/session/disconnect":
            self.disconnected.set()
            return httpx.Response(200, json={"session": None})
        if path == "/state":
            return httpx.Response(
                200,
                json={
                    "robot": "so101-skydive-simulator",
                    "joint_names": list(JOINT_NAMES[:5]),
                    "arms": [
                        {
                            "arm": "arm",
                            "mode": self.mode,
                            "revision": self.revision,
                            "measured_joints": HOME[:5].tolist(),
                            "gripper_opening": self.opening,
                            "measured_joint_velocities": [0] * 5,
                            "fault": None,
                            "interlocks": self.interlocks,
                            "base_pose": None,
                            "sampled_unix_nano": str(time.time_ns()),
                            "active_trip": None,
                            "tool": {"position": (forward_kinematics(HOME) / 1000).tolist()},
                        }
                    ],
                },
            )
        if path == "/job-runs":
            assert request.method == "POST" and uuid.UUID(body["request_id"]).version == 4
            assert body["server_instance_id"] == "srv" and body["purpose"].strip()
            if body["expected_revisions"] != {"arm": self.revision}:
                return httpx.Response(409, json={"detail": "stale revision"})
            self.jobs.append(body)
            self.run_id = f"run-{len(self.jobs)}"
            if self.on_submit:
                self.on_submit()
            return httpx.Response(200, json=self.run_id)
        if path == f"/job-runs/{self.run_id}/input":
            assert request.method == "POST"
            return httpx.Response(200, json=self.run_id)
        if path == f"/job-runs/{self.run_id}/cancel":
            return httpx.Response(204)
        if path == f"/job-runs/{self.run_id}":
            assert request.method == "GET"
            return httpx.Response(
                200,
                json={
                    "id": self.run_id,
                    "phase": {"state": self.terminal},
                    "steps": [
                        [
                            {
                                "arm": "arm",
                                "record": {
                                    "phase": {
                                        "completion": {
                                            "outcome": "completed",
                                            "gripper": {
                                                "kind": "stopped_short",
                                                "measured_angle_radians": 0.5,
                                            },
                                        }
                                    }
                                },
                            }
                        ]
                    ],
                },
            )
        if path == "/commands":
            assert body["command"] == {"kind": "stop"} and body["arm"] == "arm"
            assert uuid.UUID(body["operation_id"]).version == 4
            assert body["server_instance_id"] == "srv" and "expected_revision" not in body
            return httpx.Response(200, json={"status": self.control_status, "records": []})
        if path.startswith("/operations/"):
            assert path == f"/operations/{self.calls[-2][2]['operation_id']}/completion"
            assert body == {"id": "srv"}
            return httpx.Response(
                200,
                json={
                    "records": [
                        {
                            "arm": "arm",
                            "record": {"phase": {"completion": {"outcome": "completed"}}},
                        }
                    ]
                },
            )
        if path in {"/cameras/sim_overview", "/cameras/sim_wrist"}:
            self.camera_attempts += 1
            if self.camera_attempts == 1:
                return httpx.Response(504)
            return httpx.Response(200, content=b"\xff\xd8mock jpeg\xff\xd9")
        raise AssertionError(f"unexpected request {path}")

    def client(self, *, own=False):
        self.disconnected = Event()
        return HebbianRua(
            "http://test.local",
            transport=httpx.MockTransport(self),
            token="test-token",
            connection_id=None if own else CONNECTION,
        )


class SessionStream(httpx.SyncByteStream):
    def __init__(self, done):
        self.done = done

    def __iter__(self):
        yield b"event: session\ndata: {}\n\n"
        if not self.done.wait(3):
            raise TimeoutError("connection was not released")


def test_real_wire_format_and_session_lifetime():
    server = Server()
    with server.client(own=True) as backend:
        observed = backend.observe()
        lease = Lease(17, observed.revision)
        backend.start(lease)
        assert server.jobs[0]["program"] == {
            "kind": "interactive",
            "arm": "arm",
            "max_joint_speed": 1.25,
        }
        p = forward_kinematics(HOME)
        backend.target(lease, 1, HOME, p)
        backend.arrive(lease, p)
        backend.hold(lease, 2)
        backend.finish(lease)
    assert server.disconnected.is_set()
    inputs = [body for _, path, body in server.calls if path.endswith("/input")]
    assert inputs[0].keys() == {"kind", "sequence", "target"}
    assert inputs[0]["kind"] == "target" and inputs[0]["sequence"] == 1
    target = inputs[0]["target"]
    assert target.keys() == {"position", "orientation"}
    assert target["position"] == pytest.approx([0.279193639, 0.000708855, 0.092373720])
    assert target["orientation"]["kind"] == "quaternion"
    assert np.linalg.norm(target["orientation"]["quaternion"]) == pytest.approx(1)
    assert inputs[1:] == [{"kind": "hold", "sequence": 2}, {"kind": "finish"}]
    assert server.calls[-1] == ("POST", BASE + "/session/disconnect", {"connection_id": CONNECTION})


def test_jaw_uses_source_job_and_new_interactive_reservation():
    server = Server()
    with server.client() as backend:
        lease = Lease(1, 11)
        backend.start(lease)
        backend.hold(lease, 1)
        goal = HOME.copy()
        goal[5] = 0
        backend.gripper(lease, minimum_jerk(HOME, goal))
        server.opening = 0.5 / 1.5
        assert backend.observe().holding
        server.opening = 1.0
        assert not backend.observe().holding
        server.opening = 0.5 / 1.5
        assert not backend.observe().holding
        backend.hold(lease, 1)
        backend.finish(lease)
    assert [p["program"]["kind"] for p in server.jobs] == ["interactive", "source", "interactive"]
    assert server.jobs[1]["program"]["job"] == {
        "steps": [
            {"arms": {"arm": {"kind": "gripper", "gripper_opening": 0.0, "max_joint_speed": 1.25}}}
        ]
    }
    assert len({p["request_id"] for p in server.jobs}) == 3
    assert [path for _, path, body in server.calls if body and body.get("kind") == "hold"] == [
        BASE + "/job-runs/run-1/input",
        BASE + "/job-runs/run-3/input",
    ]
    assert not server.disconnected.is_set()  # borrowed connection


def test_tighter_speed_limits_propagate_to_every_server_reservation():
    server = Server()
    with server.client() as backend:
        workspace = Workspace(joint_speed=0.3)
        RuaCoordinator(backend, workspace=workspace).execute("arm.hold()")
        lease = Lease(2, 11, workspace=workspace)
        backend.start(lease)
        backend.hold(lease, 1)
        goal = HOME.copy()
        goal[5] = 0
        backend.gripper(lease, minimum_jerk(HOME, goal, workspace))
        backend.finish(lease)
    programs = [job["program"] for job in server.jobs]
    assert [p["kind"] for p in programs] == ["interactive", "interactive", "source", "interactive"]
    for program in programs:
        if program["kind"] == "source":
            program = program["job"]["steps"][0]["arms"]["arm"]
        assert program["max_joint_speed"] == 0.3


def test_stop_is_unfenced_and_recovery_never_clears_server_interlocks():
    server = Server()
    with server.client() as backend:
        lease = Lease(1, 11)
        backend.start(lease)
        server.revision += 1
        backend.stop()
        with pytest.raises(Preempted):
            backend.hold(lease, 1)
        server.interlocks = [{"kind": "recovery_approval_required"}]
        with pytest.raises(BackendError, match="operator"):
            backend.recover()
        server.interlocks = []
        backend.recover()
        assert backend.observe().revision == 12
        assert sum(p.endswith("/commands") for _, p, _ in server.calls) == 1


def test_late_admission_gets_cancelled_and_cannot_become_active():
    server = Server()
    with server.client() as backend:
        lease = Lease(1, 11)
        server.on_submit = lease.cancelled.set
        with pytest.raises(Preempted):
            backend.start(lease)
        assert server.calls[-1][1].endswith("/job-runs/run-1/cancel")
        assert not any(p.endswith("/input") for _, p, _ in server.calls)


def test_input_order_is_enforced_before_http_and_failed_finish_is_not_success():
    server = Server()
    with server.client() as backend:
        lease = Lease(1, 11)
        backend.start(lease)
        for n in (0, 2, 5):
            with pytest.raises(BackendError, match="sequence"):
                backend.hold(lease, n)
        backend.hold(lease, 1)
        with pytest.raises(BackendError, match="sequence"):
            backend.hold(lease, 1)
        server.terminal = "stopped"
        with pytest.raises(BackendError, match="ended stopped"):
            backend.finish(lease)
    assert sum(path.endswith("/input") for _, path, _ in server.calls) == 2


def test_no_retry_on_stale_start_or_refused_stop():
    server = Server()
    with server.client() as backend:
        with pytest.raises(httpx.HTTPStatusError):
            backend.start(Lease(1, 10))
        assert sum(p.endswith("/job-runs") for _, p, _ in server.calls) == 1
        server.control_status = "refused"
        with pytest.raises(BackendError, match="stop refused"):
            backend.stop()


def test_snapshot_routes_and_bounded_retry():
    server = Server()
    with server.client() as backend:
        for view in ("sim_overview", "sim_wrist"):
            assert backend.snapshot(view).startswith(b"\xff\xd8")
            assert server.calls[-1][1] == BASE + "/cameras/" + view
        assert server.camera_attempts == 3
        with pytest.raises(ValueError):
            backend.snapshot("../another")


def test_loss_of_connection_stream_prevents_new_motion_but_allows_stop():
    server = Server()
    with server.client(own=True) as backend:
        lease = Lease(1, 11)
        backend.start(lease)
        backend._live.clear()
        with pytest.raises(BackendError, match="ownership stream"):
            backend.target(lease, 1, HOME, forward_kinematics(HOME))
        assert not any(path.endswith("/input") for _, path, _ in server.calls)
        backend.stop()
        assert any(path.endswith("/commands") for _, path, _ in server.calls)
