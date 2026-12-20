"""Voice epoch fencing, serialized interactive jobs and motion supervision."""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import sandbox
from .backends.base import Backend, BackendError, Lease, Observation, Preempted
from .backends.local_sim import LocalSim
from .kinematics import (
    DEFAULT_WORKSPACE,
    DT,
    HOME,
    Z_FLOOR,
    Pixel,
    Vector,
    Workspace,
    _ck,
    forward_kinematics,
    inverse_kinematics,
    minimum_jerk,
)


class StaleCell(Preempted):
    """A planner reply arrived after its authority expired."""


class Busy(RuntimeError):
    """A runner owns the arm or its stop has not drained."""


class Interlocked(RuntimeError):
    """A stopped or faulted arm requires an explicit recovery."""


@dataclass(frozen=True, slots=True)
class Ticket:
    cell: int
    epoch: int
    revision: int
    expected_revision: int  # RUA's observed hardware revision, never fabricated.

    @property
    def key(self) -> tuple[int, int, int]:
        return self.cell, self.epoch, self.revision


@dataclass(frozen=True, slots=True)
class State:
    epoch: int = 0
    revision: int = 0  # Local interlock generation, distinct from server feedback.
    issued: int = 0
    pending: tuple[tuple[int, int, int], ...] = ()
    active: tuple[int, ...] = ()
    owner_epoch: int = 0
    owner_revision: int = 0
    job: int = 0
    seq: int = 0
    phase: str = "idle"
    z_mm: int = int(Z_FLOOR)  # Last authorized TCP command, rounded down.
    speed: int = 0  # mm/s, rounded up.
    stop_latch: bool = False
    fault_latch: bool = False
    prev_revision: int = 0
    prev_seq: int = 0
    prev_job: int = 0


@dataclass(frozen=True, slots=True)
class TransitionEvent:
    index: int
    action: str
    params: tuple[int, ...]
    state: State
    monotonic_ns: int

    def as_dict(self) -> dict:
        s = self.state
        event: dict[str, object] = {
            "index": self.index,
            "state": {
                "epoch": s.epoch,
                "revision": s.revision,
                "issued": s.issued,
                "pending": s.pending,
                "active": s.active,
                "owner_epoch": s.owner_epoch,
                "owner_revision": s.owner_revision,
                "job": s.job,
                "seq": s.seq,
                "phase": s.phase,
                "z_mm": s.z_mm,
                "speed": s.speed,
                "stop_latch": s.stop_latch,
                "fault_latch": s.fault_latch,
                "prev_revision": s.prev_revision,
                "prev_seq": s.prev_seq,
                "prev_job": s.prev_job,
            },
            "monotonic_ns": self.monotonic_ns,
        }
        if self.action != "Init":
            # everystate conform treats an initial observation as unlabelled.
            event["action"] = self.action
        if self.params:
            event["params"] = self.params
        return event


class RuaCoordinator:
    """A single arm. The state mutex is never held during a network round trip."""

    def __init__(self, backend: Backend | None = None, *, workspace: Workspace = DEFAULT_WORKSPACE):
        self.backend = backend if backend is not None else LocalSim()
        self.workspace = workspace
        self._state = State()
        self._lock = threading.RLock()
        self._control = threading.RLock()
        self._running = threading.Lock()
        self._lease: Lease | None = None
        self._tickets: dict[int, Ticket] = {}
        self._trace = [TransitionEvent(0, "Init", (), self._state, time.monotonic_ns())]

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    @property
    def epoch(self) -> int:
        return self.state.epoch

    @property
    def revision(self) -> int:
        return self.state.revision

    @property
    def trace(self) -> tuple[TransitionEvent, ...]:
        with self._lock:
            return tuple(self._trace)

    def write_trace(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as stream:
            for event in self.trace:
                stream.write(json.dumps(event.as_dict(), separators=(",", ":")) + "\n")

    def _record(self, action: str, *params: int, **changes: object) -> None:
        # Call only under _lock. History variables are part of the TLA+ state.
        s = self._state
        nxt = State(
            epoch=changes.get("epoch", s.epoch),  # type: ignore[arg-type]
            revision=changes.get("revision", s.revision),  # type: ignore[arg-type]
            issued=changes.get("issued", s.issued),  # type: ignore[arg-type]
            pending=changes.get("pending", s.pending),  # type: ignore[arg-type]
            active=changes.get("active", s.active),  # type: ignore[arg-type]
            owner_epoch=changes.get("owner_epoch", s.owner_epoch),  # type: ignore[arg-type]
            owner_revision=changes.get("owner_revision", s.owner_revision),  # type: ignore[arg-type]
            job=changes.get("job", s.job),  # type: ignore[arg-type]
            seq=changes.get("seq", s.seq),  # type: ignore[arg-type]
            phase=changes.get("phase", s.phase),  # type: ignore[arg-type]
            z_mm=changes.get("z_mm", s.z_mm),  # type: ignore[arg-type]
            speed=changes.get("speed", s.speed),  # type: ignore[arg-type]
            stop_latch=changes.get("stop_latch", s.stop_latch),  # type: ignore[arg-type]
            fault_latch=changes.get("fault_latch", s.fault_latch),  # type: ignore[arg-type]
            prev_revision=s.revision,
            prev_seq=s.seq,
            prev_job=s.job,
        )
        self._state = nxt
        trace = self._trace
        trace.append(TransitionEvent(len(trace), action, params, nxt, time.monotonic_ns()))

    def _record_target(self, z: int, speed: int, seq: int) -> None:
        s = self._state
        nxt = State(
            s.epoch,
            s.revision,
            s.issued,
            s.pending,
            s.active,
            s.owner_epoch,
            s.owner_revision,
            s.job,
            seq,
            "moving",
            z,
            speed,
            s.stop_latch,
            s.fault_latch,
            s.revision,
            s.seq,
            s.job,
        )
        self._state = nxt
        trace = self._trace
        trace.append(TransitionEvent(len(trace), "Target", (z, speed), nxt, time.monotonic_ns()))

    def _revoke(self, action: str) -> None:
        s = self._state
        if self._lease is not None:
            self._lease.cancelled.set()
            self._lease = None
        fault = action == "Fault" or s.fault_latch
        self._record(
            action,
            epoch=s.epoch + int(action == "Barge"),
            revision=s.revision + 1,
            active=(),
            owner_epoch=0,
            owner_revision=0,
            speed=0,
            phase="faulted" if fault else "stopped",
            fault_latch=fault,
            stop_latch=True,
        )

    def _stop_backend(self) -> None:
        try:
            self.backend.stop()
        except BaseException:
            with self._lock:
                if not self._state.fault_latch:
                    self._revoke("Fault")
            raise

    def voice(self) -> int:
        """Fence older planners immediately. A confirmed barge-in may accept new work."""
        with self._control:
            with self._lock:
                if not self._state.active:
                    self._record("Voice", epoch=self._state.epoch + 1)
                    return self._state.epoch
                self._revoke("Barge")
            self._stop_backend()
            # This acknowledges a successful brake only. Explicit stops/faults
            # do not take this path and remain latched across voice turns.
            self.recover()
            return self.epoch

    def stop(self) -> None:
        with self._control:
            with self._lock:
                self._revoke("Stop")
            self._stop_backend()

    def fault(self) -> None:
        with self._control:
            with self._lock:
                self._revoke("Fault")
            self._stop_backend()

    def recover(self) -> None:
        with self._control:
            with self._lock:
                if self._state.phase not in {"stopped", "faulted"}:
                    raise Interlocked("recovery requires a stopped or faulted arm")
                self._record("Recover", phase="recovering")
            try:
                self.backend.recover()
            except BaseException:
                with self._lock:
                    self._revoke("Fault")
                raise
            with self._lock:
                self._record("Recovered", phase="idle", fault_latch=False, stop_latch=False)

    def issue(self, epoch: int) -> Ticket:
        """Capture authority before the planner starts, never on reply."""
        with self._lock:
            revision = self._state.revision
            self._can_issue(epoch)
        observed = self.backend.observe()
        with self._lock:
            self._can_issue(epoch)
            s = self._state
            if revision != s.revision:
                raise StaleCell("arm changed during observation")
            ticket = Ticket(s.issued + 1, epoch, revision, observed.revision)
            self._tickets[ticket.cell] = ticket
            self._record("Plan", issued=ticket.cell, pending=(*s.pending, ticket.key))
            return ticket

    def _can_issue(self, epoch: int) -> None:
        if type(epoch) is not int or epoch <= 0 or epoch != self._state.epoch:
            raise StaleCell("voice epoch has expired")
        if self._state.stop_latch:
            raise Interlocked(self._state.phase)
        if self._state.active:
            raise Busy("arm already has a runner")

    def discard(self, ticket: Ticket) -> None:
        """Drop a rejected, failed or cancelled planner turn without moving."""
        with self._lock:
            if self._tickets.get(ticket.cell) is ticket:
                del self._tickets[ticket.cell]
                pending = tuple(t for t in self._state.pending if t != ticket.key)
                self._record("Discard", ticket.cell, pending=pending)

    def _fresh(self, ticket: Ticket) -> None:
        s = self._state
        if (
            self._tickets.get(ticket.cell) is not ticket
            or ticket.cell != s.issued
            or ticket.epoch != s.epoch
            or ticket.revision != s.revision
        ):
            self.discard(ticket)
            raise StaleCell("unknown, replayed or superseded cell")

    def run_cell(self, ticket: Ticket, source: str) -> object:
        with self._lock:
            self._fresh(ticket)
        try:
            tree = sandbox.validate(source)
        except sandbox.InvalidCell:
            self.discard(ticket)
            raise
        if not self._running.acquire(blocking=False):
            raise Busy("previous runner is still draining")
        try:
            with self._lock:
                self._fresh(ticket)
                self._can_issue(ticket.epoch)
                s = self._state
                lease = Lease(ticket.cell, ticket.expected_revision, workspace=self.workspace)
                self._lease = lease
                del self._tickets[ticket.cell]
                self._record(
                    "Start",
                    ticket.cell,
                    active=(ticket.cell,),
                    pending=tuple(t for t in s.pending if t != ticket.key),
                    owner_epoch=ticket.epoch,
                    owner_revision=ticket.revision,
                    job=s.job + 1,
                    seq=0,
                    phase="holding",
                )
            runner = Runner(self, lease)
            try:
                runner.observe()
                self.backend.start(lease)
                result = sandbox._dispatch(
                    tree, sandbox.Arm(runner), sandbox.Scene(runner), lease.checkpoint
                )
                lease.checkpoint()
                self.backend.finish(lease)
                with self._lock:
                    lease.checkpoint()
                    self._lease = None
                    self._record(
                        "Finish", active=(), owner_epoch=0, owner_revision=0, phase="idle", speed=0
                    )
                return result
            except BaseException as exc:
                with self._control:
                    with self._lock:
                        if self._lease is not lease:
                            raise Preempted(f"cell {ticket.cell} interrupted") from exc
                        # A transport can also revoke its own lease. Without a
                        # coordinator stop transition this is a lost reservation.
                        self._revoke("Fault")
                    self._stop_backend()
                raise
        finally:
            self._running.release()

    def execute(self, source: str) -> object:
        """Convenience path for an immediate, new voice turn."""
        return self.run_cell(self.issue(self.voice()), source)


class Runner:
    """Capability bound to one lease. Untrusted cells never see this object."""

    def __init__(self, coordinator: RuaCoordinator, lease: Lease):
        self._c = coordinator
        self._lease = lease
        self._backend = coordinator.backend
        self._workspace = coordinator.workspace

    def observe(self) -> Observation:
        self._lease.checkpoint()
        observed = self._backend.observe()
        self._lease.checkpoint()
        if observed.revision != self._lease.expected_revision:
            raise BackendError("arm revision changed during cell")
        self._workspace.check_joints(observed.joints)
        self._workspace.check_positions(forward_kinematics(observed.joints))
        return observed

    def _motion(self, start: Vector, goal: Vector) -> None:
        lease = self._lease
        checkpoint = lease.checkpoint
        path = minimum_jerk(start, goal, self._workspace, checkpoint=checkpoint)
        joints = path.joints
        positions = path.positions
        speeds = path.speeds
        n = len(joints)
        backend = self._backend
        realtime = backend.realtime
        coord = self._c
        lock = coord._lock
        if (
            _ck is not None
            and not realtime
            and type(backend) is LocalSim
            and LocalSim.target is type(backend).target
            and RuaCoordinator._record is type(coord)._record
        ):
            with lock, backend._lock:
                checkpoint()
                if (
                    backend._lease is not lease
                    or backend._blocked
                    or backend._revision != lease.expected_revision
                ):
                    raise BackendError("inactive simulated lease")
                if coord._state.seq != backend._seq or coord._state.seq + (n - 1) > 2**32 - 1:
                    raise BackendError("out-of-order input")
                held = backend._held
                if held is not None:
                    # Validate clearance against all other tabletop objects for every sample.
                    gx, gy, gz = (
                        float(backend._grasp_offset[0]),
                        float(backend._grasp_offset[1]),
                        float(backend._grasp_offset[2]),
                    )
                    others = tuple(
                        (
                            other.name,
                            other.x_mm,
                            other.y_mm,
                            other.z_mm,
                            other.height_mm,
                            (held.width_mm + other.width_mm) * 0.5,
                        )
                        for other in backend.objects.values()
                        if other is not held
                    )
                    px = positions[1:, 0].tolist()
                    py = positions[1:, 1].tolist()
                    pz = positions[1:, 2].tolist()
                    held_h = held.height_mm
                    for xi, yi, zi in zip(px, py, pz, strict=True):
                        ox, oy = xi + gx, yi + gy
                        bottom = zi + gz
                        if bottom < 0.0:
                            bottom = 0.0
                        for oname, tx, ty, tz, th, min_gap in others:
                            if bottom >= tz + th or bottom + held_h <= tz:
                                continue
                            if (ox - tx) * (ox - tx) + (oy - ty) * (oy - ty) < min_gap * min_gap:
                                raise BackendError(f"carried object overlaps {oname}")
                new_state, completed, cancelled = _ck.step_motion_local(
                    joints,
                    positions,
                    speeds,
                    State,
                    TransitionEvent,
                    coord._state,
                    coord._trace,
                    lease.cancelled,
                    backend._button_specs,
                    backend._pressed,
                    backend._record_tcp,
                    backend.tcp_history,
                )
                coord._state = new_state
                if completed > 0:
                    backend._seq += completed
                    backend.ticks += completed
                    backend._q = joints[completed]
                    backend._xyz = positions[completed]
                    if held is not None:
                        backend._cached_objects = None
                        final_x = float(backend._xyz[0]) + float(backend._grasp_offset[0])
                        final_y = float(backend._xyz[1]) + float(backend._grasp_offset[1])
                        final_z = float(backend._xyz[2]) + float(backend._grasp_offset[2])
                        held.x_mm = final_x
                        held.y_mm = final_y
                        held.z_mm = final_z if final_z > 0.0 else 0.0
                        opening = float(backend._q[5]) * 40.0
                        if opening > held.width_mm + 2.0:
                            held.z_mm = 0.0
                            backend._held = None
                        else:
                            if not backend._q.flags.writeable:
                                backend._q = backend._q.copy()
                            backend._q[5] = held.width_mm / 40.0
                if cancelled:
                    raise Preempted(f"cell {lease.cell} was preempted")
            checkpoint()
            backend.arrive(lease, positions[-1])
            checkpoint()
            return
        target_fn = backend.target
        record_target = coord._record_target
        floor = math.floor
        ceil = math.ceil
        deadline = time.monotonic() + DT if realtime else 0.0
        for i in range(1, n):
            if realtime:
                lease.cancelled.wait(max(0.0, deadline - time.monotonic()))
                # A late dispatch never causes a burst of catch-up targets.
                deadline = time.monotonic() + DT
            with lock:
                checkpoint()
                seq = coord._state.seq + 1
            xyz = positions[i]
            target_fn(lease, seq, joints[i], xyz)
            with lock:
                checkpoint()
                z = floor(float(xyz[2]))
                sp = ceil(float(speeds[i]))
                record_target(z, sp, seq)
        checkpoint()
        backend.arrive(lease, positions[-1])
        checkpoint()

    def move_xyz(self, target: Vector) -> None:
        start = self.observe().joints
        goal = inverse_kinematics(
            target, start, workspace=self._workspace, checkpoint=self._lease.checkpoint
        )
        self._motion(start, goal)

    def move(self, uv: Pixel, z_mm: float) -> None:
        target = self._backend.camera.unproject(uv, z_mm)
        self.move_xyz(target)

    def home(self) -> None:
        start = self.observe().joints
        goal = HOME.copy()
        goal[5] = start[5]
        self._motion(start, goal)

    def grip(self, jaw: float) -> None:
        start = self.observe().joints
        if np.isclose(start[5], jaw, atol=1e-6):
            return
        goal = start.copy()
        goal[5] = jaw
        path = minimum_jerk(start, goal, self._workspace, checkpoint=self._lease.checkpoint)
        self.hold()
        self._backend.gripper(self._lease, path)
        with self._c._lock:
            self._lease.checkpoint()
            self._c._record("Grip", job=self._c._state.job + 1, seq=0)

    def hold(self) -> None:
        with self._c._lock:
            self._lease.checkpoint()
            seq = self._c._state.seq + 1
        self._backend.hold(self._lease, seq)
        with self._c._lock:
            self._lease.checkpoint()
            self._c._record("Hold", seq=seq, phase="holding", speed=0)
