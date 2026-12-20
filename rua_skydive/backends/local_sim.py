"""Deterministic, quasistatic tabletop plant with a rigid finger contact model."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from io import BytesIO
from threading import RLock

import numpy as np
from PIL import Image, ImageDraw

from ..kinematics import (
    DEFAULT_WORKSPACE,
    DT,
    HOME,
    Camera,
    Pixel,
    SafetyError,
    Trajectory,
    Vector,
    forward_kinematics,
)
from .base import BackendError, Lease, Observation, Preempted


@dataclass
class TableObject:
    name: str
    x_mm: float
    y_mm: float
    width_mm: float = 26
    height_mm: float = 32
    mass_g: float = 45
    color: str = "tomato"
    button: bool = False
    presses: int = 0
    z_mm: float = 0.0  # Bottom surface above the table.


@dataclass
class Person:
    name: str
    x_mm: float
    y_mm: float
    z_mm: float = 120.0
    voice_id: str | None = None


def default_people() -> tuple[Person, ...]:
    return (
        Person("alice", 225, 78, 125.0, voice_id="spk_alice"),
        Person("bob", 220, -76, 125.0, voice_id="spk_bob"),
        Person("charlie", 245, 0, 125.0, voice_id="spk_charlie"),
    )


def default_objects() -> tuple[TableObject, ...]:
    return (
        TableObject("red cube", 210, 65, color="#e2493d"),
        TableObject("blue cube", 175, -46, color="#3864d9"),
        TableObject("green puck", 230, -90, 30, 22, 30, "#42a573"),
        TableObject("yellow button", 170, 76, 24, 14, 20, "#f1b521", True),
    )


class LocalSim:
    """No wall clock by default. Each accepted setpoint advances time by 10 ms."""

    def __init__(
        self,
        objects: tuple[TableObject, ...] | None = None,
        *,
        people: tuple[Person, ...] = (),
        active_speaker: str | None = None,
        camera: Camera | None = None,
        realtime: bool = False,
        record_tcp: bool = False,
    ) -> None:
        self.camera = camera or Camera()
        self.realtime = realtime
        items = default_objects() if objects is None else objects
        self.objects = {item.name: replace(item) for item in items}
        if len(self.objects) != len(items):
            raise ValueError("object names must be unique")
        for obj in self.objects.values():
            if not all(
                math.isfinite(n) and n > 0 for n in (obj.width_mm, obj.height_mm, obj.mass_g)
            ):
                raise ValueError("invalid object geometry or mass")
            self.camera.project([obj.x_mm, obj.y_mm, obj.z_mm])
        self.people = {person.name: replace(person) for person in people}
        if len(self.people) != len(people):
            raise ValueError("person names must be unique")
        for person in self.people.values():
            self.camera.project([person.x_mm, person.y_mm, person.z_mm])
        if active_speaker is not None and active_speaker not in self.people:
            raise ValueError(f"unknown active speaker: {active_speaker}")
        self._active_speaker = active_speaker
        self._buttons = tuple(obj for obj in self.objects.values() if obj.button)
        self._button_specs = tuple(
            (
                obj.name,
                float(obj.x_mm),
                float(obj.y_mm),
                float(obj.width_mm) * 0.5,
                float(obj.height_mm),
                obj,
            )
            for obj in self._buttons
        )
        self._graspables = tuple(obj for obj in self.objects.values() if not obj.button)
        self._cached_objects: dict[str, Pixel] | None = {
            name: self.camera.project((obj.x_mm, obj.y_mm, obj.z_mm))
            for name, obj in self.objects.items()
        }
        self._cached_people: dict[str, Pixel] = {
            name: self.camera.project((p.x_mm, p.y_mm, p.z_mm)) for name, p in self.people.items()
        }
        self._lock = RLock()
        self._lease: Lease | None = None
        self._revision = 0
        self._seq = 0
        self._q = HOME.copy()
        self._xyz = forward_kinematics(self._q)
        self._held: TableObject | None = None
        self._grasp_offset = np.zeros(3)
        self._pressed: set[str] = set()
        self._blocked = False
        self.ticks = 0
        self._record_tcp = record_tcp
        self.tcp_history: list[tuple[float, float, float]] = []

    def set_speaker(self, name: str | None) -> None:
        with self._lock:
            if name is not None:
                key = name.strip().lower()
                match = next(
                    (
                        p.name
                        for p in self.people.values()
                        if p.name.lower() == key or (p.voice_id and p.voice_id.lower() == key)
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(f"unknown speaker: {name}")
                self._active_speaker = match
            else:
                self._active_speaker = None

    @property
    def held_object(self) -> str | None:
        with self._lock:
            return self._held.name if self._held else None

    def observe(self) -> Observation:
        with self._lock:
            if self._cached_objects is None:
                objects = {}
                for name, obj in self.objects.items():
                    try:
                        objects[name] = self.camera.project((obj.x_mm, obj.y_mm, obj.z_mm))
                    except SafetyError:
                        # A lifted object may leave the calibrated image.
                        continue
                self._cached_objects = objects
            else:
                objects = self._cached_objects
            load = self._held.mass_g * 0.00980665 if self._held else 0.0
            return Observation(
                self._revision,
                self._q.copy(),
                self._held is not None,
                load,
                dict(objects),
                people=dict(self._cached_people),
                active_speaker=self._active_speaker,
            )

    def start(self, lease: Lease) -> None:
        with self._lock:
            lease.checkpoint()
            if (
                self._blocked
                or self._lease is not None
                or lease.expected_revision != self._revision
            ):
                raise BackendError("busy, stopped or stale simulated arm")
            self._lease = lease
            self._seq = 0

    def _check(self, lease: Lease, seq: int | None = None) -> None:
        lease.checkpoint()
        if self._lease is not lease or self._blocked or self._revision != lease.expected_revision:
            raise BackendError("inactive simulated lease")
        if seq is not None:
            if type(seq) is not int or seq != self._seq + 1 or seq > 2**32 - 1:
                raise BackendError("out-of-order input")
            self._seq = seq

    def _check_clearance(self, xyz: Vector, *, release: bool = False) -> None:
        """Reject an overlap before moving the held body's circular footprint."""
        if self._held is None:
            return
        x, y, bottom = xyz + self._grasp_offset
        bottom = 0.0 if release else max(0.0, bottom)
        for other in self.objects.values():
            if (
                other is self._held
                or bottom >= other.z_mm + other.height_mm
                or bottom + self._held.height_mm <= other.z_mm
            ):
                continue
            gap = math.hypot(x - other.x_mm, y - other.y_mm)
            if gap < (self._held.width_mm + other.width_mm) / 2:
                raise BackendError(f"carried object overlaps {other.name}")

    def _contacts(self, closing: bool) -> None:
        xyz = self._xyz
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        opening = float(self._q[5]) * 40.0  # 60 mm maximum aperture.
        for obj in self._buttons:
            if math.hypot(x - obj.x_mm, y - obj.y_mm) <= obj.width_mm * 0.5 and z <= obj.height_mm:
                if obj.name not in self._pressed:
                    self._pressed.add(obj.name)
                    obj.presses += 1
            else:
                self._pressed.discard(obj.name)
        if not self._held and closing:
            for obj in self._graspables:
                if (
                    math.hypot(x - obj.x_mm, y - obj.y_mm) <= 6.0
                    and obj.z_mm < z < obj.z_mm + obj.height_mm
                    and opening <= obj.width_mm < 60.0
                    and obj.mass_g <= 180.0
                ):
                    self._held = obj
                    self._grasp_offset = np.array(
                        (obj.x_mm - x, obj.y_mm - y, obj.z_mm - z), dtype=float
                    )
                    break
        if self._held is not None:
            self._cached_objects = None
            obj = self._held
            go = self._grasp_offset
            obj.x_mm = x + float(go[0])
            obj.y_mm = y + float(go[1])
            bottom = z + float(go[2])
            obj.z_mm = bottom if bottom > 0.0 else 0.0
            if opening > obj.width_mm + 2.0:
                obj.z_mm = 0.0
                self._held = None
            else:
                if not self._q.flags.writeable:
                    self._q = self._q.copy()
                self._q[5] = obj.width_mm / 40.0

    def target(self, lease: Lease, seq: int, joints: Vector, xyz: Vector) -> None:
        with self._lock:
            self._check(lease, seq)
            if self._held is not None:
                self._check_clearance(xyz)
            self._q = joints if not joints.flags.writeable else joints.copy()
            self._xyz = xyz if not xyz.flags.writeable else xyz.copy()
            if self._record_tcp:
                self.tcp_history.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))
            self.ticks += 1
            self._contacts(False)

    def arrive(self, lease: Lease, xyz: Vector) -> None:
        with self._lock:
            self._check(lease)
            dx = float(self._xyz[0]) - float(xyz[0])
            dy = float(self._xyz[1]) - float(xyz[1])
            dz = float(self._xyz[2]) - float(xyz[2])
            if dx * dx + dy * dy + dz * dz > 0.01:
                raise BackendError("simulated tool did not arrive")

    def hold(self, lease: Lease, seq: int) -> None:
        with self._lock:
            self._check(lease, seq)

    def finish(self, lease: Lease) -> None:
        with self._lock:
            self._check(lease)
            self._lease = None

    def gripper(self, lease: Lease, trajectory: Trajectory) -> None:
        joints = trajectory.joints
        n = len(joints)
        closing = float(joints[-1, 5]) < float(joints[0, 5])
        if self.realtime:
            for i in range(1, n):
                lease.cancelled.wait(DT)
                with self._lock:
                    self._check(lease)
                    if not closing and self._held is not None:
                        self._check_clearance(self._xyz, release=True)
                    if not self._q.flags.writeable:
                        self._q = self._q.copy()
                    self._q[5] = float(joints[i, 5])
                    self._contacts(closing)
                    self.ticks += 1
                    if self._held is not None and closing:
                        break
            with self._lock:
                self._check(lease)
                self._seq = 0
            return
        with self._lock:
            self._check(lease)
            if not self._q.flags.writeable:
                self._q = self._q.copy()
            x, y, z = float(self._xyz[0]), float(self._xyz[1]), float(self._xyz[2])
            cancelled = lease.cancelled
            jaws = joints[:, 5].tolist()
            for i in range(1, n):
                if cancelled.is_set():
                    raise Preempted(f"cell {lease.cell} was preempted")
                if not closing and self._held is not None:
                    self._check_clearance(self._xyz, release=True)
                jaw = jaws[i]
                self._q[5] = jaw
                opening = jaw * 40.0
                if not self._held and closing:
                    for obj in self._graspables:
                        if (
                            math.hypot(x - obj.x_mm, y - obj.y_mm) <= 6.0
                            and obj.z_mm < z < obj.z_mm + obj.height_mm
                            and opening <= obj.width_mm < 60.0
                            and obj.mass_g <= 180.0
                        ):
                            self._held = obj
                            self._grasp_offset = np.array(
                                (obj.x_mm - x, obj.y_mm - y, obj.z_mm - z), dtype=float
                            )
                            break
                if self._held is not None:
                    self._cached_objects = None
                    obj = self._held
                    go = self._grasp_offset
                    obj.x_mm = x + float(go[0])
                    obj.y_mm = y + float(go[1])
                    bottom = z + float(go[2])
                    obj.z_mm = bottom if bottom > 0.0 else 0.0
                    if opening > obj.width_mm + 2.0:
                        obj.z_mm = 0.0
                        self._held = None
                    else:
                        self._q[5] = obj.width_mm / 40.0
                self.ticks += 1
                if self._held is not None and closing:
                    break
            self._check(lease)
            self._seq = 0  # A gripper job releases and reopens the interactive stream.

    def stop(self) -> None:
        with self._lock:
            self._revision += 1
            self._blocked = True
            self._lease = None

    def recover(self) -> None:
        with self._lock:
            DEFAULT_WORKSPACE.check_joints(self._q)
            DEFAULT_WORKSPACE.check_positions(self._xyz)
            self._blocked = False

    def snapshot(self, name: str = "sim_overview") -> bytes:
        if name not in {"sim_overview", "sim_wrist"}:
            raise ValueError("unknown camera")
        with self._lock:
            canvas = Image.new("RGB", (640, 480), "#dad7cf")
            draw = ImageDraw.Draw(canvas)
            for obj in self.objects.values():
                if name == "sim_wrist":
                    # Orthographic crop centred on the TCP.
                    x = 320 + 4 * (self._xyz[1] - obj.y_mm)
                    y = 240 + 4 * (self._xyz[0] - obj.x_mm)
                    size = 2 * obj.width_mm
                else:
                    try:
                        u, v = self.camera.project((obj.x_mm, obj.y_mm, obj.z_mm))
                    except SafetyError:
                        continue
                    x, y = 640 * u, 480 * v
                    size = 1.25 * obj.width_mm
                shape = draw.ellipse if obj.button or "puck" in obj.name else draw.rectangle
                shape((x - size, y - size, x + size, y + size), fill=obj.color, outline="#333333")
            data = BytesIO()
            canvas.save(data, "JPEG", quality=92)
            return data.getvalue()
