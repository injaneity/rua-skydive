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
    SafetyError,
    Trajectory,
    Vector,
    forward_kinematics,
)
from .base import BackendError, Lease, Observation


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
        camera: Camera | None = None,
        realtime: bool = False,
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

    @property
    def held_object(self) -> str | None:
        with self._lock:
            return self._held.name if self._held else None

    def observe(self) -> Observation:
        with self._lock:
            objects = {}
            for name, obj in self.objects.items():
                try:
                    objects[name] = self.camera.project([obj.x_mm, obj.y_mm, obj.z_mm])
                except SafetyError:
                    # A lifted object may leave the calibrated image.
                    continue
            load = self._held.mass_g * 0.00980665 if self._held else 0.0
            return Observation(
                self._revision, self._q.copy(), self._held is not None, load, objects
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
        x, y, z = self._xyz
        opening = self._q[5] * 40.0  # 60 mm maximum aperture.
        for obj in self.objects.values():
            distance = math.hypot(x - obj.x_mm, y - obj.y_mm)
            if obj.button:
                if distance <= obj.width_mm / 2 and z <= obj.height_mm:
                    if obj.name not in self._pressed:
                        self._pressed.add(obj.name)
                        obj.presses += 1
                else:
                    self._pressed.discard(obj.name)
            elif (
                not self._held
                and closing
                and distance <= 6
                and obj.z_mm < z < obj.z_mm + obj.height_mm
                and opening <= obj.width_mm < 60
                and obj.mass_g <= 180
            ):
                self._held = obj
                self._grasp_offset = np.array([obj.x_mm, obj.y_mm, obj.z_mm]) - self._xyz
        if self._held:
            obj = self._held
            x, y, bottom = self._xyz + self._grasp_offset
            obj.x_mm, obj.y_mm = float(x), float(y)
            obj.z_mm = max(0.0, float(bottom))
            if opening > obj.width_mm + 2:
                obj.z_mm = 0.0
                self._held = None
            else:
                self._q[5] = obj.width_mm / 40

    def target(self, lease: Lease, seq: int, joints: Vector, xyz: Vector) -> None:
        with self._lock:
            self._check(lease, seq)
            self._check_clearance(xyz)
            self._q = joints.copy()
            self._xyz = xyz.copy()
            self.ticks += 1
            self._contacts(False)

    def arrive(self, lease: Lease, xyz: Vector) -> None:
        with self._lock:
            self._check(lease)
            if np.linalg.norm(self._xyz - xyz) > 0.1:
                raise BackendError("simulated tool did not arrive")

    def hold(self, lease: Lease, seq: int) -> None:
        with self._lock:
            self._check(lease, seq)

    def finish(self, lease: Lease) -> None:
        with self._lock:
            self._check(lease)
            self._lease = None

    def gripper(self, lease: Lease, trajectory: Trajectory) -> None:
        closing = trajectory.joints[-1, 5] < trajectory.joints[0, 5]
        for q in trajectory.joints[1:]:
            if self.realtime:
                lease.cancelled.wait(DT)
            with self._lock:
                self._check(lease)
                if not closing and self._held:
                    self._check_clearance(self._xyz, release=True)
                self._q[5] = q[5]
                self._contacts(closing)
                self.ticks += 1
                if self._held and closing:
                    break  # The servo stalls against the rigid object.
        with self._lock:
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
