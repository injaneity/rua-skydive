"""Contract between the single runner and a synchronous, cancellable arm."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import Protocol

from ..kinematics import DEFAULT_WORKSPACE, Camera, Pixel, Trajectory, Vector, Workspace


class Preempted(RuntimeError):
    """A voice turn or a supervisor revoked this runner's lease."""


class BackendError(RuntimeError):
    """The arm could not confirm a requested operation."""


@dataclass(frozen=True)
class Lease:
    cell: int
    expected_revision: int
    cancelled: Event = field(default_factory=Event)
    workspace: Workspace = field(default=DEFAULT_WORKSPACE, kw_only=True)

    def checkpoint(self) -> None:
        if self.cancelled.is_set():
            raise Preempted(f"cell {self.cell} was preempted")


@dataclass(frozen=True)
class Observation:
    revision: int
    joints: Vector
    holding: bool
    load_n: float | None
    objects: dict[str, Pixel]
    people: dict[str, Pixel] = field(default_factory=dict)
    active_speaker: str | None = None


class Backend(Protocol):
    camera: Camera
    realtime: bool

    def observe(self) -> Observation: ...
    def start(self, lease: Lease) -> None: ...
    def target(self, lease: Lease, seq: int, joints: Vector, xyz: Vector) -> None: ...
    def arrive(self, lease: Lease, xyz: Vector) -> None: ...
    def hold(self, lease: Lease, seq: int) -> None: ...
    def finish(self, lease: Lease) -> None: ...
    def gripper(self, lease: Lease, trajectory: Trajectory) -> None: ...
    def stop(self) -> None: ...
    def recover(self) -> None: ...
    def snapshot(self, name: str) -> bytes: ...
