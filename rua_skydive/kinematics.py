"""SO-101 soft-gripper kinematics. Units are mm, radians and seconds.

Joint origins, fixed RPY rotations and travel come from Hebbian's
robot-soft-gripper-camera.urdf. q[5] opens the moving jaw. The TCP is the
nominal closed-finger midpoint fixed to the wrist, as in the RUA profile.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

try:
    from . import _fast_kinematics as _ck
except ImportError:  # pragma: no cover - pure-Python fallback
    _ck = None

Vector = NDArray[np.float64]
Pixel = tuple[float, float]
HZ = 100
DT = 1 / HZ
Z_FLOOR = 8.0
MAX_SPEED = 200.0
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Restrict the jaw to the configured closed/open positions within its URDF limits.
LOWER = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385, 0.0])
UPPER = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121, 1.5])
HOME = np.array([0.0, -0.55, 0.65, 0.75, 0.0, 1.5])


class SafetyError(ValueError):
    """A motion or a calibration is outside the validated envelope."""


def _vector(value: ArrayLike, n: int) -> Vector:
    array = np.asarray(value, dtype=float)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise SafetyError(f"expected {n} finite values")
    return array


def pixel(uv: Sequence[float]) -> Pixel:
    if isinstance(uv, tuple) and len(uv) == 2:
        u, v = uv[0], uv[1]
        if (
            type(u) in (int, float)
            and type(v) in (int, float)
            and 0.0 <= u <= 1.0
            and 0.0 <= v <= 1.0
        ):
            return float(u), float(v)
    point = _vector(uv, 2)
    if np.any((point < 0) | (point > 1)):
        raise SafetyError("expected normalized image coordinates")
    return float(point[0]), float(point[1])


@dataclass(frozen=True)
class Camera:
    """Normalized image to tabletop homography, optionally with depth calibration.

    Intrinsics are in normalized image units. Depth is optical Z in mm.
    camera_to_world is a rigid transform in mm from optical right/down/forward.
    """

    homography: ArrayLike = ((0, -110, 265), (-250, 0, 125), (0, 0, 1))
    intrinsics: ArrayLike | None = None
    camera_to_world: ArrayLike | None = None

    @classmethod
    def from_table_points(cls, pixels: ArrayLike, xy_mm: ArrayLike) -> Camera:
        """Fit a homography to four or more measured, non-collinear landmarks."""
        uv = np.asarray(pixels, dtype=float)
        xy = np.asarray(xy_mm, dtype=float)
        if (
            uv.ndim != 2
            or uv.shape[1] != 2
            or xy.shape != uv.shape
            or len(uv) < 4
            or not np.isfinite(xy).all()
        ):
            raise SafetyError("expected matching N by 2 arrays of at least four landmarks")
        rows = []
        for point, (x, y) in zip(uv, xy, strict=True):
            u, v = pixel(point)
            rows.extend(([u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]))
        h, _, rank, _ = np.linalg.lstsq(rows, xy.ravel(), rcond=None)
        if rank < 8:
            raise SafetyError("degenerate landmark configuration")
        return cls(np.append(h, 1).reshape(3, 3))

    def __post_init__(self) -> None:
        for name, n in (("homography", 3), ("intrinsics", 3), ("camera_to_world", 4)):
            value = getattr(self, name)
            if value is None and name != "homography":
                continue
            matrix = np.array(value, dtype=float)
            if (
                matrix.shape != (n, n)
                or not np.isfinite(matrix).all()
                or np.linalg.cond(matrix) > 1e10
            ):
                raise SafetyError(f"invalid {name}")
            if n == 4:
                rotation = matrix[:3, :3]
                if (
                    not np.allclose(matrix[3], [0, 0, 0, 1])
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                    or np.linalg.det(rotation) < 0
                ):
                    raise SafetyError("camera transform must be rigid")
            matrix.setflags(write=False)
            object.__setattr__(self, name, matrix)
        h = np.asarray(self.homography, dtype=float)
        h_inv = np.linalg.inv(h)
        h_inv.setflags(write=False)
        object.__setattr__(self, "_h_flat", tuple(float(x) for x in h.ravel()))
        object.__setattr__(self, "_h_inv_flat", tuple(float(x) for x in h_inv.ravel()))
        if self.intrinsics is not None:
            k_inv = np.linalg.inv(np.asarray(self.intrinsics, dtype=float))
            k_inv.setflags(write=False)
            object.__setattr__(self, "_k_inv", k_inv)
        else:
            object.__setattr__(self, "_k_inv", None)

    def unproject(
        self, uv: Pixel, z_mm: float = Z_FLOOR, *, depth_mm: float | None = None
    ) -> Vector:
        u, v = pixel(uv)
        if depth_mm is not None:
            if self.intrinsics is None or self.camera_to_world is None:
                raise SafetyError("depth requires intrinsics and extrinsics")
            if not math.isfinite(depth_mm) or depth_mm <= 0:
                raise SafetyError("depth must be positive")
            ray = self._k_inv @ np.array((u, v, 1.0), dtype=float)
            if ray[2] <= 1e-10:
                raise SafetyError("invalid depth ray")
            camera_point = ray * (depth_mm / ray[2])
            return _vector((self.camera_to_world @ np.append(camera_point, 1))[:3], 3)
        if not math.isfinite(z_mm):
            raise SafetyError("expected 3 finite values")
        h0, h1, h2, h3, h4, h5, h6, h7, h8 = self._h_flat
        w = h6 * u + h7 * v + h8
        if abs(w) < 1e-10:
            raise SafetyError("point on projection horizon")
        inv_w = 1.0 / w
        return np.array(
            ((h0 * u + h1 * v + h2) * inv_w, (h3 * u + h4 * v + h5) * inv_w, float(z_mm)),
            dtype=float,
        )

    def project(self, xyz_mm: ArrayLike) -> Pixel:
        if isinstance(xyz_mm, (tuple, list)) and len(xyz_mm) == 3:
            x, y, z = xyz_mm[0], xyz_mm[1], xyz_mm[2]
            if (
                type(x) in (int, float)
                and type(y) in (int, float)
                and type(z) in (int, float)
                and math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(z)
            ):
                x, y = float(x), float(y)
            else:
                vec = _vector(xyz_mm, 3)
                x, y = float(vec[0]), float(vec[1])
        else:
            vec = _vector(xyz_mm, 3)
            x, y = float(vec[0]), float(vec[1])
        i0, i1, i2, i3, i4, i5, i6, i7, i8 = self._h_inv_flat
        w = i6 * x + i7 * y + i8
        if abs(w) < 1e-10:
            raise SafetyError("point on projection horizon")
        inv_w = 1.0 / w
        u = (i0 * x + i1 * y + i2) * inv_w
        v = (i3 * x + i4 * y + i5) * inv_w
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise SafetyError("expected normalized image coordinates")
        return u, v


def _rpy(roll: float, pitch: float, yaw: float) -> Vector:
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


_ORIGINS = np.array(
    [
        [38.8353, -0.00000897657, 62.4],
        [-30.3992, -18.2778, -54.2],
        [-112.57, -28.0, 0],
        [-134.9, 5.2, 0],
        [0, -61.1, 18.1],
    ]
)
_FIXED = (
    _rpy(3.14159, 0, -3.14159),
    _rpy(-1.5708, -1.5708, 0),
    _rpy(0, 0, 1.5708),
    _rpy(0, 0, -1.5708),
    _rpy(1.5708, 0.0486795, 3.14159),
)
_TCP = np.array([-0.777061, 0.848136, -106.683131])
_TOOL_ROTATION = _rpy(0, 3.14159, 0)
for _constant in (LOWER, UPPER, HOME, _ORIGINS, *_FIXED, _TCP, _TOOL_ROTATION):
    _constant.setflags(write=False)


@dataclass(frozen=True, slots=True)
class Pose:
    position: Vector
    rotation: Vector
    jaw_rad: float


def _chain(q: Vector) -> tuple[Pose, Vector, Vector]:
    """Spatial joint origins and axes also give the exact geometric Jacobian."""
    rotation = np.eye(3)
    position = np.zeros(3)
    origins = np.empty((5, 3))
    axes = np.empty((5, 3))
    for i, fixed in enumerate(_FIXED):
        position = position + rotation @ _ORIGINS[i]
        rotation = rotation @ fixed
        origins[i] = position
        axes[i] = rotation[:, 2]
        c, s = math.cos(q[i]), math.sin(q[i])
        rotation = rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pose = Pose(position + rotation @ _TCP, rotation @ _TOOL_ROTATION, float(q[5]))
    return pose, origins, axes


def forward_pose(joints: ArrayLike) -> Pose:
    if _ck is not None:
        try:
            pos, rot, jaw = _ck.forward_pose(joints)
            return Pose(pos, rot, jaw)
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
    return _chain(_vector(joints, 6))[0]


def forward_kinematics(joints: ArrayLike) -> Vector:
    if _ck is not None:
        try:
            return _ck.forward_kinematics(joints)
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
    return forward_pose(joints).position


def _positions(q: Vector) -> Vector:
    """Evaluate an entire sampled curve without a Python loop over time."""
    n = len(q)
    rotations = np.broadcast_to(np.eye(3), (n, 3, 3))
    positions = np.zeros((n, 3))
    rz = np.zeros((n, 3, 3))
    rz[:, 2, 2] = 1
    for i, fixed in enumerate(_FIXED):
        positions += rotations @ _ORIGINS[i]
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        rz[:, 0, 0] = rz[:, 1, 1] = c
        rz[:, 1, 0], rz[:, 0, 1] = s, -s
        rotations = rotations @ fixed @ rz
    return positions + rotations @ _TCP


@dataclass(frozen=True)
class Workspace:
    z_floor: float = Z_FLOOR
    reach_mm: float = 425.0
    max_speed: float = MAX_SPEED
    max_acceleration: float = 800.0
    joint_speed: float = 1.25
    joint_acceleration: float = 4.0

    def __post_init__(self) -> None:
        bounds = (
            self.z_floor,
            self.reach_mm,
            self.max_speed,
            self.max_acceleration,
            self.joint_speed,
            self.joint_acceleration,
        )
        if not all(math.isfinite(x) and x > 0 for x in bounds):
            raise SafetyError("invalid workspace bounds")
        if self.z_floor < Z_FLOOR or self.max_speed > MAX_SPEED or self.reach_mm > 425:
            raise SafetyError("cannot relax the hard workspace bounds")
        if self.joint_speed > 1.25 or self.joint_acceleration > 4 or self.max_acceleration > 800:
            raise SafetyError("cannot relax the hard rate limits")

    def clamp(self, target: ArrayLike) -> Vector:
        position = _vector(target, 3).copy()
        position[2] = max(position[2], self.z_floor)
        self.check_positions(position)
        return position

    def check_positions(self, positions: ArrayLike) -> None:
        if isinstance(positions, np.ndarray) and positions.ndim == 1 and positions.shape[0] == 3:
            x, y, z = float(positions[0]), float(positions[1]), float(positions[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise SafetyError("invalid tool position")
            if z < self.z_floor:
                raise SafetyError("tool below table clearance")
            if x * x + y * y + z * z > self.reach_mm * self.reach_mm:
                raise SafetyError("outside reach sphere")
            return
        p = np.atleast_2d(np.asarray(positions, dtype=float))
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
            raise SafetyError("invalid tool position")
        if np.any(p[:, 2] < self.z_floor):
            raise SafetyError("tool below table clearance")
        if np.any(np.linalg.norm(p, axis=1) > self.reach_mm):
            raise SafetyError("outside reach sphere")

    def check_joints(self, joints: ArrayLike) -> None:
        if isinstance(joints, np.ndarray) and joints.ndim == 1 and joints.shape[0] == 6:
            q0, q1, q2, q3, q4, q5 = (
                float(joints[0]),
                float(joints[1]),
                float(joints[2]),
                float(joints[3]),
                float(joints[4]),
                float(joints[5]),
            )
            if not (
                -1.91986 <= q0 <= 1.91986
                and -1.74533 <= q1 <= 1.74533
                and -1.69 <= q2 <= 1.69
                and -1.65806 <= q3 <= 1.65806
                and -2.74385 <= q4 <= 2.84121
                and 0.0 <= q5 <= 1.5
            ):
                raise SafetyError("joint travel exceeded")
            return
        q = np.atleast_2d(np.asarray(joints, dtype=float))
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
            raise SafetyError("invalid joint vector")
        if np.any((q < LOWER) | (q > UPPER)):
            raise SafetyError("joint travel exceeded")


DEFAULT_WORKSPACE = Workspace()


def inverse_kinematics(
    target_mm: ArrayLike,
    seed: ArrayLike = HOME,
    *,
    workspace: Workspace = DEFAULT_WORKSPACE,
    tolerance_mm: float = 0.08,
    max_iterations: int = 100,
    checkpoint: Callable[[], None] | None = None,
) -> Vector:
    """Damped least squares with joint projection and bounded multi-start.

    Solve TCP position with the wrist roll and jaw retained. A small upward
    margin ensures convergence at a clamped floor never authorizes penetration.
    """
    if _ck is not None:
        try:
            return _ck.inverse_kinematics(
                target_mm,
                seed,
                workspace.z_floor,
                workspace.reach_mm,
                tolerance_mm,
                max_iterations,
                checkpoint,
            )
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
    goal = workspace.clamp(target_mm)
    if not math.isfinite(tolerance_mm) or not 0 < tolerance_mm <= 1:
        raise SafetyError("invalid IK tolerance")
    goal[2] = max(goal[2], workspace.z_floor + tolerance_mm)
    start = _vector(seed, 6)
    workspace.check_joints(start)
    yaw = -math.atan2(goal[1], goal[0] - _ORIGINS[0, 0])
    best = math.inf
    # The same sagittal plane can be reached with the arm folded back
    # past the pan axis. Try that branch only if the near-seed solve fails.
    reverse = yaw - math.copysign(math.pi, yaw)
    for guess in (
        start,
        [yaw, -0.8, 0.7, 1.1, *start[4:]],
        [yaw, 0.2, -0.8, 1.0, *start[4:]],
        [reverse, 0.8, 1.25, 1.35, *start[4:]],
        [reverse, -1.4, -0.7, -0.9, *start[4:]],
        [yaw, -1.4, -0.7, -0.9, *start[4:]],
        [yaw, 1.3, 0.4, 0.3, *start[4:]],
    ):
        q = np.clip(guess, LOWER, UPPER)
        for _ in range(max_iterations):
            if checkpoint is not None:
                checkpoint()
            pose, origins, axes = _chain(q)
            error = goal - pose.position
            distance = float(np.linalg.norm(error))
            best = min(best, distance)
            if distance <= tolerance_mm:
                workspace.check_positions(pose.position)
                return q
            jac = np.cross(axes[:4], pose.position - origins[:4]).T
            # Units are mm/rad. More damping far from the target limits
            # singularity amplification without hurting convergence near it.
            damping = min(18.0, 1.0 + distance * 0.09)
            # Remove saturated joints that can only increase the residual
            # when projected. Re-solve with the remaining free columns.
            for _axis in range(5):
                delta = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(3), error)
                blocked = ((q[:4] <= LOWER[:4]) & (delta < 0)) | (
                    (q[:4] >= UPPER[:4]) & (delta > 0)
                )
                if not blocked.any():
                    break
                jac[:, blocked] = 0
            step = delta * min(1.0, 0.24 / max(float(np.max(np.abs(delta))), 1e-12))
            new = np.clip(q[:4] + step, LOWER[:4], UPPER[:4])
            if np.max(np.abs(new - q[:4])) < 1e-10:
                break
            q[:4] = new
    raise SafetyError(f"IK did not converge (closest error {best:.3f} mm)")


@dataclass(frozen=True, slots=True)
class Trajectory:
    """Includes the initial sample. All samples are separated by exactly DT."""

    joints: Vector
    positions: Vector
    speeds: Vector

    @property
    def duration(self) -> float:
        return (len(self.joints) - 1) * DT


def _rates(q: Vector, p: Vector) -> tuple[Vector, tuple[float, float, float, float]]:
    dq = np.diff(q, axis=0) * HZ
    dp = np.diff(p, axis=0) * HZ
    # Include the zero-velocity intervals before and after each segment.
    ddq = np.diff(dq, axis=0, prepend=np.zeros((1, 6)), append=np.zeros((1, 6))) * HZ
    ddp = np.diff(dp, axis=0, prepend=np.zeros((1, 3)), append=np.zeros((1, 3))) * HZ
    speeds = np.linalg.norm(dp, axis=1)
    return np.r_[0.0, speeds], (
        float(np.max(np.abs(dq))),
        float(np.max(np.abs(ddq))),
        float(np.max(speeds)),
        float(np.max(np.linalg.norm(ddp, axis=1))),
    )


def verify_trajectory(joints: ArrayLike, workspace: Workspace = DEFAULT_WORKSPACE) -> Trajectory:
    """Recompute TCP and finite differences from the actual 100 Hz setpoints."""
    if _ck is not None:
        try:
            q, positions, speeds = _ck.verify_trajectory(
                joints,
                workspace.z_floor,
                workspace.reach_mm,
                workspace.max_speed,
                workspace.max_acceleration,
                workspace.joint_speed,
                workspace.joint_acceleration,
            )
            return Trajectory(q, positions, speeds)
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
    q = np.array(joints, dtype=float, copy=True)
    if q.ndim != 2 or len(q) < 2:
        raise SafetyError("expected at least two samples")
    workspace.check_joints(q)
    positions = _positions(q)
    workspace.check_positions(positions)
    speeds, rates = _rates(q, positions)
    limits = (
        workspace.joint_speed,
        workspace.joint_acceleration,
        workspace.max_speed,
        workspace.max_acceleration,
    )
    for rate, limit, label in zip(
        rates,
        limits,
        ("joint velocity", "joint acceleration", "TCP speed", "TCP acceleration"),
        strict=True,
    ):
        if rate > limit:
            raise SafetyError(f"{label} exceeds limit")
    for array in (q, positions, speeds):
        array.setflags(write=False)
    return Trajectory(q, positions, speeds)


def minimum_jerk(
    start: ArrayLike,
    goal: ArrayLike,
    workspace: Workspace = DEFAULT_WORKSPACE,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> Trajectory:
    """Time-scale the endpoint-flat quintic to satisfy both sets of limits."""
    if _ck is not None:
        try:
            q, positions, speeds = _ck.minimum_jerk(
                start,
                goal,
                workspace.z_floor,
                workspace.reach_mm,
                workspace.max_speed,
                workspace.max_acceleration,
                workspace.joint_speed,
                workspace.joint_acceleration,
                checkpoint,
            )
            return Trajectory(q, positions, speeds)
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
    a, b = _vector(start, 6), _vector(goal, 6)
    workspace.check_joints([a, b])
    delta = b - a
    excursion = float(np.max(np.abs(delta)))
    # Exact peak derivatives of 10s^3 - 15s^4 + 6s^5 on the unit interval.
    seconds = max(
        0.02,
        1.875 * excursion / workspace.joint_speed,
        math.sqrt((10 / math.sqrt(3)) * excursion / workspace.joint_acceleration),
    )
    for _ in range(8):
        if checkpoint is not None:
            checkpoint()
        if seconds > 60:
            raise SafetyError("segment exceeds motion budget")
        ticks = math.ceil(seconds * HZ)
        t = np.linspace(0, 1, ticks + 1)[:, None]
        q = a + (t**3 * (10 + t * (-15 + 6 * t))) * delta
        q[0], q[-1] = a, b
        p = _positions(q)
        workspace.check_positions(p)
        _, (v, acc, speed, accel) = _rates(q, p)
        scale = max(
            v / workspace.joint_speed,
            math.sqrt(acc / workspace.joint_acceleration),
            speed / workspace.max_speed,
            math.sqrt(accel / workspace.max_acceleration),
        )
        if scale <= 1:
            return verify_trajectory(q, workspace)
        seconds = ticks * DT * scale * 1.01
    raise SafetyError("unable to time-scale motion")
