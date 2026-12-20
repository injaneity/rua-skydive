"""Real-time MuJoCo joint feedback for the SO-101 preset executor.

The motion lock is deliberately independent of the physics lock. A wave or park
can take seconds, but observers must be able to see it move and interrupt it.
"""
import math
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import mujoco as mj
import numpy as np

from robot_controller import JOINT_NAMES, NAME_TO_ID, SERVO_IDS, MotionCancelled
from . import assets

# The base joint's positive MJCF rotation is clockwise from above. The virtual
# servo convention mirrors the app (larger pan ticks turn the camera left).
ZERO = np.array([2047, 2047, 2047, 2047, 2047, 1411])
SCALE = np.array([-1, 1, 1, 1, 1, 1]) * (math.tau / 4096)
REST = np.array([2047, 1230, 2810, 2490, 2047, 1700])
BLOCKS = {"coral": (.263, -.098), "mint": (.227, .006), "blue": (.312, .086)}
STEP = .002

# Simulator-only calibration for the green block at its original location.
# Each row is [seconds, ticks for joints 1..6]. The gripper holds the block
# through frictional contacts, without attaching it or changing its position.
MINT_PICK = [
    [1.4, 2066, 1442, 2530, 2789, 2063, 1815],  # approach
    [.75, 2066, 1837, 2402, 2829, 2060, 1770],  # align
    [.75, 2066, 2029, 2379, 2757, 2060, 1770],  # lower
    [.55, 2066, 2029, 2379, 2757, 2060, 1528],  # squeeze
    [.70, 2066, 1770, 2430, 2821, 2060, 1528],  # clear table
    [.90, 2066, 1368, 2568, 2760, 2065, 1528],  # hold
]


def scene():
    assets.prepare()
    root = ET.parse(assets.MODEL).getroot()
    root.find("compiler").set("meshdir", assets.ROOT.as_posix())
    root.find("option").attrib.update(timestep=str(STEP), iterations="40")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size="0 0 .05")
    for color, (x, y) in BLOCKS.items():
        obj = ET.SubElement(world, "body", name=color, pos=f"{x} {y} .015")
        ET.SubElement(obj, "freejoint")
        ET.SubElement(obj, "geom", name=color, type="box", size=".015 .015 .015",
                      mass=".022", friction="2 .01 .001", condim="4", solref=".006 1")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if [model.joint(i).name for i in range(6)] != list(JOINT_NAMES.values()):
        raise ValueError("Unexpected arm joint order")
    return model


class SimController:
    """Independent virtual servos. Never constructs the serial controller."""

    fault = None  # This controller has no hardware bus.

    def __init__(self):
        self._lock = threading.RLock()
        self._physics = threading.Lock()
        self.cancel_event = threading.Event()
        self.model = scene()
        self.data = mj.MjData(self.model)
        ends = np.sort(self.model.jnt_range[:6] / SCALE[:, None] + ZERO[:, None], axis=1)
        self.limits = {sid: (math.ceil(lo), math.floor(hi))
                       for sid, (lo, hi) in zip(SERVO_IDS, ends)}
        # A 50 tick command margin puts the closed jaw at model angle zero.
        self.limits[6] = (1361, self.limits[6][1])
        self._closed = False
        self.start_pos = dict(zip(SERVO_IDS, REST.tolist()))
        self.reset()

    def reset(self):
        with self._lock, self._physics:
            self._ensure_open()
            self.is_lifted = self.torque_enabled = False
            self.cancel_event.clear()
            mj.mj_resetData(self.model, self.data)
            self.data.qpos[:6] = self.data.ctrl[:] = (REST - ZERO) * SCALE
            self._goal = self.data.ctrl.copy()
            self._speed = np.zeros(6)
            self._velocity = np.zeros(6)
            self._accel = np.zeros(6)
            mj.mj_forward(self.model, self.data)
            self._clock = time.monotonic()

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("Simulator closed")

    def close(self):
        self.cancel_event.set()
        with self._lock:
            self._closed = True

    def _advance(self):
        """Integrate elapsed time at 500 Hz. Discard long idle/suspend backlogs."""
        d = self.data
        now = time.monotonic()
        # Allow nonblocking snap() to finish even without a browser polling.
        if self._speed.any() and self.cancel_event.is_set():
            self._halt()
        self._clock = max(self._clock, now - (6. if self._speed.any() else .5))
        while self._clock + STEP <= now:
            self._clock += STEP
            # The unpowered arm rests in a virtual support. Only the blocks
            # continue to fall. Powered servos have gravity compensation.
            if not self.torque_enabled:
                d.qpos[:6] = d.ctrl
                d.qvel[:6] = 0
            if self._speed.any():
                self._velocity = np.minimum(self._speed, self._velocity + self._accel * STEP)
                limit = self._velocity * STEP
                d.ctrl[:] += np.clip(self._goal - d.ctrl, -limit, limit)
                if np.allclose(self._goal, d.ctrl, atol=1e-6):
                    self._speed.fill(0)
            d.qfrc_applied[:6] = d.qfrc_bias[:6]
            mj.mj_step(self.model, d)

    def _ticks(self):
        return np.rint(self.data.qpos[:6] / SCALE + ZERO).astype(int).tolist()

    def _read_positions(self):
        with self._physics:
            self._advance()
            return dict(zip(SERVO_IDS, self._ticks()))

    def state(self):
        with self._physics:
            self._ensure_open()
            self._advance()
            ticks = self._ticks()
            blocks = {name: (self.data.body(name).xpos * 1000).round(1).tolist() for name in BLOCKS}
            mint = self.data.body("mint")
            calibrated = (math.dist(mint.xpos, (*BLOCKS["mint"], .015)) < .002
                          and abs(mint.xquat[0]) > .999)
            return {
                "connected": True, "simulated": True, "port": "mujoco",
                "torque_enabled": self.torque_enabled, "is_lifted": self.is_lifted,
                "positions": dict(zip(JOINT_NAMES.values(), ticks)),
                "positions_by_id": dict(zip(map(str, SERVO_IDS), ticks)),
                "limits": {name: list(self.limits[i]) for i, name in JOINT_NAMES.items()},
                "min_voltage": None, "temps_c": dict.fromkeys(JOINT_NAMES.values()),
                "tool_mm": self._tool(), "blocks_mm": blocks,
                "mint_pick_path": MINT_PICK if calibrated else None,
            }

    def _tool(self):
        return (self.data.site("gripper_frame").xpos * 1000).round(1).tolist()

    def frame(self):
        with self._physics:
            self._advance()
            d = self.data
            # One world-space rigid transform per visible geometry. The wrist
            # board's local +Z is the optical axis and +X points up.
            return {
                "poses": np.column_stack((d.geom_xpos, d.geom_xmat)).round(6).tolist(),
                "ticks": self._ticks(), "tool": self._tool(),
                "torque": self.torque_enabled, "lifted": self.is_lifted,
            }

    def enable_torque(self):
        with self._lock:
            self._ensure_open()
            self._check_cancel()
            with self._physics:
                self._advance()
                self.torque_enabled = True
            return self.state()

    def _halt(self):
        self._speed.fill(0)
        self.data.ctrl[:] = self._goal[:] = self.data.qpos[:6]

    def _wait(self, seconds):
        if self.cancel_event.wait(seconds):
            with self._physics:
                self._halt()
            raise MotionCancelled("Motion cancelled by STOP")

    def move(self, pose, duration=.8, margin=40, *, allow_during_cancel=False):
        duration = max(.05, min(6., float(duration)))
        with self._lock:
            self._ensure_open()
            goals = self._resolve_pose(pose, margin)
            if not self.torque_enabled:
                self.enable_torque()
            if not allow_during_cancel:
                self._check_cancel()
            with self._physics:
                self._advance()
                self._speed.fill(0)
                start = self.data.ctrl.copy()
            target = start.copy()
            for sid, value in goals.items():
                target[sid-1] = (value - ZERO[sid-1]) * SCALE[sid-1]
            t0 = time.monotonic()
            while True:
                phase = min(1., (time.monotonic() - t0) / duration)
                with self._physics:
                    self._advance()
                    self.data.ctrl[:] = start + (target - start) * (.5 - .5 * math.cos(math.pi * phase))
                if phase >= 1:
                    break
                delay = min(.008, duration * (1 - phase))
                if allow_during_cancel:
                    time.sleep(delay)
                else:
                    self._wait(delay)
            return self.state()

    def snap(self, pose, speed=3400, acc=254, wait=0.):
        with self._lock:
            goals = self._resolve_pose(pose, margin=50)
            self.enable_torque()
            with self._physics:
                self._advance()
                self._goal[:] = self.data.ctrl
                self._velocity.fill(0)
                for sid, value in goals.items():
                    j = sid - 1
                    self._goal[j] = (value - ZERO[j]) * SCALE[j]
                    self._speed[j] = min(3400, max(50, int(speed))) * abs(SCALE[j])
                    self._accel[j] = min(254, max(1, int(acc))) * 100 * abs(SCALE[j])
            deadline = time.monotonic() + min(3., float(wait))
            while (remaining := deadline - time.monotonic()) > 0:
                self._wait(min(.02, remaining))
                with self._physics:
                    self._advance()
            return self.state()

    def park(self, force=False):
        with self._lock:
            if self.torque_enabled:
                with self._physics:
                    self._halt()
                if self._read_positions()[2] > 1450:
                    self.move({1: 2047, 2: 1450, 3: 2700, 4: 2450, 5: 2047},
                              1.1, allow_during_cancel=True)
                self.move(self.start_pos, 1.3, margin=0, allow_during_cancel=True)
                with self._physics:
                    self._advance()
                    self.torque_enabled = self.is_lifted = False
                    self.data.qpos[:6] = self.data.ctrl
                    self.data.qvel[:6] = 0
                    mj.mj_forward(self.model, self.data)
            return self.state()

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise MotionCancelled("Motion cancelled by STOP")

    def _resolve_pose(self, pose: dict[Any, Any], margin: int = 40) -> dict[int, int]:
        resolved: dict[int, int] = {}
        for k, v in pose.items():
            sid = k if isinstance(k, int) else NAME_TO_ID.get(str(k))
            if sid not in SERVO_IDS:
                raise ValueError(f"Unknown joint '{k}'. Valid: {list(JOINT_NAMES.values())} or 1..6")
            lo, hi = self.limits[sid]
            eff_lo = min(lo + margin, (lo + hi) // 2)
            eff_hi = max(hi - margin, (lo + hi) // 2)
            resolved[sid] = max(eff_lo, min(eff_hi, int(round(float(v)))))
        return resolved

    def lift(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            self._check_cancel()
            self.enable_torque()
            pos = self._read_positions()
            if pos[2] < 1400:
                self.move({1: 2047, 2: 1450, 3: 2700, 4: 2450, 5: 2047}, duration=1.2)
            self.move({1: 2047, 2: 1860, 3: 2120, 4: 2047, 5: 2047, 6: 1850}, duration=1.1)
            self.is_lifted = True
            return self.state()

    def gripper(self, open_frac: float, duration: float = 0.4) -> dict[str, Any]:
        open_frac = max(0.0, min(1.0, float(open_frac)))
        with self._lock:
            self._ensure_open()
            lo, hi = self.limits[6]
            target = int(round((lo + 50) + open_frac * ((hi - 50) - (lo + 50))))
            return self.move({6: target}, duration=duration)

    def look(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, duration: float = 0.6) -> dict[str, Any]:
        """Aim wrist camera: pan_deg (-70..70), tilt_deg (-60..60, positive = look up)."""
        pan_deg = max(-70.0, min(70.0, float(pan_deg)))
        tilt_deg = max(-60.0, min(60.0, float(tilt_deg)))
        ticks_per_deg = 4096.0 / 360.0
        pan = int(round(2047 + pan_deg * ticks_per_deg))
        wrist = int(round(2047 - tilt_deg * ticks_per_deg))
        return self.move({1: pan, 4: wrist}, duration=duration)

    def wave(self, cycles: int = 2) -> dict[str, Any]:
        cycles = max(1, min(6, int(cycles)))
        with self._lock:
            if not self.is_lifted:
                self.lift()
            for _ in range(cycles):
                self.move({1: 2280, 4: 1720, 5: 2350, 6: 2200}, duration=0.55)
                self.move({1: 1810, 4: 2350, 5: 1750, 6: 1650}, duration=0.55)
            return self.move({1: 2047, 4: 2047, 5: 2047, 6: 1850}, duration=0.5)

    def stop_and_park(self) -> dict[str, Any]:
        self.cancel_event.set()
        return self.park(force=True)
