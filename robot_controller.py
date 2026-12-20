#!/usr/bin/env python3
"""Thread-safe, hardware-safe SO-101 servo controller with cancellation and auto-park."""

import glob
import math
import threading
import time
from typing import Any
import serial

BAUD = 1_000_000
SERVO_IDS = [1, 2, 3, 4, 5, 6]
JOINT_NAMES = {
    1: "shoulder_pan",
    2: "shoulder_lift",
    3: "elbow_flex",
    4: "wrist_flex",
    5: "wrist_roll",
    6: "gripper",
}
NAME_TO_ID = {v: k for k, v in JOINT_NAMES.items()}
NAME_TO_ID.update({str(k): k for k in SERVO_IDS})

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

ADDR_MIN_ANGLE_LIMIT = 9
ADDR_TORQUE_ENABLE = 40
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_TIME = 44
ADDR_GOAL_SPEED = 46
ADDR_PRESENT_POS = 56
ADDR_PRESENT_VOLT = 62
ADDR_PRESENT_TEMP = 63


def checksum(data: bytes) -> int:
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    body = bytes([servo_id, length, inst]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def u16_le(b: bytes, offset: int = 0) -> int:
    return b[offset] | (b[offset + 1] << 8)


def pack_u16(val: int) -> bytes:
    val = max(0, min(4095, int(round(val))))
    return bytes([val & 0xFF, (val >> 8) & 0xFF])


def find_so101_port(preferred: str = "/dev/cu.usbmodem5CF70272951") -> str | None:
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    if preferred in ports:
        return preferred
    return ports[0] if ports else None


class MotionCancelled(Exception):
    pass


class SO101Controller:
    def __init__(self, port: str | None = None):
        self.port = port or find_so101_port()
        self._lock = threading.RLock()
        self._ser: serial.Serial | None = None
        self.cancel_event = threading.Event()
        self.limits: dict[int, tuple[int, int]] = {}
        self.start_pos: dict[int, int] = {}
        self.torque_enabled = False
        self.is_lifted = False

    def connect(self) -> dict[str, Any]:
        with self._lock:
            if self._ser and self._ser.is_open:
                return self.state()
            self.port = find_so101_port(self.port or "/dev/cu.usbmodem5CF70272951")
            if not self.port:
                raise RuntimeError("No /dev/cu.usbmodem* robot port found. Is the SO-101 plugged in?")
            self._ser = serial.Serial(self.port, BAUD, timeout=0.02)
            time.sleep(0.05)
            self.limits = self._read_limits()
            self.start_pos = self._read_positions()
            self.torque_enabled = self._read_any_torque()
            return self.state()

    def close(self) -> None:
        with self._lock:
            if self._ser and self._ser.is_open:
                try:
                    if self.torque_enabled:
                        self.park(force=True)
                except Exception:
                    pass
                try:
                    self._ser.close()
                except Exception:
                    pass
            self._ser = None

    def _ensure_open(self) -> serial.Serial:
        if not self._ser or not self._ser.is_open:
            self.connect()
        assert self._ser is not None
        return self._ser

    def _read_response(self, ser: serial.Serial, timeout: float = 0.04) -> bytes | None:
        deadline = time.monotonic() + timeout
        buf = bytearray()
        while time.monotonic() < deadline:
            chunk = ser.read(ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)
                idx = buf.find(b"\xff\xff")
                if idx != -1 and len(buf) >= idx + 4:
                    pkt_len = buf[idx + 3]
                    total_len = idx + 4 + pkt_len
                    if len(buf) >= total_len:
                        pkt = bytes(buf[idx:total_len])
                        if checksum(pkt[2:-1]) == pkt[-1]:
                            return pkt
                        return None
        return None

    def _read_mem(self, sid: int, addr: int, length: int) -> bytes | None:
        ser = self._ensure_open()
        for _ in range(3):
            ser.reset_input_buffer()
            ser.write(build_packet(sid, INST_READ, bytes([addr, length])))
            resp = self._read_response(ser)
            if resp is not None and resp[2] == sid:
                params = resp[5:-1]
                if len(params) == length:
                    return params
        return None

    def _write_mem(self, sid: int, addr: int, data: bytes) -> bool:
        ser = self._ensure_open()
        for _ in range(3):
            ser.reset_input_buffer()
            ser.write(build_packet(sid, INST_WRITE, bytes([addr]) + data))
            resp = self._read_response(ser)
            if resp is not None and resp[2] == sid:
                return True
        return False

    def _write_pos_ex(self, sid: int, pos: int, speed: int = 1200, acc: int = 40) -> bool:
        payload = (
            bytes([max(0, min(254, int(acc)))])
            + pack_u16(pos)
            + pack_u16(0)
            + pack_u16(max(1, min(3400, int(speed))))
        )
        return self._write_mem(sid, ADDR_ACCELERATION, payload)

    def _read_limits(self) -> dict[int, tuple[int, int]]:
        out = {}
        for sid in SERVO_IDS:
            raw = self._read_mem(sid, ADDR_MIN_ANGLE_LIMIT, 4)
            if raw is None:
                raise RuntimeError(f"Failed to read EEPROM limits from servo {sid}")
            out[sid] = (u16_le(raw, 0), u16_le(raw, 2))
        return out

    def _read_positions(self) -> dict[int, int]:
        out = {}
        for sid in SERVO_IDS:
            raw = self._read_mem(sid, ADDR_PRESENT_POS, 2)
            if raw is None:
                raise RuntimeError(f"Failed to read position from servo {sid}")
            out[sid] = u16_le(raw, 0)
        return out

    def _read_any_torque(self) -> bool:
        for sid in SERVO_IDS:
            raw = self._read_mem(sid, ADDR_TORQUE_ENABLE, 1)
            if raw is None:
                raise RuntimeError(f"Cannot verify torque on servo {sid}")
            if raw[0]:
                return True
        return False

    def _read_min_voltage(self) -> float:
        volts = []
        for sid in SERVO_IDS:
            raw = self._read_mem(sid, ADDR_PRESENT_VOLT, 1)
            if raw is not None:
                volts.append(raw[0] / 10.0)
        return min(volts) if volts else 0.0

    def _check_voltage(self) -> None:
        v = self._read_min_voltage()
        if v < 4.2:
            time.sleep(0.02)
            v2 = self._read_min_voltage()
            if v2 < 4.2:
                raise RuntimeError(f"Low voltage ({v:.1f}V -> {v2:.1f}V) - stopping safely")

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

    def state(self) -> dict[str, Any]:
        with self._lock:
            if not self._ser or not self._ser.is_open:
                try:
                    self.connect()
                except Exception as e:
                    return {"connected": False, "error": str(e)}
            positions = self._read_positions()
            volts = {}
            temps = {}
            for sid in SERVO_IDS:
                v = self._read_mem(sid, ADDR_PRESENT_VOLT, 1)
                t = self._read_mem(sid, ADDR_PRESENT_TEMP, 1)
                volts[JOINT_NAMES[sid]] = round(v[0] / 10.0, 1) if v else None
                temps[JOINT_NAMES[sid]] = t[0] if t else None
            return {
                "connected": True,
                "port": self.port,
                "torque_enabled": self.torque_enabled,
                "is_lifted": self.is_lifted,
                "min_voltage": min((x for x in volts.values() if x is not None), default=0.0),
                "positions": {JOINT_NAMES[sid]: positions[sid] for sid in SERVO_IDS},
                "positions_by_id": {str(sid): positions[sid] for sid in SERVO_IDS},
                "limits": {JOINT_NAMES[sid]: list(self.limits[sid]) for sid in SERVO_IDS},
                "temps_c": temps,
            }

    def enable_torque(self) -> dict[str, Any]:
        with self._lock:
            self._check_cancel()
            self._ensure_open()
            self._check_voltage()
            if not self.torque_enabled:
                pos = self._read_positions()
                # Remember parked starting pose if not yet lifted
                if not self.is_lifted:
                    self.start_pos = dict(pos)
                for sid in SERVO_IDS:
                    self._check_cancel()
                    self._write_pos_ex(sid, pos[sid], speed=450, acc=20)
                time.sleep(0.03)
                self._check_cancel()
                for sid in SERVO_IDS:
                    self._write_mem(sid, ADDR_TORQUE_ENABLE, bytes([1]))
                self.torque_enabled = True
                time.sleep(0.08)
            return self.state()

    def move(
        self,
        pose: dict[Any, Any],
        duration: float = 0.8,
        margin: int = 40,
        rate_hz: float = 25.0,
        check_voltage: bool = True,
        allow_during_cancel: bool = False,
    ) -> dict[str, Any]:
        duration = max(0.05, min(6.0, float(duration)))
        with self._lock:
            self._ensure_open()
            if not allow_during_cancel:
                self._check_cancel()
            if not self.torque_enabled:
                self.enable_torque()

            cur = self._read_positions()
            target_partial = self._resolve_pose(pose, margin=margin)
            target = {sid: target_partial.get(sid, cur[sid]) for sid in SERVO_IDS}

            for sid in SERVO_IDS:
                if not allow_during_cancel:
                    self._check_cancel()
                self._write_mem(sid, ADDR_ACCELERATION, bytes([25]))
                self._write_mem(sid, ADDR_GOAL_TIME, pack_u16(0))
                self._write_mem(sid, ADDR_GOAL_SPEED, pack_u16(900))

            steps = max(1, int(round(duration * rate_hz)))
            dt = duration / steps
            t0 = time.monotonic()
            for i in range(1, steps + 1):
                if not allow_during_cancel:
                    self._check_cancel()
                alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
                for sid in target_partial:
                    if not allow_during_cancel:
                        self._check_cancel()
                    val = int(round(cur[sid] + (target[sid] - cur[sid]) * alpha))
                    self._write_mem(sid, ADDR_GOAL_POSITION, pack_u16(val))
                if check_voltage and i % 12 == 0:
                    self._check_voltage()
                sleep_s = (t0 + i * dt) - time.monotonic()
                if sleep_s > 0:
                    if allow_during_cancel:
                        time.sleep(sleep_s)
                    else:
                        if self.cancel_event.wait(sleep_s):
                            raise MotionCancelled("Motion cancelled by STOP")

            return self.state()

    def snap(self, pose: dict[Any, Any], speed: int = 3400, acc: int = 254, wait: float = 0.0) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            self._check_cancel()
            if not self.torque_enabled:
                self.enable_torque()
            resolved = self._resolve_pose(pose, margin=50)
            self._check_voltage()
            for sid, val in resolved.items():
                self._check_cancel()
                self._write_pos_ex(sid, val, speed=min(3400, max(50, int(speed))), acc=min(254, max(1, int(acc))))
            if wait > 0:
                if self.cancel_event.wait(min(3.0, float(wait))):
                    raise MotionCancelled("Motion cancelled by STOP")
            return self.state()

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

    def park(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if not self._ser or not self._ser.is_open:
                return {"connected": False, "torque_enabled": False}
            if self.torque_enabled:
                try:
                    pos = self._read_positions()
                    rest = self.start_pos or {1: 2047, 2: 960, 3: 3120, 4: 2800, 5: 2047, 6: 1410}
                    if pos[2] > 1450:
                        self.move(
                            {1: rest[1], 2: 1450, 3: 2700, 4: rest[4], 5: 2047, 6: rest[6]},
                            duration=1.1, margin=10, check_voltage=False, allow_during_cancel=True,
                        )
                    self.move(
                        rest, duration=1.3, margin=0, check_voltage=False, allow_during_cancel=True
                    )
                    time.sleep(0.2)
                finally:
                    for sid in SERVO_IDS:
                        self._write_mem(sid, ADDR_TORQUE_ENABLE, bytes([0]))
                    self.torque_enabled = False
                    self.is_lifted = False
            else:
                for sid in SERVO_IDS:
                    self._write_mem(sid, ADDR_TORQUE_ENABLE, bytes([0]))
                self.is_lifted = False
            self.torque_enabled = self._read_any_torque()
            return self.state()

    def stop_and_park(self) -> dict[str, Any]:
        self.cancel_event.set()
        return self.park(force=True)
