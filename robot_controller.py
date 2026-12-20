import glob
import math
import os
import threading
import time

import serial

try:
    from termios import error as TerminalError
except ImportError:
    TerminalError = OSError

BAUD = 1_000_000
TICKS_PER_DEG = 4096 / 360
RIGHT_SIGN = int(os.environ.get("SO101_RIGHT_SIGN", "1"))
UP_SIGN = int(os.environ.get("SO101_UP_SIGN", "-1"))
LEVEL_ROLL = int(os.environ.get("SO101_LEVEL_ROLL", "2079"))
if RIGHT_SIGN not in (-1, 1) or UP_SIGN not in (-1, 1) or not 0 <= LEVEL_ROLL <= 4095:
    raise ValueError("Invalid SO101 camera calibration")
AIM_AXES = {"turnRight": (1, RIGHT_SIGN), "turnLeft": (1, -RIGHT_SIGN),
            "lookUp": (4, UP_SIGN), "lookDown": (4, -UP_SIGN)}
SERVO_IDS = range(1, 7)
JOINT_NAMES = dict(zip(SERVO_IDS, ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")))
NAME_TO_ID = {name: sid for sid, name in JOINT_NAMES.items()}
NAME_TO_ID.update({str(sid): sid for sid in SERVO_IDS})
INST_PING, INST_READ, INST_WRITE = 1, 2, 3
INST_SYNC_WRITE, BROADCAST = 0x83, 0xFE
LIMITS, TORQUE, ACCEL, GOAL, GOAL_TIME = 9, 40, 41, 42, 44
POSITION, VOLTAGE, TEMPERATURE = 56, 62, 63
MIN_VOLTAGE = 4.2
FAST_VOLTAGE = 4.8


class MotionCancelled(Exception):
    pass


class ArmUnplugged(OSError):
    pass


def find_so101_port():
    if port := os.getenv("SO101_PORT"):
        return port
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    if not ports:
        raise ArmUnplugged('Arm unplugged')
    if len(ports) != 1:
        raise RuntimeError("Expected one SO-101 serial port. Set SO101_PORT explicitly.")
    return ports[0]


def build_packet(sid, instruction, params=b""):
    body = bytes([sid, len(params) + 2, instruction]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 255])


def read_response(port, timeout=0.04):
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        buf.extend(port.read(port.in_waiting or 1))
        start = buf.find(b"\xff\xff")
        if start < 0 or len(buf) < start + 4:
            continue
        end = start + 4 + buf[start + 3]
        if len(buf) >= end:
            packet = bytes(buf[start:end])
            if len(packet) >= 6 and sum(packet[2:]) & 255 == 255:
                return packet
            break
    return None


def u16_le(data, offset=0):
    return int.from_bytes(data[offset:offset + 2], "little")


def pack_u16(value):
    return max(0, min(4095, round(value))).to_bytes(2, "little")


def goal_bytes(position, speed, acc):
    if not 1 <= speed <= 4095 or not 1 <= acc <= 254:
        raise ValueError('Expected explicit servo speed and acceleration')
    return bytes([acc]) + pack_u16(position) + b'\0\0' + pack_u16(speed)


def sync_packet(positions, speed=1800, acc=60):
    data = b''.join(bytes([sid]) + goal_bytes(positions[sid], speed, acc) for sid in SERVO_IDS)
    return build_packet(BROADCAST, INST_SYNC_WRITE, bytes([ACCEL, 7]) + data)


class SO101Controller:
    def __init__(self, port=None):
        self.port = port
        self._ser = None
        self._lock = threading.Lock()
        self._tx = threading.Lock()
        self._ticket = threading.Event()
        self.limits = {}
        self.start_pos = None
        self.torque_enabled = None
        self.fault = None
        self._voltage = None

    def cancel(self, ticket):
        with self._tx:
            ticket.set()

    def _check_cancel(self):
        if self._ticket.is_set():
            raise MotionCancelled("Cell expired")

    def _exchange(self, sid, addr, data, length=0):
        instruction = INST_READ if length else INST_WRITE
        packet = build_packet(sid, instruction, bytes([addr]) + data)
        for _ in range(3):
            self._ser.reset_input_buffer()
            with self._tx:
                if not length and not (addr == TORQUE and data == b"\0"):
                    self._check_cancel()
                if self._ser.write(packet) != len(packet):
                    raise OSError("Short serial write")
            reply = read_response(self._ser)
            if reply and reply[2] == sid and len(reply) == length + 6:
                if reply[4] == 1:
                    time.sleep(0.015)
                    continue
                if reply[4]:
                    raise OSError(f"Servo {sid} error {reply[4]} at register {addr}")
                return reply[5:-1]
        raise OSError(f"Servo {sid} did not acknowledge register {addr}")

    def _read(self, sid, addr, length=1):
        return int.from_bytes(self._exchange(sid, addr, bytes([length]), length), "little")

    def _positions(self):
        positions = {sid: self._read(sid, POSITION, 2) for sid in SERVO_IDS}
        if max(positions.values()) > 4095:
            raise OSError("Invalid position")
        return positions

    def _torque(self):
        values = [self._read(sid, TORQUE) for sid in SERVO_IDS]
        if len(set(values)) != 1 or values[0] not in (0, 1):
            raise OSError("Inconsistent torque readback")
        return bool(values[0])

    def _check_voltage(self):
        minimum = min(self._read(sid, VOLTAGE) for sid in SERVO_IDS) / 10
        if minimum < MIN_VOLTAGE:
            time.sleep(0.02)
            minimum = min(self._read(sid, VOLTAGE) for sid in SERVO_IDS) / 10
        if minimum < MIN_VOLTAGE:
            raise OSError(f"Low voltage: {minimum:.1f} V")
        self._voltage = minimum
        return minimum

    def _open(self):
        if self._ser and self._ser.is_open:
            return
        self.port = self.port or find_so101_port()
        if self._missing():
            raise ArmUnplugged('Arm unplugged')
        self._ser = serial.Serial(self.port, BAUD, timeout=0.02, write_timeout=0.2, exclusive=True)
        time.sleep(0.05)
        self.limits = {}
        for sid in SERVO_IDS:
            raw = self._exchange(sid, LIMITS, b"\4", 4)
            low, high = u16_le(raw), u16_le(raw, 2)
            if not 0 <= low < high <= 4095:
                raise OSError(f"Invalid limits on servo {sid}")
            self.limits[sid] = low, high
        self.torque_enabled = self._torque()
        if self.torque_enabled:
            raise OSError("Unexpected powered arm at connection")

    def _check_power(self):
        if self._torque() != self.torque_enabled:
            raise OSError("Unexpected torque change")
        return self._check_voltage()

    def _snapshot(self):
        positions = self._positions()
        voltage = self._check_power()
        return {
            "connected": True, "port": self.port, "torque_enabled": self.torque_enabled,
            "is_lifted": positions[2] >= 1400, "min_voltage": voltage,
            "positions": {JOINT_NAMES[sid]: positions[sid] for sid in SERVO_IDS},
            "positions_by_id": {str(sid): positions[sid] for sid in SERVO_IDS},
            "limits": {JOINT_NAMES[sid]: self.limits[sid] for sid in SERVO_IDS},
            "temps_c": {JOINT_NAMES[sid]: self._read(sid, TEMPERATURE) for sid in SERVO_IDS},
        }

    def _release(self):
        self.torque_enabled = None
        for sid in SERVO_IDS:
            try:
                self._exchange(sid, TORQUE, b"\0")
            except Exception:
                continue
        self.torque_enabled = self._torque()
        if self.torque_enabled:
            raise OSError("Torque still enabled")

    def _disconnect(self):
        if self._ser:
            port, self._ser = self._ser, None
            port.close()

    def _missing(self):
        return bool(self.port and self.port.startswith(('/dev/cu.usbmodem', '/dev/tty.usbmodem')) and not os.path.exists(self.port))

    def _bus_error(self, error):
        if not self.fault and not self.torque_enabled and not self.start_pos and (isinstance(error, ArmUnplugged) or self._missing()):
            try:
                self._disconnect()
            except (OSError, TerminalError):
                pass
            self.torque_enabled = None
            return {'connected': False, 'unplugged': True, 'torque_enabled': None, 'error': 'Arm unplugged'}
        return self._fail(error)

    def _gentle_lower(self):
        if not (self._ser and self._ser.is_open):
            return
        try:
            saved_ticket = self._ticket
            self._ticket = threading.Event()
            if not self._torque():
                return
            self.torque_enabled = True
            cur = self._positions()
            if cur[2] < 1200:
                return
            rest = dict(self.start_pos) if self.start_pos else {
                1: cur[1], 2: 1030, 3: 3100, 4: 2770, 5: LEVEL_ROLL, 6: cur[6],
            }
            normal = not self.fault and self.start_pos and self._check_voltage() >= FAST_VOLTAGE
            if cur[2] > 1420:
                fold = {**rest, 1: cur[1], 2: 1420, 3: 2700, 4: 2450, 5: LEVEL_ROLL}
                duration = max(0.74, max(abs(cur[sid] - fold[sid]) for sid in SERVO_IDS) / 1000)
                self._move(fold, duration if normal else 1.1, margin=10, speed=1050 if normal else 500)
                normal = normal and self._check_voltage() >= FAST_VOLTAGE
            if normal:
                cur = self._positions()
                duration = max(0.54, max(abs(cur[sid] - rest[sid]) for sid in SERVO_IDS) / 1000)
                self._move(rest, duration, margin=0, speed=950)
            else:
                self._move(rest, 1.3, margin=0, speed=450)
            time.sleep(0.2)
        except Exception:
            pass
        finally:
            self._ticket = saved_ticket

    def _fail(self, error):
        self.fault = str(error)
        if self._ser and self._ser.is_open:
            try:
                if self.torque_enabled:
                    self._gentle_lower()
            except Exception:
                pass
        self.torque_enabled = None
        if self._ser and self._ser.is_open:
            try:
                self._release()
            except Exception as exc:
                self.fault += f"; {exc}"
        try:
            self._disconnect()
        except (OSError, TerminalError) as exc:
            self.fault += f"; {exc}"
        return {"connected": False, "torque_enabled": self.torque_enabled, "error": self.fault}

    def state(self):
        with self._lock:
            if self.fault:
                return {"connected": False, "torque_enabled": self.torque_enabled, "error": self.fault}
            try:
                self._open()
                return self._snapshot()
            except (OSError, RuntimeError, TerminalError) as exc:
                return self._bus_error(exc)

    def _sync_write(self, target, speed=1800, acc=60, margin=40):
        if not self.torque_enabled or self.fault:
            raise RuntimeError('Stream inhibited')
        packet = sync_packet(self._resolve_pose(target, margin), speed=speed, acc=acc)
        with self._tx:
            self._check_cancel()
            start = time.perf_counter_ns()
            if self._ser.write(packet) != len(packet):
                raise OSError('Short sync write')
            return round((time.perf_counter_ns() - start) / 1e6, 3)

    def teleop_sample(self, ticket, target=None, *, wake=False, check=False, read_pos=True, speed=1800, acc=60, margin=40):
        with self._lock:
            self._ticket = ticket
            self._check_cancel()
            if self.fault:
                raise RuntimeError(self.fault)
            if (wake or target is not None) and not (self._ser and self._ser.is_open):
                raise MotionCancelled('Arm connection changed')
            try:
                self._open()
                if check or wake or self._voltage is None:
                    self._check_power()
                if self._voltage < FAST_VOLTAGE:
                    speed, acc = (650, 18) if margin < 40 else (1800, 60)
                if wake and not self.torque_enabled:
                    if self._read(2, POSITION, 2) >= 1400:
                        raise ValueError('Support arm at rest before lifting')
                    self._enable()
                elapsed = self._sync_write(target, speed=speed, acc=acc, margin=margin) if target is not None else None
                ticks = list(self._positions().values()) if (read_pos or wake or target is None) else [int(target[sid]) for sid in SERVO_IDS]
                return {'connected': True, 'torque_enabled': self.torque_enabled, 'min_voltage': self._voltage,
                        'ticks': ticks, 'limits': list(self.limits.values()), 'write_ms': elapsed}
            except (OSError, RuntimeError, TerminalError) as exc:
                return self._bus_error(exc)

    def monitor(self):
        with self._lock:
            if self.torque_enabled and not self.fault:
                try:
                    self._check_power()
                except Exception as exc:
                    return self._fail(exc)

    def _resolve_pose(self, pose, margin=40):
        if not isinstance(pose, dict) or not pose:
            raise ValueError("Expected a non-empty pose")
        resolved = {}
        for key, value in pose.items():
            sid = NAME_TO_ID.get(str(key))
            if not sid:
                raise ValueError(f"Unknown joint: {key}")
            low, high = self.limits[sid]
            pad = min(margin, (high - low) // 2)
            resolved[sid] = max(low + pad, min(high - pad, round(float(value))))
        return resolved

    def _goal(self, sid, position, speed, acc):
        self._exchange(sid, ACCEL, goal_bytes(position, speed, acc))

    def _enable(self):
        self._check_power()
        if self.torque_enabled:
            return
        self.start_pos = self._positions()
        if self.start_pos[2] >= 1400:
            raise ValueError("Start with the arm supported in its resting pose")
        for sid, position in self._resolve_pose(self.start_pos, margin=0).items():
            self._goal(sid, position, 450, 18)
        time.sleep(0.03)
        try:
            for sid in SERVO_IDS:
                self._exchange(sid, TORQUE, b"\1")
            if not self._torque():
                raise OSError("Torque did not engage")
            self.torque_enabled = True
        except MotionCancelled:
            self._release()
            raise
        time.sleep(0.08)

    def _move(self, pose, duration, margin=40, speed=900):
        if not 1 <= speed <= 4095:
            raise ValueError('Expected explicit servo speed')
        target = self._resolve_pose(pose, margin)
        duration = max(0.05, min(6.0, float(duration)))
        self._enable()
        current = self._positions()
        for sid in target:
            self._exchange(sid, ACCEL, bytes([25]))
            self._exchange(sid, GOAL_TIME, b"\0\0" + pack_u16(speed))
        steps = max(1, round(duration * 25))
        start = time.monotonic()
        for step in range(1, steps + 1):
            alpha = (1 - math.cos(math.pi * step / steps)) / 2
            for sid, goal in target.items():
                position = current[sid] + (goal - current[sid]) * alpha
                low, high = self.limits[sid]
                position = max(low + margin, min(high - margin, position))
                self._exchange(sid, GOAL, pack_u16(position))
            if step % 8 == 0:
                self._check_voltage()
            if self._ticket.wait(start + step * duration / steps - time.monotonic()):
                raise MotionCancelled("Motion cancelled")

    def _lift(self):
        if self._read(2, POSITION, 2) < 1400:
            self._move({1: 2047, 2: 1360, 3: 2700, 4: 2200, 5: LEVEL_ROLL}, 1.3, speed=750)
        self._move({1: 2047, 2: 1820, 3: 2060, 4: 2000, 5: LEVEL_ROLL, 6: 1850}, 1.2, speed=750)

    def _elevate(self):
        if self._read(2, POSITION, 2) < 1400:
            self._move({1: 2047, 2: 1360, 3: 2700, 4: 2200, 5: LEVEL_ROLL}, 1.3, speed=750)
        self._move({1: 2047, 2: 1780, 3: 1940, 4: 1920, 5: LEVEL_ROLL, 6: 1850}, 1.2, speed=750)

    def _wave(self, cycles=2):
        cycles = max(1, min(6, int(cycles)))
        if self._read(2, POSITION, 2) < 1400:
            self._lift()
        for _ in range(cycles):
            self._move({1: 2280, 4: 1720, 5: LEVEL_ROLL, 6: 2200}, 0.55)
            self._move({1: 1810, 4: 2350, 5: LEVEL_ROLL, 6: 1650}, 0.55)
        self._move({1: 2047, 4: 2047, 5: LEVEL_ROLL, 6: 1850}, 0.5)

    def _aim(self, target, duration):
        if self._read(2, POSITION, 2) < 1400:
            raise ValueError("Lift before aiming")
        target = {**target, 5: LEVEL_ROLL}
        if self._resolve_pose(target) != target:
            raise ValueError("Aim outside joint limits")
        for sid, limit in ((1, 70), (4, 60)):
            if sid in target and abs(target[sid] - 2047) > round(limit * TICKS_PER_DEG):
                raise ValueError("Aim outside safe angle range")
        self._move(target, duration)

    def _relative(self, axis, deg=10, duration=0.6):
        sid, sign = axis
        if not 0 <= deg <= (70 if sid == 1 else 60):
            raise ValueError("Expected positive degrees within aim range")
        origin = self._read(sid, POSITION, 2)
        self._aim({sid: origin + sign * round(deg * TICKS_PER_DEG)}, duration)

    def _level(self, duration=0.6):
        self._aim({}, duration)

    def _nod(self, deg=10):
        if not 1 <= deg <= 20:
            raise ValueError("Nod range is 1..20 degrees")
        origin = self._read(4, POSITION, 2)
        if abs(origin - 2047) > round(60 * TICKS_PER_DEG):
            raise ValueError("Cannot nod from outside aim range")
        self._aim({4: origin - UP_SIGN * round(deg * TICKS_PER_DEG)}, 0.4)
        self._aim({4: origin}, 0.4)

    def _look(self, pan_deg=0, tilt_deg=0, duration=0.6):
        if not -70 <= pan_deg <= 70 or not -60 <= tilt_deg <= 60:
            raise ValueError("Expected pan ±70 and tilt ±60 degrees")
        self._aim({1: 2047 + RIGHT_SIGN * round(pan_deg * TICKS_PER_DEG),
                   4: 2047 + UP_SIGN * round(tilt_deg * TICKS_PER_DEG)}, duration)

    def _gripper(self, open_frac=0.5, duration=0.4):
        low, high = self.limits[6]
        fraction = max(0.0, min(1.0, float(open_frac)))
        self._move({6: low + 50 + fraction * (high - low - 100)}, duration)

    def _snap(self, pose, speed=3400, acc=254, wait=0):
        speed = max(50, min(3400, int(speed)))
        acc = max(1, min(254, int(acc)))
        wait = min(3, float(wait))
        target = self._resolve_pose(pose, 50)
        self._enable()
        for sid, goal in target.items():
            self._goal(sid, goal, speed, acc)
        deadline = time.monotonic() + wait
        while (remaining := deadline - time.monotonic()) > 0:
            if self._ticket.wait(min(0.25, remaining)):
                raise MotionCancelled("Snap cancelled")
            self._check_voltage()

    def command(self, ticket, method, args):
        with self._lock:
            self._ticket = ticket
            self._check_cancel()
            if self.fault:
                raise RuntimeError(self.fault)
            actions = {"enable": self._enable, "lift": self._lift, "elevate": self._elevate, "wave": self._wave, "snap": self._snap, "look": self._look,
                       "levelCamera": self._level, "nod": self._nod,
                       "gripper": self._gripper, "move": lambda pose, duration=0.8: self._move(pose, duration)}
            try:
                self._open()
                if method in AIM_AXES:
                    self._relative(AIM_AXES[method], **args)
                elif method != "state":
                    actions[method](**args)
                return self._snapshot()
            except (OSError, RuntimeError, TerminalError) as exc:
                return self._bus_error(exc)

    def stop_and_park(self):
        with self._lock:
            self._ticket = threading.Event()
            try:
                self._open()
                if self.torque_enabled or self._torque():
                    self.torque_enabled = True
                    self._gentle_lower()
                self._release()
                state = self._snapshot()
                if state["is_lifted"] or state["torque_enabled"]:
                    raise OSError("Resting pose and torque off not confirmed")
                self.fault = None
                self.start_pos = None
                return state
            except Exception as exc:
                return self._bus_error(exc)

    def close(self):
        with self._lock:
            try:
                if self._ser and self.torque_enabled is not False:
                    self._release()
            finally:
                self._disconnect()
