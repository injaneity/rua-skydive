#!/usr/bin/env python3
"""Gentle, smooth wake-up and wave routine for an SO-101 arm (Feetech STS3215)."""

import math
import sys
import time
import serial

PORT = "/dev/cu.usbmodem5CF70272951"
BAUD = 1_000_000
SERVO_IDS = [1, 2, 3, 4, 5, 6]

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

# Feetech STS3215 register addresses
ADDR_MIN_ANGLE_LIMIT = 9   # 2 bytes (EEPROM)
ADDR_MAX_ANGLE_LIMIT = 11  # 2 bytes (EEPROM)
ADDR_TORQUE_ENABLE = 40    # 1 byte
ADDR_ACCELERATION = 41     # 1 byte (0=max, 1..254 = 100 steps/s^2)
ADDR_GOAL_POSITION = 42    # 2 bytes
ADDR_GOAL_TIME = 44        # 2 bytes
ADDR_GOAL_SPEED = 46       # 2 bytes (0=max, steps/s)
ADDR_PRESENT_POS = 56      # 2 bytes
ADDR_PRESENT_LOAD = 60     # 2 bytes
ADDR_PRESENT_VOLT = 62     # 1 byte (0.1V)
ADDR_PRESENT_TEMP = 63     # 1 byte (°C)


def checksum(data: bytes) -> int:
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    body = bytes([servo_id, length, inst]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def read_response(ser: serial.Serial, timeout: float = 0.04) -> bytes | None:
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


def read_mem(ser: serial.Serial, sid: int, addr: int, length: int) -> bytes | None:
    for _ in range(3):
        ser.reset_input_buffer()
        ser.write(build_packet(sid, INST_READ, bytes([addr, length])))
        resp = read_response(ser)
        if resp is not None and resp[2] == sid:
            params = resp[5:-1]
            if len(params) == length:
                return params
    return None


def write_mem(ser: serial.Serial, sid: int, addr: int, data: bytes) -> bool:
    for _ in range(3):
        ser.reset_input_buffer()
        ser.write(build_packet(sid, INST_WRITE, bytes([addr]) + data))
        resp = read_response(ser)
        if resp is not None and resp[2] == sid:
            return True
    return False


def u16_le(b: bytes, offset: int = 0) -> int:
    return b[offset] | (b[offset + 1] << 8)


def pack_u16(val: int) -> bytes:
    val = max(0, min(4095, int(round(val))))
    return bytes([val & 0xFF, (val >> 8) & 0xFF])


def read_limits(ser: serial.Serial) -> dict[int, tuple[int, int]]:
    limits = {}
    for sid in SERVO_IDS:
        raw = read_mem(ser, sid, ADDR_MIN_ANGLE_LIMIT, 4)
        if raw is None:
            raise RuntimeError(f"Failed to read limits for servo {sid}")
        limits[sid] = (u16_le(raw, 0), u16_le(raw, 2))
    return limits


def read_positions(ser: serial.Serial) -> dict[int, int]:
    pos = {}
    for sid in SERVO_IDS:
        raw = read_mem(ser, sid, ADDR_PRESENT_POS, 2)
        if raw is None:
            raise RuntimeError(f"Failed to read position for servo {sid}")
        pos[sid] = u16_le(raw, 0)
    return pos


def read_min_voltage(ser: serial.Serial) -> float:
    volts = []
    for sid in SERVO_IDS:
        raw = read_mem(ser, sid, ADDR_PRESENT_VOLT, 1)
        if raw is not None:
            volts.append(raw[0] / 10.0)
    return min(volts) if volts else 0.0


def clamp_pose(
    pose: dict[int, float],
    limits: dict[int, tuple[int, int]],
    margin: int = 40,
) -> dict[int, int]:
    out = {}
    for sid, val in pose.items():
        lo, hi = limits[sid]
        eff_lo = min(lo + margin, (lo + hi) // 2)
        eff_hi = max(hi - margin, (lo + hi) // 2)
        out[sid] = max(eff_lo, min(eff_hi, int(round(val))))
    return out


def set_motion_params(ser: serial.Serial, accel: int, speed: int) -> None:
    for sid in SERVO_IDS:
        write_mem(ser, sid, ADDR_ACCELERATION, bytes([max(1, min(254, accel))]))
        write_mem(ser, sid, ADDR_GOAL_TIME, pack_u16(0))
        write_mem(ser, sid, ADDR_GOAL_SPEED, pack_u16(max(50, min(1500, speed))))


def send_pose(ser: serial.Serial, pose: dict[int, int]) -> None:
    for sid in SERVO_IDS:
        if sid in pose:
            write_mem(ser, sid, ADDR_GOAL_POSITION, pack_u16(pose[sid]))


def move_smooth(
    ser: serial.Serial,
    current: dict[int, float],
    target: dict[int, float],
    limits: dict[int, tuple[int, int]],
    duration: float,
    margin: int = 40,
    rate_hz: float = 25.0,
    label: str = "",
    check_voltage: bool = True,
) -> dict[int, float]:
    clamped_target = clamp_pose(target, limits, margin=margin)
    if label:
        print(f"-> {label} ({duration:.1f}s)")
    steps = max(1, int(round(duration * rate_hz)))
    dt = duration / steps
    t0 = time.monotonic()
    for i in range(1, steps + 1):
        # Cosine ease-in-out
        alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
        interp = {
            sid: int(round(current[sid] + (clamped_target[sid] - current[sid]) * alpha))
            for sid in SERVO_IDS
        }
        send_pose(ser, interp)
        # Periodic voltage safety check (confirm once to ignore single-sample glitches)
        if check_voltage and i % 10 == 0:
            vmin = read_min_voltage(ser)
            if vmin < 4.2:
                time.sleep(0.02)
                vmin2 = read_min_voltage(ser)
                if vmin2 < 4.2:
                    raise RuntimeError(f"Low voltage detected ({vmin:.1f}V -> {vmin2:.1f}V) - aborting motion")
        next_t = t0 + i * dt
        sleep_s = next_t - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)
    return {sid: float(clamped_target[sid]) for sid in SERVO_IDS}


def main():
    with serial.Serial(PORT, BAUD, timeout=0.02) as ser:
        time.sleep(0.05)
        limits = read_limits(ser)
        start_pos = read_positions(ser)
        vmin = read_min_voltage(ser)
        print(f"Connected! Min servo voltage: {vmin:.1f}V")
        print(f"Start pose: {start_pos}")
        if vmin < 4.5:
            print(f"Voltage too low ({vmin:.1f}V). Check external power supply.")
            sys.exit(1)

        # Initialize goal = current pos before enabling torque so there is zero jerk
        set_motion_params(ser, accel=18, speed=400)
        send_pose(ser, start_pos)
        time.sleep(0.05)

        torque_enabled = False
        cur = {sid: float(start_pos[sid]) for sid in SERVO_IDS}

        try:
            for sid in SERVO_IDS:
                write_mem(ser, sid, ADDR_TORQUE_ENABLE, bytes([1]))
            torque_enabled = True
            time.sleep(0.15)

            # 1. Lift smoothly into a compact upright "ready" pose
            #    First raise shoulder while elbow stays mostly tucked, then unfold forearm
            lift_mid = {
                1: 2047,
                2: 1400,
                3: 2750,
                4: 2450,
                5: 1700,
                6: start_pos[6],
            }
            cur = move_smooth(ser, cur, lift_mid, limits, duration=1.8, label="Lifting gently")

            ready_pose = {
                1: 2047,  # centered
                2: 1820,  # slightly back from pure vertical (compact & balanced)
                3: 2150,  # forearm raised nicely
                4: 2047,  # wrist neutral
                5: 2047,  # wrist roll centered
                6: 1850,  # gripper slightly open
            }
            cur = move_smooth(ser, cur, ready_pose, limits, duration=1.6, label="Moving to ready pose")
            time.sleep(0.2)

            # 2. Friendly wave! (gentle pan + wrist flex + wrist roll + gripper hello)
            set_motion_params(ser, accel=25, speed=550)

            wave_left = {
                1: 2300,  # pan gently left/one side
                2: 1820,
                3: 2100,
                4: 1700,  # tilt wrist up/back
                5: 2350,  # slight roll
                6: 2150,  # open gripper a bit
            }
            wave_right = {
                1: 1790,  # pan gently right/other side
                2: 1820,
                3: 2100,
                4: 2380,  # tilt wrist forward/down
                5: 1740,  # slight counter-roll
                6: 1620,  # close gripper partway
            }

            for cycle in range(2):
                cur = move_smooth(ser, cur, wave_left, limits, duration=0.85, label=f"Wave {cycle + 1}A")
                cur = move_smooth(ser, cur, wave_right, limits, duration=0.85, label=f"Wave {cycle + 1}B")

            # One cute quick gripper chomp/wave at center
            center_open = {**ready_pose, 4: 1800, 6: 2250}
            center_close = {**ready_pose, 4: 2150, 6: 1550}
            cur = move_smooth(ser, cur, center_open, limits, duration=0.75, label="Center & open gripper")
            cur = move_smooth(ser, cur, center_close, limits, duration=0.55, label="Little wave nod")
            cur = move_smooth(ser, cur, ready_pose, limits, duration=0.65, label="Back to ready")
            time.sleep(0.25)

            actual = read_positions(ser)
            print(f"Ready pose actual: {actual} (min volt: {read_min_voltage(ser):.1f}V)")

        finally:
            if torque_enabled:
                print("-> Gently returning to original resting pose...")
                set_motion_params(ser, accel=15, speed=320)
                try:
                    # Read actual current positions before returning
                    now_pos = {sid: float(p) for sid, p in read_positions(ser).items()}
                    # Fold elbow slightly first on the way back down
                    retract_mid = {
                        1: start_pos[1],
                        2: 1400,
                        3: 2750,
                        4: start_pos[4],
                        5: start_pos[5],
                        6: start_pos[6],
                    }
                    now_pos = move_smooth(
                        ser, now_pos, retract_mid, limits,
                        duration=1.6, margin=10, label="Tucking forearm", check_voltage=False,
                    )
                    move_smooth(
                        ser, now_pos, {sid: float(p) for sid, p in start_pos.items()}, limits,
                        duration=1.8, margin=0, label="Resting down", check_voltage=False,
                    )
                    time.sleep(0.3)
                except Exception as e:
                    print(f"Warning during return to rest: {e}")
                finally:
                    for sid in SERVO_IDS:
                        write_mem(ser, sid, ADDR_TORQUE_ENABLE, bytes([0]))
                    print("Torque disabled safely. Done!")


if __name__ == "__main__":
    main()
