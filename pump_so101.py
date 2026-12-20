#!/usr/bin/env python3
"""Fast, exaggerated wrist-only up-and-down motion for an SO-101 arm."""

import argparse
import sys
import time
import serial

from wave_so101 import (
    PORT,
    BAUD,
    SERVO_IDS,
    ADDR_TORQUE_ENABLE,
    ADDR_ACCELERATION,
    ADDR_GOAL_POSITION,
    ADDR_GOAL_SPEED,
    ADDR_PRESENT_POS,
    pack_u16,
    u16_le,
    read_mem,
    read_limits,
    read_positions,
    read_min_voltage,
    clamp_pose,
    set_motion_params,
    send_pose,
    move_smooth,
    write_mem,
)


def write_pos_ex(ser: serial.Serial, sid: int, pos: int, speed: int = 4095, acc: int = 0) -> bool:
    """Atomic Feetech WritePosEx: writes Acc(41), GoalPos(42-43), GoalTime(44-45), GoalSpeed(46-47)."""
    payload = (
        bytes([max(0, min(254, acc))])
        + pack_u16(pos)
        + pack_u16(0)
        + pack_u16(max(1, min(4095, speed)))
    )
    return write_mem(ser, sid, ADDR_ACCELERATION, payload)


def wait_until_joint_reaches(
    ser: serial.Serial,
    sid: int,
    threshold: int,
    increasing: bool,
    timeout: float = 0.6,
) -> int:
    """Poll joint position tightly and return the instant it crosses threshold."""
    deadline = time.monotonic() + timeout
    last_pos = threshold
    while time.monotonic() < deadline:
        raw = read_mem(ser, sid, ADDR_PRESENT_POS, 2)
        if raw is not None:
            last_pos = u16_le(raw, 0)
            if increasing and last_pos >= threshold:
                return last_pos
            if not increasing and last_pos <= threshold:
                return last_pos
        time.sleep(0.001)
    return last_pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=20, help="Number of full wrist cycles (default: 20)")
    parser.add_argument("--wide", action="store_true", help="Wider ~108° slower sweep instead of max-frequency ~75° whip")
    args = parser.parse_args()
    cycles = max(1, min(40, args.cycles))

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

        set_motion_params(ser, accel=20, speed=450)
        send_pose(ser, start_pos)
        time.sleep(0.05)

        torque_enabled = False
        cur = {sid: float(start_pos[sid]) for sid in SERVO_IDS}

        try:
            for sid in SERVO_IDS:
                write_mem(ser, sid, ADDR_TORQUE_ENABLE, bytes([1]))
            torque_enabled = True
            time.sleep(0.12)

            # 1. Lift arm smoothly and hold shoulder/elbow steady
            set_motion_params(ser, accel=16, speed=380)
            lift_mid = {
                1: 2047,
                2: 1450,
                3: 2700,
                4: 2450,
                5: 2047,
                6: start_pos[6],
            }
            cur = move_smooth(ser, cur, lift_mid, limits, duration=1.5, label="Lifting")

            ready_pose = {
                1: 2047,  # centered & steady
                2: 1900,  # upright & steady
                3: 2080,  # forearm out & steady
                4: 2047,  # wrist neutral
                5: 3050,  # sideways grip
                6: 1760,  # loosely curled grip
            }
            cur = move_smooth(ser, cur, ready_pose, limits, duration=1.3, label="Moving into position")
            time.sleep(0.15)

            # 2. All in the wrist (ID 4)! Hold IDs 1, 2, 3, 5, 6 steady.
            # Command targets past the reversal thresholds so P-gain stays at 100% duty cycle
            # the whole way (zero end-of-stroke deceleration), with acc=0 and max speed=4095.
            wrist_cmd_up = clamp_pose({4: 1150}, limits, margin=120)[4]
            wrist_cmd_down = clamp_pose({4: 2950}, limits, margin=120)[4]
            if args.wide:
                trig_up, trig_down = 1440, 2660
            else:
                trig_up, trig_down = 1660, 2440  # ~70° snappy whip at 100% full speed!

            print(
                f"-> MAX-SPEED wrist-only motion ({cycles} cycles): "
                f"reversal {trig_up} <-> {trig_down} (cmd {wrist_cmd_up}/{wrist_cmd_down}, acc=0, speed=4095)"
            )
            t0 = time.monotonic()
            min_seen_volt = vmin

            for i in range(cycles):
                write_pos_ex(ser, 4, wrist_cmd_up, speed=4095, acc=0)
                pos_top = wait_until_joint_reaches(ser, 4, trig_up, increasing=False, timeout=0.7)

                write_pos_ex(ser, 4, wrist_cmd_down, speed=4095, acc=0)
                pos_bot = wait_until_joint_reaches(ser, 4, trig_down, increasing=True, timeout=0.7)

                if (i + 1) % 5 == 0 or i == 0 or i == cycles - 1:
                    v = read_min_voltage(ser)
                    min_seen_volt = min(min_seen_volt, v)
                    print(f"   cycle {i+1}/{cycles}: wrist {pos_top} -> {pos_bot} (volt={v:.1f}V)")
                    if v < 4.2:
                        time.sleep(0.02)
                        if read_min_voltage(ser) < 4.2:
                            raise RuntimeError(f"Low voltage ({v:.1f}V) - stopping safely")

            elapsed = time.monotonic() - t0
            print(f"Done! {cycles} full wrist cycles in {elapsed:.2f}s ({cycles/elapsed:.2f} Hz), min volt={min_seen_volt:.1f}V")

            # Smoothly return wrist to neutral before parking
            set_motion_params(ser, accel=20, speed=450)
            now_pos = {sid: float(p) for sid, p in read_positions(ser).items()}
            move_smooth(ser, now_pos, ready_pose, limits, duration=0.5, label="Back to ready")
            time.sleep(0.15)

        finally:
            if torque_enabled:
                print("-> Gently returning to original resting pose...")
                set_motion_params(ser, accel=15, speed=340)
                try:
                    now_pos = {sid: float(p) for sid, p in read_positions(ser).items()}
                    retract_mid = {
                        1: start_pos[1],
                        2: 1450,
                        3: 2700,
                        4: start_pos[4],
                        5: 2047,
                        6: start_pos[6],
                    }
                    now_pos = move_smooth(
                        ser, now_pos, retract_mid, limits,
                        duration=1.2, margin=10, label="Tucking forearm", check_voltage=False,
                    )
                    move_smooth(
                        ser, now_pos, {sid: float(p) for sid, p in start_pos.items()}, limits,
                        duration=1.4, margin=0, label="Resting down", check_voltage=False,
                    )
                    time.sleep(0.25)
                except Exception as e:
                    print(f"Warning during return to rest: {e}")
                finally:
                    for sid in SERVO_IDS:
                        write_mem(ser, sid, ADDR_TORQUE_ENABLE, bytes([0]))
                    print("Torque disabled safely. Done!")


if __name__ == "__main__":
    main()
