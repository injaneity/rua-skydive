#!/usr/bin/env python3
"""Read-only probe for Feetech SMS/STS servos on SO-101."""

import sys
import time
import serial

PORT = "/dev/cu.usbmodem5CF70272951"
BAUDS = [1_000_000, 500_000, 115_200]

# Feetech STS/SMS protocol instructions
INST_PING = 0x01
INST_READ = 0x02


def checksum(data: bytes) -> int:
    return (~sum(data)) & 0xFF


def build_packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    length = len(params) + 2
    body = bytes([servo_id, length, inst]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def read_response(ser: serial.Serial, timeout: float = 0.05) -> bytes | None:
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
            # Find header 0xFF 0xFF
            idx = buf.find(b"\xff\xff")
            if idx != -1 and len(buf) >= idx + 4:
                pkt_len = buf[idx + 3]
                total_len = idx + 4 + pkt_len
                if len(buf) >= total_len:
                    pkt = bytes(buf[idx:total_len])
                    # Verify checksum
                    if checksum(pkt[2:-1]) == pkt[-1]:
                        return pkt
                    return None
    return None


def ping(ser: serial.Serial, servo_id: int) -> bool:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, INST_PING))
    resp = read_response(ser, timeout=0.03)
    return resp is not None and resp[2] == servo_id


def read_mem(ser: serial.Serial, servo_id: int, addr: int, length: int) -> bytes | None:
    ser.reset_input_buffer()
    ser.write(build_packet(servo_id, INST_READ, bytes([addr, length])))
    resp = read_response(ser, timeout=0.05)
    if resp is None or resp[2] != servo_id:
        return None
    params = resp[5:-1]
    if len(params) != length:
        return None
    return params


def u16_le(b: bytes, offset: int) -> int:
    return b[offset] | (b[offset + 1] << 8)


def s16_sign_bit11(val: int) -> int:
    # Feetech homing offset uses bit 11 as sign magnitude (for STS3215)
    if val & (1 << 11):
        return -(val & 0x7FF)
    return val & 0x7FF


def main():
    for baud in BAUDS:
        print(f"Probing {PORT} at {baud} baud...")
        try:
            with serial.Serial(PORT, baudrate=baud, timeout=0.02) as ser:
                time.sleep(0.05)
                found = []
                for sid in range(1, 21):
                    if ping(ser, sid):
                        found.append(sid)
                if found:
                    print(f"Found servo IDs at {baud} baud: {found}")
                    for sid in found:
                        # Read EEPROM header (addr 3..33 -> 31 bytes)
                        eeprom = read_mem(ser, sid, 3, 31)
                        # Read RAM status (addr 40..66 -> 27 bytes)
                        ram = read_mem(ser, sid, 40, 27)
                        if eeprom and ram:
                            model = u16_le(eeprom, 0)
                            min_lim = u16_le(eeprom, 9 - 3)
                            max_lim = u16_le(eeprom, 11 - 3)
                            max_torque = u16_le(eeprom, 16 - 3)
                            homing = u16_le(eeprom, 31 - 3)
                            mode = eeprom[33 - 3]

                            torque_en = ram[0]
                            acc = ram[1]
                            goal_pos = u16_le(ram, 42 - 40)
                            goal_spd = u16_le(ram, 46 - 40)
                            pos = u16_le(ram, 56 - 40)
                            spd = u16_le(ram, 58 - 40)
                            load = u16_le(ram, 60 - 40)
                            volt = ram[62 - 40] / 10.0
                            temp = ram[63 - 40]
                            moving = ram[66 - 40]
                            print(
                                f"  ID {sid}: model={model}, pos={pos} ({pos*360/4096:.1f}°), "
                                f"limits=[{min_lim}, {max_lim}], homing={s16_sign_bit11(homing)} (raw={homing}), "
                                f"mode={mode}, torque_en={torque_en}, max_torque={max_torque}, "
                                f"volt={volt:.1f}V, temp={temp}°C, moving={moving}"
                            )
                        else:
                            print(f"  ID {sid}: responded to ping, read failed (eeprom={bool(eeprom)}, ram={bool(ram)})")
                    return
        except Exception as e:
            print(f"Error at {baud}: {e}")
    print("No servos responded on any tested baud rate.")


if __name__ == "__main__":
    main()
