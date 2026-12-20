#!/usr/bin/env python3
import time

import serial

from robot_controller import BAUD, INST_PING, INST_READ, build_packet, find_so101_port, read_response, u16_le


def query(port, sid, address=None, length=0):
    port.reset_input_buffer()
    port.write(build_packet(sid, INST_READ, bytes([address, length])) if length else build_packet(sid, INST_PING))
    reply = read_response(port)
    if reply and reply[2] == sid and len(reply) == length + 6 and not reply[4]:
        return reply[5:-1]


def main():
    device = find_so101_port()
    for baud in (BAUD, 500_000, 115_200):
        print(f"Probing {device} at {baud} baud...")
        with serial.Serial(device, baud, timeout=0.02, write_timeout=0.05, exclusive=True) as port:
            time.sleep(0.05)
            found = [sid for sid in range(1, 21) if query(port, sid) is not None]
            for sid in found:
                eeprom, ram = query(port, sid, 3, 31), query(port, sid, 40, 27)
                if not eeprom or not ram:
                    print(f"ID {sid}: read failed")
                    continue
                raw = u16_le(eeprom, 28)
                homing = (raw & 2047) * (-1 if raw & 2048 else 1)
                print(f"ID {sid}: model={u16_le(eeprom)}, pos={u16_le(ram, 16)}, "
                      f"limits=[{u16_le(eeprom, 6)}, {u16_le(eeprom, 8)}], homing={homing}, "
                      f"mode={eeprom[30]}, torque_en={ram[0]}, max_torque={u16_le(eeprom, 13)}, "
                      f"volt={ram[22]/10:.1f}V, temp={ram[23]}°C, moving={ram[26]}")
            if found:
                return
    raise SystemExit("No servos responded.")


if __name__ == "__main__":
    main()
