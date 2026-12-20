#!/usr/bin/env python3
import argparse

from wave_so101 import demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    up, down = (1440, 2660) if args.wide else (1660, 2440)
    demo(f"""
        await robot.lift();
        await robot.move({{wrist_roll: 3050, gripper: 1760}});
        for (let cycle = 0; cycle < {args.cycles}; cycle++) {{
            for (const wrist_flex of [{up}, {down}])
                await robot.snap({{wrist_flex}}, {{wait: 0.36}});
        }}
    """)
