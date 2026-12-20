"""Run offline transcripts or connect the live audio bridge."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .backends.hebbian_rua import HebbianRua
from .backends.local_sim import LocalSim
from .coordinator import RuaCoordinator
from .live_bridge import LiveBridge, microphone_session
from .trace_check import validate_trace

DEMO = (
    "What do you see?",
    "Pick up the red cube",
    "Are you holding anything?",
    "Place it on the right",
    "Slide the green puck to the center",
    "Press the yellow button",
    "Go home",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commands", nargs="*", help="one quoted transcript per voice turn")
    parser.add_argument("--trace", type=Path, help="write formal JSON Lines observations")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cloud", action="store_true", help="plan transcripts with Terra")
    mode.add_argument("--live", action="store_true", help="use GPT-Live and the microphone")
    parser.add_argument("--effort", choices=("none", "low"), default="low")
    parser.add_argument("--mujoco", action="store_true", help="use the prepared RUA simulator")
    parser.add_argument("--server", default="http://127.0.0.1:18792", help="RUA API origin")
    parser.add_argument("--robot-id", help="explicit RUA robot ID")
    args = parser.parse_args()
    if args.live and args.commands:
        parser.error("microphone mode does not take transcripts")
    if (args.cloud or args.live) and not os.environ.get("OPENAI_API_KEY"):
        parser.error("cloud and live modes need OPENAI_API_KEY")
    if (args.cloud or args.mujoco) and not (args.commands or args.live):
        parser.error("provide a transcript or use --live")
    context = (
        HebbianRua(args.server, robot_id=args.robot_id, token=os.getenv("RUA_API_TOKEN"))
        if args.mujoco
        else nullcontext(LocalSim(realtime=args.live))
    )
    with context as backend:
        c = RuaCoordinator(backend)
        bridge = LiveBridge(c, offline=not (args.cloud or args.live), reasoning_effort=args.effort)
        try:
            if args.live:
                asyncio.run(microphone_session(bridge))
            else:
                for instruction in args.commands or DEMO:
                    turn = bridge.turn(instruction)
                    print(json.dumps({"transcript": instruction, **asdict(turn)}))
        except KeyboardInterrupt:
            if c.state.active:
                c.stop()
        finally:
            if args.trace:
                c.write_trace(args.trace)
        state = validate_trace(c.trace, require_complete=True)
        print(
            json.dumps(
                {
                    "phase": state.phase,
                    "events": len(c.trace),
                    "jobs": state.job,
                    "revision": state.revision,
                }
            )
        )


if __name__ == "__main__":
    main()
