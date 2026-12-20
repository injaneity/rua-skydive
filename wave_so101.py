#!/usr/bin/env python3
import json
import os
from urllib.request import Request, urlopen


def demo(code):
    base = f"http://127.0.0.1:{int(os.getenv('LIVE_ROBOT_PORT', '8787'))}/api"
    payload = json.dumps({"code": code, "park_after": True}).encode()
    try:
        with urlopen(Request(f"{base}/repl", payload, {"Content-Type": "application/json"}), timeout=40) as response:
            result = json.load(response)
    except (KeyboardInterrupt, TimeoutError):
        with urlopen(f"{base}/stop", data=b"", timeout=10) as response:
            print(json.load(response))
        raise
    if not result.get("ok"):
        raise SystemExit(result)
    print("Done. Parked with torque off.")


if __name__ == "__main__":
    demo("await robot.wave();")
