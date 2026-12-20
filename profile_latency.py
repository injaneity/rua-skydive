"""uv run --with 'httpx[http2]' --with websockets --with pillow profile_latency.py --help"""

import argparse
import base64
import io
import json
import math
import os
import random
import re
import statistics
import threading
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import httpx
from PIL import Image, ImageDraw
from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
LOCAL = "http://127.0.0.1:8787"
API = "https://api.openai.com/v1"
SOL = "gpt-6.2-sol"
BASE = "gpt-5.4"
READ = "return await robot.state();"

CODER_SYSTEM_PROMPT = """You are the live JavaScript Code Mode brain for an embodied SO-101 6-DOF desktop robot arm paired with GPT-Live-1.2 (which handles voice + live video).
You control the physical robot by writing and executing async JavaScript via the `run_js` tool inside a persistent Node.js REPL.

### Available `robot` JS API (all methods are async — ALWAYS `await` them!):
- `await robot.state()` -> `{ connected, torque_enabled, is_lifted, min_voltage, positions, limits, temps_c }`
- `await robot.lift()` -> smoothly lifts arm from parked pose to balanced upright ready pose (call this first if `is_lifted` is false!)
- `await robot.move(pose, durationSec = 0.8)` -> smooth cosine-eased multi-joint move. `pose` keys can be joint names or IDs 1..6.
- `await robot.snap(pose, { speed = 3400, acc = 254, wait = 0.0 })` -> fast atomic WritePosEx move! IMPORTANT: max speed is `3400` (never use 0 or >3400!).
- `await robot.gripper(openFrac, duration = 0.4)` -> `0.0` (closed) to `1.0` (open)
- `await robot.look(panDeg, tiltDeg, duration = 0.6)` -> aim wrist camera: `panDeg` (-70..70), `tiltDeg` (-60..60, positive looks UP)
- `await robot.wave(cycles = 2)` -> quick friendly wave
- `await robot.park()` -> smoothly returns arm to resting pose and disables torque (ONLY park when asked to stop/park/rest; otherwise stay lifted & ready!)
- `await robot.sleep(seconds)` -> cancellable sleep
- `await robot.say(text)` -> inject a short live commentary update into GPT-Live-1.2's voice right away (great for narrating mid-sequence!)

### SO-101 Joint Map & Calibrated Geometry (4096 ticks = 360°, ~11.4 ticks/deg):
- `shoulder_pan` (ID 1): center `2047` (range ~788..3306). Higher/lower pans left/right.
- `shoulder_lift` (ID 2): parked back ~`950`, upright balanced ~`1860..2047`, leaning forward >`2150` (avoid >`2450` so you don't hit the desk!).
- `elbow_flex` (ID 3): folded back ~`3140`, neutral raised ~`2080`, extended higher ~`1600`.
- `wrist_flex` (ID 4): center `2047` (range ~882..3213). Lower (~`1400`) pitches UP; higher (~`2700`) pitches DOWN. Lightweight & super fast!
- `wrist_roll` (ID 5): center `2047` (range ~133..3962). `3050` is +90° sideways; `1050` is -90°.
- `gripper` (ID 6): closed ~`1361`, open ~`2734`.

### Rules for Cooking:
1. Check `robot.state()` or current state provided. If the arm is parked (`shoulder_lift < 1400` or `!is_lifted`), call `await robot.lift()` first!
2. You have full creative freedom to compose smooth, expressive, multi-step JS choreography (loops, sinusoidal waves, curious camera scanning, nodding, gripper chomps, reacting to what you see in the attached wrist camera image!).
3. Keep every single `run_js` script under ~12 seconds so interaction feels super snappy and live.
4. Hardware safety: every move is automatically clamped to EEPROM limits and voltage-monitored, and you should never slam the shoulder forward into the table (`shoulder_lift` <= 2350 unless carefully elevated).
5. After executing your JS code, reply with a concise 1-2 sentence summary of what you did and observed so GPT-Live-1.2 can narrate it naturally aloud."""

RUN_JS_TOOL_CHAT = {
    "type": "function",
    "function": {
        "name": "run_js",
        "description": "Execute async JavaScript code live in the persistent Node.js REPL connected to the physical SO-101 robot arm.",
        "parameters": {
            "type": "object",
            "properties": {
                "explanation": {
                    "type": "string",
                    "description": "Brief 3-8 word summary of what this JS snippet does.",
                },
                "code": {
                    "type": "string",
                    "description": "Async JavaScript body (top-level await allowed; use `robot.*` API and optional `return` value).",
                },
            },
            "required": ["code"],
        },
    },
}

REALISTIC_PROMPTS = [
    ("user: Can you look left and give me a quick friendly wave?", "Execute the robot action requested in the live conversation."),
    ("user: Nod yes twice and open your gripper wide.", "Execute the robot action requested in the live conversation."),
    ("user: Tilt your wrist camera up a bit to look around.", "Execute the robot action requested in the live conversation."),
    ("user: Do a quick curious tilt to the right then back to center.", "Execute the robot action requested in the live conversation."),
    ("user: Chomp your gripper twice and pan slightly right.", "Execute the robot action requested in the live conversation."),
]


def make_synthetic_wrist_frame() -> tuple[str, int]:
    rng = random.Random(42)
    width, height = 480, 360
    img = Image.new("RGB", (width, height), (32, 36, 44))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 220, width, height], fill=(128, 102, 78))
    draw.rectangle([40, 30, 260, 195], fill=(22, 26, 36), outline=(80, 90, 110), width=3)
    draw.rectangle([310, 150, 390, 260], fill=(190, 65, 55), outline=(230, 210, 200), width=2)
    for _ in range(450):
        x0 = rng.randint(0, width - 20)
        y0 = rng.randint(0, height - 20)
        x1 = x0 + rng.randint(4, 24)
        y1 = y0 + rng.randint(4, 24)
        col = (rng.randint(25, 225), rng.randint(25, 225), rng.randint(25, 225))
        draw.rectangle([x0, y0, x1, y1], fill=col)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=72)
    raw = buf.getvalue()
    data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    return data_url, len(raw)


def elapsed(start):
    return round(1000 * (time.perf_counter() - start), 3)


def stats(values):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return {"n": 0}
    return {
        "n": len(ordered), "min_ms": ordered[0], "max_ms": ordered[-1],
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def metrics(rows, keys):
    return {key: stats(row.get(key) for row in rows) for key in keys}


def parse_log_file(path):
    sessions, errors, seen = [], Counter(), set()
    duplicates = malformed = line_no = 0
    pattern = re.compile(r'^\[(?:sideband|datachannel)\] ([^:]+): (.*)')
    with path.open(errors="replace") as stream:
        for line_no, line in enumerate(stream, 1):
            match = pattern.match(line)
            if not match:
                continue
            kind, raw = match.groups()
            if kind == "session.started":
                sessions.append([])
                continue
            if kind not in {"session.input_transcript.delta", "session.delegation.created",
                            "session.thinking.appended", "session.commentary.appended", "error"}:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                malformed += 1
                continue
            identity = event.get("event_id")
            if identity and identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
            if kind == "error":
                errors[event["error"].get("code", "unspecified")] += 1
                continue
            if not sessions:
                sessions.append([])
            sessions[-1].append((line_no, event))

    windows = []
    for session, events in enumerate(sessions, 1):
        boundaries = [index for index, (_, event) in enumerate(events)
                      if event["type"] == "session.delegation.created"]
        previous = 0
        for index, stop in zip(boundaries, boundaries[1:] + [len(events)]):
            line, delegation = events[index]
            offset = delegation["offset_ms"]
            transcript = [event["end_ms"] for _, event in events[previous:index]
                          if event["type"] == "session.input_transcript.delta" and event["delta"].strip()]
            previous = index + 1
            speech = transcript[-1] if transcript else None
            next_offset = events[stop][1]["offset_ms"] if stop < len(events) else math.inf
            following = [(event["type"], event["start_ms"]) for _, event in events[index+1:stop]
                         if offset <= event.get("start_ms", -1) < next_offset]
            thinking = next((stamp for kind, stamp in following if kind == "session.thinking.appended"), None)
            comments = [stamp for kind, stamp in following if kind == "session.commentary.appended"]
            after = next((stamp for stamp in comments if thinking is not None and stamp > thinking), None)
            valid_speech = speech is not None and 0 <= offset - speech <= 4000
            windows.append({
                "session": session, "line": line, "input_end_ms": speech, "delegation_ms": offset,
                "thinking_ms": thinking, "commentary_ms": comments,
                "input_to_delegation_ms": offset - speech if valid_speech else None,
                "delegation_to_thinking_ms": thinking - offset if thinking is not None else None,
                "thinking_to_commentary_ms": after - thinking if after is not None else None,
                "delegation_to_commentary_ms": after - offset if after is not None else None,
                "input_to_commentary_ms": after - speech if valid_speech and after is not None else None,
            })
    chain = [row for row in windows if row["input_to_commentary_ms"] is not None]
    keys = [key for key in windows[0] if "_to_" in key] if windows else []
    return {"file": path.name, "lines": line_no, "sessions": len(sessions),
            "errors": dict(errors), "duplicates": duplicates, "malformed": malformed,
            "metrics": metrics(windows, keys), "complete_chains": metrics(chain, keys), "windows": windows}


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def local_reads(count):
    rows = []
    reference = None

    def check_state(state):
        nonlocal reference
        positions = state.get("positions", {})
        ensure(state.get("connected") and len(positions) == 6 and len(state.get("temps_c", {})) == 6,
               "incomplete_state")
        if reference is None:
            reference = state
        ensure(all(abs(value - reference["positions"][joint]) <= 5 for joint, value in positions.items())
               and state["torque_enabled"] == reference["torque_enabled"], "robot_activity")

    with httpx.Client(base_url=LOCAL, timeout=2, trust_env=False) as client:
        with connect("ws://127.0.0.1:8787/ws/ui", open_timeout=3, close_timeout=1, proxy=None) as ui:
            def monitor(wait):
                try:
                    while True:
                        event = json.loads(ui.recv(timeout=wait))
                        if event["type"] == "robot_state":
                            check_state(event["data"])
                        elif event["type"] in {"repl_start", "repl_result"}:
                            ensure(event["data"].get("source") == "user" and event["data"].get("code") == READ,
                                   "other_repl_activity")
                        else:
                            raise ValueError("server_activity")
                except TimeoutError:
                    return

            initial = json.loads(ui.recv(timeout=2))
            ensure(initial["type"] == "robot_state", "unknown_state")
            check_state(initial["data"])
            link = json.loads(ui.recv(timeout=2))
            ensure(link["type"] == "sideband" and link["data"]["connected"] is False, "live_session")
            monitor(0.5)
            for index in range(count + 1):
                start = time.perf_counter()
                state = client.get("/api/robot/state").raise_for_status().json()
                read = elapsed(start)
                check_state(state)
                monitor(0.003)
                start = time.perf_counter()
                result = client.post("/api/repl", json={"code": READ}).raise_for_status().json()
                repl = elapsed(start)
                ensure(result.get("ok") is True, "repl_failed")
                check_state(result["result"])
                row = {"get_ms": read, "post_ms": repl, "vm_including_state_ms": result["durationMs"],
                       "local_total_ms": round(read + repl, 3)}
                if index:
                    rows.append(row)
                else:
                    warmup = row
                monitor(0.04)
    return {"warmup": warmup, "trials": rows, "metrics": metrics(rows, rows[0])}


def pacing(count=12, tick=0.04):
    samples = {"wait_overshoot_ms": [], "sleep_overshoot_ms": [],
               "wait_after_signal_ms": [], "sleep_after_signal_ms": []}
    for _ in range(count):
        for name in ("sleep", "wait"):
            flag = threading.Event()
            pause = flag.wait if name == "wait" else time.sleep
            start = time.perf_counter()
            pause(tick)
            samples[name + "_overshoot_ms"].append(round(elapsed(start) - tick * 1000, 3))
            signal = []

            def interrupt():
                signal.append(time.perf_counter())
                flag.set()

            timer = threading.Timer(tick / 4, interrupt)
            timer.start()
            pause(tick)
            end = time.perf_counter()
            timer.join()
            if end >= signal[0]:
                samples[name + "_after_signal_ms"].append(round(1000 * (end - signal[0]), 3))
    return {"tick_ms": tick * 1000, "signal_at_ms": tick * 250,
            "metrics": {name: stats(values) for name, values in samples.items()}}


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ANGLES = (2045, 1860, 2120, 2047, 2047, 1850)
FIXTURE = {
    "connected": True, "is_lifted": True, "torque_enabled": True, "min_voltage": 5.1,
    "positions": dict(zip(JOINTS, ANGLES)), "positions_by_id": dict(enumerate(ANGLES, 1)),
    "temps_c": dict.fromkeys(JOINTS, 31),
    "limits": dict(zip(JOINTS, [(788,3306), (866,3228), (952,3143), (882,3213), (133,3962), (1361,2734)])),
}
TOOL = {"type": "function", **RUN_JS_TOOL_CHAT["function"]}
CASES = {
    "chat_cold_img": (BASE, "cold", "default", True),
    "chat_warm_img": (BASE, "warm", "default", True),
    "chat_warm_text": (BASE, "warm", "default", False),
    "sol_default_img": (SOL, "warm", "default", True),
    "sol_fast_img": (SOL, "warm", "fast", True),
    "sol_ultra_img": (SOL, "warm", "ultrafast", True),
    "sol_ultra_cold_img": (SOL, "cold", "ultrafast", True),
    "sol_ultra_text": (SOL, "warm", "ultrafast", False),
    "ws_ultra_img": (SOL, "ws", "ultrafast", True),
    "ws_ultra_text": (SOL, "ws", "ultrafast", False),
    "ws_direct_img": (SOL, "ws", "ultrafast", True),
}


def request_body(case, index, frame, effort="low"):
    model, _, tier, image = CASES[case]
    transcript, prompt = REALISTIC_PROMPTS[index % len(REALISTIC_PROMPTS)]
    text = (f"User / Live Request: {prompt}\n\nRecent GPT-Live conversation:\n{transcript}\n\n"
            f"Current SO-101 robot telemetry:\n{json.dumps(FIXTURE, indent=2)}")
    common = {"model": model, "store": False, "parallel_tool_calls": False, "tool_choice": "required"}
    if model == BASE:
        content = [{"type": "text", "text": text}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": frame, "detail": "low"}})
        return {**common, "messages": [{"role": "system", "content": CODER_SYSTEM_PROMPT},
                                      {"role": "user", "content": content}],
                "tools": [RUN_JS_TOOL_CHAT], "stream_options": {"include_usage": True},
                "max_completion_tokens": 512}
    content = [{"type": "input_text", "text": text}]
    if image:
        content.append({"type": "input_image", "image_url": frame, "detail": "low"})
    data = {**common, "service_tier": tier, "reasoning": {"effort": effort},
            "instructions": CODER_SYSTEM_PROMPT, "max_output_tokens": 512, "tools": [TOOL],
            "input": [{"role": "user", "content": content}]}
    if case == "ws_direct_img":
        for key in ("tools", "parallel_tool_calls", "tool_choice"):
            data.pop(key)
        data["instructions"] = CODER_SYSTEM_PROMPT.split("5. After executing")[0] + (
            "5. Return only the async JavaScript body for run_js, no Markdown, tool wrapper or summary.")
    return data


def summary_body(body, call, frame):
    result = json.dumps({"repl": {"ok": True, "logs": [], "result": None, "durationMs": 800},
                         "robot_state": {key: FIXTURE[key] for key in ("is_lifted", "min_voltage", "positions")}})
    summary = {**body, "tool_choice": "none"}
    if body["model"] == BASE:
        summary["messages"] = body["messages"] + [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": result},
            {"role": "user", "content": [{"type": "text", "text": "Summarize briefly."},
                                          {"type": "image_url", "image_url": {"url": frame, "detail": "low"}}]},
        ]
    else:
        summary["previous_response_id"] = call["response_id"]
        summary["input"] = [
            {"type": "function_call_output", "call_id": call["id"], "output": result},
            {"role": "user", "content": [{"type": "input_text", "text": "Summarize briefly."},
                                          {"type": "input_image", "image_url": frame, "detail": "low"}]},
        ]
    return summary


def http_events(client, body, timing):
    starts = {}

    def trace(name, _info):
        category, phase, point = name.split(".", 2)
        if category == "connection" and phase in ("connect_tcp", "start_tls"):
            if point == "started":
                starts[phase] = time.perf_counter()
            elif point == "complete":
                timing[phase + "_ms"] = elapsed(starts[phase])

    path = "/chat/completions" if body["model"] == BASE else "/responses"
    with client.stream("POST", API + path, json={**body, "stream": True}, extensions={"trace": trace}) as response:
        response.raise_for_status()
        timing["transport"] = response.http_version
        timing["setup_ms"] = round(timing.get("connect_tcp_ms", 0) + timing.get("start_tls_ms", 0), 3)
        for line in response.iter_lines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    yield {"type": "chat.done"}
                    continue
                if chunk:
                    yield json.loads(chunk)


def ws_events(socket, body, timing):
    timing["transport"] = "WebSocket"
    deadline = time.monotonic() + 30
    socket.send(json.dumps({"type": "response.create", **body}, separators=(",", ":")))
    while True:
        event = json.loads(socket.recv(timeout=max(0, deadline - time.monotonic())))
        yield event
        if event["type"] in {"response.completed", "response.failed", "response.incomplete", "error"}:
            return


def generate(channel, body, mode):
    timing = {}
    stream = http_events if isinstance(channel, httpx.Client) else ws_events
    is_chat = body["model"] == BASE
    call, usage, parts = {}, {}, []
    finished = terminal = False
    started = time.perf_counter()
    for event in stream(channel, body, timing):
        now = elapsed(started)
        timing.setdefault("first_event_ms", now)
        kind = event.get("type")
        piece = ""
        if is_chat:
            terminal |= kind == "chat.done"
            usage = event.get("usage") or usage
            if event.get("service_tier"):
                timing["tier"] = event["service_tier"]
            for choice in event.get("choices", []):
                chunk = choice["delta"]
                if mode == "tool":
                    for tool in chunk.get("tool_calls") or []:
                        ensure(tool["index"] == 0, "multiple_tool_calls")
                        if tool.get("id"):
                            call["id"] = tool["id"]
                        function = tool.get("function", {})
                        if function.get("name"):
                            call["name"] = function["name"]
                        piece += function.get("arguments", "")
                else:
                    piece = chunk.get("content")
                if choice.get("finish_reason") == ("tool_calls" if mode == "tool" else "stop"):
                    timing["ready_ms"] = now
                    finished = True
        elif kind in {"error", "response.failed", "response.incomplete"}:
            raise ValueError("invalid_stream_terminal")
        elif kind == ("response.function_call_arguments.delta" if mode == "tool" else "response.output_text.delta"):
            piece = event.get("delta")
        elif kind == ("response.function_call_arguments.done" if mode == "tool" else "response.output_text.done"):
            timing["ready_ms"] = now
            finished = True
        elif kind == "response.completed":
            response = event["response"]
            terminal = response["status"] == "completed"
            timing["tier"] = response.get("service_tier")
            ensure(timing["tier"] == body["service_tier"], "tier_mismatch")
            usage = response.get("usage") or {}
            if mode == "tool":
                calls = [item for item in response["output"] if item["type"] == "function_call"]
                ensure(len(calls) == 1 and calls[0]["arguments"] == "".join(parts), "tool_stream_mismatch")
                call = {"name": calls[0]["name"], "id": calls[0]["call_id"], "response_id": response["id"]}
        if piece:
            timing.setdefault("ttft_ms", now)
            parts.append(piece)
    timing["total_ms"] = elapsed(started)
    ensure(finished and terminal and parts, "missing_output_or_terminal")
    text = "".join(parts)
    if mode == "tool":
        ensure(call.get("name") == "run_js" and call.get("id"), "wrong_tool")
        code = json.loads(text)["code"]
        ensure(isinstance(code, str) and code.strip(), "missing_js")
        if is_chat:
            call = {"id": call["id"], "type": "function", "function": {"name": "run_js", "arguments": text}}
    elif mode == "direct":
        ensure("robot." in text and "```" not in text, "not_direct_code")
    timing["output_chars"] = len(text)
    timing["output_tokens"] = usage.get("output_tokens", usage.get("completion_tokens"))
    timing["cached_tokens"] = (usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return timing, call


def failure(error):
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP_{error.response.status_code}"
    if type(error) is ValueError and re.fullmatch("[a-z_]{1,40}", str(error)):
        return str(error)
    return type(error).__name__


def benchmark(trials, report, save, selected=None):
    secret = os.environ.get("OPENAI_API_KEY_FILE")
    key = Path(secret).read_text().strip() if secret else os.environ.get("OPENAI_API_KEY", "").strip()
    ensure(key, "missing_key")
    headers = {"Authorization": "Bearer " + key}
    frame, size = make_synthetic_wrist_frame()
    rng = random.Random(101)
    results = report.setdefault("api", {"synthetic_jpeg_bytes": size, "store": False, "trials": [], "warmups": []})
    cases = {name: spec for name, spec in CASES.items() if not selected or name in selected}
    models = {spec[0] for spec in cases.values()}

    def http(model):
        return httpx.Client(http2=model == SOL, headers=headers, trust_env=False, timeout=30,
                            limits=httpx.Limits(max_connections=1, keepalive_expiry=100))

    with ExitStack() as stack:
        clients = {model: stack.enter_context(http(model)) for model in models}
        if SOL in models:
            probe = request_body("sol_ultra_text", 0, frame, effort="none")
            response = clients[SOL].post(API + "/responses", json=probe)
            error = response.json().get("error") or {}
            results["effort_none"] = {"status": response.status_code, "param": error.get("param"), "code": error.get("code")}
            print("effort=none", results["effort_none"], flush=True)
            ensure(response.status_code in (200, 400), "probe_failed")
            if response.is_success and "sol_ultra_img" in cases:
                cases["sol_ultra_img_none"] = CASES["sol_ultra_img"]
        warmups = ["chat_warm_text"] if any(name.startswith("chat_warm") for name in cases) else []
        if any(spec[1] == "ws" for spec in cases.values()):
            started = time.perf_counter()
            socket = stack.enter_context(connect("wss://api.openai.com/v1/responses", additional_headers=headers,
                                                 open_timeout=12, close_timeout=2, proxy=None))
            results["ws_open_ms"] = elapsed(started)
            warmups.append("ws_ultra_text")
        for warmup in warmups:
            channel = clients[BASE] if warmup.startswith("chat") else socket
            timing, _ = generate(channel, request_body(warmup, 0, frame), "tool")
            results["warmups"].append(timing)
        for index in range(trials):
            for case in rng.sample(list(cases), len(cases)):
                model, path, tier, image = cases[case]
                row = {"trial": index + 1, "case": case, "model": model, "image": image,
                       "requested_tier": tier, "path": path}
                source = case.removesuffix("_none")
                effort = "none" if case.endswith("_none") else "low"
                body = request_body(source, index, frame, effort)
                mode = "direct" if case == "ws_direct_img" else "tool"
                try:
                    with ExitStack() as trial:
                        channel = socket if path == "ws" else clients[model]
                        if path == "cold":
                            channel = trial.enter_context(http(model))
                        timing, call = generate(channel, body, mode)
                        row.update(timing)
                        if path == "warm" and timing["setup_ms"]:
                            row["excluded"] = "reconnected"
                        if case in ("chat_cold_img", "chat_warm_img", "ws_ultra_img"):
                            summary_channel = trial.enter_context(http(model)) if path == "cold" else channel
                            row["summary"], _ = generate(summary_channel, summary_body(body, call, frame), "summary")
                            row["two_turn_ms"] = round(timing["total_ms"] + row["summary"]["total_ms"], 3)
                except Exception as exc:
                    row["summary_error" if "total_ms" in row else "error"] = failure(exc)
                results["trials"].append(row)
                save()
                print(index + 1, case, row.get("ttft_ms"), row.get("total_ms"), row.get("two_turn_ms", ""),
                      row.get("error") or row.get("summary_error") or row.get("excluded", ""), flush=True)
                if row.get("error") in {"HTTP_401", "HTTP_403", "HTTP_429", "TimeoutError"}:
                    raise RuntimeError("request_stopped")


def summarize(report):
    trials = [row for row in report["api"]["trials"] if not row.get("excluded") and "total_ms" in row]
    groups = {}
    for case in sorted({row["case"] for row in trials}):
        runs = [row for row in trials if row["case"] == case]
        group = metrics(runs, ["ttft_ms", "ready_ms", "total_ms", "two_turn_ms", "setup_ms"])
        group["summary_ms"] = stats(row.get("summary", {}).get("total_ms") for row in runs)
        groups[case] = group
    report["api"]["metrics"] = groups
    pairs = {}
    for first, second in [("chat_cold_img", "ws_ultra_img"), ("chat_warm_img", "ws_ultra_img"),
                          ("sol_ultra_img", "ws_ultra_img"), ("sol_ultra_cold_img", "sol_ultra_img"),
                          ("chat_warm_img", "chat_warm_text"), ("sol_ultra_img", "sol_ultra_text"),
                          ("ws_ultra_img", "ws_ultra_text"), ("ws_ultra_img", "ws_direct_img")]:
        left, right = [{row["trial"]: row["total_ms"] for row in trials if row["case"] == name}
                       for name in (first, second)]
        matched = sorted(left.keys() & right.keys())
        differences = [round(left[key] - right[key], 3) for key in matched]
        pairs[first + "_minus_" + second] = {"deltas_ms": differences, **stats(differences)}
    report["api"]["paired"] = pairs
    local = report.get("local", {}).get("metrics", {}).get("local_total_ms", {}).get("p50_ms")
    if local is not None:
        report["read_path_estimates"] = {}
        for case, group in groups.items():
            first = group["total_ms"]["p50_ms"]
            report["read_path_estimates"][case] = {
                "sum_of_medians_ms": round(first + local, 3),
                "api_percent": round(100 * first / (first + local), 2),
            }


def wire_estimates():
    results = {}
    for name, width in (("position", 2), ("position_speed_accel", 7)):
        individual = 6 * (6 + 1 + width + 6)
        broadcast = 6 + 2 + 6 * (1 + width)
        results[name] = {"six_acknowledged_bytes": individual, "sync_write_bytes": broadcast,
                         "ideal_wire_saving_ms": (individual - broadcast) * 10 / 1000}
    return {"baud": 1_000_000, "bits_per_byte": 10, "assumed_ack_bytes": 6, "estimates": results}


def main():
    parser = argparse.ArgumentParser(description="Read-only SO-101 latency bench. Generated code is never executed.")
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--local", action="store_true", help="Read idle hardware via :8787. Manual REPL resets cancellation on older servers.")
    parser.add_argument("--api", action="store_true", help="Use paid API with synthetic fixtures and OPENAI_API_KEY_FILE or OPENAI_API_KEY")
    parser.add_argument("--trials", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--cases", choices=CASES, nargs="+", help="Limit --api to named cases")
    parser.add_argument("--output", type=Path, default=HERE / "latency_profile_results.json")
    args = parser.parse_args()
    if not (args.logs or args.api or args.local):
        parser.error("provide log paths, --api or --local")
    if args.cases and not args.api:
        parser.error("--cases requires --api")
    if args.output.exists():
        parser.error("choose a new --output path to preserve past measurements")
    report = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "logs": [], "errors": {}}

    def save():
        pending = args.output.with_suffix(".partial.json")
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(args.output)

    for path in args.logs:
        log = parse_log_file(path)
        report["logs"].append(log)
        print(path.name, "delegations", len(log["windows"]), "complete chains", log["complete_chains"], flush=True)
    if args.local:
        try:
            report["local"] = local_reads(12)
            print("local", report["local"]["metrics"], flush=True)
        except Exception as exc:
            report["errors"]["local"] = failure(exc)
        report["pacing"] = pacing()
        report["wire_model"] = wire_estimates()
    save()
    if args.api:
        try:
            benchmark(args.trials, report, save, args.cases)
        except Exception as exc:
            report["errors"]["api"] = failure(exc)
        if "api" in report:
            summarize(report)
            for case, group in report["api"]["metrics"].items():
                print(case, "n", group["total_ms"]["n"], "TTFT", group["ttft_ms"]["p50_ms"],
                      "total", group["total_ms"]["p50_ms"], "two-turn", group["two_turn_ms"].get("p50_ms"))
            failures = [row for row in report["api"]["trials"] if row.get("error") or row.get("summary_error")]
            if failures:
                report["errors"]["failed_trials"] = len(failures)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    print(args.output, report["errors"], flush=True)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
