"""Standalone MuJoCo voice session. Only the GPT Responses transport is shared with hardware."""
import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import websockets

from live_robot_server import ResponsesWSClient
from robot_controller import MotionCancelled
from .controller import SimController
from .presets import VOICE_INSTRUCTIONS, dispatch
from .routes import register
from .skills import compile_skills

HERE = Path(__file__).resolve().parent
PORT = 8788
LIVE_MODEL = os.environ.get("GPT_LIVE_MODEL", "gpt-live-1.2")
CODER_MODEL = os.environ.get("GPT_CODER_MODEL", "gpt-6.2-sol")
CODER_SERVICE_TIER = os.environ.get("GPT_CODER_SERVICE_TIER", "ultrafast")
CODER_REASONING_EFFORT = os.environ.get("GPT_CODER_REASONING_EFFORT", "low")
STOP_WORD = re.compile(r"\b(?:stop|cancel|freeze|park)\b", re.IGNORECASE)


def load_api_key():
    filename = os.environ.get("OPENAI_API_KEY_FILE")
    if filename:
        return Path(filename).read_text().strip()
    return os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("OPEN_API_KEY", "").strip()


class SimulatorApp:
    def __init__(self, *, offline=False):
        self.api_key = "" if offline else load_api_key()
        self.robot = SimController()
        self.live_instructions = VOICE_INSTRUCTIONS
        self.last_sequence = []
        self.preset_settings = {"model": CODER_MODEL, "service_tier": CODER_SERVICE_TIER,
                                "reasoning": {"effort": CODER_REASONING_EFFORT}}
        self.responses = ResponsesWSClient(self.api_key)
        self.ui_clients: set[web.WebSocketResponse] = set()
        self.latest_frame_data_url: str | None = None
        self.latest_frame_ts: float = 0.0
        self.transcript: list[dict[str, str]] = []
        self._delta_buf: dict[str, str] = {"user": "", "assistant": ""}
        self._seen_event_ids: dict[Any, None] = {}
        self._seen_delegations: set[str] = set()
        self.last_end = -1
        self._sim_frame = None
        self.epoch = 0
        self._words = ""
        self._stopped = False
        self._closing = False
        self._park_task: asyncio.Task | None = None
        self._park_failed = False
        self._motion_lock = asyncio.Lock()
        self.sideband_ws: Any = None
        self.sideband_task: asyncio.Task | None = None
        self.active_session_id: str | None = None
        self.cook_lock = asyncio.Lock()
        self.active_cook_task: asyncio.Task | None = None
        self.last_cook_result: dict[str, Any] | None = None

    async def broadcast_ui(self, event_type: str, payload: Any) -> None:
        if not self.ui_clients:
            return
        msg = json.dumps({"type": event_type, "ts": time.time(), "data": payload})

        async def send(ws):
            try:
                await asyncio.wait_for(ws.send_str(msg), 0.5)
            except Exception:
                self._ui_gone(ws)

        await asyncio.gather(*(send(ws) for ws in self.ui_clients))

    def _ui_gone(self, ws) -> None:
        if ws not in self.ui_clients:
            return
        self.ui_clients.remove(ws)
        if not self.ui_clients and not self._closing:
            if self.active_session_id:
                self._end_session(self.active_session_id)
            else:
                self._request_park()

    async def send_sideband(self, obj: dict[str, Any]) -> bool:
        if self.sideband_ws is None:
            return False
        try:
            await asyncio.wait_for(self.sideband_ws.send(json.dumps(obj)), 1)
            return True
        except Exception as e:
            await self.broadcast_ui("log", {"level": "warn", "text": f"Sideband send failed: {e}"})
            return False

    def _record_transcript(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.transcript.append({"role": role, "text": text})
        if len(self.transcript) > 24:
            self.transcript = self.transcript[-24:]

    def _end_session(self, session_id: str) -> None:
        if not session_id or session_id != self.active_session_id:
            return
        self.active_session_id = self.sideband_ws = None
        self._request_park()
        if self.sideband_task and self.sideband_task is not asyncio.current_task():
            self.sideband_task.cancel()

    async def attach_sideband(self, session_id: str) -> None:
        if self.active_session_id or self._blocked():
            raise web.HTTPConflict(text="Session active or robot inhibited")
        self._seen_event_ids.clear()
        self.last_end = -1
        self._sim_frame = None
        self._words = ""
        self._stopped = False
        self._delta_buf = {"user": "", "assistant": ""}
        self.transcript.clear()
        self.active_session_id = session_id
        self.sideband_task = asyncio.create_task(self._sideband_loop(session_id))

    def _busy(self) -> bool:
        task = self.active_cook_task
        return bool(task and not task.done())

    def _blocked(self) -> bool:
        return self._closing or self._park_failed or self.robot.fault is not None or bool(self._park_task and not self._park_task.done())

    def _preempt(self) -> None:
        self.robot.cancel_event.set()
        self.epoch += 1
        if self._busy() and self.active_cook_task is not asyncio.current_task() and not self.active_cook_task.cancelling():
            self.active_cook_task.cancel()

    def _request_park(self) -> asyncio.Task:
        self._preempt()
        self.last_sequence = []
        self._words = ""
        self._delta_buf["user"] = ""
        if self._park_task is None or self._park_task.done():
            self._park_task = asyncio.create_task(self._park())
        return self._park_task

    async def _park(self) -> dict[str, Any]:
        try:
            state = await asyncio.to_thread(self.robot.stop_and_park)
            self._park_failed = not state.get("connected") or state.get("torque_enabled") is not False or state.get("is_lifted") is not False
        except Exception as exc:
            self._park_failed = True
            state = {"error": str(exc)}
        text = "Park not confirmed. Check the arm." if self._park_failed else "Parked. Torque disabled."
        print(f"[stop] {text}", flush=True)
        await self.broadcast_ui("robot_state", state)
        await self.broadcast_ui("cook_status", {"running": False, "summary": text, "parked": not self._park_failed})
        return {"ok": not self._park_failed, "state": state}

    def _check_epoch(self, epoch: int) -> None:
        if epoch != self.epoch or self._blocked():
            raise MotionCancelled("Interrupted")

    def _start_cook(self, prompt: str, delegation_id: str | None = None, read_only: bool = False) -> asyncio.Task:
        task = asyncio.create_task(self.run_presets(prompt, delegation_id, epoch=self.epoch, read_only=read_only))
        self.active_cook_task = task
        return task

    def _input_delta(self, delta: str, end_ms: int) -> None:
        if self._stopped and not self._blocked() and end_ms - self.last_end > 750:
            self._words = ""
            self._stopped = False
        self._words = (self._words + delta)[-2048:]
        if not delta.strip():
            return
        self.last_end = end_ms
        if not self._stopped and (STOP_WORD.search(self._words) or STOP_WORD.search(delta)):
            self._stopped = True
            self._request_park()
        elif self._busy() or self._motion_lock.locked():
            self._preempt()

    async def _delegate(self, evt: dict[str, Any]) -> None:
        delegation = evt.get("delegation") or {}
        key = delegation.get("id") or evt.get("delegation_id") or evt.get("id")
        if not key or delegation.get("target", "client") != "client" or key in self._seen_delegations:
            return
        self._seen_delegations.add(key)
        offset = evt.get("offset_ms", delegation.get("offset_ms", self.last_end))
        # Live sometimes emits the handoff at the start of its final 200 ms
        # transcript frame. Only coalesce that exact adjacent pair in MuJoCo.
        same_frame = self._sim_frame == (offset, self.last_end)
        self._sim_frame = None
        stale = not isinstance(offset, (float, int)) or (offset < self.last_end and not same_frame)
        prompt = self._words.strip()
        accepted = not stale and prompt and not self._stopped and not self._blocked() and not self._busy()
        if not stale:
            self._words = ""
            self._stopped = False
            for role, text in self._delta_buf.items():
                self._record_transcript(role, text)
                self._delta_buf[role] = ""
        if accepted:
            self._start_cook(prompt, key)
        await self.send_sideband({
            "type": "session.thinking.append", "delegation_id": key,
            "content": "" if accepted else "No new action. Do not repeat a motion.",
        })

    async def _handle_live_event(self, evt: dict[str, Any], source: str = "sideband") -> None:
        etype = evt.get("type", "")
        if self._closing or not etype or "audio.delta" in etype or "audio.append" in etype:
            return
        if etype == "session.closed":
            self._end_session(self.active_session_id)
            return
        eid = evt.get("event_id")
        delta = evt.get("delta")
        speech = etype == "session.input_transcript.delta" and isinstance(delta, str)
        if speech:
            end_ms = evt.get("end_ms", self.last_end)
            if not isinstance(end_ms, (int, float)) or end_ms < self.last_end:
                return
            if "end_ms" in evt:
                eid = (etype, evt.get("start_ms"), end_ms, delta)
        if eid:
            if eid in self._seen_event_ids:
                return
            self._seen_event_ids[eid] = None
            if len(self._seen_event_ids) > 500:
                self._seen_event_ids.pop(next(iter(self._seen_event_ids)))

        if etype != "session.delegation.created":
            self._sim_frame = None
        if speech:
            # A sentence terminator can arrive after Live has already handed off.
            if not self._words.strip() and delta.strip() in (".", "!", "?"):
                return
            start_ms = evt.get("start_ms")
            if (delta.strip() and isinstance(start_ms, (int, float))
                    and start_ms >= self.last_end and end_ms - start_ms == 200):
                self._sim_frame = (start_ms, end_ms)
            epoch = self.epoch
            self._input_delta(delta, end_ms)
            self._delta_buf["user"] = (self._delta_buf["user"] + delta)[-2048:]
            if delta.strip():
                await self.broadcast_ui("heard", {"text": self._words.strip()})
            if epoch != self.epoch:
                await self.broadcast_ui("cook_status", {"running": False, "summary": "Parking..." if self._stopped else "Interrupted."})
            return
        if etype == "session.delegation.created":
            await self._delegate(evt)
            return

        print(f"[{source}] {etype}", flush=True)

        role = "user" if ("input" in etype or evt.get("role") == "user") else "assistant"

        if isinstance(delta, str) and ("transcript" in etype or "text" in etype):
            self._delta_buf[role] += delta
            return

        # Extract completed transcript text from common OpenAI Live / Realtime event shapes
        txt = (
            evt.get("transcript")
            or evt.get("text")
            or (evt.get("item", {}) if isinstance(evt.get("item"), dict) else {}).get("transcript")
            or (evt.get("content", {}) if isinstance(evt.get("content"), dict) else {}).get("transcript")
        )
        if not txt and ("done" in etype or "completed" in etype) and self._delta_buf.get(role):
            txt = self._delta_buf[role]
            self._delta_buf[role] = ""

        if isinstance(txt, str) and txt.strip():
            self._delta_buf[role] = ""
            self._record_transcript(role, txt)
            await self.broadcast_ui("transcript", {"role": role, "text": txt.strip()})

    async def _sideband_loop(self, session_id: str) -> None:
        url = f"wss://api.openai.com/v1/live/sessions/{session_id}/attach"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with websockets.connect(url, additional_headers=headers, close_timeout=1) as ws:
                if self.active_session_id != session_id:
                    return
                self.sideband_ws = ws
                await self.broadcast_ui("sideband", {"connected": True, "session_id": session_id})
                async for raw in ws:
                    if self.active_session_id != session_id:
                        break
                    evt = json.loads(raw)
                    await self._handle_live_event(evt, source="sideband")
                    if evt.get("type") == "session.closed":
                        await self.broadcast_ui("log", {"level": "info", "text": "GPT-Live session closed."})
                        break
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._end_session(session_id)
            await self.broadcast_ui("log", {"level": "error", "text": f"Sideband error: {e}"})
        finally:
            self._end_session(session_id)
            if not self.active_session_id:
                await self.broadcast_ui("sideband", {"connected": False, "session_id": session_id})

    def _frame(self) -> list[dict[str, Any]]:
        if self.latest_frame_data_url and time.time() - self.latest_frame_ts < 10:
            return [{"type": "input_image", "image_url": self.latest_frame_data_url, "detail": "low"}]
        return []

    async def run_presets(self, prompt: str, delegation_id: str | None = None, *,
                          epoch: int | None = None, read_only: bool = False) -> dict[str, Any]:
        epoch = self.epoch if epoch is None else epoch
        plan = compile_skills({"steps": [{"op": "state"}]}) if read_only else None
        return await dispatch(self, epoch, plan=plan, prompt=prompt, delegation_id=delegation_id)

    async def handle_index(self, request: web.Request) -> web.Response:
        return web.FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})

    async def handle_ws_ui(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=5)
        await ws.prepare(request)
        self.ui_clients.add(ws)
        try:
            state = await asyncio.to_thread(self.robot.state)
            async with asyncio.timeout(1):
                await ws.send_json({"type": "robot_state", "ts": time.time(), "data": state})
                await ws.send_json({"type": "sideband", "ts": time.time(), "data": {
                    "connected": self.sideband_ws is not None, "session_id": self.active_session_id}})
            async for _ in ws:
                pass
        finally:
            self._ui_gone(ws)
        return ws

    async def handle_create_session(self, request: web.Request) -> web.Response:
        if not self.api_key:
            return web.json_response({"error": "Set OPENAI_API_KEY and restart for GPT control."}, status=503)
        epoch = self.epoch
        body = await request.json()
        if self.active_session_id or self._blocked() or self.epoch != epoch:
            raise web.HTTPConflict(text="Session active or robot inhibited")
        sdp_offer = body.get("sdp", "")
        voice = body.get("voice", "marin")
        extra_instructions = body.get("instructions", "").strip()
        instructions = self.live_instructions + (f"\n\nAdditional user directive: {extra_instructions}" if extra_instructions else "")

        payload = {
            "session": {
                "model": LIVE_MODEL,
                "instructions": instructions,
                "speech_eagerness": "high",
                "audio": {"output": {"voice": voice}},
                "delegation": {"type": "client"},
            },
            "transport": {
                "type": "webrtc",
                "sdp": sdp_offer,
            },
        }
        async with aiohttp.ClientSession() as http:
            async with http.post(
                "https://api.openai.com/v1/live/sessions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as resp:
                data = await resp.json()
                if resp.status >= 400:
                    return web.json_response({"error": data}, status=resp.status)

        session_id = (data.get("session") or {}).get("id")
        answer_sdp = (data.get("transport") or {}).get("sdp")
        if not session_id or not answer_sdp or self.epoch != epoch:
            raise web.HTTPConflict(text="Invalid or interrupted session")
        await self.attach_sideband(session_id)
        await self.broadcast_ui("log", {"level": "info", "text": f"Connected to {LIVE_MODEL} ({session_id})!"})
        return web.json_response({"session_id": session_id, "sdp": answer_sdp, "model": LIVE_MODEL})

    def _store_frame(self, data_url) -> None:
        if isinstance(data_url, str) and data_url.startswith("data:image/"):
            self.latest_frame_data_url = data_url
            self.latest_frame_ts = time.time()

    async def handle_frame(self, request: web.Request) -> web.Response:
        body = await request.json()
        if self.active_session_id and request.headers.get("X-Live-Session") == self.active_session_id:
            self._store_frame(body.get("data_url"))
        return web.json_response({"ok": True})

    async def handle_client_event(self, request: web.Request) -> web.Response:
        evt = await request.json()
        if self.active_session_id and request.headers.get("X-Live-Session") == self.active_session_id and isinstance(evt, dict):
            if evt.get("type") == "session.closed":
                self._end_session(self.active_session_id)
            elif evt.get("type") == "session.input_transcript.delta" and STOP_WORD.search(str(evt.get("delta"))):
                self._stopped = True
                self._request_park()
        return web.json_response({"ok": True})

    async def handle_cook(self, request: web.Request) -> web.Response:
        if not self.api_key:
            return web.json_response({"error": "Set OPENAI_API_KEY and restart for GPT control."}, status=503)
        epoch = self.epoch
        body = await request.json()
        prompt = body.get("prompt") if isinstance(body, dict) else None
        prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not prompt:
            return web.json_response({"ok": False, "error": "A request is required"}, status=400)
        if not body.get("read_only") and STOP_WORD.search(prompt):
            return await self.handle_stop(request)
        if epoch != self.epoch or self._busy() or self._blocked():
            return web.json_response({"ok": False, "error": "Robot busy or inhibited"}, status=409)
        self._store_frame(body.get("data_url"))
        task = self._start_cook(prompt, read_only=bool(body.get("read_only")))
        if body.get("wait"):
            return await self._wait_for_task(task)
        return web.json_response({"ok": True, "started": True})

    async def _wait_for_task(self, task: asyncio.Task) -> web.Response:
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() and self.active_cook_task is task:
                self._request_park()
            result = {"ok": False, "summary": "Interrupted."}
        except MotionCancelled:
            result = {"ok": False, "summary": "Interrupted."}
        return web.json_response(result)

    async def handle_stop(self, request: web.Request) -> web.Response:
        result = await asyncio.shield(self._request_park())
        return web.json_response(result, status=200 if result["ok"] else 503)

    async def handle_robot_state(self, request: web.Request) -> web.Response:
        state = await asyncio.to_thread(self.robot.state)
        return web.json_response(state)

SERVER_PORT = web.AppKey("port", int)


@web.middleware
async def local_only(request, handler):
    port = request.app[SERVER_PORT]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if request.host not in hosts or request.headers.get("Origin", f"http://{request.host}") != f"http://{request.host}":
        raise web.HTTPForbidden()
    if request.method == "POST" and request.path != "/sim/api/stop" and request.content_type != "application/json":
        raise web.HTTPUnsupportedMediaType()
    return await handler(request)


async def create_app(*, port=PORT, offline=False) -> web.Application:
    ctrl = SimulatorApp(offline=offline)
    app = web.Application(client_max_size=10 * 1024 * 1024, middlewares=[local_only])
    app[SERVER_PORT] = port
    register(app, ctrl)
    warm_task = asyncio.create_task(ctrl.responses.warm_up()) if ctrl.api_key else None

    # A stale simulator tab cannot address any hardware command route.
    prefix = "/sim"
    app.router.add_get("/", ctrl.handle_index)
    app.router.add_get(prefix + "/ws/ui", ctrl.handle_ws_ui)
    app.router.add_post(prefix + "/api/session", ctrl.handle_create_session)
    app.router.add_post(prefix + "/api/frame", ctrl.handle_frame)
    app.router.add_post(prefix + "/api/client-event", ctrl.handle_client_event)
    app.router.add_post(prefix + "/api/cook", ctrl.handle_cook)
    app.router.add_post(prefix + "/api/stop", ctrl.handle_stop)
    app.router.add_get(prefix + "/api/robot/state", ctrl.handle_robot_state)

    async def on_shutdown(app_: web.Application) -> None:
        ctrl._closing = True
        park = ctrl._request_park()
        background = [t for t in (warm_task, ctrl.sideband_task) if t]
        for task in background:
            task.cancel()
        if ctrl.active_cook_task:
            background.append(ctrl.active_cook_task)
        await asyncio.gather(park, *background, return_exceptions=True)
        await asyncio.to_thread(ctrl.robot.close)
        await asyncio.gather(ctrl.responses.close(), *(c.close() for c in tuple(ctrl.ui_clients)),
                             return_exceptions=True)

    app.on_shutdown.append(on_shutdown)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 MuJoCo simulator with GPT-Live presets")
    parser.add_argument("--sim", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--offline", action="store_true", help="Local preset buttons only.")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    print(f"SO-101 MuJoCo simulator at http://127.0.0.1:{args.port}/", flush=True)
    web.run_app(create_app(port=args.port, offline=args.offline), host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
