import asyncio
import base64
import json
from threading import Event

import httpx
import pytest

import rua_skydive.live_bridge as voice
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.live_bridge import (
    ClientSession,
    LiveBridge,
    LocalPlanner,
    PlanningError,
    TerraPlanner,
)
from rua_skydive.sandbox import InvalidCell
from rua_skydive.trace_check import validate_trace


def fragment(delta, start=0, end=100):
    return {
        "type": "session.input_transcript.delta",
        "delta": delta,
        "start_ms": start,
        "end_ms": end,
    }


def delegation(key, ms=150):
    return {
        "type": "session.delegation.created",
        "offset_ms": ms,
        "delegation": {"type": "delegation", "id": key, "target": "client"},
    }


@pytest.mark.parametrize("effort", ["none", "low"])
def test_responses_has_the_requested_model_effort_calibrated_images_and_context(effort):
    requests = []

    def respond(request):
        assert (
            request.method == "POST" and str(request.url) == "https://api.openai.com/v1/responses"
        )
        assert request.headers["Authorization"] == "Bearer fake"
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == "gpt-6.1-terra" and body["reasoning"] == {"effort": effort}
        assert body["store"] is False
        contents = body["input"][0]["content"]
        assert [part["text"] for part in contents[1::2]] == ["sim_overview", "sim_wrist"]
        for picture in contents[2::2]:
            assert picture["type"] == "input_image"
            data = picture["image_url"].split(",")[1]
            assert base64.b64decode(data).startswith(b"\xff\xd8")
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "arm.look_at((0.4, 0.6))\narm.verify_state(holding=False)",
                            }
                        ],
                    },
                ],
            },
        )

    planner = TerraPlanner("fake", effort, transport=httpx.MockTransport(respond))
    bridge = LiveBridge(RuaCoordinator(), planner=planner)
    assert bridge.turn("look there").result["holding"] is False
    bridge.turn("again")
    context = json.loads(requests[-1]["input"][0]["content"][0]["text"])
    assert context["history"] == ["look there"] and context["request"] == "again"
    assert "red cube" in context["scene"]


@pytest.mark.parametrize(
    ("status", "source", "error"),
    [
        ("incomplete", "arm.home()", PlanningError),
        ("completed", "CLARIFY", PlanningError),
        ("completed", "arm.home()\nimport sys", InvalidCell),
    ],
)
def test_incomplete_unsafe_or_ambiguous_cloud_outputs_cannot_move(status, source, error):
    def respond(_):
        return httpx.Response(
            200,
            json={
                "status": status,
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": source}]}
                ],
            },
        )

    c = RuaCoordinator()
    b = LiveBridge(c, planner=TerraPlanner("fake", transport=httpx.MockTransport(respond)))
    with pytest.raises(error):
        b.turn("look somewhere")
    assert not c.state.pending and c.backend.ticks == 0 and c.state.job == 0


def test_key_selects_online_planner_only_when_requested_or_available(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(LiveBridge(RuaCoordinator()).planner, LocalPlanner)
    with pytest.raises(ValueError):
        LiveBridge(RuaCoordinator(), offline=False)
    monkeypatch.setenv("OPENAI_API_KEY", "testing")
    assert isinstance(LiveBridge(RuaCoordinator()).planner, TerraPlanner)
    assert isinstance(LiveBridge(RuaCoordinator(), offline=True).planner, LocalPlanner)
    with pytest.raises(ValueError):
        LiveBridge(RuaCoordinator(), reasoning_effort="medium")


def test_delayed_client_delegation_cannot_execute_after_interruption():
    class DelayedPlanner(LocalPlanner):
        def __init__(self):
            self.started = Event()
            self.resume = Event()

        def plan(self, text, *args):
            if text == "pick up the red cube":
                self.started.set()
                if not self.resume.wait(3):
                    raise TimeoutError
                return "arm.pick(scene.locate('red cube'))"
            return super().plan(text, *args)

    async def exercise():
        c = RuaCoordinator()
        planner = DelayedPlanner()
        outgoing = []

        async def send(event):
            outgoing.append(event)

        session = ClientSession(LiveBridge(c, planner=planner), send)
        await session.handle(fragment("pick up"))
        await session.handle(fragment(" the red cube", 100, 220))
        await session.handle(delegation("old", 230))
        assert await asyncio.to_thread(planner.started.wait, 1)
        await session.handle(fragment("hold", 300, 380))
        await session.handle(delegation("new", 391))
        await session.handle(delegation("new", 391))  # replay
        planner.resume.set()
        await session.drain()
        assert c.backend.ticks == 0 and c.state.epoch == 2
        assert [e.action for e in c.trace].count("Start") == 1
        assert any(e.action == "Discard" and e.params == (1,) for e in c.trace)
        assert [(e["type"], e["delegation_id"]) for e in outgoing] == [
            ("session.commentary.append", "new")
        ]
        validate_trace(c.trace, require_complete=True)

    asyncio.run(exercise())


def test_stop_transcript_does_not_wait_for_client_delegation_or_terra():
    async def exercise():
        c = RuaCoordinator()
        sent = []

        async def send(event):
            sent.append(event)

        s = ClientSession(LiveBridge(c, api_key="unused"), send)
        await s.handle(fragment("stop"))
        assert c.state.stop_latch and c.state.job == 0 and not sent
        await s.handle(delegation("stop-id"))
        await s.drain()
        assert sent[0]["delegation_id"] == "stop-id" and "stopped" in sent[0]["content"]
        assert c.revision == 1

    asyncio.run(exercise())


def test_missing_or_delayed_transcripts_do_not_reuse_authority():
    async def exercise():
        c = RuaCoordinator()
        sent = []

        async def send(event):
            sent.append(event)

        s = ClientSession(LiveBridge(c, offline=True), send)
        await s.handle(delegation("no-text"))
        await s.handle(fragment("hold", 200, 350))
        await s.handle(fragment("go home", 100, 180))
        await s.handle(delegation("prior", 190))
        await s.handle(delegation("current", 400))
        await s.drain()
        assert [e["type"] for e in sent] == [
            "session.thinking.append",
            "session.thinking.append",
            "session.commentary.append",
        ]
        assert c.state.seq == 1 and c.backend.ticks == 0

    asyncio.run(exercise())


def test_primary_websocket_audio_framing_and_handshake(monkeypatch):
    sent = []
    played = []
    started = Event()

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def send(self, data):
            sent.append(json.loads(data))

        async def recv(self):
            started.set()
            return json.dumps({"type": "session.started"})

        async def __aiter__(self):
            while not any(e["type"] == "session.close" for e in sent):
                await asyncio.sleep(0)
            yield json.dumps({"type": "session.output_audio.delta", "delta": "AQI="})
            yield json.dumps({"type": "session.closed"})

    def connect(url, **kwargs):
        assert url == "wss://api.openai.com/v1/live/sessions"
        assert kwargs["additional_headers"] == {"Authorization": "Bearer fake"}
        return Socket()

    async def audio():
        assert started.is_set()
        yield bytes([1, 2, 3, 4])

    monkeypatch.setattr(voice, "connect", connect)
    asyncio.run(LiveBridge(RuaCoordinator(), api_key="fake").stream(audio(), played.append))
    config = sent[0]["session"]
    assert sent[0]["type"] == "session.start"
    assert config["model"] == "gpt-live-1.2" and config["delegation"] == {"type": "client"}
    assert config["audio"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert sent[1] == {"type": "session.input_audio.append", "audio": "AQIDBA=="}
    assert sent[2] == {"type": "session.close"} and played == [bytes([1, 2])]


def test_single_tabletop_camera_is_enough_for_terra(monkeypatch):
    c = RuaCoordinator()
    recorded = []
    capture = c.backend.snapshot

    def snapshot(name):
        recorded.append(name)
        return capture()

    monkeypatch.setattr(c.backend, "snapshot", snapshot)

    def respond(request):
        content = json.loads(request.content)["input"][0]["content"]
        assert len(content) == 3 and content[1]["text"] == "laptop"
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "arm.hold()"}]}
                ],
            },
        )

    b = LiveBridge(
        c,
        planner=TerraPlanner("fake", transport=httpx.MockTransport(respond)),
        overview_camera="laptop",
        wrist_camera=None,
    )
    b.turn("hold")
    assert recorded == ["laptop"]


def test_fragmented_stop_only_trips_once():
    async def exercise():
        c = RuaCoordinator()
        sent = []

        async def send(event):
            sent.append(event)

        s = ClientSession(LiveBridge(c, offline=True), send)
        await s.handle(fragment("Stop"))
        await s.handle(fragment(" now", 100, 240))
        await s.handle(delegation("stop", 250))
        await s.drain()
        assert c.state.phase == "stopped" and c.revision == 1
        assert sent[0]["type"] == "session.commentary.append"

    asyncio.run(exercise())


def test_disconnecting_while_a_cell_is_running_revokes_authority():
    async def exercise():
        from rua_skydive import LocalSim

        c = RuaCoordinator(LocalSim(realtime=True))
        sent = []

        async def send(event):
            sent.append(event)

        s = ClientSession(LiveBridge(c, offline=True), send)
        await s.handle(fragment("pick up the red cube"))
        await s.handle(delegation("motion"))
        async with asyncio.timeout(2):
            while c.state.seq < 2:
                await asyncio.sleep(0.005)
        await s.close()
        assert c.state.stop_latch and c.state.phase == "stopped"
        assert not c.state.active and not sent
        assert c.backend.held_object is None
        validate_trace(c.trace, require_complete=True)

    asyncio.run(exercise())
