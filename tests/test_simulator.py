"""Run against a loopback server and MuJoCo. No cloud, JS interpreter or USB."""
import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer, unused_port
import pytest

import sim.server as live
import live_robot_server as hardware
from sim.controller import SimController, REST


@asynccontextmanager
async def simulator():
    port = unused_port()
    with patch.object(hardware, "SO101Controller", side_effect=AssertionError("serial forbidden")), \
         patch.object(hardware, "NodeJSRepl", side_effect=AssertionError("JS forbidden")), \
         patch.object(live, "load_api_key", side_effect=AssertionError("cloud forbidden")):
        app = await live.create_app(port=port, offline=True)
        async with TestClient(TestServer(app, port=port)) as client:
            yield client


async def state(client):
    response = await client.get("/sim/api/robot/state")
    result = await response.json()
    assert result["connected"] and result["simulated"] and result["port"] == "mujoco"
    return result


async def run(client, *steps):
    response = await client.post("/sim/api/skills", json={"steps": list(steps)})
    return await response.json()


def test_isolated_routes_and_offline_presets():
    async def check():
        async with simulator() as client:
            before = await state(client)
            assert before["min_voltage"] is None
            assert not before["torque_enabled"]
            assert (await client.post("/api/repl", json={})).status == 404
            assert (await client.post("/sim/api/session", json={})).status == 503
            assert (await client.post("/sim/api/cook", json={})).status == 503
            assert (await client.post("/sim/internal/robot/lift", json={})).status == 404
            assert (await client.post("/sim/api/repl", json={"code": "await robot.lift()"})).status == 404
            assert (await client.get("/sim/assets/assets.toml")).status == 404
            assert (await run(client, {"op": "state"}))["state"] == before
            assert not (await run(client, {"op": "run_js", "code": "return await robot.lift()"}))["ok"]
            assert (await run(client, {"op": "gripper", "opening": 1, "seconds": .25}))["ok"]
            assert (await state(client))["positions"]["gripper"] > 1900
            assert (await client.post("/sim/reset", json={})).status == 200
            assert await state(client) == before
    asyncio.run(check())


def test_feedback_interrupt_park_and_rearm():
    async def check():
        async with simulator() as client:
            start = await state(client)
            async with client.ws_connect("/sim/poses") as ws:
                assert await ws.receive_json() == {"cloud": False}
                initial = await ws.receive_json()
                moving = asyncio.create_task(run(client, {"op": "wave", "cycles": 4}))
                async with asyncio.timeout(5):
                    while True:
                        frame = await ws.receive_json()
                        if frame["tool"][2] > initial["tool"][2] + 20:
                            break
                assert frame["busy"] and frame["poses"] != initial["poses"]
                assert (await client.post("/sim/reset", json={})).status == 409
                assert (await client.post("/sim/api/skills", json={"steps": [{"op": "ready"}]})).status == 409
                stop = await client.post("/sim/api/stop")
                assert (await stop.json())["ok"]
                assert not (await moving)["ok"]
                assert await state(client) == start
                assert (await run(client, {"op": "look", "pan": 20, "tilt": 5, "seconds": .3}))["ok"]
                final = await state(client)
                assert final["positions"]["shoulder_pan"] > 2130
                assert final["tool_mm"][1] > 0
    asyncio.run(check())


def test_snap_wait_limits_and_cancellation():
    arm = SimController()
    assert arm._resolve_pose({"shoulder_pan": -100, "6": 4096}) == {
        1: arm.limits[1][0] + 40, 6: arm.limits[6][1] - 40,
    }
    with pytest.raises(ValueError):
        arm.move({"not_a_servo": 2000})
    result = arm.snap({"1": 2320}, wait=.45)
    assert abs(result["positions"]["shoulder_pan"] - 2320) < 25
    arm.cancel_event.set()
    with pytest.raises(live.MotionCancelled):
        arm.move({2: 2000})
    arm.reset()
    assert list(arm.state()["positions"].values()) == REST.tolist()
    arm.close()


def test_sim_handoff_matches_adjacent_frame_only():
    async def check():
        ctrl = live.SimulatorApp(offline=True)
        ctrl._start_cook = Mock()
        ctrl.send_sideband = AsyncMock()
        async def say(start, delta):
            await ctrl._handle_live_event({"type": "session.input_transcript.delta",
                                           "delta": delta, "start_ms": start, "end_ms": start + 200})
        async def delegate(key, offset):
            await ctrl._handle_live_event({"type": "session.delegation.created",
                                           "offset_ms": offset, "delegation": {"id": key, "target": "client"}})
        await say(200, "Please")
        await say(400, " wave")
        await say(400, " wave")  # Same event from both channels
        ctrl._start_cook.assert_not_called()
        await delegate("one", 400)
        await delegate("one", 600)
        ctrl._start_cook.assert_called_once_with("Please wave", "one")
        await say(600, ".")  # A trailing punctuation packet can arrive after delegation.
        assert not ctrl._words.strip()
        await say(1000, "look")
        await say(1200, " left")
        await delegate("stale", 1000)
        await delegate("overlap", 1300)
        assert ctrl._start_cook.call_count == 1
        await delegate("normal", 1400)
        ctrl._start_cook.assert_called_with("look left", "normal")
        await say(2000, "stop")
        await delegate("stop", 2000)
        assert (await ctrl._park_task)["ok"]
        assert ctrl._start_cook.call_count == 2
    asyncio.run(check())


def test_simulator_stays_separate():
    with patch.object(hardware, "LiveRobotApp", side_effect=AssertionError("physical app forbidden")):
        app = live.SimulatorApp(offline=True)
        assert app.robot.state()["simulated"]
        assert not hasattr(app, "voice") and not hasattr(app, "repl")
        assert live.LIVE_MODEL.startswith("gpt-")
        app.robot.close()
