import asyncio
import json
from unittest.mock import AsyncMock, Mock, call, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer, unused_port

import sim.server as live
from sim.skills import SKILLS, compile_skills, decode, execute
from sim.shortcuts import COMMANDS, lookup


def test_exact_presets_are_bounded_and_context_free():
    for phrase in COMMANDS:
        assert lookup(phrase, [])["steps"]
    plan = lookup("Look left twenty degrees.Then wave once.", [])
    assert plan == decode([["look", 20], ["wave", 1]], [])
    edit = lookup("Change the wave to two cycles.", plan["steps"])
    assert edit["run"] == [1] and edit["steps"][1]["cycles"] == 2
    assert lookup("Change the wave to two cycles.", [{"op": "wave"}]*2) is None
    assert lookup("Change the wave to two cycles.", []) is None
    for phrase in ("don't wave", "wave if the cube is green", "wave?", "wave 99 times",
                   "look left 20 degrees then do something", "wave twice; execute()"):
        assert lookup(phrase, []) is None


@pytest.mark.parametrize("steps", [
    [], [{"op": "wave", "cycles": True}], [{"op": "wave", "cycles": 2.5}],
    [{"op": "look", "pan": 71}], [{"op": "look", "tilt": float("nan")}],
    [{"op": "gripper"}], [{"op": "sleep"}], [{"op": "ready", "code": "foo"}],
    [{"op": "wave", "cycles": 4}] * 2, [{"op": "state"}] * 7,
    [{"op": "look", "pan": "0); robot.lift()"}],
])
def test_bad_sequence(steps):
    with pytest.raises(ValueError):
        compile_skills({"steps": steps})


def test_fixed_routines_and_parameter_edits():
    original = decode([["look", 30], ["wave", 2]], [])
    previous = original["steps"]
    edit = decode([["set", 2, "cycles", 3]], previous)
    replay = decode([["again"], ["set", 2, "cycles", 3]], previous)
    assert original["steps"][1]["cycles"] == 2
    assert replay["steps"] == edit["steps"] and edit["steps"][1]["cycles"] == 3
    assert replay["run"] == [0, 1] and edit["run"] == [1]
    for plan, expected in [
        (original, [call.look(30, 0, .6), call.wave(2)]),
        (edit, [call.wave(3)]),
        (replay, [call.look(30, 0, .6), call.wave(3)]),
    ]:
        arm = Mock(is_lifted=True)
        for idx in plan["run"]:
            execute(arm, plan["steps"][idx])
        assert [c for c in arm.method_calls if c[0] != "_check_cancel"] == expected


@pytest.mark.parametrize("rows", [
    [["set", 1, "cycles", 0]], [["set", 0, "cycles", 2]], [["set", True, "cycles", 2]],
    [["set", 1, "cycles", 1], ["set", 1, "cycles", 2]], [["again"], ["look", 1]],
    [["set", 1, "op", "ready"]], [["wave", 1, 2]], [["ready"], ["run_js", "foo"]],
    [["wave", 1], ["sleep", 0]], [["state"], ["ready"]], [["look", 0], ["pick"]],
])
def test_invalid_rows_and_edits(rows):
    with pytest.raises(ValueError):
        decode(rows, [{"op": "wave", "cycles": 2}])


def test_simulated_skill_dispatch():
    async def check():
        port = unused_port()
        ctrl = live.SimulatorApp(offline=True)
        assert not hasattr(ctrl, "repl")
        with patch.object(live, "SimulatorApp", return_value=ctrl):
            app = await live.create_app(port=port, offline=True)
        async with TestClient(TestServer(app, port=port)) as client:
            async def run(name, args, *, status="completed"):
                call = {"type": "function_call", "name": name, "arguments": json.dumps(args)}
                ctrl.responses.create_response = AsyncMock(return_value=(
                    {"status": status, "output": [call]}, "mock"))
                result = await ctrl.run_presets("test", "mock-turn")
                ctrl.responses.create_response.assert_awaited_once()
                tools = ctrl.responses.create_response.call_args.args[0]["tools"]
                assert [t["name"] for t in tools] == ["skills"]
                return result

            assert set((await (await client.get("/sim/api/skills")).json())["presets"]) == set(SKILLS)
            for bad in [
                await run("skills", {"steps": [["ready"], ["look", 99]]}),
                await run("skills", {"steps": [["ready"], ["joint", 1, 1]]}),
                await run("skills", {"steps": [["ready"]]}, status="incomplete"),
                await run("run_js", {"code": "await robot.lift()"}),
                await run("skills", {"steps": [["ready"]], "code": "await robot.lift()"}),
            ]:
                assert not bad["ok"] and not bad["blocks"]
            ctrl.responses.create_response = AsyncMock(side_effect=AssertionError("No GPT for state"))
            state = await ctrl.run_presets("lift", read_only=True)
            assert state["ok"] and not state["state"]["is_lifted"] and not ctrl.last_sequence
            ctrl.responses.create_response.assert_not_awaited()
            good = await run("skills", {"steps": [["look", 20, 0, .4], ["gripper", .75], ["state"]]})
            assert good["ok"], good
            assert good["timing"]["route"] == "presets"
            state = good["state"]
            assert state["simulated"] and state["is_lifted"]
            assert state["positions_by_id"]["1"] > 2150 and state["positions_by_id"]["6"] > 2050

            ctrl.responses.create_response = AsyncMock(side_effect=AssertionError("No GPT for data"))
            async def direct(body):
                return await (await client.post("/sim/api/skills", json=body)).json()
            assert not (await direct({"updates": [[2, "opening", 4]]}))["ok"]
            assert ctrl.last_sequence[1]["opening"] == .75
            edit = await direct({"updates": [[2, "opening", .1]]})
            assert edit["ok"] and edit["timing"]["llm_ms"] == 0 and edit["plan"]["run"] == [1]
            assert len(edit["blocks"]) == 1 and ctrl.last_sequence[1]["opening"] == .1
            assert (await direct({"repeat": True}))["plan"]["run"] == [0, 1, 2]
            assert (await client.post("/sim/reset", json={})).status == 200
            assert not (await direct({"repeat": True}))["ok"]
            ctrl.responses.create_response.assert_not_awaited()

    asyncio.run(check())
