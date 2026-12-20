"""Tests for the voice (gpt-live-1.2) -> action eval suite and social/steering primitives."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from evals.voice_action_eval import run_eval
from rua_skydive.backends.local_sim import LocalSim, default_people
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.sandbox import InvalidCell, validate


def test_voice_action_eval_all_cases_pass_and_conform():
    everystate = shutil.which("everystate") or str(Path.home() / ".cargo" / "bin" / "everystate")
    everystate_bin = everystate if Path(everystate).is_file() else None
    report = run_eval(live=False, everystate_bin=everystate_bin)
    assert report["summary"]["passed"] == report["summary"]["total"] == 7
    if everystate_bin is not None:
        assert report["summary"]["everystate_conformed"] == 7
    for case in report["cases"]:
        assert case["passed"], case
        assert case["trace_events"] > 0


@pytest.mark.parametrize(
    "bad_source",
    [
        "arm.point_at('alice')",
        "arm.wave_at((1.5, 0.5))",
        "arm.nudge(123)",
        "arm.nudge('left', 1.5)",
        "arm.nudge('left', -0.2)",
        "scene.locate_person(123)",
        "scene.active_speaker('alice')",
        "scene.list_people('bob')",
    ],
)
def test_new_primitives_enforce_strict_sandbox_typing(bad_source):
    with pytest.raises(InvalidCell):
        validate(bad_source)


def test_unknown_speaker_raises_cleanly():
    sim = LocalSim(people=default_people(), active_speaker=None)
    c = RuaCoordinator(sim)
    with pytest.raises(Exception, match="no active speaker"):
        c.execute("scene.active_speaker()")
