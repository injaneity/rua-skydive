from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from rua_skydive.backends.base import BackendError
from rua_skydive.backends.local_sim import LocalSim, TableObject
from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.kinematics import HOME
from rua_skydive.live_bridge import LiveBridge, LocalPlanner, PlanningError
from rua_skydive.trace_check import validate_trace


def test_voice_pick_place_press_slide_home_and_observe():
    sim = LocalSim()
    c = RuaCoordinator(sim)
    b = LiveBridge(c, offline=True)
    assert b.turn("What do you see?").result == (
        "blue cube",
        "green puck",
        "red cube",
        "yellow button",
    )
    before = sim.observe().objects.copy()
    b.turn("Pick up the red cube")
    assert sim.held_object == "red cube"
    assert sim.objects["red cube"].z_mm > 65
    assert sim.observe().load_n == pytest.approx(0.045 * 9.80665)
    assert sim.observe().joints[5] == pytest.approx(26 / 40)
    assert b.turn("Are you holding anything?").result["holding"]
    b.turn("Place it on the right")
    after = sim.observe()
    assert after.objects["red cube"] == pytest.approx(LocalPlanner.destinations["right"], abs=0.001)
    assert not after.holding and after.load_n == 0
    assert sim.objects["red cube"].z_mm == 0
    assert after.objects["blue cube"] == before["blue cube"]
    b.turn("Slide the green puck to the center")
    assert sim.observe().objects["green puck"] == pytest.approx((0.5, 0.5), abs=0.001)
    b.turn("Press the yellow button")
    assert sim.objects["yellow button"].presses == 1
    b.turn("Go home")
    np.testing.assert_array_equal(sim.observe().joints, HOME)
    assert sim.ticks > 1000 and c.epoch == 7
    validate_trace(c.trace, require_complete=True)


def test_same_inputs_produce_identical_transitions_and_scene():
    def run():
        c = RuaCoordinator()
        b = LiveBridge(c, offline=True)
        b.turn("pick up the red cube and then put it at (0.47, 0.30)")
        return (
            [(e.action, e.params, e.state) for e in c.trace],
            c.backend.observe().objects,
            c.backend.snapshot(),
        )

    assert run() == run()


def test_camera_grounding_and_snapshot_changes_follow_moved_objects():
    sim = LocalSim()
    a = sim.snapshot()
    wrist = sim.snapshot("sim_wrist")
    with Image.open(BytesIO(a)) as image:
        assert image.size == (640, 480) and image.format == "JPEG"
        u, v = sim.observe().objects["red cube"]
        r, g, b = image.getpixel((round(u * 640), round(v * 480)))
        assert r > 2 * g and r > 2 * b
    assert a != wrist
    LiveBridge(RuaCoordinator(sim), offline=True).turn("move the red cube to the right")
    assert a != sim.snapshot()
    with pytest.raises(ValueError):
        sim.snapshot("unknown")


@pytest.mark.parametrize(
    "objects",
    [(), (TableObject("heavy", 210, 0, mass_g=500),), (TableObject("wide", 210, 0, width_mm=90),)],
)
def test_failed_grasp_does_not_report_or_lift_an_object(objects):
    c = RuaCoordinator(LocalSim(objects))
    with pytest.raises(BackendError, match="unexpected gripper"):
        c.execute("arm.pick((0.5, 0.5))")
    assert not c.backend.observe().holding and c.backend.observe().load_n == 0
    assert c.state.phase == "faulted"
    assert c.state.z_mm <= 18
    validate_trace(c.trace, require_complete=True)


def test_collision_during_placement_preserves_contact_and_faults():
    c = RuaCoordinator()
    with pytest.raises(BackendError, match="overlaps"):
        c.execute("arm.pick(scene.locate('red cube'))\narm.place(scene.locate('blue cube'))")
    assert c.backend.held_object == "red cube"
    assert c.state.phase == "faulted"


def test_slide_stops_before_crossing_an_obstacle_but_a_lift_clears_it():
    table = (TableObject("cube", 210, 65), TableObject("barrier", 210, 0))
    sim = LocalSim(table)
    c = RuaCoordinator(sim)
    with pytest.raises(BackendError, match="overlaps barrier"):
        c.execute("arm.slide(scene.locate('cube'), (0.76, 0.5))")
    cube = sim.objects["cube"]
    assert 26 <= cube.y_mm <= 28 and cube.z_mm < 1
    assert sim.held_object == "cube" and c.state.phase == "faulted"
    validate_trace(c.trace, require_complete=True)

    sim = LocalSim(table)
    c = RuaCoordinator(sim)
    c.execute("arm.pick(scene.locate('cube'))\narm.place((0.76, 0.5))")
    assert sim.objects["cube"].y_mm == pytest.approx(-65, abs=0.1)
    assert sim.objects["barrier"].y_mm == 0 and not sim.observe().holding


def test_unclear_offline_instruction_motion_and_stop_words():
    c = RuaCoordinator()
    b = LiveBridge(c, offline=True)
    for text in ("pick up the cube", "please go anywhere", "wave hello", "press the green button"):
        with pytest.raises(PlanningError):
            b.turn(text)
    assert c.backend.ticks == 0 and not c.state.pending
    assert b.turn("Emergency stop!").result == "stopped"
    assert c.state.stop_latch
    validate_trace(c.trace, require_complete=True)
