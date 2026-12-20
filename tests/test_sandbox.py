import pytest

from rua_skydive.coordinator import RuaCoordinator
from rua_skydive.sandbox import InvalidCell, validate
from rua_skydive.trace_check import validate_trace


@pytest.mark.parametrize(
    "payload",
    [
        "import os",
        "from os import system",
        "eval('1')",
        "exec('1')",
        "__import__('os')",
        "open('path')",
        "globals()",
        "arm.__class__()",
        "scene.__dict__",
        "arm._runner.home()",
        "arm.home.__call__()",
        "arm.home = 4",
        "getattr(arm, 'home')()",
        "arm = scene.locate('x')",
        "scene = True",
        "a = arm.home",
        "a = lambda: arm.home()",
        "arm.x()",
        "(1).__class__",
        "while True: arm.hold()",
        "for i in (0,1): arm.home()",
        "[arm.home() for x in (0,1)]",
        "def foo(): arm.home()",
        "try:\n arm.home()\nexcept: pass",
        "class C: pass",
        "f'{arm.home()}'",
        "arm.pick(*[(0.1,0.2)])",
        "arm.pick(**{})",
        "arm.pick(arm.home())",
        "arm.pick('red cube')",
        "scene.locate(1)",
        "arm.pick((1.2,0))",
        "arm.place((True,0))",
        "arm.press((-1,0))",
        "arm.pick((1e400,0))",
        "arm.pick((0,0,0))",
        "arm.slide((0,0))",
        "arm.hold(1)",
        "arm.home(untrusted=True)",
        "arm.verify_state(holding=1)",
        "arm.look_at((1/2,0.5))",
        "print(scene.list_objects())",
        "a = 'x' * 999999999",
        "arm.pick(scene.list_objects()[0])",
        "if False:\n import os",
        "if True:\n a=0\narm.press((a,0))",
        "arm.hold()\n" * 17,
        "x=" + "1" * 4500,
        "arm.pick(",
    ],
)
def test_whole_cell_is_rejected_before_any_motion(payload):
    c = RuaCoordinator()
    with pytest.raises(InvalidCell):
        c.execute("arm.home()\n" + payload)
    assert c.backend.ticks == 0
    assert c.state.job == 0 and c.state.phase == "idle"
    assert c.trace[-1].action == "Discard"
    validate_trace(c.trace, require_complete=True)


@pytest.mark.parametrize("source", ["", "  ", "# comment only", "\x00", "(" * 400 + ")" * 400])
def test_empty_and_malformed_cells(source):
    with pytest.raises(InvalidCell):
        validate(source)


def test_local_variables_branch_logic_and_verification():
    c = RuaCoordinator()
    result = c.execute("""
uv = scene.locate("blue cube")
if not arm.has_object():
    arm.pick(uv)
else:
    arm.home()
arm.verify_state(holding=True)
""")
    assert result["holding"] and result["load_n"] > 0
    assert c.backend.held_object == "blue cube"
    assert c.execute("u=0.7\narm.place([u, 0.48])\narm.has_object()") is False
    with pytest.raises(InvalidCell):
        c.execute("arm.pick(uv)")
