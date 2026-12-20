"""Preset library for MuJoCo. Only numeric arguments reach the motion handlers.

A plan has a complete ordered list of steps and the indexes to run this turn.
An edit keeps the other steps for later replay without repeating their motions.
"""
import math
from dataclasses import asdict, dataclass
from typing import Callable

MAX_STEPS = 6
MAX_SECONDS = 9


@dataclass(frozen=True)
class Parameter:
    label: str
    low: float
    high: float
    initial: float
    unit: str = ""
    integer: bool = False
    required: bool = False

    def check(self, key, value):
        if (type(value) not in (float, int) or not self.low <= value <= self.high
                or not math.isfinite(value) or (self.integer and type(value) is not int)):
            raise ValueError(f"{key} must be {self.low} to {self.high} {self.unit}".strip())


@dataclass(frozen=True)
class Skill:
    label: str
    params: dict[str, Parameter]
    duration: Callable[[dict], float]


def seconds(default):
    return Parameter("Time", .2, 2, default, "s")


# Parameter order is also the compact GPT wire format. All human-facing controls
# and validation read the same defaults, units and bounds.
SKILLS = {
    "look": Skill("Look", {
        "pan": Parameter("Pan", -70, 70, 0, "°"),
        "tilt": Parameter("Tilt", -60, 60, 0, "°"),
        "seconds": seconds(.6)
    }, lambda s: s["seconds"]),
    "wave": Skill("Wave", {
        "cycles": Parameter("Cycles", 1, 4, 2, integer=True)
    }, lambda s: 1.1*s["cycles"] + .5),
    "gripper": Skill("Gripper", {
        "opening": Parameter("Opening", 0, 1, .5, required=True),
        "seconds": seconds(.4)
    }, lambda s: s["seconds"]),
    "sleep": Skill("Wait", {
        "seconds": Parameter("Pause", .1, 2, .5, "s", required=True)
    }, lambda s: s["seconds"]),
    "scan": Skill("Scan", {
        "angle": Parameter("Sweep", 5, 65, 30, "°"),
        "seconds": seconds(.6)
    }, lambda s: 3*s["seconds"]),
    "nod": Skill("Nod", {
        "cycles": Parameter("Cycles", 1, 3, 1, integer=True),
        "angle": Parameter("Tilt", 5, 35, 15, "°"),
        "seconds": seconds(.35)
    }, lambda s: (2*s["cycles"]+1)*s["seconds"]),
    "joint": Skill("Joint", {
        "id": Parameter("Joint", 1, 6, 1, integer=True, required=True),
        "ticks": Parameter("Ticks", 0, 4095, 2047, integer=True, required=True),
        "seconds": seconds(.65)
    }, lambda s: s["seconds"]),
    "ready": Skill("Lift", {}, lambda s: 2.3),
    "pick": Skill("Pick green cube", {}, lambda s: 5.35),
    "state": Skill("Read state", {}, lambda s: 0),
}


def catalog():
    return {op: {"label": skill.label, "params": {k: asdict(v) for k, v in skill.params.items()}}
            for op, skill in SKILLS.items()}


def compile_skills(args):
    """Validate every step before lifting. Never accept or construct source code."""
    if type(args) is not dict or set(args) != {"steps"}:
        raise ValueError("Expected only steps")
    steps = args["steps"]
    if type(steps) is not list or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError("Expected 1–6 steps")
    result, duration = [], 0.
    for i, step in enumerate(steps):
        op = step.get("op") if type(step) is dict else None
        if type(op) is not str or op not in SKILLS:
            raise ValueError("Unknown preset")
        skill = SKILLS[op]
        if set(step) - {"op", *skill.params}:
            raise ValueError(f"Unknown parameter for {op}")
        resolved = {"op": op}
        for key, param in skill.params.items():
            if param.required and key not in step:
                raise ValueError(f"Missing {op}.{key}")
            value = step.get(key, param.initial)
            param.check(f"{op}.{key}", value)
            resolved[key] = value
        if op == "state" and i != len(steps)-1:
            raise ValueError("Read state at the end")
        if op == "pick" and any(x["op"] != "ready" for x in result):
            raise ValueError("Start with the green cube pickup or lift first.")
        duration += skill.duration(resolved)
        result.append(resolved)
    if duration > MAX_SECONDS + 1e-8:
        raise ValueError("Shorten the sequence to 9 seconds or less, excluding automatic lift.")
    return {"steps": result, "run": list(range(len(result)))}


def decode(rows, previous):
    """Resolve compact GPT data, with 1-based step numbers for follow-up edits."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Please specify a preset or sequence.")
    if isinstance(rows[0], str):
        rows = [rows]
    if not all(type(row) is list and row and type(row[0]) is str for row in rows):
        raise ValueError("Expected preset rows")
    if rows[0][0] == "ask" and len(rows) == 1 and len(rows[0]) == 2 and type(rows[0][1]) is str:
        raise ValueError(rows[0][1][:180])
    replay = rows[0] == ["again"]
    if replay or rows[0][0] == "set":
        if not previous:
            raise ValueError("Run a preset before editing or repeating it.")
        steps = [step.copy() for step in previous]
        edits = rows[1:] if replay else rows
        changed = set()
        if len(edits) > 12:
            raise ValueError("Too many edits")
        for row in edits:
            if len(row) != 4 or row[0] != "set":
                raise ValueError("Expected a parameter update")
            _, n, key, value = row
            if type(n) is not int or not 1 <= n <= len(steps) or type(key) is not str:
                raise ValueError("Unknown step")
            if key not in SKILLS[steps[n-1]["op"]].params or (n, key) in changed:
                raise ValueError("Invalid or duplicate parameter update")
            steps[n-1][key] = value
            changed.add((n, key))
        plan = compile_skills({"steps": steps})
        if not replay:
            plan["run"] = sorted({n-1 for n, _ in changed})
        return plan
    steps = []
    for op, *values in rows:
        if op not in SKILLS or len(values) > len(SKILLS[op].params):
            raise ValueError("Unknown preset or too many arguments")
        steps.append({"op": op, **dict(zip(SKILLS[op].params, values))})
    return compile_skills({"steps": steps})


def preflight(plan, state):
    if not state.get("simulated") or not state.get("connected"):
        raise ValueError("No simulated arm connected.")
    limits = list(state["limits"].values())
    for i in plan["run"]:
        step = plan["steps"][i]
        if step["op"] == "joint":
            lo, hi = limits[step["id"]-1]
            if not lo <= step["ticks"] <= hi:
                raise ValueError(f"Joint {step['id']} needs {lo}–{hi} ticks.")
        if step["op"] == "pick" and not state.get("mint_pick_path"):
            raise ValueError("Reset the scene to restore the green cube first.")


def describe(step):
    op = step["op"]
    if op == "look":
        return f"Look {step['pan']:g}° / {step['tilt']:g}°"
    if op == "gripper":
        return f"Gripper {step['opening']:.0%}"
    if op == "sleep":
        return f"Wait {step['seconds']:g} s"
    if op == "joint":
        return f"Joint {step['id']} to {step['ticks']}"
    if op == "scan":
        return f"Scan ±{step['angle']:g}°"
    if op in ("wave", "nod"):
        return f"{SKILLS[op].label} ×{step['cycles']}"
    return SKILLS[op].label


def execute(arm, step):
    """Run one validated preset in the simulator. No eval or dynamic method lookup."""
    from robot_controller import MotionCancelled

    op = step["op"]
    arm._check_cancel()
    if op in ("look", "wave", "nod", "scan", "pick") and not arm.is_lifted:
        arm.lift()
    if op == "ready":
        arm.lift()
    elif op == "look":
        arm.look(step["pan"], step["tilt"], step["seconds"])
    elif op == "gripper":
        arm.gripper(step["opening"], step["seconds"])
    elif op == "sleep":
        if arm.cancel_event.wait(step["seconds"]):
            raise MotionCancelled("Interrupted")
    elif op == "wave":
        arm.wave(step["cycles"])
    elif op == "joint":
        arm.move({step["id"]: step["ticks"]}, step["seconds"])
    elif op == "scan":
        for pan in (step["angle"], -step["angle"], 0):
            arm.look(pan, 0, step["seconds"])
    elif op == "nod":
        for tilt in [-step["angle"], step["angle"]] * step["cycles"] + [0]:
            arm.look(0, tilt, step["seconds"])
    elif op == "pick":
        before = arm.state()
        if not before["mint_pick_path"]:
            raise ValueError("Green cube moved. Reset the scene first.")
        for seconds, *pose in before["mint_pick_path"]:
            arm.move(dict(enumerate(pose, 1)), seconds)
        if arm.cancel_event.wait(.3):
            raise MotionCancelled("Interrupted")
        delta = round(arm.state()["blocks_mm"]["mint"][2] - before["blocks_mm"]["mint"][2])
        if delta <= 50:
            raise ValueError("Missed grasp. Reset the scene before trying again.")
        return f"Green cube raised {delta} mm."
    elif op == "state":
        return "Simulated ticks " + ", ".join(str(n) for n in arm.state()["positions"].values())
    else:
        raise ValueError("Unknown preset")
    return describe(step)
