"""Precompiled, exact aliases for the simulator's preset buttons.

These are the reviewed results of a one-time GPT pass over sample commands.
Expand permitted parameter values at startup, never learn phrases from a session.
No partial transcript, substring, fuzzy match or generated code is executable.
"""
from types import MappingProxyType

from .skills import SKILLS, decode


def _numbers(n):
    """Display forms of a preset's integer value in a GPT-Live transcript."""
    units = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
    yield str(n)
    if n < 20:
        yield units[n]
    elif n == 100:
        yield "one hundred"
    elif n % 10 == 0:
        yield tens[n // 10]
    else:
        yield f"{tens[n // 10]}-{units[n % 10]}"
        yield f"{tens[n // 10]} {units[n % 10]}"


def _build():
    commands = {
        "lift": (("ready",),), "lift the arm": (("ready",),),
        "look straight ahead": (("look", 0, 0),),
        "wave": (("wave", 2),), "nod": (("nod", 1),),
        "scan left and right": (("scan", 30),),
        "open the gripper, wait half a second, then close it":
            (("gripper", 1), ("sleep", .5), ("gripper", 0)),
    }
    edits = {}
    waves = {}
    for op in ("wave", "nod"):
        counts = SKILLS[op].params["cycles"]
        for n in range(counts.low, counts.high + 1):
            suffixes = [f"{v} times" for v in _numbers(n)]
            if n <= 2:
                suffixes.append("once" if n == 1 else "twice")
            for suffix in suffixes:
                phrase = f"{op} {suffix}"
                commands[phrase] = ((op, n),)
                edits[f"change the {op} to {suffix}"] = (op, "cycles", n)
                if op == "wave":
                    waves[phrase] = (op, n)
            for value in _numbers(n):
                edits[f"change the {op} to {value} cycle" + ("s" if n != 1 else "")] = (op, "cycles", n)
    for side, sign in (("left", 1), ("right", -1), ("up", 1), ("down", -1)):
        pan = side in ("left", "right")
        limit = SKILLS["look"].params["pan" if pan else "tilt"].high
        for n in range(limit + 1):
            row = ("look", sign*n) if pan else ("look", 0, sign*n)
            phrases = [f"look {side}"] if n == 30 else []
            for value in _numbers(n):
                degrees = value + (" degree" if n == 1 else " degrees")
                phrases.extend((f"look {side} {degrees}", f"look {degrees} {side}"))
                if pan:
                    phrases.append(f"turn {side} {degrees}")
            for phrase in phrases:
                commands[phrase] = (row,)
                if pan and phrase.startswith("look "):
                    for wave, step in waves.items():
                        # Separate GPT-Live transcript deltas sometimes leave no
                        # space after sentence punctuation, e.g. "degrees.Then".
                        for join in (", then ", " then ", " and ", ".then ", ". then ", ",then "):
                            commands[phrase + join + wave] = (row, step)
                    commands[phrase + ", then open the gripper"] = (row, ("gripper", 1))
    for noun in ("gripper", "jaw"):
        commands[f"open the {noun}"] = (("gripper", 1),)
        commands[f"close the {noun}"] = (("gripper", 0),)
        commands[f"open the {noun} halfway"] = (("gripper", .5),)
        for n in range(101):
            row = (("gripper", n/100),)
            commands[f"open the {noun} to {n}%"] = row
            for value in _numbers(n):
                commands[f"open the {noun} to {value} percent"] = row
    sweep = SKILLS["scan"].params["angle"]
    for n in range(sweep.low, sweep.high + 1):
        for value in _numbers(n):
            commands[f"scan {value} degrees"] = (("scan", n),)
    return MappingProxyType(commands), MappingProxyType(edits)


COMMANDS, EDITS = _build()


def lookup(prompt, previous):
    """Called only for a submitted request or a complete, accepted GPT-Live delegation."""
    key = " ".join(prompt.casefold().split()).removesuffix(".")
    if key in COMMANDS:
        return decode([list(row) for row in COMMANDS[key]], previous)
    if key in EDITS:
        op, parameter, value = EDITS[key]
        matching = [i for i, step in enumerate(previous, 1) if step["op"] == op]
        if len(matching) == 1:
            return decode([["set", matching[0], parameter, value]], previous)
    return None
