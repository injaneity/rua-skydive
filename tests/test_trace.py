import json
from dataclasses import replace

import pytest

from rua_skydive.coordinator import RuaCoordinator, StaleCell
from rua_skydive.trace_check import TraceViolation, validate_trace


def example_trace():
    c = RuaCoordinator()
    late = c.issue(c.voice())
    c.execute("arm.look_at((0.52,0.41))\narm.hold()")
    with pytest.raises(StaleCell):
        c.run_cell(late, "arm.home()")
    c.stop()
    c.fault()
    c.recover()
    return c


def test_jsonl_preserves_every_transition_and_is_a_formal_observation(tmp_path):
    c = example_trace()
    out = tmp_path / "trace.jsonl"
    c.write_trace(out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert "action" not in records[0]
    assert records[1]["action"] == "Voice" and "params" not in records[1]
    assert len(records) == len(c.trace) and len(records) > 50
    assert validate_trace(records, require_complete=True) == c.state
    assert validate_trace(c.trace) == c.state


@pytest.mark.parametrize(
    ("action", "change", "rule"),
    [
        ("Plan", {"seq": False}, "TypeOK"),
        ("Start", {"owner_epoch": 0}, "NoStaleCellExecution"),
        ("Start", {"active": (2, 2)}, "SingleActiveJob"),
        ("Stop", {"prev_revision": 3}, "RevisionMonotonicity"),
        ("Hold", {"seq": 1000}, "SeqMonotonicity"),
        ("Target", {"z_mm": 7}, "WorkspaceSafety"),
        ("Target", {"speed": 201}, "WorkspaceSafety"),
        ("Finish", {"stop_latch": True}, "StopDominance"),
        ("Fault", {"fault_latch": False}, "FaultContainment"),
    ],
)
def test_each_tla_invariant_detects_a_concrete_violation(action, change, rule):
    trace = list(example_trace().trace)
    i = next(i for i, e in enumerate(trace) if action == e.action)
    trace[i] = replace(trace[i], state=replace(trace[i].state, **change))
    with pytest.raises(TraceViolation, match=rule):
        validate_trace(trace)


@pytest.mark.parametrize(
    ("action", "replace_fields", "message"),
    [
        ("Start", {"params": (1,)}, "Start guard"),
        ("Discard", {"params": (20,)}, "unissued"),
        ("Recovered", {"action": "Finish"}, "requires a current job"),
        ("Target", {"params": (75, 4)}, "changed"),
        ("Target", {"params": (0, 0)}, "Target guard"),
        ("Voice", {"action": "Unknown"}, "unknown action"),
        ("Voice", {"index": 1.0}, "index"),
        ("Plan", {"monotonic_ns": 0}, "clock"),
    ],
)
def test_action_relation_cannot_be_faked_with_locally_safe_states(action, replace_fields, message):
    trace = list(example_trace().trace)
    i = next(i for i, e in enumerate(trace) if e.action == action)
    trace[i] = replace(trace[i], **replace_fields)
    with pytest.raises(TraceViolation, match=message):
        validate_trace(trace)


def test_checker_rejects_truncation_missing_fields_and_empty_trace():
    c = example_trace()
    with pytest.raises(TraceViolation, match="empty trace"):
        validate_trace([])
    with pytest.raises(TraceViolation, match="unfinished"):
        validate_trace(c.trace[:3], require_complete=True)
    with pytest.raises(TraceViolation, match="index"):
        validate_trace([c.trace[0], *c.trace[2:]])
    bad = c.trace[0].as_dict()
    del bad["state"]["active"]
    with pytest.raises(TraceViolation, match="incomplete"):
        validate_trace([bad])
