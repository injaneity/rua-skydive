"""Independent, unbounded finite-trace checker for specs/RuaCoordinator.tla."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import fields, replace
from pathlib import Path

from .coordinator import State, TransitionEvent
from .kinematics import MAX_SPEED, Z_FLOOR

PHASES = {"idle", "moving", "holding", "stopped", "faulted", "recovering"}
RUNNING = {"moving", "holding"}
LATCHED = {"stopped", "faulted", "recovering"}


class TraceViolation(ValueError):
    """A concrete observation fails a guard, effect or invariant."""


def _require(condition: bool, rule: str) -> None:
    if not condition:
        raise TraceViolation(rule)


def _nat(n: object) -> bool:
    return type(n) is int and n >= 0


def _invariants(s: State, action: str) -> None:
    for key in (
        "epoch",
        "revision",
        "issued",
        "owner_epoch",
        "owner_revision",
        "job",
        "seq",
        "z_mm",
        "speed",
        "prev_revision",
        "prev_seq",
        "prev_job",
    ):
        _require(_nat(getattr(s, key)), f"TypeOK: {key}")
    _require(
        s.phase in PHASES and type(s.stop_latch) is bool and type(s.fault_latch) is bool,
        "TypeOK: phase or latches",
    )
    _require(len(set(s.pending)) == len(s.pending), "TypeOK: duplicate ticket")
    for p in s.pending:
        _require(
            len(p) == 3
            and all(map(_nat, p))
            and 1 <= p[0] <= s.issued
            and 1 <= p[1] <= s.epoch
            and p[2] <= s.revision
            and p[0] not in s.active,
            "TypeOK: pending ticket",
        )
    _require(all(_nat(c) and 1 <= c <= s.issued for c in s.active), "TypeOK: active")
    if s.active:
        _require(
            s.owner_epoch == s.epoch
            and s.owner_revision == s.revision
            and all(c == s.issued for c in s.active),
            "NoStaleCellExecution",
        )
    _require(
        len(s.active) <= 1
        and bool(s.active) == (s.phase in RUNNING)
        and (bool(s.active) or s.owner_epoch == s.owner_revision == 0),
        "SingleActiveJob",
    )
    interlock = action in {"Stop", "Barge", "Fault"}
    reserve = action in {"Start", "Grip"}
    next_seq = 0 if reserve else s.prev_seq + int(action in {"Target", "Hold"})
    _require(s.revision == s.prev_revision + int(interlock), "RevisionMonotonicity")
    _require(s.job == s.prev_job + int(reserve) and s.seq == next_seq, "SeqMonotonicity")
    _require(
        Z_FLOOR <= s.z_mm <= 425 and s.speed <= MAX_SPEED and (s.phase == "moving" or s.speed == 0),
        "WorkspaceSafety",
    )
    _require(
        s.stop_latch == (s.phase in LATCHED)
        and (not s.stop_latch or (not s.active and s.speed == 0)),
        "StopDominance",
    )
    _require(
        (
            not s.fault_latch
            or (s.stop_latch and s.phase in {"faulted", "recovering"} and not s.active)
        )
        and (s.phase != "faulted" or s.fault_latch),
        "FaultContainment",
    )


def _successor(s: State, action: str, params: tuple[int, ...]) -> State:
    """Check the Next relation, including all UNCHANGED clauses."""
    base = replace(s, prev_revision=s.revision, prev_seq=s.seq, prev_job=s.job)
    arity = {"Start": 1, "Discard": 1, "Target": 2}.get(action, 0)
    _require(len(params) == arity and all(map(_nat, params)), "invalid action parameters")
    running = bool(s.active) and s.phase in RUNNING and not (s.stop_latch or s.fault_latch)
    if action == "Voice":
        _require(not s.active and s.phase != "recovering", "Voice guard")
        return replace(base, epoch=s.epoch + 1)
    if action == "Plan":
        _require(s.phase == "idle" and s.epoch > 0, "Plan guard")
        return replace(
            base, issued=s.issued + 1, pending=(*s.pending, (s.issued + 1, s.epoch, s.revision))
        )
    if action in {"Start", "Discard"}:
        (cell,) = params
        _require(any(p[0] == cell for p in s.pending), "unissued or replayed cell")
        pending = tuple(p for p in s.pending if p[0] != cell)
        if action == "Discard":
            return replace(base, pending=pending)
        _require(
            s.phase == "idle"
            and not s.active
            and cell == s.issued
            and (cell, s.epoch, s.revision) in s.pending,
            "Start guard: stale or busy",
        )
        return replace(
            base,
            pending=pending,
            active=(cell,),
            owner_epoch=s.epoch,
            owner_revision=s.revision,
            phase="holding",
            job=s.job + 1,
            seq=0,
        )
    if action in {"Target", "Hold", "Finish", "Grip", "Barge"}:
        _require(running, f"{action} requires a current job")
    if action == "Target":
        z, v = params
        _require(Z_FLOOR <= z <= 425 and v <= MAX_SPEED, "Target guard")
        return replace(base, phase="moving", seq=s.seq + 1, z_mm=z, speed=v)
    if action == "Hold":
        return replace(base, phase="holding", seq=s.seq + 1, speed=0)
    if action == "Grip":
        _require(s.phase == "holding" and s.seq > 0, "Grip requires hold")
        return replace(base, job=s.job + 1, seq=0)
    if action == "Finish":
        return replace(base, active=(), owner_epoch=0, owner_revision=0, speed=0, phase="idle")
    if action in {"Stop", "Barge", "Fault"}:
        _require(action != "Stop" or s.phase != "recovering", "Stop guard")
        faulted = s.fault_latch or action == "Fault"
        return replace(
            base,
            epoch=s.epoch + int(action == "Barge"),
            revision=s.revision + 1,
            active=(),
            owner_epoch=0,
            owner_revision=0,
            speed=0,
            fault_latch=faulted,
            stop_latch=True,
            phase="faulted" if faulted else "stopped",
        )
    if action == "Recover":
        _require(s.phase in {"faulted", "stopped"}, "Recover guard")
        return replace(base, phase="recovering")
    if action == "Recovered":
        _require(s.phase == "recovering", "Recovered guard")
        return replace(base, phase="idle", stop_latch=False, fault_latch=False)
    raise TraceViolation(f"unknown action {action!r}")


def _decode(record: Mapping) -> TransitionEvent:
    _require(isinstance(record, Mapping), "expected an observation")
    _require(
        set(record) <= {"state", "index", "action", "params", "monotonic_ns"},
        "unexpected observation field",
    )
    _require(isinstance(record["state"], Mapping), "invalid state")
    values = dict(record["state"])
    _require(set(values) == {f.name for f in fields(State)}, "incomplete or extra state fields")
    for name in ("active", "pending"):
        _require(isinstance(values[name], (tuple, list)), "invalid state set")
    values["active"] = tuple(values["active"])
    values["pending"] = tuple(tuple(p) for p in values["pending"])
    params = record.get("params", ())
    _require(isinstance(params, (list, tuple)), "invalid params")
    return TransitionEvent(
        record["index"],
        record.get("action", "Init"),
        tuple(params),
        State(**values),
        record["monotonic_ns"],
    )


def validate_trace(
    observations: Iterable[TransitionEvent | Mapping], *, require_complete: bool = False
) -> State:
    """Return the final state. A finite prefix does not prove temporal liveness."""
    previous = None
    last_time = 0
    for index, record in enumerate(observations):
        try:
            event = _decode(record.as_dict() if isinstance(record, TransitionEvent) else record)
            _require(_nat(event.index) and event.index == index, "index gap or duplicate")
            _require(
                _nat(event.monotonic_ns) and event.monotonic_ns >= last_time, "clock regressed"
            )
            _require(type(event.action) is str, "invalid action")
            _invariants(event.state, event.action)
            if previous is None:
                _require(
                    event.action == "Init" and not event.params and event.state == State(),
                    "initial state mismatch",
                )
            else:
                expected = _successor(previous, event.action, event.params)
                differences = [
                    f.name
                    for f in fields(State)
                    if getattr(expected, f.name) != getattr(event.state, f.name)
                ]
                _require(
                    not differences, f"{event.action} changed {', '.join(differences)} incorrectly"
                )
            previous, last_time = event.state, event.monotonic_ns
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise TraceViolation(f"event {index}: {exc}") from exc
    if previous is None:
        raise TraceViolation("empty trace")
    if require_complete:
        _require(
            not previous.active and not previous.pending and previous.phase != "recovering",
            "unfinished work at end of trace",
        )
    return previous


def check_everystate(trace: Path, spec: Path, executable: str = "everystate") -> dict:
    """Specialize the finite exploration domains, keeping all safety limits fixed."""
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    validate_trace(records)
    states = [r["state"] for r in records]
    config = spec.with_suffix(".cfg").read_text()
    for symbol, field in (
        ("MaxEpoch", "epoch"),
        ("MaxRevision", "revision"),
        ("MaxCells", "issued"),
        ("MaxJobs", "job"),
        ("MaxSeq", "seq"),
        ("Heights", "z_mm"),
        ("Speeds", "speed"),
    ):
        values = {state[field] for state in states}
        new = (
            str(max(1, max(values)))
            if symbol.startswith("Max")
            else "{" + ", ".join(map(str, sorted(values))) + "}"
        )
        config = re.sub(rf"(?m)^(\s*{symbol}\s*=\s*).*", rf"\g<1>{new}", config)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "runtime.cfg"
        path.write_text(config)
        result = subprocess.run(
            [executable, "conform", "-json", "-config", str(path), "-trace", str(trace), str(spec)],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise TraceViolation(result.stdout or result.stderr)
    verdict = json.loads(result.stdout)
    _require(
        verdict["status"] == "conforms"
        and verdict["matched"] == len(records)
        and verdict["ignored"] == 0,
        "incomplete formal replay",
    )
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--complete", action="store_true", help="reject outstanding work")
    parser.add_argument("--everystate", nargs="?", const="everystate", metavar="BINARY")
    package = Path(__file__).resolve().parent
    bundled = package / "specs" / "RuaCoordinator.tla"
    default_spec = bundled if bundled.is_file() else package.parent / "specs" / bundled.name
    parser.add_argument("--spec", type=Path, default=default_spec)
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8") as f:
            state = validate_trace((json.loads(line) for line in f), require_complete=args.complete)
        result = {"status": "conforms", "phase": state.phase, "epoch": state.epoch}
        if args.everystate:
            result["everystate"] = check_everystate(args.trace, args.spec, args.everystate)
        print(json.dumps(result))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
