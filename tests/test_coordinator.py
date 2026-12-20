from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from rua_skydive.backends.base import BackendError, Preempted
from rua_skydive.backends.local_sim import LocalSim
from rua_skydive.coordinator import Busy, Interlocked, RuaCoordinator, StaleCell
from rua_skydive.trace_check import validate_trace


def test_out_of_order_plans_previous_epoch_and_same_epoch_are_rejected():
    c = RuaCoordinator()
    first = c.issue(c.voice())
    epoch = c.voice()
    second, latest = c.issue(epoch), c.issue(epoch)
    assert c.run_cell(latest, "arm.has_object()") is False
    for old in first, second, latest:
        with pytest.raises(StaleCell):
            c.run_cell(old, "arm.home()")
    assert c.backend.ticks == 0
    assert [e.action for e in c.trace].count("Start") == 1
    assert [e.action for e in c.trace].count("Discard") == 2
    validate_trace(c.trace, require_complete=True)


def test_ticket_cannot_be_forged_transferred_or_replayed():
    c, other = RuaCoordinator(), RuaCoordinator()
    ticket = c.issue(c.voice())
    for counterfeit in [replace(ticket), other.issue(other.voice())]:
        with pytest.raises(StaleCell):
            c.run_cell(counterfeit, "arm.hold()")
    c.run_cell(ticket, "arm.hold()")
    with pytest.raises(StaleCell):
        c.run_cell(ticket, "arm.hold()")
    assert c.state.seq == 1


def test_interactive_sequences_reset_only_after_new_reservations():
    c = RuaCoordinator()
    c.execute('arm.hold()\narm.pick(scene.locate("red cube"))\narm.hold()')
    c.execute("arm.hold()")
    grouped = {}
    for event in c.trace:
        if event.action in {"Hold", "Target"}:
            grouped.setdefault(event.state.job, []).append(event.state.seq)
    assert list(grouped) == [1, 2, 3]
    for seq in grouped.values():
        assert seq == list(range(1, len(seq) + 1))
    assert c.state.seq == 1 and c.state.phase == "idle"
    validate_trace(c.trace, require_complete=True)


class BlockedTarget(LocalSim):
    """Keep one acknowledgement in flight until the test releases it."""

    def __init__(self):
        super().__init__()
        self.waiting = Event()
        self.release = Event()
        self.sequences = []

    def target(self, lease, seq, joints, xyz):
        super().target(lease, seq, joints, xyz)
        self.sequences.append((lease.cell, seq))
        if seq == 6:
            self.waiting.set()
            if not self.release.wait(3):
                raise TimeoutError("test did not release blocked target")


def test_barge_in_revokes_lease_without_waiting_for_outstanding_io():
    sim = BlockedTarget()
    c = RuaCoordinator(sim)
    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(c.execute, 'arm.pick(scene.locate("red cube"))')
        assert sim.waiting.wait(2)
        assert c.state.phase == "moving"
        with pytest.raises(Busy):
            c.issue(c.epoch)
        try:
            assert pool.submit(c.voice).result(timeout=1) == 2
            assert not c.state.active and c.state.phase == "idle"
            assert c.revision == 1
            next_plan = c.issue(c.epoch)
            with pytest.raises(Busy):
                c.run_cell(next_plan, "arm.hold()")
        finally:
            sim.release.set()
        with pytest.raises(Preempted):
            job.result(timeout=2)
    assert sim.sequences == [(1, i) for i in range(1, 7)]
    assert c.run_cell(next_plan, "arm.verify_state(holding=False)")["holding"] is False
    actions = [e.action for e in c.trace]
    assert actions[actions.index("Barge") :][:3] == ["Barge", "Recover", "Recovered"]
    assert "Target" not in actions[actions.index("Barge") :]
    validate_trace(c.trace, require_complete=True)


def test_explicit_stop_and_fault_are_latched_over_voice_turns():
    c = RuaCoordinator()
    previous = c.issue(c.voice())
    c.stop()
    assert c.state.phase == "stopped" and c.revision == 1
    with pytest.raises(Interlocked):
        c.issue(c.voice())
    c.recover()
    with pytest.raises(StaleCell):
        c.run_cell(previous, "arm.home()")
    c.fault()
    c.stop()
    assert c.state.phase == "faulted" and c.state.fault_latch and c.revision == 3
    with pytest.raises(Interlocked):
        c.execute("arm.hold()")
    c.recover()
    c.execute("arm.hold()")
    validate_trace(c.trace, require_complete=True)


def test_stop_fences_old_replies_even_without_a_new_voice_epoch():
    c = RuaCoordinator()
    ticket = c.issue(c.voice())
    c.stop()
    c.recover()
    assert ticket.epoch == c.epoch and ticket.revision < c.revision
    with pytest.raises(StaleCell):
        c.run_cell(ticket, "arm.hold()")
    assert c.state.job == 0


def test_external_revision_change_before_admission_cannot_move():
    sim = LocalSim()
    c = RuaCoordinator(sim)
    ticket = c.issue(c.voice())
    sim.stop()
    sim.recover()
    with pytest.raises(BackendError, match="revision changed"):
        c.run_cell(ticket, "arm.home()")
    assert sim.ticks == 0 and c.state.phase == "faulted"
    validate_trace(c.trace, require_complete=True)


def test_recovery_failure_does_not_clear_fault(monkeypatch):
    c = RuaCoordinator()
    c.fault()

    def fail():
        raise BackendError("still interlocked")

    monkeypatch.setattr(c.backend, "recover", fail)
    with pytest.raises(BackendError, match="still interlocked"):
        c.recover()
    assert c.state.fault_latch and c.state.phase == "faulted"
    assert [e.action for e in c.trace][-2:] == ["Recover", "Fault"]
    validate_trace(c.trace, require_complete=True)


def test_lost_stop_acknowledgement_faults_instead_of_rearming(monkeypatch):
    c = RuaCoordinator()

    def fail():
        raise TimeoutError("stop timed out")

    monkeypatch.setattr(c.backend, "stop", fail)
    with pytest.raises(TimeoutError):
        c.stop()
    assert c.state.fault_latch and c.state.stop_latch
    with pytest.raises(Interlocked):
        c.issue(c.voice())
    validate_trace(c.trace, require_complete=True)


def test_transport_side_revocation_does_not_leave_a_phantom_runner():
    class LostLease(LocalSim):
        def target(self, lease, seq, joints, xyz):
            lease.cancelled.set()
            lease.checkpoint()

    c = RuaCoordinator(LostLease())
    with pytest.raises(Preempted):
        c.execute("arm.look_at((0.45,0.5))")
    assert c.state.phase == "faulted" and not c.state.active
    validate_trace(c.trace, require_complete=True)
