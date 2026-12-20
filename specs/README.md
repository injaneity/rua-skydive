# Coordinator model

[RuaCoordinator.tla](RuaCoordinator.tla) describes one arm. A set of pending triples holds cell ID, voice epoch and local revision. The planner may drop any ticket, deliver stale requests after newer ones, or return a currently authorized cell. Only the latest pending ticket with the current epoch and revision can start a runner. The active set records ownership independently of the controller phase.

A runner can send a target, hold, transfer through a gripper job, or finish. Stop, fault and barge-in atomically revoke ownership and invalidate outstanding tickets. The accepted gripper transfer is one abstract transition. The runtime fences each step inside that transfer. The model records command authorization and confirmed progress. It abstracts away network latency, continuous dynamics and the physical state during braking.

## Exhaustive checks

Use [Everystate 0.3.1](https://github.com/injaneity/everystate/tree/c1544c8dc536fb3460badab96db354f1165700ed) or TLC. Run from the package root.

```sh
everystate -json specs/RuaCoordinator.tla
uv run python specs/check_model.py --everystate everystate
java -XX:+UseParallelGC -Xmx1400m -cp "$TLA2TOOLS_JAR" tlc2.TLC \
  -workers 2 -config specs/RuaCoordinator.cfg specs/RuaCoordinator.tla
```

The [configuration](RuaCoordinator.cfg) explores three voice epochs, two interlock revisions, three planner requests, four interactive reservations, and up to four numbered inputs per reservation. Candidate heights include values below the floor and beyond the reach bound. Candidate speeds include a value above the ceiling. The action guards filter these independently of the invariants.

| Invariant | What must hold |
| --- | --- |
| TypeOK | State, ticket components, counters, latches and phases are well typed |
| NoStaleCellExecution | The runner owns the latest cell and its captured epoch and revision remain current |
| SingleActiveJob | At most one runner owns the arm, exactly when moving or holding |
| RevisionMonotonicity | Every interlock advances the revision once and other events preserve it |
| SeqMonotonicity | Reservations reset sequence, targets and holds advance it once, other events preserve it |
| WorkspaceSafety | The last authorized height and speed stay in bounds, with zero speed outside moving |
| StopDominance | A latched stop excludes active work through recovery |
| FaultContainment | An outstanding fault remains stopped or recovering and cannot own a runner |

The three leads-to properties check that accepted runners drain, pending plans eventually drain and recovery ends. Weak fairness applies to finishing, planner cleanup and recovery completion. The environment can decline to request recovery indefinitely. Deadlock checking is enabled. Only the drained idle state at exhausted environment bounds can explicitly park. The optional mutation harness checks all eight invariants, removes each fairness assumption in turn and introduces a terminal deadlock in temporary copies. The original model remains unchanged.

## Concrete replay

```sh
uv run rua-skydive --trace demo.jsonl
uv run rua-trace demo.jsonl --complete
uv run rua-trace demo.jsonl --complete --everystate everystate
```

One JSON observation records the initial state, followed by indexed action labels, parameters, monotonic timestamps and post-states. The Python checker verifies every guard, changed field, unchanged field, parameter, invariant and history value. By default it accepts a valid finite prefix. `--complete` also rejects pending tickets, an active job or unfinished recovery.

The optional second check runs `everystate conform` against the actual observations. It writes a temporary configuration with counter domains large enough for the trace and the observed integer height and speed choices. It leaves the safety limits, actions and invariants intact. The model derives the hidden counter-event kind from each action. No hidden steps or ignored observations are accepted. Finite replay checks safety and transition conformance. Temporal liveness is checked separately by exhaustive search over the bounded model.
