--------------------------- MODULE RuaCoordinator ---------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS MaxEpoch, MaxRevision, MaxCells, MaxJobs, MaxSeq,
          Z_FLOOR, MAX_SPEED, Heights, Speeds

VARIABLES epoch, revision, issued, pending, active, owner_epoch, owner_revision,
          job, seq, phase, z_mm, speed, stop_latch, fault_latch,
          prev_revision, prev_seq, prev_job, counter_event

vars == <<epoch, revision, issued, pending, active, owner_epoch, owner_revision,
          job, seq, phase, z_mm, speed, stop_latch, fault_latch,
          prev_revision, prev_seq, prev_job, counter_event>>

\* A history variable records which counter the accepted event must advance.
\* The runtime checker gets this information from the logged action label.
History(event) ==
    /\ prev_revision' = revision /\ prev_seq' = seq /\ prev_job' = job
    /\ counter_event' = event

Init ==
    /\ epoch = 0 /\ revision = 0 /\ issued = 0 /\ pending = {}
    /\ active = {} /\ owner_epoch = 0 /\ owner_revision = 0
    /\ job = 0 /\ seq = 0 /\ phase = "idle"
    /\ z_mm = Z_FLOOR /\ speed = 0
    /\ stop_latch = FALSE /\ fault_latch = FALSE
    /\ prev_revision = 0 /\ prev_seq = 0 /\ prev_job = 0 /\ counter_event = "none"

Voice ==
    /\ active = {} /\ phase # "recovering" /\ epoch < MaxEpoch
    /\ epoch' = epoch + 1
    /\ History("none")
    /\ UNCHANGED <<revision, issued, pending, active, owner_epoch, owner_revision,
                   job, seq, phase, z_mm, speed, stop_latch, fault_latch>>

\* A request captures the epoch and local interlock revision before planning.
\* More than one plan may be in flight. Only the newest reply has authority.
Plan ==
    /\ phase = "idle" /\ epoch > 0 /\ issued < MaxCells
    /\ issued' = issued + 1
    /\ pending' = pending \cup {<<issued + 1, epoch, revision>>}
    /\ History("none")
    /\ UNCHANGED <<epoch, revision, active, owner_epoch, owner_revision, job,
                   seq, phase, z_mm, speed, stop_latch, fault_latch>>

Discard(c) ==
    /\ \E p \in pending : p[1] = c
    /\ pending' = {p \in pending : p[1] # c}
    /\ History("none")
    /\ UNCHANGED <<epoch, revision, issued, active, owner_epoch, owner_revision,
                   job, seq, phase, z_mm, speed, stop_latch, fault_latch>>

Start(c) ==
    /\ phase = "idle" /\ active = {} /\ job < MaxJobs
    /\ c = issued
    /\ \E p \in pending :
        /\ p[1] = c /\ p[2] = epoch /\ p[3] = revision
        /\ pending' = pending \ {p}
        /\ owner_epoch' = p[2] /\ owner_revision' = p[3]
    /\ active' = active \cup {c}
    /\ job' = job + 1 /\ seq' = 0 /\ phase' = "holding"
    /\ History("reserve")
    /\ UNCHANGED <<epoch, revision, issued, z_mm, speed, stop_latch, fault_latch>>

Running == /\ active # {} /\ phase \in {"moving", "holding"}
           /\ owner_epoch = epoch /\ owner_revision = revision
           /\ ~stop_latch /\ ~fault_latch

Target(z, v) ==
    /\ Running /\ seq < MaxSeq
    /\ z >= Z_FLOOR /\ z <= 425 /\ v <= MAX_SPEED
    /\ z_mm' = z /\ speed' = v /\ seq' = seq + 1 /\ phase' = "moving"
    /\ History("input")
    /\ UNCHANGED <<epoch, revision, issued, pending, active, owner_epoch,
                   owner_revision, job, stop_latch, fault_latch>>

Hold ==
    /\ Running /\ seq < MaxSeq
    /\ phase' = "holding" /\ seq' = seq + 1 /\ speed' = 0
    /\ History("input")
    /\ UNCHANGED <<epoch, revision, issued, pending, active, owner_epoch,
                   owner_revision, job, z_mm, stop_latch, fault_latch>>

\* A confirmed jaw source job separates two interactive reservations.
Grip ==
    /\ Running /\ phase = "holding" /\ seq > 0 /\ job < MaxJobs
    /\ job' = job + 1 /\ seq' = 0
    /\ History("reserve")
    /\ UNCHANGED <<epoch, revision, issued, pending, active, owner_epoch,
                   owner_revision, phase, z_mm, speed, stop_latch, fault_latch>>

Finish ==
    /\ Running
    /\ active' = {} /\ owner_epoch' = 0 /\ owner_revision' = 0
    /\ phase' = "idle" /\ speed' = 0
    /\ History("none")
    /\ UNCHANGED <<epoch, revision, issued, pending, job, seq, z_mm, stop_latch, fault_latch>>

Revoke(fault) ==
    /\ revision < MaxRevision
    /\ revision' = revision + 1
    /\ active' = {} /\ owner_epoch' = 0 /\ owner_revision' = 0
    /\ speed' = 0 /\ stop_latch' = TRUE /\ fault_latch' = fault
    /\ phase' = IF fault THEN "faulted" ELSE "stopped"
    /\ History("interlock")
    /\ UNCHANGED <<issued, pending, job, seq, z_mm>>

Barge == /\ Running /\ epoch < MaxEpoch
         /\ epoch' = epoch + 1 /\ Revoke(FALSE)

Stop == /\ phase # "recovering" /\ UNCHANGED epoch /\ Revoke(fault_latch)

Fault == /\ UNCHANGED epoch /\ Revoke(TRUE)

Recover ==
    /\ phase \in {"stopped", "faulted"}
    /\ phase' = "recovering"
    /\ History("none")
    /\ UNCHANGED <<epoch, revision, issued, pending, active, owner_epoch,
                   owner_revision, job, seq, z_mm, speed, stop_latch, fault_latch>>

Recovered ==
    /\ phase = "recovering"
    /\ phase' = "idle" /\ stop_latch' = FALSE /\ fault_latch' = FALSE
    /\ History("none")
    /\ UNCHANGED <<epoch, revision, issued, pending, active, owner_epoch,
                   owner_revision, job, seq, z_mm, speed>>

\* Only a fully drained model at its finite environment bounds may park.
Quiescent ==
    /\ epoch = MaxEpoch /\ revision = MaxRevision /\ issued = MaxCells
    /\ phase = "idle" /\ pending = {} /\ active = {}
    /\ UNCHANGED vars

DropOne == \E c \in 1..MaxCells : Discard(c)

Next ==
    \/ Voice \/ Plan \/ (\E c \in 1..MaxCells : Discard(c))
    \/ (\E c \in 1..MaxCells : Start(c))
    \/ (\E z \in Heights, v \in Speeds : Target(z, v))
    \/ Hold \/ Grip \/ Finish \/ Barge \/ Stop \/ Fault
    \/ Recover \/ Recovered \/ Quiescent

TypeOK ==
    /\ epoch \in 0..MaxEpoch /\ revision \in 0..MaxRevision
    /\ issued \in 0..MaxCells /\ job \in 0..MaxJobs /\ seq \in 0..MaxSeq
    /\ active \subseteq 1..issued
    /\ \A p \in pending : /\ p[1] \in 1..issued /\ p[2] \in 1..epoch
                         /\ p[3] \in 0..revision /\ p[1] \notin active
    /\ owner_epoch \in 0..MaxEpoch /\ owner_revision \in 0..MaxRevision
    /\ prev_job \in 0..MaxJobs /\ prev_revision \in 0..MaxRevision
    /\ prev_seq \in 0..MaxSeq
    /\ counter_event \in {"input", "reserve", "interlock", "none"}
    /\ phase \in {"idle", "moving", "holding", "stopped", "faulted", "recovering"}
    /\ z_mm \in 0..1000 /\ speed \in 0..1000
    /\ stop_latch \in BOOLEAN /\ fault_latch \in BOOLEAN

NoStaleCellExecution ==
    active # {} => /\ owner_epoch = epoch /\ owner_revision = revision
                    /\ \A c \in active : c = issued

SingleActiveJob ==
    /\ Cardinality(active) <= 1
    /\ (active # {}) <=> (phase \in {"moving", "holding"})
    /\ active = {} => (owner_epoch = 0 /\ owner_revision = 0)

RevisionMonotonicity ==
    revision = prev_revision + (IF counter_event = "interlock" THEN 1 ELSE 0)

SeqMonotonicity ==
    /\ job = prev_job + (IF counter_event = "reserve" THEN 1 ELSE 0)
    /\ seq = IF counter_event = "reserve" THEN 0
             ELSE IF counter_event = "input" THEN prev_seq + 1 ELSE prev_seq

WorkspaceSafety ==
    /\ z_mm >= Z_FLOOR /\ z_mm <= 425 /\ speed <= MAX_SPEED
    /\ phase # "moving" => speed = 0

StopDominance ==
    /\ stop_latch <=> (phase \in {"stopped", "faulted", "recovering"})
    /\ stop_latch => (active = {} /\ speed = 0)

FaultContainment ==
    /\ fault_latch => (stop_latch /\ phase \in {"faulted", "recovering"} /\ active = {})
    /\ phase = "faulted" => fault_latch

\* Only the runner, planner cleanup and recovery completion are fair.
\* The environment need never speak again or request fault recovery.
Spec == Init /\ [][Next]_vars /\ WF_vars(Finish) /\ WF_vars(DropOne) /\ WF_vars(Recovered)
RunnerDrains == (active # {}) ~> (active = {})
PlannerDrains == (pending # {}) ~> (pending = {})
RecoveryEnds == (phase = "recovering") ~> (phase # "recovering")
=============================================================================
