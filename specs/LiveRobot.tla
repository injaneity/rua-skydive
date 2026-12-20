---------------------------- MODULE LiveRobot ----------------------------
EXTENDS Naturals, FiniteSets
VARIABLES job, bus, mode, power, online, seen, starts, late, violation
vars == <<job, bus, mode, power, online, seen, starts, late, violation>>
stable == <<online, seen, starts, late, violation>>
network == {"ws", "retry", "http"}
ready == {"parked", "open"}
parking == {"stop", "lower", "disable", "trip"}
Init == /\ job = "idle" /\ bus = {} /\ mode = "parked" /\ power = "off"
        /\ online = TRUE /\ seen = FALSE /\ starts = 0 /\ late = "none" /\ violation = FALSE

Admit == job = "idle" /\ mode \in ready
Delegate == /\ Admit /\ online /\ ~seen
            /\ job' = "ws" /\ seen' = TRUE /\ starts' = starts + 1
            /\ UNCHANGED <<bus, mode, power, online, late, violation>>
Manual == /\ Admit /\ job' \in {"cell", "ws"} /\ online' = TRUE
          /\ UNCHANGED <<bus, mode, power, seen, starts, late, violation>>
Retry == /\ job \in {"ws", "retry"} /\ job' = IF job = "ws" THEN "retry" ELSE "http"
         /\ UNCHANGED <<bus, mode, power, stable>>
Tickets(possible) == IF possible THEN {"current", "expired"} ELSE {"current"}
Plan == /\ job \in network /\ job' = "cell"
        /\ \E epoch \in Tickets(late # "none") : epoch = "current" /\ violation' = (violation \/ epoch = "expired")
        /\ UNCHANGED <<bus, mode, power, online, seen, starts, late>>
TakeBus == /\ job = "cell" /\ bus = {} /\ bus' = bus \cup {"current"}
           /\ \E cell \in Tickets(late = "cell") : cell = "current" /\ violation' = (violation \/ cell = "expired")
           /\ UNCHANGED <<job, mode, power, online, seen, starts, late>>
Write == /\ \E ticket \in bus \ {"park"} :
                /\ ticket = "current"
                /\ violation' = (violation \/ ticket = "expired" \/ mode \notin ready)
         /\ power' = "on" /\ mode' = "open"
         /\ UNCHANGED <<job, bus, online, seen, starts, late>>
Expire == /\ job' = IF job = "idle" THEN "idle" ELSE "drain"
          /\ late' = IF job = "cell" THEN "cell" ELSE IF job \in network /\ late = "none" THEN "plan" ELSE late
          /\ bus' = IF "current" \in bus THEN {"expired"} ELSE bus
Interrupt == /\ job \in network \cup {"cell"} /\ Expire
             /\ UNCHANGED <<mode, power, online, seen, starts, violation>>
Complete == /\ job = "cell" /\ Expire /\ UNCHANGED <<mode, power, online, seen, starts, violation>>
Unlock == /\ job = "drain" /\ job' = "idle" /\ UNCHANGED <<bus, mode, power, stable>>
DropBus == /\ bus \cap {"expired", "current"} # {} /\ bus' = bus \cap {"park"}
           /\ UNCHANGED <<job, mode, power, stable>>

RequestStop == /\ Expire /\ mode' = IF mode \in parking THEN mode ELSE "stop"
               /\ UNCHANGED <<power, seen, starts, violation>>
Stop == RequestStop /\ UNCHANGED online
Timeout == /\ job = "http" /\ Expire /\ mode' = IF power = "on" THEN "stop" ELSE mode
           /\ UNCHANGED <<power, online, seen, starts, violation>>
Disconnect == online /\ RequestStop /\ online' = FALSE
Reconnect == /\ ~online /\ Admit /\ online' = TRUE
             /\ UNCHANGED <<job, bus, mode, power, seen, starts, late, violation>>
Park == /\ mode = "stop" /\ bus = {} /\ bus' = bus \cup {"park"}
        /\ mode' = IF power = "on" THEN "lower" ELSE "disable"
        /\ UNCHANGED <<job, power, stable>>
AtRest == /\ mode = "lower" /\ mode' = "disable" /\ UNCHANGED <<job, bus, power, stable>>
Fault == /\ mode \in ready \cup {"lower", "disable"} /\ Expire
         /\ mode' = "trip" /\ power' = "pending" /\ UNCHANGED <<online, seen, starts, violation>>
TryAll == /\ mode = "trip" /\ bus \subseteq {"park"} /\ power = "pending"
          /\ bus' = {"park"} /\ power' = "unknown" /\ UNCHANGED <<job, mode, stable>>
FailSafe == /\ mode = "trip" /\ power = "unknown" /\ bus' = {} /\ mode' = "fault"
            /\ UNCHANGED <<job, power, stable>>
Verify == /\ mode = "disable" /\ bus' = {} /\ mode' = "parked" /\ power' = "off"
          /\ UNCHANGED <<job, stable>>

Next == Delegate \/ Manual \/ Retry \/ Plan \/ TakeBus \/ Write \/ Interrupt \/ Complete \/ Unlock
        \/ DropBus \/ Stop \/ Timeout \/ Disconnect \/ Reconnect \/ Park \/ AtRest \/ Fault \/ TryAll \/ FailSafe \/ Verify
Spec == Init /\ [][Next]_vars /\ WF_vars(Retry \/ Plan \/ Timeout) /\ WF_vars(Complete)
        /\ WF_vars(Unlock) /\ WF_vars(DropBus) /\ WF_vars(Park) /\ WF_vars(AtRest)
        /\ WF_vars(Verify) /\ WF_vars(TryAll) /\ WF_vars(FailSafe)

Exclusive == Cardinality(bus) <= 1
Fenced == ~violation
StopWins == mode \notin ready => job \in {"idle", "drain"}
VerifiedOff == mode = "parked" => power = "off"
CutAttempted == mode = "fault" => power = "unknown"
ClosedSafe == ~online => mode # "open" /\ job \in {"idle", "drain"}
Once == starts <= 1
CookReleases == (job # "idle") ~> (job = "idle")
StopCompletes == (mode \in parking) ~> (mode \in {"parked", "fault"})
HealthyPark == (mode \in {"stop", "lower", "disable"}) ~> (mode \in {"parked", "trip"})
FaultLatches == (mode = "trip") ~> (mode = "fault")
============================================================================
