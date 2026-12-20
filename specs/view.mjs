export const title = "SO-101 motion and shutdown";
export function state({ mode, job }) {
  if (["trip", "fault"].includes(mode)) return "Inhibited";
  if (mode === "disable") return "Verify torque off";
  if (["stop", "lower"].includes(mode)) return "Parking";
  if (["ws", "retry", "http"].includes(job)) return "Planning";
  if (job === "cell") return "JS cell";
  return mode === "open" ? "Powered" : "Parked";
}
export function step(action, from, to) {
  if (action === "Fault" && !["JS cell", "Verify torque off", "Powered", "Parking"].includes(state(from))) return null;
  if (action === "Manual" && to.job === "cell") return null;
  if (from.mode === "fault" && to.mode === "stop") return "retry STOP";
  return { Delegate: "request", Manual: "request", Plan: "current plan", Complete: "done",
    Interrupt: "barge-in", Stop: "STOP or close", Disconnect: "STOP or close", Park: "already down",
    AtRest: "lowered", Fault: "fault", Verify: "confirmed", Timeout: "timeout" }[action] ?? null;
}
