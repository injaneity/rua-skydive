#!/usr/bin/env node
/**
 * Persistent Node.js v22 JavaScript REPL for SO-101 live robot control.
 * Protocol: newline-delimited JSON over stdin -> stdout.
 * Input:  { id, code, timeoutMs? }
 * Output: { id, ok, result?, logs, error?, durationMs }
 */

import readline from "node:readline";
import util from "node:util";
import vm from "node:vm";
import { AsyncLocalStorage } from "node:async_hooks";

const ROBOT_API = process.env.ROBOT_API_URL || "http://127.0.0.1:8787/internal/robot";
const cell = new AsyncLocalStorage();

async function callRobot(method, args = {}) {
  const res = await fetch(`${ROBOT_API}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Robot-Cell": cell.getStore() },
    body: JSON.stringify(args),
  });
  const data = await res.json();
  if (!res.ok || data.error) {
    throw new Error(data.error || `Robot API HTTP ${res.status}`);
  }
  return data.result;
}

let activeLogs = [];

const sandboxConsole = {
  log: (...args) => activeLogs.push(args.map((a) => (typeof a === "string" ? a : util.inspect(a, { depth: 4 }))).join(" ")),
  info: (...args) => activeLogs.push(args.map((a) => (typeof a === "string" ? a : util.inspect(a, { depth: 4 }))).join(" ")),
  warn: (...args) => activeLogs.push("[warn] " + args.map((a) => (typeof a === "string" ? a : util.inspect(a, { depth: 4 }))).join(" ")),
  error: (...args) => activeLogs.push("[error] " + args.map((a) => (typeof a === "string" ? a : util.inspect(a, { depth: 4 }))).join(" ")),
};

const robot = {
  /** Read current joint positions, EEPROM limits, voltage, and temperatures */
  state: () => callRobot("state"),
  /** Enable torque safely (initializes goal=present first) */
  enable: () => callRobot("enable"),
  /** Smoothly lift arm from resting pose into balanced upright ready pose */
  lift: () => callRobot("lift"),
  /** Smooth cosine-eased move. pose = { shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper } or IDs 1..6 */
  move: (pose, duration = 0.8) => callRobot("move", { pose, duration }),
  /** Fast atomic WritePosEx move. speed: 50..3400, acc: 1..254, wait: optional seconds */
  snap: (pose, opts = {}) => callRobot("snap", { pose, ...opts }),
  /** Set gripper opening: 0.0 (closed) .. 1.0 (open) */
  gripper: (openFrac, duration = 0.4) => callRobot("gripper", { open_frac: openFrac, duration }),
  /** Aim wrist camera relative to center: panDeg (-70..70), tiltDeg (-60..60, + = up) */
  look: (panDeg = 0, tiltDeg = 0, duration = 0.6) => callRobot("look", { pan_deg: panDeg, tilt_deg: tiltDeg, duration }),
  /** Friendly wave routine */
  wave: (cycles = 2) => callRobot("wave", { cycles }),
  /** Smoothly return to original resting pose and disable torque */
  park: () => callRobot("park"),
  /** Cancellable sleep in seconds */
  sleep: (seconds) => callRobot("sleep", { seconds }),
  /** Tell GPT-Live-1.2 something to say aloud right now */
  say: (text) => callRobot("say", { text }),
};

const context = vm.createContext({
  robot,
  sleep: (s) => robot.sleep(s),
  console: sandboxConsole,
  Math,
  Date,
  JSON,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  Map,
  Set,
  setTimeout,
  clearTimeout,
});

// Helper to run async JS while allowing top-level await & returning final value
async function evalCode(code, timeoutMs = 25000) {
  activeLogs = [];
  const t0 = Date.now();

  // Wrap in async function; also support single-expression return fallback
  const wrapped = `(async () => {\n${code}\n})()`;
  const script = new vm.Script(wrapped, { filename: "gpt-live-repl.js" });
  const promise = script.runInContext(context, { timeout: 5000 });

  const timeoutPromise = new Promise((_, reject) =>
    setTimeout(() => reject(new Error(`JS execution timed out after ${timeoutMs}ms`)), timeoutMs)
  );

  const value = await Promise.race([promise, timeoutPromise]);
  let serialized;
  try {
    serialized = value === undefined ? null : JSON.parse(JSON.stringify(value));
  } catch {
    serialized = util.inspect(value, { depth: 4 });
  }
  return {
    result: serialized,
    logs: activeLogs.slice(-50),
    durationMs: Date.now() - t0,
  };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch (e) {
    process.stdout.write(JSON.stringify({ id: null, ok: false, error: `Invalid JSON: ${e.message}`, logs: [] }) + "\n");
    return;
  }
  try {
    const out = await cell.run(req.id, () => evalCode(req.code || "", req.timeoutMs || 25000));
    process.stdout.write(JSON.stringify({ id: req.id, ok: true, ...out }) + "\n");
  } catch (err) {
    process.stdout.write(
      JSON.stringify({
        id: req.id,
        ok: false,
        error: err && err.stack ? err.stack.split("\n").slice(0, 4).join("\n") : String(err),
        logs: activeLogs.slice(-50),
      }) + "\n"
    );
  }
});
