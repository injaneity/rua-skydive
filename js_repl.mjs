import readline from "node:readline";
import { format } from "node:util";
import vm from "node:vm";

async function evaluate({ id, code, timeoutMs }) {
  const started = Date.now();
  const logs = [];
  let timer;
  const controller = new AbortController();
  const log = (...args) => {
    logs.push(format(...args).slice(0, 800));
    if (logs.length > 50) logs.shift();
  };
  async function call(method, args = {}) {
    const response = await fetch(`${process.env.ROBOT_API_URL}/${method}`, {
      method: "POST", signal: controller.signal,
      headers: { "Content-Type": "application/json", "X-Robot-Cell": id },
      body: JSON.stringify(args),
    });
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
    return data.result;
  }
  const robot = Object.freeze({
    state: () => call("state"),
    enable: () => call("enable"),
    lift: () => call("lift"),
    elevate: () => call("elevate"),
    move: (pose, duration) => call("move", { pose, duration }),
    snap: (pose, { speed, acc, wait } = {}) => call("snap", { pose, speed, acc, wait }),
    gripper: (open_frac, duration) => call("gripper", { open_frac, duration }),
    look: (pan_deg, tilt_deg, duration) => call("look", { pan_deg, tilt_deg, duration }),
    turnLeft: (deg, duration) => call("turnLeft", { deg, duration }),
    turnRight: (deg, duration) => call("turnRight", { deg, duration }),
    lookUp: (deg, duration) => call("lookUp", { deg, duration }),
    lookDown: (deg, duration) => call("lookDown", { deg, duration }),
    levelCamera: (duration) => call("levelCamera", { duration }),
    nod: (deg) => call("nod", { deg }),
    wave: (cycles) => call("wave", { cycles }),
    park: () => call("park"),
    sleep: (seconds) => call("sleep", { seconds }),
    say: (text) => call("say", { text }),
    useCamera: (source) => call("useCamera", { source }),
  });
  try {
    const context = { robot, sleep: robot.sleep,
      console: { log, info: log, warn: (...args) => log("[warn]", ...args), error: (...args) => log("[error]", ...args) } };
    const body = `(async () => {\n${code}\n})()`;
    const value = vm.runInNewContext(body, context, { timeout: 5000, filename: "robot-cell.js" });
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error("Cell timed out")), timeoutMs);
    });
    const result = await Promise.race([value, timeout]);
    return JSON.stringify({ id, ok: true, result: result ?? null, logs, durationMs: Date.now() - started });
  } catch (error) {
    return JSON.stringify({ id, ok: false, error: String(error), logs });
  } finally {
    controller.abort();
    clearTimeout(timer);
  }
}

for await (const line of readline.createInterface({ input: process.stdin })) {
  process.stdout.write(await evaluate(JSON.parse(line)) + "\n");
}
