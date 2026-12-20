import { editor } from "./editor.js";
import { createScene } from "./scene.js";

const $ = id => document.getElementById(id);
const motion = document.querySelectorAll("[data-action]");
const actions = {
  lift: {op:"ready"}, wave: {op:"wave", cycles:1},
  left: {op:"look", pan:30}, right: {op:"look", pan:-30},
  open: {op:"gripper", opening:1}, close: {op:"gripper", opening:0}
};
let sequence;
const names = ["Pan", "Shoulder", "Elbow", "Wrist flex", "Wrist roll", "Gripper"];
const wrist = $("wrist");
let engine, ready = false, cloud = false, busy = false, submitting = false, view = "orbit";
let sliders = [], latest, dragging = -1;
let show, videoActive = false;

function select(id) {
  view = id;
  document.querySelectorAll("[data-view]").forEach(el => el.setAttribute("aria-pressed", el.dataset.view === id));
  $("hint").hidden = view !== "orbit";
  engine?.selectView(id);
}

function controls() {
  const idle = ready && !busy && !submitting;
  sequence?.enable(idle);
  motion.forEach(btn => btn.disabled = !idle);
  sliders.forEach(({ input }) => input.disabled = !idle);
  $("parkBtn").disabled = !ready;
  $("resetBtn").disabled = !idle;
  $("graspBtn").disabled = !idle;
  $("request").disabled = !ready || !cloud;
  $("sendBtn").disabled = !idle || !cloud || !$("request").value.trim();
  if (!videoActive) $("talkBtn").disabled = !ready || !cloud;
}

function connection(on) {
  ready = on;
  $("connection").classList.toggle("connected", on);
  $("connection").lastElementChild.textContent = on ? "Simulation online" : "Disconnected";
  controls();
}

async function command(path, args) {
  if (submitting || busy || !ready) return;
  submitting = true;
  controls();
  $("timing").textContent = "";
  try {
    const response = await fetch("/sim/" + path, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(args)
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || result.summary || "Command failed");
    if (path === "reset") {
      select("orbit");
      show("Scene reset. Arm parked and blocks restored.", true);
    } else if (path === "api/cook") {
      if ($("request").value.trim() === args.prompt) $("request").value = "";
    } else {
      show(result.summary || "Motion complete", true);
    }
  } catch (error) {
    show(error.message, true);
  } finally {
    submitting = false;
    controls();
  }
}

function run(steps) {
  command("api/skills", { steps });
}

function updateSlider(i, ticks) {
  const { input, value } = sliders[i];
  input.value = ticks;
  input.style.setProperty("--p", ((ticks - input.min) / (input.max - input.min) * 100) + "%");
  value.textContent = ticks;
}

function makeSliders(limits) {
  sliders = Object.values(limits).map(([min, max], i) => {
    const label = document.createElement("label");
    const value = document.createElement("output");
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min, max, disabled: true });
    input.setAttribute("aria-label", names[i] + " servo ticks");
    input.oninput = () => { dragging = i; updateSlider(i, input.valueAsNumber); };
    input.onchange = () => {
      dragging = -1;
      run([{op:"joint", id:i+1, ticks:input.valueAsNumber}]);
    };
    input.onpointercancel = input.onblur = () => { dragging = -1; };
    label.append(names[i], input, value);
    $("joints").append(label);
    return { value, input };
  });
}

function listen() {
  const socket = new WebSocket("ws://" + location.host + "/sim/poses");
  socket.onmessage = event => {
    const frame = JSON.parse(event.data);
    if ("cloud" in frame) {
      cloud = frame.cloud;
      if (!cloud) show("Manual mode. Set OPENAI_API_KEY and restart for GPT.", true);
      return;
    }
    const idleChanged = busy !== frame.busy;
    busy = frame.busy;
    if (!ready) {
      $("load").hidden = true;
      connection(true);
    }
    if (idleChanged) controls();
    // Static scenes cost no continuous GPU draws. Keep the wrist video
    // producing frames for WebRTC even while the arm holds still.
    if (latest === event.data) return;
    latest = event.data;
    engine.apply(frame.poses);
    frame.ticks.forEach((ticks, i) => { if (dragging !== i) updateSlider(i, ticks); });
    document.querySelectorAll(".position output").forEach((el, i) => el.value = Math.round(frame.tool[i]));
  };
  socket.onclose = () => {
    connection(false);
    $("load").textContent = "Reconnecting to the simulation…";
    $("load").hidden = false;
    setTimeout(listen, 1500);
  };
}

export async function initialize(caption) {
  show = caption;
  try {
    const state = await (await fetch("/sim/api/robot/state")).json();
    if (!state.simulated) throw new Error("Simulator only. Check the server.");
    makeSliders(state.limits);
    sequence = await editor(run, updates => command("api/skills", {updates}), Object.values(state.limits));
    engine = await createScene($("scene"), wrist);
  } catch (err) {
    $("load").textContent = "Could not load the 3D view. " + err.message;
    console.error(err);
    return;
  }
  motion.forEach(btn => btn.onclick = () => run([actions[btn.dataset.action]]));
  $("graspBtn").onclick = () => run([{op:"pick"}]);
  $("request").oninput = controls;
  $("prompt").onsubmit = event => {
    event.preventDefault();
    const prompt = $("request").value.trim();
    if (!prompt || !cloud || submitting || busy) return;
    show("Selecting presets…", true);
    command("api/cook", { prompt, wait: true, data_url: wrist.toDataURL("image/jpeg", .8) });
  };
  document.querySelectorAll("[data-view]").forEach(btn => btn.onclick = () => select(btn.dataset.view));
  $("switchCamBtn").onclick = () => select(view === "wrist" ? "orbit" : "wrist");
  $("centerBtn").onclick = () => select("orbit");
  $("resetBtn").onclick = () => command("reset", {});
  window.addEventListener("keydown", e => {
    if (e.key === "Escape" && !e.repeat) $("parkBtn").click();
  });
  listen();
}

export function startVideo() {
  if (!ready) throw new Error("Wait for the simulated camera.");
  videoActive = true;
  engine.stream(true);
  return wrist.captureStream(15);
}

export function stopVideo() {
  videoActive = false;
  engine?.stream(false);
  controls();
}

export function handleMessage(msg) {
  sequence?.message(msg);
  if (msg.type === "preset_start") show(msg.data.explanation, true);
  if (msg.data?.timing?.dispatch_ms != null) {
    const timing = msg.data.timing;
    $("timing").textContent = timing.source + " · " + timing.dispatch_ms + " ms";
  }
  if (msg.type === "cook_status" && msg.data.running && msg.data.prompt) {
    show(msg.data.prompt, true);
    $("timing").textContent = "";
  }
  if (msg.type === "heard") show(msg.data.text, true);
}
