import {createScene} from './scene.js';

const canvas = document.querySelector('#arm');
const laptopVideo = document.querySelector('#laptopVideo');
const wristVideo = document.querySelector('#wristVideo');
const status = document.querySelector('#status');
const motionKeys = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'KeyZ', 'KeyX',
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
]);
const keys = new Set();
let scene, socket, state, gesture, drag, grip, reconnect, cameraBusy = false, leaving = false;
let cameraOnly = true, stopping = false;

const metrics = ['reach', 'height', 'hint'].map(id => document.getElementById(id));
const tracks = ['Pan', 'Lift', 'Elbow', 'Pitch', 'Roll', 'Claw'].map((name, index) => {
  const label = document.createElement('label');
  label.style.setProperty('--joint', ['#f59e0b','#f59e0b','#0ea5e9','#7c3aed','#7c3aed','#10b981'][index]);
  label.innerHTML = `<span>${name}</span><b>—</b><input type="range" aria-label="${name}" disabled><small></small><small></small>`;
  const [, value, input, min, max] = label.children;
  input.addEventListener('input', () => {
    if (!state?.can_target) return;
    release();
    send({joint: [index, input.valueAsNumber]});
  });
  document.querySelector('#tracks').append(label);
  return {input, value, min, max};
});

function text(element, content) {
  if (element.textContent !== content) element.textContent = content;
}

const degrees = ticks => `${Math.round((ticks - 2047) * 360 / 4096)}°`;
const aperture = (ticks = state.ticks[5]) => {
  const low = state.low?.[5] ?? 1401, high = state.high?.[5] ?? 2694;
  return Math.max(0, Math.min(1, (ticks - low) / (high - low)));
};
const canDrag = () => state?.can_target ?? ['live', 'sim'].includes(state?.phase);

function telemetry() {
  const [reach, height, hint] = metrics;
  const available = Boolean(state?.can_target);
  const [forward, lateral, vertical] = state?.tcp ?? [];
  text(reach, state?.tcp ? `${(Math.hypot(forward, lateral) / 10).toFixed(1)} cm` : '—');
  text(height, state?.tcp ? `${(vertical / 10).toFixed(1)} cm` : '—');
  text(hint, available ? 'Click a track to set a joint' : state?.ticks && !state.low ? 'Tracks need server update' : '');
  tracks.forEach(({input, value, min, max}, index) => {
    input.disabled = !available;
    if (!state?.ticks) {
      text(value, '—');
      return;
    }
    const ticks = state.ticks[index];
    const format = position => index === 5 ? `${Math.round(aperture(position) * 100)}%` : degrees(position);
    const reading = format(ticks);
    const goal = state.joint?.[0] === index ? state.joint[1] : null;
    text(value, goal === null ? reading : `${reading} → ${format(goal)}`);
    if (!state.low) return;
    if (Number(input.min) !== state.low[index] || Number(input.max) !== state.high[index]) {
      input.min = state.low[index];
      input.max = state.high[index];
      text(min, index === 5 ? 'Closed' : degrees(input.min));
      text(max, index === 5 ? 'Open' : degrees(input.max));
    }
    const position = goal ?? ticks;
    if (!input.matches(':active') && input.valueAsNumber !== position) input.value = position;
    const description = format(position);
    if (input.ariaValueText !== description) input.ariaValueText = description;
  });
}

function show(phase, message) {
  if (status.textContent !== message) status.textContent = message;
  if (status.dataset.phase !== phase) status.dataset.phase = phase;
}

function renderStatus() {
  if (!state) return;
  if (state.phase === 'fault') {
    show('fault', 'Stopped · Press P to reset and reconnect');
    return;
  }
  const modeTag = cameraOnly ? 'Dual-cam view' : '3D + Laptop view';
  const clawPct = Math.round(aperture() * 100);
  const labels = {
    live: `${modeTag} · ${(state.write_ms ?? 0).toFixed(1)} ms · ${state.voltage?.toFixed(1)} V · Claw ${clawPct}%`,
    parked: `${modeTag} · Parked · Press U to elevate`,
    support: `${modeTag} · Torque off · Support arm at rest`,
    sim: `${modeTag} · Sim only · Arm unplugged`,
    lifting: `${modeTag} · Elevating smoothly`,
    parking: `${modeTag} · Parking smoothly`,
  };
  show(state.phase, labels[state.phase] || state.phase);
}

function toggleView() {
  cameraOnly = !cameraOnly;
  document.body.classList.toggle('camera-only', cameraOnly);
  if (cameraOnly) {
    release();
    send({clear: true});
  }
  renderStatus();
}

function send(extra = {}) {
  if (socket?.readyState !== WebSocket.OPEN || !state || state.phase === 'fault') return;
  if (!extra.park && socket.bufferedAmount > 1024) return;
  socket.send(JSON.stringify({epoch: state.epoch, keys: [...keys], drag, ...extra}));
}

function release() {
  keys.clear();
  gesture = drag = grip = null;
}

function park() {
  release();
  send({park: true});
}

function connect() {
  if (leaving || stopping || document.hidden || socket?.readyState <= WebSocket.OPEN) return;
  clearTimeout(reconnect);
  socket = new WebSocket(`ws://${location.host}/ws/teleop`);
  socket.onmessage = event => {
    if (event.target !== socket || stopping) return;
    const next = JSON.parse(event.data);
    if (state?.epoch !== next.epoch || next.phase === 'parking') release();
    state = next;
    if (state.phase !== 'fault') scene.pose(state, aperture());
    telemetry();
    renderStatus();
  };
  socket.onclose = event => {
    if (event.target !== socket || stopping) return;
    release();
    if (leaving) return;
    if (state?.phase === 'fault') {
      show('fault', 'Stopped · Press P to reset and reconnect');
      return;
    }
    show('offline', 'Arm unavailable · Reconnecting · P to park');
    state = null;
    telemetry();
    reconnect = setTimeout(connect, 2000);
  };
}

async function recover() {
  if (stopping) return;
  stopping = true;
  clearTimeout(reconnect);
  release();
  socket?.close();
  show('parking', 'Requesting park');
  try {
    const response = await fetch('/api/stop', {method: 'POST'});
    if (!response.ok) throw Error('Park request failed');
    show('offline', 'Reconnecting');
  } catch {
    show('fault', 'Park not confirmed · P to retry');
  } finally {
    stopping = false;
    state = null;
    telemetry();
    connect();
  }
}

function key(event) {
  const {code} = event;
  if (!motionKeys.has(code) && !['KeyM', 'KeyU', 'KeyR', 'KeyT', 'KeyP', 'Escape', 'Space'].includes(code)) return;
  const pressed = event.type === 'keydown';
  if (pressed && (event.metaKey || event.ctrlKey || event.altKey || document.hidden)) return;
  event.preventDefault();
  if (event.repeat) return;
  if (pressed && code === 'KeyM') {
    toggleView();
    return;
  }
  if (pressed && (!state || state.phase === 'fault') && ['KeyP', 'Escape'].includes(code)) {
    recover();
    return;
  }
  if (!state || state.phase === 'fault') return;
  if (motionKeys.has(code)) {
    if (pressed) keys.add(code);
    else keys.delete(code);
    if (code === 'KeyZ' || code === 'KeyX') grip = null;
    send({coarse: event.shiftKey});
  } else if (pressed) {
    if (code === 'KeyU') {
      release();
      send({elevate: true});
    } else if (code === 'KeyR') {
      release();
      send({reset: true});
    } else if (code === 'KeyT') {
      release();
      send({tap: true});
    } else if (code === 'Space') {
      grip = (grip ?? aperture()) > 0.25 ? 0 : 1;
      send({grip});
    } else {
      park();
    }
  }
}

const isWrist = device => /shunccm|1bcf[:\s-]+2281/i.test(device.label);
const isLaptop = device => !isWrist(device) && /facetime|built-in|macbook/i.test(device.label) && !/desk view/i.test(device.label);
const cameraRank = device => isLaptop(device) ? 3 : (!isWrist(device) && !/desk view/i.test(device.label)) ? 2 : !isWrist(device) ? 1 : 0;
const cameras = async () => (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
const stopVideo = el => el?.srcObject?.getTracks().forEach(track => track.stop());
const stopCameras = () => { stopVideo(laptopVideo); stopVideo(wristVideo); };

async function attachFeed(el, candidates, constraints, onReconnect) {
  if (!el || leaving) return;
  const current = el.srcObject?.getVideoTracks()[0];
  for (const device of candidates) {
    if (leaving) break;
    if (current?.readyState === 'live' && device.deviceId === current.getSettings().deviceId) return;
    let next;
    try {
      next = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {deviceId: {exact: device.deviceId}, ...constraints},
      });
    } catch {
      continue;
    }
    if (leaving) { next.getTracks().forEach(track => track.stop()); return; }
    stopVideo(el);
    const track = next.getVideoTracks()[0];
    track.onended = () => {
      if (el.srcObject !== next) return;
      el.srcObject = null;
      onReconnect();
    };
    el.srcObject = next;
    await el.play().catch(() => {});
    return;
  }
}

async function connectCameras(cycleLaptop = false) {
  if (!navigator.mediaDevices || cameraBusy || leaving) return;
  cameraBusy = true;
  try {
    let devices = await cameras();
    if (!devices.some(device => device.label)) {
      const probe = await navigator.mediaDevices.getUserMedia({audio: false, video: true});
      try { devices = await cameras(); }
      finally { probe.getTracks().forEach(track => track.stop()); }
    }
    const laptopCandidates = devices.filter(d => !isWrist(d)).sort((a, b) => cameraRank(b) - cameraRank(a));
    if (cycleLaptop && laptopVideo?.srcObject) {
      const currentId = laptopVideo.srcObject.getVideoTracks()[0]?.getSettings().deviceId;
      const idx = laptopCandidates.findIndex(d => d.deviceId === currentId);
      if (idx >= 0) laptopCandidates.push(...laptopCandidates.splice(0, idx + 1));
    }
    const wristCandidates = devices.filter(isWrist);
    await attachFeed(
      laptopVideo,
      laptopCandidates.length ? laptopCandidates : devices,
      {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30, max: 30}},
      () => connectCameras(),
    );
    await attachFeed(
      wristVideo,
      wristCandidates,
      {width: {ideal: 640}, height: {ideal: 480}, frameRate: {ideal: 15, max: 15}},
      () => connectCameras(),
    );
  } catch {
  } finally {
    cameraBusy = false;
  }
}

function bind() {
  window.addEventListener('keydown', key);
  window.addEventListener('keyup', key);
  window.addEventListener('blur', () => { release(); send({clear: true}); });
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (cameraOnly || !event.isPrimary || ![0, 2].includes(event.button)) return;
    if (event.button === 0 && !canDrag()) return;
    canvas.setPointerCapture(event.pointerId);
    gesture = {id: event.pointerId, move: event.button === 0 ? scene.beginDrag(event) : null, left: event.clientX, top: event.clientY};
  });
  canvas.addEventListener('pointermove', event => {
    if (gesture?.id !== event.pointerId) return;
    if (gesture.move) {
      if (!drag && Math.hypot(event.clientX - gesture.left, event.clientY - gesture.top) < 4) return;
      drag = gesture.move(event);
      send();
    } else {
      scene.orbit(event.clientX - gesture.left, event.clientY - gesture.top);
      gesture.left = event.clientX;
      gesture.top = event.clientY;
    }
  });
  canvas.addEventListener('lostpointercapture', event => {
    if (gesture?.id !== event.pointerId) return;
    gesture = drag = null;
    send();
  });
  canvas.addEventListener('wheel', event => {
    if (cameraOnly || !canDrag() || event.ctrlKey) return;
    event.preventDefault();
    grip = Math.max(0, Math.min(1, (grip ?? aperture()) - Math.sign(event.deltaY) * 0.1));
    send({grip});
  }, {passive: false});
  laptopVideo?.addEventListener('click', () => connectCameras(true));
  wristVideo?.addEventListener('click', () => connectCameras(false));
  navigator.mediaDevices?.addEventListener('devicechange', () => connectCameras());
  setInterval(() => { if (!document.hidden) send(); }, 100);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (state?.connected) park();
      else { release(); send({clear: true}); }
    } else if (!socket || socket.readyState === WebSocket.CLOSED) {
      clearTimeout(reconnect);
      connect();
    }
  });
  window.addEventListener('pagehide', () => {
    leaving = true;
    clearTimeout(reconnect);
    park();
    socket?.close();
    stopCameras();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) location.reload();
  });
}

try {
  scene = await createScene(canvas);
  bind();
  connect();
  connectCameras();
} catch (error) {
  show('fault', '3D unavailable · Check WebGL');
  console.error(error);
}
