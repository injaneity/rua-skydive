import {createScene} from './scene.js';

const canvas = document.querySelector('#arm');
const video = document.querySelector('#laptopVideo');
const status = document.querySelector('#status');
const motionKeys = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'KeyZ', 'KeyX',
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
]);
const keys = new Set();
let scene, socket, state, gesture, drag, grip, reconnect, cameraBusy = false, leaving = false;
let cameraOnly = false;

function show(phase, message) {
  if (status.textContent !== message) status.textContent = message;
  if (status.dataset.phase !== phase) status.dataset.phase = phase;
}

const aperture = () => Math.max(0, Math.min(1, ((state?.ticks?.[5] ?? 1850) - 1401) / (2694 - 1401)));

function renderStatus() {
  if (!state) return;
  if (state.phase === 'fault') {
    show('fault', 'Stopped · Press P to reset and reconnect');
    return;
  }
  const modeTag = cameraOnly ? 'Camera view' : 'Follow-me view';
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
  if (cameraOnly && drag) {
    gesture = drag = null;
    send();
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
  if (leaving || document.hidden) return;
  socket = new WebSocket(`ws://${location.host}/ws/teleop`);
  socket.onmessage = event => {
    const next = JSON.parse(event.data);
    if (state?.epoch !== next.epoch || next.phase === 'parking') release();
    state = next;
    if (state.phase !== 'fault') scene?.pose(state);
    renderStatus();
  };
  socket.onclose = () => {
    release();
    if (leaving) return;
    if (state?.phase === 'fault') {
      show('fault', 'Stopped · Press P to reset and reconnect');
      return;
    }
    show('offline', 'Arm unavailable · Reconnecting');
    state = null;
    reconnect = setTimeout(connect, 2000);
  };
}

function key(event) {
  const {code} = event;
  if (!motionKeys.has(code) && !['KeyM', 'KeyU', 'KeyR', 'KeyP', 'Escape', 'Space'].includes(code)) return;
  const pressed = event.type === 'keydown';
  if (pressed && (event.metaKey || event.ctrlKey || event.altKey || document.hidden)) return;
  event.preventDefault();
  if (event.repeat) return;
  if (pressed && code === 'KeyM') {
    toggleView();
    return;
  }
  if (pressed && state?.phase === 'fault' && ['KeyP', 'Escape'].includes(code)) {
    fetch('/api/stop', {method: 'POST'}).finally(() => {
      state = null;
      clearTimeout(reconnect);
      connect();
    });
    return;
  }
  if (!state) return;
  if (motionKeys.has(code)) {
    if (pressed) keys.add(code);
    else keys.delete(code);
    if (code === 'KeyZ' || code === 'KeyX') grip = null;
    send();
  } else if (pressed) {
    if (code === 'KeyU') {
      release();
      send({elevate: true});
    } else if (code === 'KeyR') {
      release();
      send({reset: true});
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
const stopCamera = () => video?.srcObject?.getTracks().forEach(track => track.stop());

async function connectCamera(cycle = false) {
  if (!navigator.mediaDevices || cameraBusy || leaving) return;
  cameraBusy = true;
  const current = video.srcObject?.getVideoTracks()[0];
  try {
    let devices = await cameras();
    if (!devices.some(device => device.label)) {
      const probe = await navigator.mediaDevices.getUserMedia({audio: false, video: true});
      try { devices = await cameras(); }
      finally { probe.getTracks().forEach(track => track.stop()); }
    }
    devices.sort((a, b) => cameraRank(b) - cameraRank(a));
    if (cycle && current) {
      const idx = devices.findIndex(d => d.deviceId === current.getSettings().deviceId);
      if (idx >= 0) devices.push(...devices.splice(0, idx + 1));
    }
    for (const device of devices) {
      if (leaving) break;
      if (current?.readyState === 'live' && device.deviceId === current.getSettings().deviceId) return;
      let next;
      try {
        next = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {deviceId: {exact: device.deviceId}, width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30, max: 30}},
        });
      } catch {
        continue;
      }
      if (leaving) { next.getTracks().forEach(track => track.stop()); return; }
      stopCamera();
      const track = next.getVideoTracks()[0];
      track.onended = () => {
        if (video.srcObject !== next) return;
        video.srcObject = null;
        connectCamera();
      };
      video.srcObject = next;
      await video.play().catch(() => {});
      return;
    }
  } catch {
  } finally {
    cameraBusy = false;
  }
}

function bind() {
  window.addEventListener('keydown', key);
  window.addEventListener('keyup', key);
  window.addEventListener('blur', () => { release(); send(); });
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (cameraOnly || !event.isPrimary || !state || ![0, 2].includes(event.button)) return;
    canvas.setPointerCapture(event.pointerId);
    gesture = {id: event.pointerId, move: scene.beginDrag(event), left: event.clientX, top: event.clientY};
  });
  canvas.addEventListener('pointermove', event => {
    if (gesture?.id !== event.pointerId) return;
    if (gesture.move) {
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
    if (cameraOnly || !state || event.ctrlKey) return;
    event.preventDefault();
    grip = Math.max(0, Math.min(1, (grip ?? aperture()) - Math.sign(event.deltaY) * 0.1));
    send({grip});
  }, {passive: false});
  video.addEventListener('click', () => connectCamera(true));
  navigator.mediaDevices?.addEventListener('devicechange', () => connectCamera());
  setInterval(() => { if (!document.hidden) send(); }, 100);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (state?.connected) park();
      else { release(); send(); }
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
    stopCamera();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) location.reload();
  });
}

try {
  scene = await createScene(canvas);
  bind();
  connect();
  connectCamera();
} catch (error) {
  show('fault', '3D unavailable · Check WebGL');
  console.error(error);
}
