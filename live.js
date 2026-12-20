import * as simulator from "/sim/assets/viewer.js";
const prefix = "/sim";

const camVideo = document.getElementById("camVideo");
const remoteAudio = document.getElementById("remoteAudio");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const caption = document.getElementById("caption");
const talkBtn = document.getElementById("talkBtn");
const muteBtn = document.getElementById("muteBtn");
const parkBtn = document.getElementById("parkBtn");

let audioStream = null;
let videoStream = null;
let liveSessionId = null;
let pc = null;
let dc = null;
let frameTimer = null;
let captionTimer = null;
let micMuted = false;
let isLive = false;
let isActing = false;
let isPlanning = false;

const canvas = document.createElement("canvas");
const ctx = canvas.getContext("2d");

function showCaption(text, persist = false) {
  if (!text) return;
  caption.textContent = text;
  caption.title = text;
  caption.classList.add("show");
  if (captionTimer) clearTimeout(captionTimer);
  if (!persist) {
    captionTimer = setTimeout(() => caption.classList.remove("show"), 5500);
  }
}

function updateStatus() {
  if (isActing) {
    statusDot.className = "dot acting";
    statusText.textContent = isPlanning ? "Planning…" : "Moving…";
  } else if (isLive) {
    statusDot.className = "dot live";
    statusText.textContent = micMuted ? "Muted" : "Listening";
  } else {
    statusDot.className = "dot";
    statusText.textContent = "Ready";
  }
}

async function initAudio() {
  if (!audioStream) {
    audioStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false,
    });
    audioStream.getAudioTracks().forEach((t) => (t.enabled = !micMuted));
  }
}

async function initMedia() {
  videoStream = simulator.startVideo();
  camVideo.srcObject = videoStream;
  await camVideo.play();
}

function startFrameSync(sessionId) {
  if (frameTimer) clearInterval(frameTimer);
  frameTimer = setInterval(() => {
    if (!camVideo.videoWidth || !camVideo.videoHeight) return;
    const w = 480;
    const h = Math.round((camVideo.videoHeight / camVideo.videoWidth) * w);
    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(camVideo, 0, 0, w, h);
    fetch(prefix + "/api/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Live-Session": sessionId },
      body: JSON.stringify({ data_url: canvas.toDataURL("image/jpeg", 0.72) }),
    }).catch(() => {});
  }, 900);
}

function releaseMedia() {
  clearInterval(frameTimer);
  audioStream?.getTracks().forEach(t => t.stop());
  audioStream = null;
  videoStream?.getTracks().forEach(t => t.stop());
  camVideo.srcObject = null;
  videoStream = null;
  simulator.stopVideo();
  if (liveSessionId) {
    fetch(prefix + "/api/client-event", {
      method: "POST",
      headers: {"Content-Type":"application/json", "X-Live-Session": liveSessionId},
      body: JSON.stringify({type:"session.closed"}), keepalive:true
    }).catch(() => {});
    liveSessionId = null;
  }
  remoteAudio.srcObject = null;
  micMuted = false;
  muteBtn.textContent = "Mute";
  muteBtn.classList.remove("muted");
}

async function toggleLive() {
  if (pc) {
    pc.close();
    pc = null;
    dc = null;
    isLive = false;
    releaseMedia();
    talkBtn.textContent = "Start talking";
    talkBtn.classList.remove("live");
    muteBtn.classList.add("hidden");
    updateStatus();
    showCaption("Disconnected");
    return;
  }

  talkBtn.disabled = true;
  talkBtn.textContent = "Connecting...";
  try {
    await initAudio();
    if (!videoStream) await initMedia();

    pc = new RTCPeerConnection();
    pc.ontrack = (e) => {
      remoteAudio.srcObject = e.streams[0];
      remoteAudio.play().catch(() => {});
    };
    const conn = pc;
    pc.onconnectionstatechange = () => {
      if (pc !== conn) return;
      const st = pc?.connectionState;
      isLive = st === "connected";
      updateStatus();
      if (st === "connected") {
        showCaption("Connected — just talk to it!");
      } else if (st === "failed" || st === "disconnected") {
        if (st === "failed") toggleLive();
        showCaption("Connection lost");
      }
    };

    for (const track of audioStream.getAudioTracks()) {
      pc.addTrack(track, audioStream);
    }
    for (const track of videoStream.getVideoTracks()) {
      const transceiver = pc.addTransceiver(track, { direction: "sendonly", streams: [videoStream] });
      if (RTCRtpSender.getCapabilities) {
        const caps = RTCRtpSender.getCapabilities("video");
        if (caps?.codecs) {
          const h264 = caps.codecs.filter((c) => c.mimeType.toLowerCase() === "video/h264");
          const others = caps.codecs.filter((c) => c.mimeType.toLowerCase() !== "video/h264");
          if (h264.length && transceiver.setCodecPreferences) {
            transceiver.setCodecPreferences([...h264, ...others]);
          }
        }
      }
    }

    dc = pc.createDataChannel("oai-events");
    dc.onmessage = (e) => {
      if (conn !== pc) return;
      try {
        const evt = JSON.parse(e.data);
        if (liveSessionId && evt.type && !evt.type.includes("audio.delta")) {
          fetch(prefix + "/api/client-event", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Live-Session": liveSessionId },
            body: JSON.stringify(evt),
          }).catch(() => {});
        }
      } catch {}
    };

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    await new Promise((resolve) => {
      if (pc.iceGatheringState === "complete") return resolve();
      const timer = setTimeout(resolve, 1500);
      pc.onicegatheringstatechange = () => {
        if (pc.iceGatheringState === "complete") {
          clearTimeout(timer);
          resolve();
        }
      };
    });

    const res = await fetch(prefix + "/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, voice: "marin" }),
    });
    const data = await res.json();
    if (!res.ok || !data.sdp) {
      const message = data.error?.error?.message || data.error?.message;
      throw new Error(message || "Could not start GPT-Live. Check API access and try again.");
    }

    liveSessionId = data.session_id;
    startFrameSync(liveSessionId);
    await pc.setRemoteDescription({ type: "answer", sdp: data.sdp });
    isLive = true;
    talkBtn.textContent = "End";
    talkBtn.classList.add("live");
    muteBtn.classList.remove("hidden");
    updateStatus();
  } catch (err) {
    if (pc) { pc.close(); pc = null; }
    isLive = false;
    releaseMedia();
    talkBtn.textContent = "Start talking";
    talkBtn.classList.remove("live");
    muteBtn.classList.add("hidden");
    updateStatus();
    showCaption(`Error: ${err.message || err}`);
  } finally {
    talkBtn.disabled = false;
  }
}

function connectUIWS() {
  const ws = new WebSocket(`ws://${location.host}${prefix}/ws/ui`);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    simulator.handleMessage(msg);
    if (msg.type === "cook_status") {
      isActing = !!msg.data.running;
      isPlanning = isActing && msg.data.source === "GPT";
      updateStatus();
      if (msg.data.summary && !msg.data.running) {
        showCaption(msg.data.summary);
      }
    } else if (msg.type === "preset_start") {
      isActing = true;
      isPlanning = false;
      updateStatus();
      showCaption(msg.data.explanation || "Moving...", true);
    } else if (msg.type === "transcript") {
      showCaption(msg.data.text);
    }
  };
  ws.onclose = () => setTimeout(connectUIWS, 1500);
}

talkBtn.onclick = toggleLive;

muteBtn.onclick = () => {
  micMuted = !micMuted;
  if (audioStream) audioStream.getAudioTracks().forEach((t) => (t.enabled = !micMuted));
  muteBtn.textContent = micMuted ? "Unmute" : "Mute";
  muteBtn.classList.toggle("muted", micMuted);
  updateStatus();
};

parkBtn.onclick = async () => {
  parkBtn.disabled = true;
  showCaption("Parking arm...", true);
  try {
    const response = await fetch(prefix + "/api/stop", { method: "POST" });
    if (!response.ok || !(await response.json()).ok) throw new Error();
    isActing = false;
    updateStatus();
    showCaption("Parked. Simulated torque off.");
  } catch {
    showCaption("Park not confirmed. Check the arm.");
  } finally {
    parkBtn.disabled = false;
  }
};

connectUIWS();
await simulator.initialize(showCaption);
