import * as THREE from "three";
import { OrbitControls } from "./OrbitControls.js";
import { RoundedBoxGeometry } from "./RoundedBoxGeometry.js";

async function loadModel() {
  const res = await fetch("/sim/model");
  if (!res.ok) throw new Error("Model download failed.");
  const bytes = await res.arrayBuffer();
  const length = new DataView(bytes).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  let offset = 4 + length;
  for (const mesh of meta.meshes) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(bytes, offset, 3 * mesh.verts), 3));
    offset += 12 * mesh.verts;
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes, offset, 3 * mesh.faces), 1));
    offset += 12 * mesh.faces;
    mesh.geometry = geo;
  }
  return meta;
}

function tableTexture() {
  const tile = document.createElement("canvas");
  tile.width = tile.height = 1024;
  const ctx = tile.getContext("2d");
  ctx.fillStyle = "#303843";
  ctx.fillRect(0, 0, 1024, 1024);
  ctx.fillStyle = "#414b56";
  for (let i = 0; i < 1024; i += 128) {
    ctx.fillRect(i, 0, 2, 1024);
    ctx.fillRect(0, i, 1024, 2);
  }
  ctx.fillStyle = "#65707a";
  for (let x = 0; x <= 1024; x += 512) {
    for (let y = 0; y <= 1024; y += 512) {
      ctx.fillRect(x - 11, y - 1, 24, 4);
      ctx.fillRect(x - 1, y - 11, 4, 24);
    }
  }
  const map = new THREE.CanvasTexture(tile);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(12, 12); // 50 mm subdivisions
  map.anisotropy = 8;
  return map;
}

export async function createScene(canvas, wristCanvas) {
  const { meshes, geoms } = await loadModel();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x202630);
  scene.fog = new THREE.Fog(0x202630, 1.1, 2.65);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const ambient = new THREE.HemisphereLight(0xf1f6ff, 0xb8c4df, 1.45);
  ambient.position.set(0, 0, 1);
  const sun = new THREE.DirectionalLight(0xfff3db, 2.55);
  sun.position.set(.45, -.52, 1.05);
  sun.target.position.set(.12, .01, .05);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -.65, right: .65, top: .65, bottom: -.65, near: .15, far: 2.5 });
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.normalBias = .00035;
  sun.shadow.bias = -.00015;
  const rim = new THREE.DirectionalLight(0xccdeff, 1.85);
  rim.position.set(-.2, .45, .35);
  scene.add(sun, sun.target, rim, ambient);
  const material = (color, roughness = .6, metalness = .05) =>
    new THREE.MeshStandardMaterial({ color, roughness, metalness, flatShading: true });
  const housing = material(0xffb719);
  const motor = material(0x24272b, .49, .17);
  const dark = material(0x414650);
  const pad = material(0x6d7380);
  const colors = { coral: 0xff5541, mint: 0x20db95, blue: 0x3686ff };
  const geometries = geoms.map(({ name, body, mesh, size }) => {
    if (name === "table") return null;
    let obj;
    if (mesh >= 0) {
      const part = meshes[mesh];
      let finish = housing;
      if (part.name.startsWith("sts3215")) finish = motor;
      if (part.name.endsWith("finger")) finish = pad;
      if (["body", "moving_carrier", "camera_mount"].includes(part.name)) finish = dark;
      obj = new THREE.Mesh(part.geometry, finish);
    } else if (body === "wrist_camera_board_link") {
      obj = new THREE.Mesh(new RoundedBoxGeometry(...size.map(v => v * 2), 2, .002), motor);
      const lens = new THREE.Mesh(new THREE.CylinderGeometry(.008, .009, .006, 24), material(0x101318));
      lens.rotation.x = Math.PI / 2;
      lens.position.z = size[2] + .002;
      obj.add(lens);
      const glass = new THREE.Mesh(new THREE.CircleGeometry(.0056, 32), material(0x284e69, .2, .4));
      glass.position.z = size[2] + .0052;
      obj.add(glass);
    } else {
      obj = new THREE.Mesh(new RoundedBoxGeometry(...size.map(v => v * 2), 3, .0018), material(colors[name]));
    }
    obj.castShadow = obj.receiveShadow = true;
    obj.matrixAutoUpdate = false;
    scene.add(obj);
    return obj;
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 4.8),
    new THREE.MeshStandardMaterial({ map: tableTexture(), roughness: 1 }));
  floor.receiveShadow = true;
  floor.position.z = -.0005;
  scene.add(floor);

  const orbit = new THREE.PerspectiveCamera(37, 1, .004, 5);
  orbit.up.set(0, 0, 1);
  const top = new THREE.OrthographicCamera(-.55, .55, .33, -.33, .01, 3);
  top.position.set(.16, 0, 1);
  const controls = new OrbitControls(orbit, canvas);
  controls.enablePan = false;
  controls.minDistance = .26;
  controls.maxDistance = 1.65;
  controls.maxPolarAngle = Math.PI * .485;
  const wrist = new THREE.PerspectiveCamera(88, 4/3, .002, 5);
  const board = geometries[geoms.findIndex(g => g.body === "wrist_camera_board_link")];
  // MJCF optical forward is +Z. Three cameras look along -Z with +Y up.
  wrist.position.set(0, 0, .018);
  wrist.rotation.set(Math.PI, 0, Math.PI/2, "ZYX");
  board.add(wrist);
  const wristContext = wristCanvas.getContext("2d", { alpha: false });
  let mode = "orbit", dirty = true, moved = true, live = false, lastVideo = 0;
  let received = false;

  function selectView(view) {
    mode = view;
    controls.enabled = view === "orbit";
    if (view === "orbit") {
      orbit.position.set(.47, -.716, .505);
      controls.target.set(.152, 0, .157);
    }
    controls.update();
    dirty = true;
  }
  selectView("orbit");
  controls.addEventListener("change", () => { dirty = true; });
  const resize = new ResizeObserver(() => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = Math.max(Math.min(devicePixelRatio, 1.75), wristCanvas.width / w, wristCanvas.height / h);
    renderer.setSize(Math.ceil(w * scale), Math.ceil(h * scale), false);
    orbit.aspect = w / h;
    // Keep the workspace in frame on a narrow viewport.
    orbit.fov = Math.max(37, THREE.MathUtils.radToDeg(2 * Math.atan(.34 / orbit.aspect)));
    orbit.updateProjectionMatrix();
    top.top = Math.max(.345, .32 / orbit.aspect);
    top.bottom = -top.top;
    top.right = top.top * orbit.aspect;
    top.left = -top.right;
    top.updateProjectionMatrix();
    dirty = moved = true;
  });
  resize.observe(canvas);

  function apply(poses) {
    for (let i = 0; i < geometries.length; i++) {
      const obj = geometries[i];
      if (!obj) continue;
      const p = poses[i];
      obj.matrix.set(p[3], p[4], p[5], p[0], p[6], p[7], p[8], p[1], p[9], p[10], p[11], p[2], 0, 0, 0, 1);
      obj.matrixWorldNeedsUpdate = true;
    }
    received = dirty = moved = true;
  }

  // One WebGL context for both cameras. Only the wrist image goes to GPT.
  function draw(now) {
    requestAnimationFrame(draw);
    if (!received || (!dirty && !((live || moved) && now - lastVideo >= 65))) return;
    const w = wristCanvas.width, h = wristCanvas.height;
    if (moved) renderer.shadowMap.needsUpdate = true;
    if ((moved || live) && now - lastVideo >= 65) {
      renderer.setScissorTest(true);
      renderer.setScissor(0, 0, w, h);
      renderer.setViewport(0, 0, w, h);
      renderer.render(scene, wrist);
      wristContext.drawImage(canvas, 0, canvas.height - h, w, h, 0, 0, w, h);
      renderer.setScissorTest(false);
      lastVideo = now;
      moved = false;
    }
    renderer.setViewport(0, 0, canvas.width, canvas.height);
    if (mode === "wrist") {
      // Letterbox instead of stretching the 4:3 optical view.
      const width = Math.min(canvas.width, canvas.height * 4/3);
      const height = width * 3/4;
      renderer.setViewport((canvas.width - width)/2, (canvas.height - height)/2, width, height);
      renderer.render(scene, wrist);
    } else {
      renderer.render(scene, mode === "top" ? top : orbit);
    }
    dirty = false;
  }
  requestAnimationFrame(draw);
  return { apply, selectView, stream(on) { live = on; } };
}
