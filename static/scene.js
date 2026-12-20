import * as Three from './three.module.min.js';

const vector = (...coords) => new Three.Vector3(...coords);
const up = vector(0, 0, 1);
const clamp = Three.MathUtils.clamp;
const solid = (color, roughness = 0.45, metalness = 0.1) => new Three.MeshStandardMaterial({color, roughness, metalness});

// High-contrast arm materials so every link & joint pops unmistakably against the studio floor
const plastic = solid(0xf1f3f7, 0.42, 0.06);
const motor = solid(0x282d37, 0.46, 0.18);
const bracket = solid(0xd4d8e0, 0.36, 0.24);
const rubber = solid(0x34d399, 0.48, 0.08); // bright emerald jaw tips for instant claw visibility
const alloy = solid(0xdce2ec, 0.26, 0.8);
const brass = solid(0xf59e0b, 0.32, 0.55);
for (const material of [plastic, motor, bracket]) material.flatShading = true;

function part(group, geometry, material, position = [0, 0, 0]) {
  const mesh = new Three.Mesh(geometry, material);
  mesh.position.set(...position);
  mesh.castShadow = mesh.receiveShadow = true;
  group.add(mesh);
  return mesh;
}

function box(group, size, position, material) {
  return part(group, new Three.BoxGeometry(...size), material, position);
}

function disk(group, radius, length, position, material) {
  const mesh = part(group, new Three.CylinderGeometry(radius, radius, length, 48), material, position);
  mesh.rotation.x = Math.PI / 2;
  return mesh;
}

function profile(group, points, width, material) {
  const shape = new Three.Shape(points.map(point => new Three.Vector2(...point)));
  const body = part(group, new Three.ExtrudeGeometry(shape, {
    depth: width, bevelThickness: 0.8, bevelSize: 0.8, bevelSegments: 2,
  }), material, [0, width / 2, 0]);
  body.rotation.x = Math.PI / 2;
  return body;
}

function texture(width, height, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d'));
  const map = new Three.CanvasTexture(canvas);
  map.colorSpace = Three.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function makeBadge(text, accent) {
  const map = texture(320, 72, ctx => {
    ctx.clearRect(0, 0, 320, 72);
    ctx.fillStyle = 'rgba(15, 18, 24, 0.88)';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.roundRect(6, 6, 308, 60, 14);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(28, 36, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 26px Inter, -apple-system, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 48, 37);
  });
  const sprite = new Three.Sprite(new Three.SpriteMaterial({
    map, transparent: true, depthTest: false, depthWrite: false,
  }));
  sprite.scale.set(108, 24.3, 1);
  sprite.renderOrder = 10;
  return sprite;
}

function makeJointRing(radius, hex) {
  const ring = new Three.Mesh(
    new Three.TorusGeometry(radius, 3.2, 16, 48),
    new Three.MeshBasicMaterial({color: hex, transparent: true, opacity: 0.95, depthTest: false}),
  );
  ring.renderOrder = 6;
  return ring;
}

function hand(wrist) {
  box(wrist, [55, 31, 8], [1, 0, -2], plastic);
  box(wrist, [58, 5, 36], [1, -15, -22], plastic);
  disk(wrist, 15, 7, [0, 0, 3], alloy);
  profile(wrist, [[-20,-5],[-29,-5],[-36,-40],[-28,-63],[-19,-62],[-25,-38]], 24, plastic);
  const jaw = new Three.Group();
  wrist.add(jaw);
  jaw.position.set(20.2, 0, -23.4);
  profile(jaw, [[-9,5],[7,6],[13,-15],[4,-40],[-4,-39],[3,-15]], 21, bracket);
  disk(jaw, 10, 29, [0,0,0], motor).rotation.x = 0;
  disk(jaw, 6, 31, [0,0,0], brass).rotation.x = 0;
  for (const side of [-1,1]) {
    const finger = new Three.Group();
    (side === -1 ? wrist : jaw).add(finger);
    finger.scale.x = side;
    if (side === 1) finger.position.set(-20.2,0,23.4);
    profile(finger, [[17,-57],[27,-58],[22,-87],[10,-106],[1,-106],[1,-95],[10,-80]], 19, rubber);
    for (let tooth = 0; tooth < 4; tooth++) {
      box(finger, [2,18,1.5], [1,0,-96 - tooth * 3], bracket);
    }
    box(finger,[12,24,8],[22,0,-59],brass);
  }
  // Wrist camera module
  const board = new Three.Group();
  board.position.set(2.711747, 71.420501, 2.218447);
  board.rotation.set(2.705260341, 0.000000307, 0, 'ZYX');
  wrist.add(board);
  box(wrist, [25,60,6], [2,41,5], bracket);
  box(board, [39,39,6], [0,0,-3], motor);
  box(board, [37,37,2], [0,0,1], solid(0x27504b, 0.5, 0.15));
  box(board, [23,23,6], [0,0,4], motor);
  disk(board, 10, 9, [0,0,10], motor);
  disk(board, 8.5, 2, [0,0,14.5], brass);
  disk(board, 7, 2, [0,0,15], solid(0x38bdf8, 0.2, 0.5));

  // Clear forward aim beam extending straight out of the claw (-Z in wrist frame)
  const aimGeo = new Three.BufferGeometry().setFromPoints([vector(0, 0, -106), vector(0, 0, -235)]);
  const aimLine = new Three.Line(aimGeo, new Three.LineDashedMaterial({
    color: 0x34d399, dashSize: 7, gapSize: 5, transparent: true, opacity: 0.9,
  }));
  aimLine.computeLineDistances();
  wrist.add(aimLine);

  return {jaw};
}

async function buildArm(links) {
  const response = await fetch('/static/arm.bin');
  if (!response.ok) throw Error('Arm geometry unavailable');
  const data = await response.arrayBuffer();
  let offset = 0;
  while (offset < data.byteLength) {
    const [link, style, count, indices] = new Uint32Array(data, offset, 4);
    offset += 16;
    const geometry = new Three.BufferGeometry();
    geometry.setAttribute('position', new Three.BufferAttribute(new Float32Array(data, offset, 3 * count), 3));
    offset += 12 * count;
    geometry.setIndex(new Three.BufferAttribute(new Uint16Array(data, offset, indices), 1));
    offset = (offset + 2 * indices + 3) & ~3;
    part(links[link], geometry, [plastic, motor, bracket][style]);
  }
}

function studio(group) {
  const map = texture(2048, 2048, ctx => {
    const gradient = ctx.createRadialGradient(1150, 1024, 80, 1024, 1024, 920);
    gradient.addColorStop(0, '#2c313c');
    gradient.addColorStop(1, '#161920');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 2048, 2048);
    // Crisp 50mm grid with emphasized 100mm major lines
    for (let i = 24; i < 2048; i += 50) {
      const major = ((i - 24) % 100) === 0;
      ctx.fillStyle = major ? 'rgba(255,255,255,0.16)' : 'rgba(255,255,255,0.07)';
      ctx.fillRect(i, 0, major ? 2 : 1, 2048);
      ctx.fillRect(0, i, 2048, major ? 2 : 1);
    }
    // Reach circle guide around robot base
    ctx.strokeStyle = 'rgba(230, 195, 132, 0.25)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(1024, 1024, 340, 0, Math.PI * 2);
    ctx.stroke();
  });
  const floor = part(group, new Three.PlaneGeometry(2048, 2048),
    new Three.MeshStandardMaterial({map, roughness: 0.9, metalness: 0.05}));
  floor.castShadow = false;

  // High-contrast floor direction labels showing WASD directly on the workspace floor
  const labels = [
    ['FRONT · W', 395, 0, '#e6c384'],
    ['BACK · S', -195, 0, '#94a3b8'],
    ['LEFT · A', 150, 275, '#38bdf8'],
    ['RIGHT · D', 150, -275, '#38bdf8'],
  ];
  for (const [text, along, across, color] of labels) {
    const labelMap = texture(512, 96, ctx => {
      ctx.fillStyle = 'rgba(15, 18, 24, 0.72)';
      ctx.beginPath();
      ctx.roundRect(12, 10, 488, 76, 16);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.font = '700 44px Inter, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, 256, 49);
    });
    const label = part(group, new Three.PlaneGeometry(132, 25),
      new Three.MeshBasicMaterial({map: labelMap, transparent: true, depthWrite: false}), [along, across, 0.6]);
    label.castShadow = label.receiveShadow = false;
  }
}

function jointAnnotations(group) {
  // Distinct color-coded rings + floating 3D badges for Shoulder, Elbow, Wrist, and Claw
  const shoulderRing = makeJointRing(32, 0xf59e0b);
  const elbowRing = makeJointRing(28, 0x38bdf8);
  const wristRing = makeJointRing(24, 0xa78bfa);

  const shoulderLabel = makeBadge('SHOULDER · A/D', '#f59e0b');
  const elbowLabel = makeBadge('ELBOW · Q/E', '#38bdf8');
  const wristLabel = makeBadge('WRIST · ↑↓ ←→', '#a78bfa');
  const clawLabel = makeBadge('CLAW · Z/X', '#34d399');

  // Glowing claw TCP orb + vertical drop-line to bright floor target crosshair
  const orb = new Three.Mesh(
    new Three.SphereGeometry(9, 28, 18),
    new Three.MeshBasicMaterial({color: 0x34d399, depthTest: false, transparent: true, opacity: 0.95}),
  );
  orb.renderOrder = 8;

  const foot = new Three.Mesh(
    new Three.RingGeometry(12, 16, 48),
    new Three.MeshBasicMaterial({color: 0x34d399, transparent: true, opacity: 0.9}),
  );
  const line = new Three.Line(
    new Three.BufferGeometry().setFromPoints([vector(), up]),
    new Three.LineDashedMaterial({color: 0x34d399, dashSize: 6, gapSize: 4, transparent: true, opacity: 0.9}),
  );
  line.frustumCulled = false;

  group.add(
    shoulderRing, elbowRing, wristRing,
    shoulderLabel, elbowLabel, wristLabel, clawLabel,
    orb, foot, line,
  );

  const pShoulder = vector(), pElbow = vector(), pWrist = vector();
  const zAxis = vector(), qAlign = new Three.Quaternion();

  function placeRing(ring, frameArr, outPos) {
    outPos.set(frameArr[3], frameArr[7], frameArr[11]);
    ring.position.copy(outPos);
    zAxis.set(frameArr[2], frameArr[6], frameArr[10]).normalize();
    qAlign.setFromUnitVectors(up, zAxis);
    ring.quaternion.copy(qAlign);
  }

  function update(frames, tcp) {
    placeRing(shoulderRing, frames[1], pShoulder);
    placeRing(elbowRing, frames[2], pElbow);
    placeRing(wristRing, frames[3], pWrist);

    shoulderLabel.position.set(pShoulder.x - 45, pShoulder.y - 68, pShoulder.z + 18);
    elbowLabel.position.set(pElbow.x - 10, pElbow.y + 72, pElbow.z + 28);
    wristLabel.position.set(pWrist.x + 15, pWrist.y - 72, pWrist.z + 32);
    clawLabel.position.set(tcp.x + 18, tcp.y + 62, tcp.z + 26);

    orb.position.copy(tcp);
    foot.position.set(tcp.x, tcp.y, 0.8);
    line.position.copy(foot.position);
    line.geometry.attributes.position.setZ(1, Math.max(0, tcp.z - 0.8));
    line.geometry.attributes.position.needsUpdate = true;
    line.computeLineDistances();
  }

  return {orb, update};
}

export async function createScene(canvas) {
  const scene = new Three.Scene();
  const sim = new Three.WebGLRenderer({canvas, antialias: true});
  sim.setClearColor(0x1b1e24);
  sim.shadowMap.enabled = true;
  sim.shadowMap.type = Three.PCFSoftShadowMap;
  sim.toneMapping = Three.ACESFilmicToneMapping;
  sim.toneMappingExposure = 1.15;

  const camera = new Three.PerspectiveCamera(40, 1, 2, 3500);
  const center = vector(155, 0, 155);
  const set = new Three.Group(), robot = new Three.Group();
  const links = Array.from({length: 6}, () => new Three.Group());
  robot.add(...links);
  set.add(robot);
  scene.add(set);

  const {jaw} = hand(links[5]);
  const annotations = jointAnnotations(set);
  await buildArm(links);
  studio(set);

  // High-contrast 3-point studio lighting so the arm silhouette pops cleanly
  const key = new Three.DirectionalLight(0xfff6ea, 2.5);
  key.position.set(320, -320, 740);
  key.target.position.set(160, 0, 60);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {left: -450, right: 450, bottom: -450, top: 450, near: 20, far: 1500});
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.55;
  key.shadow.bias = -0.00012;

  const fill = new Three.DirectionalLight(0xd8e8ff, 1.65);
  fill.position.set(-180, 420, 320);
  const rim = new Three.DirectionalLight(0xffffff, 1.0);
  rim.position.set(-300, -220, 460);
  scene.add(new Three.HemisphereLight(0xffffff, 0x454c5a, 1.35), key, key.target, fill, rim);

  let azimuth = -1.02, elevation = 0.48, aperture = 0.36;
  const tcp = vector();

  function orbit(horizontal = 0, vertical = 0) {
    azimuth -= horizontal * 0.007;
    elevation = clamp(elevation + vertical * 0.006, 0.12, 1.46);
    const distance = Math.max(580, 600 / camera.aspect);
    camera.position.set(
      Math.cos(azimuth) * Math.cos(elevation),
      Math.sin(azimuth) * Math.cos(elevation),
      Math.sin(elevation),
    );
    camera.position.multiplyScalar(distance).add(center);
    camera.up.copy(up);
    camera.lookAt(center);
    camera.updateMatrixWorld();
  }

  function resize() {
    sim.setPixelRatio(Math.min(2, devicePixelRatio));
    sim.setSize(canvas.clientWidth, canvas.clientHeight, false);
    camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    camera.updateProjectionMatrix();
    orbit();
  }
  new ResizeObserver(resize).observe(canvas.parentElement);

  function pose(state) {
    state.frames.forEach((frame, index) => {
      const joint = links[index + 1];
      joint.matrixAutoUpdate = false;
      joint.matrix.set(...frame, 0, 0, 0, 1);
      joint.matrixWorldNeedsUpdate = true;
    });
    aperture = clamp((state.ticks[5] - 1361) / (2734 - 1361), 0, 1);
    jaw.rotation.y = -1.5 * aperture;
    tcp.fromArray(state.tcp);
    annotations.update(state.frames, tcp);
  }

  function render() {
    sim.render(scene, camera);
  }

  resize();
  sim.setAnimationLoop(render);

  const ray = new Three.Raycaster();
  function pointer(event) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new Three.Vector2(
      2 * (event.clientX - rect.left) / rect.width - 1,
      1 - 2 * (event.clientY - rect.top) / rect.height,
    ), camera);
    return ray;
  }

  function beginDrag(event) {
    const pointerRay = pointer(event);
    if (event.button !== 0 || (!pointerRay.intersectObjects([robot, annotations.orb]).length && pointerRay.ray.distanceToPoint(tcp) > 18)) return null;
    const direction = camera.getWorldDirection(vector());
    const plane = new Three.Plane().setFromNormalAndCoplanarPoint(direction, tcp);
    const start = pointerRay.ray.intersectPlane(plane, vector());
    const origin = tcp.clone(), top = event.clientY;
    const scale = 2 * Math.tan(camera.fov * Math.PI / 360) * camera.position.distanceTo(tcp) / canvas.clientHeight;
    return move => {
      const offset = move.shiftKey
        ? direction.clone().multiplyScalar((top - move.clientY) * scale)
        : pointer(move).ray.intersectPlane(plane, vector()).sub(start);
      const target = offset.add(origin).clampScalar(-600, 600);
      target.z = Math.max(44, target.z);
      return target.toArray();
    };
  }

  return {pose, orbit, beginDrag};
}
