import * as Three from './three.module.min.js';

const vector = (...coords) => new Three.Vector3(...coords);
const up = vector(0, 0, 1);
const gold = 0xe6c384;
const clamp = Three.MathUtils.clamp;
const solid = (color, roughness = 0.52, metalness = 0.08) => new Three.MeshStandardMaterial({color, roughness, metalness});
const plastic = solid(0xe4ddd0, 0.56, 0.05), motor = solid(0x26282b, 0.46, 0.16), bracket = solid(0xc4beb4, 0.44, 0.18);
const rubber = solid(0x323438, 0.78, 0.04), alloy = solid(0xc6c8cc, 0.28, 0.82), brass = solid(gold, 0.34, 0.68);
for (const material of [plastic, motor, bracket]) material.flatShading = true;

const TRAY_Z = 36;
const TRAY_BOUNDS = {minX: 132, maxX: 332, minY: -162, maxY: 162};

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

function chamferBox(group, size, position, material, bevel = 2.2) {
  const [w, d, h] = size;
  const hw = w / 2 - bevel, hd = d / 2 - bevel;
  const shape = new Three.Shape();
  shape.moveTo(-hw, -hd);
  shape.lineTo(hw, -hd);
  shape.lineTo(hw, hd);
  shape.lineTo(-hw, hd);
  shape.closePath();
  const geo = new Three.ExtrudeGeometry(shape, {
    depth: Math.max(1, h - 2 * bevel),
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -(h - 2 * bevel) / 2);
  return part(group, geo, material, position);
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

function hand(wrist) {
  box(wrist, [55, 31, 8], [1, 0, -2], plastic);
  box(wrist, [58, 5, 36], [1, -15, -22], plastic);
  disk(wrist, 15, 7, [0, 0, 3], alloy);
  profile(wrist, [[-20,-5],[-29,-5],[-36,-40],[-28,-63],[-19,-62],[-25,-38]], 24, plastic);
  const jaw = new Three.Group();
  wrist.add(jaw);
  jaw.position.set(20.2, 0, -23.4);
  profile(jaw, [[-9,5],[7,6],[13,-15],[4,-40],[-4,-39],[3,-15]], 21, bracket);
  disk(jaw, 10, 29, [0,0,0], rubber).rotation.x = 0;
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
  const board = new Three.Group();
  board.position.set(2.711747, 71.420501, 2.218447);
  board.rotation.set(2.705260341, 0.000000307, 0, 'ZYX');
  wrist.add(board);
  box(wrist, [25,60,6], [2,41,5], bracket);
  box(board, [39,39,6], [0,0,-3], motor);
  box(board, [37,37,2], [0,0,1], solid(0x27504b, 0.5, 0.15));
  box(board, [23,23,6], [0,0,4], rubber);
  for (const across of [-15,15]) for (const vertical of [-15,15]) disk(board, 1.8, 3, [across,vertical,2], alloy);
  disk(board, 10, 9, [0,0,10], motor);
  disk(board, 8.5, 2, [0,0,14.5], brass);
  disk(board, 7, 2, [0,0,15], solid(0x13232f, 0.15, 0.6));
  return {jaw, board};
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

function studio(group) {
  const map = texture(2048, 2048, context => {
    const gradient = context.createRadialGradient(1200, 1024, 120, 1024, 1024, 920);
    gradient.addColorStop(0, '#2e2f34');
    gradient.addColorStop(1, '#16171a');
    context.fillStyle = gradient;
    context.fillRect(0, 0, 2048, 2048);
    for (let index = 24; index < 2048; index += 50) {
      context.fillStyle = '#ffffff16';
      context.fillRect(index, 0, 1, 2048);
      context.fillRect(0, index, 2048, 1);
      for (let other = 24; other < 2048; other += 50) {
        context.fillStyle = '#ffffff2a';
        context.fillRect(index - 1, other, 3, 1);
        context.fillRect(index, other - 1, 1, 3);
      }
    }
  });
  const floor = part(group, new Three.PlaneGeometry(2048, 2048), new Three.MeshStandardMaterial({map, roughness: 0.92, metalness: 0.04}));
  floor.castShadow = false;

  // Machined elevated work tray so graspable props sit comfortably clear of the real desk
  const trayW = TRAY_BOUNDS.maxX - TRAY_BOUNDS.minX + 44;
  const trayD = TRAY_BOUNDS.maxY - TRAY_BOUNDS.minY + 44;
  const trayCx = (TRAY_BOUNDS.minX + TRAY_BOUNDS.maxX) / 2;
  const trayCy = (TRAY_BOUNDS.minY + TRAY_BOUNDS.maxY) / 2;
  const trayTopMap = texture(1024, 1024, ctx => {
    ctx.fillStyle = '#25262b';
    ctx.fillRect(0, 0, 1024, 1024);
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 2;
    for (let i = 64; i < 1024; i += 64) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, 1024); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(1024, i); ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(230,195,132,0.22)';
    ctx.lineWidth = 6;
    ctx.strokeRect(10, 10, 1004, 1004);
  });
  const trayBody = chamferBox(group, [trayW, trayD, TRAY_Z], [trayCx, trayCy, TRAY_Z / 2],
    new Three.MeshStandardMaterial({color: 0x222327, roughness: 0.72, metalness: 0.16}), 2.5);
  trayBody.castShadow = trayBody.receiveShadow = true;
  const traySurface = part(group, new Three.PlaneGeometry(trayW - 8, trayD - 8),
    new Three.MeshStandardMaterial({map: trayTopMap, roughness: 0.8, metalness: 0.08}),
    [trayCx, trayCy, TRAY_Z + 0.15]);
  traySurface.castShadow = false;

  for (const [text, along, across] of [['FRONT', 406, 0], ['LEFT', 225, 224], ['RIGHT', 225, -224]]) {
    const labelMap = texture(384, 96, context => {
      context.fillStyle = 'rgba(255,255,255,.52)';
      context.font = '500 46px Inter, sans-serif';
      context.textAlign = 'center';
      context.fillText(text.split('').join(' '), 192, 66);
    });
    const label = part(group, new Three.PlaneGeometry(80, 20),
      new Three.MeshBasicMaterial({map: labelMap, transparent: true, depthWrite: false}), [along, across, 0.4]);
    label.castShadow = label.receiveShadow = false;
  }
}

function targets(scene, wristGroup) {
  const objects = [];

  const redCube = chamferBox(scene, [44, 44, 44], [240, -78, TRAY_Z + 22], solid(0xd95348, 0.44, 0.08), 2.4);
  redCube.rotation.z = 0.2;
  redCube.name = 'cube';

  const blueCyl = new Three.Group();
  blueCyl.name = 'cylinder';
  blueCyl.position.set(275, 68, TRAY_Z + 31);
  disk(blueCyl, 21, 62, [0, 0, 0], solid(0x4689e0, 0.36, 0.18));
  disk(blueCyl, 19.5, 2.5, [0, 0, 30.2], alloy);
  scene.add(blueCyl);

  const greenCube = chamferBox(scene, [40, 40, 40], [185, 88, TRAY_Z + 20], solid(0x4fb383, 0.46, 0.08), 2.2);
  greenCube.rotation.z = -0.18;
  greenCube.name = 'green_cube';

  for (const [mesh, radius, halfH] of [[redCube, 23, 22], [blueCyl, 21, 31], [greenCube, 21, 20]]) {
    objects.push({
      mesh,
      radius,
      halfH,
      startPos: mesh.position.clone(),
      startQuat: mesh.quaternion.clone(),
      vel: vector(),
      localPos: vector(),
      localQuat: new Three.Quaternion(),
    });
  }

  // Brass-rimmed target drop zone on the tray
  const padPos = vector(195, -108, TRAY_Z + 0.6);
  const padRadius = 46;
  const padMat = new Three.MeshStandardMaterial({color: 0x3b3528, roughness: 0.6, metalness: 0.35});
  const padDisk = disk(scene, padRadius, 1.4, [padPos.x, padPos.y, TRAY_Z + 0.7], padMat);
  padDisk.castShadow = false;
  const rimMat = new Three.MeshBasicMaterial({color: gold, transparent: true, opacity: 0.85});
  const rim = new Three.Mesh(new Three.RingGeometry(padRadius - 3, padRadius, 64), rimMat);
  rim.position.set(padPos.x, padPos.y, TRAY_Z + 1.55);
  scene.add(rim);

  // Grasp readiness ring under the nearest in-range object
  const cueMat = new Three.MeshBasicMaterial({color: gold, transparent: true, opacity: 0, depthWrite: false});
  const cueRing = new Three.Mesh(new Three.RingGeometry(27, 31, 48), cueMat);
  cueRing.position.set(0, 0, TRAY_Z + 1.7);
  scene.add(cueRing);

  let held = null;
  let lastTcp = null;
  const invWrist = new Three.Matrix4();
  const wristQuat = new Three.Quaternion();
  const invWristQuat = new Three.Quaternion();
  const uprightQuat = new Three.Quaternion();
  const tmp = vector();

  function reset() {
    held = null;
    lastTcp = null;
    for (const item of objects) {
      item.mesh.position.copy(item.startPos);
      item.mesh.quaternion.copy(item.startQuat);
      item.vel.set(0, 0, 0);
    }
  }

  function supportZ(item) {
    const onPad = Math.hypot(item.mesh.position.x - padPos.x, item.mesh.position.y - padPos.y) < padRadius - 6;
    let floor = TRAY_Z + (onPad ? 1.5 : 0) + item.halfH;
    for (const other of objects) {
      if (other === item || other === held) continue;
      const horiz = Math.hypot(item.mesh.position.x - other.mesh.position.x, item.mesh.position.y - other.mesh.position.y);
      const topOther = other.mesh.position.z + other.halfH;
      if (horiz < other.radius + item.radius * 0.45 && item.mesh.position.z >= topOther - 12) {
        floor = Math.max(floor, topOther + item.halfH);
      }
    }
    return floor;
  }

  function update(tcp, aperture, elapsed) {
    wristGroup.updateWorldMatrix(true, false);
    wristGroup.getWorldQuaternion(wristQuat);
    const tcpDelta = lastTcp ? tmp.copy(tcp).sub(lastTcp) : tmp.set(0, 0, 0);

    // Release when gripper opens cleanly
    if (held && aperture > 0.48) {
      if (elapsed > 0.001) {
        held.vel.copy(tcpDelta).divideScalar(elapsed).clampLength(0, 260);
      }
      held = null;
    }

    // Continuous grasp whenever jaws close around a nearby object
    let nearest = null;
    let nearestDist = 46;
    for (const item of objects) {
      const d = item.mesh.position.distanceTo(tcp);
      if (d < nearestDist) {
        nearestDist = d;
        nearest = item;
      }
    }

    if (!held && aperture <= 0.40 && nearest) {
      held = nearest;
      invWrist.copy(wristGroup.matrixWorld).invert();
      held.localPos.copy(held.mesh.position).applyMatrix4(invWrist);
      // Gently pull object center toward the jaw pinch point while keeping natural offset
      const tcpLocal = tcp.clone().applyMatrix4(invWrist);
      held.localPos.lerp(tcpLocal, 0.55);
      invWristQuat.copy(wristQuat).invert();
      held.localQuat.copy(invWristQuat).multiply(held.mesh.quaternion);
      held.vel.set(0, 0, 0);
    }

    // Visual cue ring under graspable or carried object
    if (held) {
      cueRing.position.set(held.mesh.position.x, held.mesh.position.y, TRAY_Z + 1.8);
      cueMat.opacity = 0.72;
    } else if (nearest) {
      cueRing.position.set(nearest.mesh.position.x, nearest.mesh.position.y, TRAY_Z + 1.8);
      cueMat.opacity = 0.48;
    } else {
      cueMat.opacity = 0;
    }

    // Step carried & free objects
    for (const item of objects) {
      const pos = item.mesh.position;
      if (item === held) {
        pos.copy(item.localPos).applyMatrix4(wristGroup.matrixWorld);
        item.mesh.quaternion.copy(wristQuat).multiply(item.localQuat);
        const floor = TRAY_Z + item.halfH;
        if (pos.z < floor) pos.z = floor;
        continue;
      }

      if (elapsed > 0) {
        // Gentle lateral push when closed gripper nudges an object
        if (aperture <= 0.45 && tcpDelta.lengthSq() > 0.01) {
          const d = pos.distanceTo(tcp);
          if (d < item.radius + 16 && Math.abs(pos.z - tcp.z) < item.halfH + 18) {
            pos.x += tcpDelta.x * 0.75;
            pos.y += tcpDelta.y * 0.75;
          }
        }

        // Gravity & horizontal damping
        item.vel.z -= 9810 * elapsed;
        pos.addScaledVector(item.vel, elapsed);
        item.vel.x *= Math.exp(-8 * elapsed);
        item.vel.y *= Math.exp(-8 * elapsed);

        // Keep objects on the work tray
        pos.x = clamp(pos.x, TRAY_BOUNDS.minX + item.radius, TRAY_BOUNDS.maxX - item.radius);
        pos.y = clamp(pos.y, TRAY_BOUNDS.minY + item.radius, TRAY_BOUNDS.maxY - item.radius);

        // Table / stack landing + gentle upright settle
        const floor = supportZ(item);
        if (pos.z <= floor) {
          pos.z = floor;
          item.vel.z = item.vel.z < -260 ? -item.vel.z * 0.14 : 0;
          item.vel.x *= Math.exp(-16 * elapsed);
          item.vel.y *= Math.exp(-16 * elapsed);
          const yaw = Math.atan2(
            2 * (item.mesh.quaternion.w * item.mesh.quaternion.z + item.mesh.quaternion.x * item.mesh.quaternion.y),
            1 - 2 * (item.mesh.quaternion.y ** 2 + item.mesh.quaternion.z ** 2),
          );
          uprightQuat.setFromAxisAngle(up, yaw);
          item.mesh.quaternion.slerp(uprightQuat, Math.min(1, 14 * elapsed));
        }
      }
    }

    // Soft horizontal collision separation between resting objects at similar heights
    for (let i = 0; i < objects.length; i++) {
      for (let j = i + 1; j < objects.length; j++) {
        const a = objects[i], b = objects[j];
        if (a === held || b === held) continue;
        if (Math.abs(a.mesh.position.z - b.mesh.position.z) >= a.halfH + b.halfH - 4) continue;
        const dx = b.mesh.position.x - a.mesh.position.x;
        const dy = b.mesh.position.y - a.mesh.position.y;
        const dist = Math.hypot(dx, dy);
        const minDist = a.radius + b.radius + 1;
        if (dist > 0.01 && dist < minDist) {
          const push = (minDist - dist) * 0.5;
          const nx = dx / dist, ny = dy / dist;
          a.mesh.position.x = clamp(a.mesh.position.x - nx * push, TRAY_BOUNDS.minX + a.radius, TRAY_BOUNDS.maxX - a.radius);
          a.mesh.position.y = clamp(a.mesh.position.y - ny * push, TRAY_BOUNDS.minY + a.radius, TRAY_BOUNDS.maxY - a.radius);
          b.mesh.position.x = clamp(b.mesh.position.x + nx * push, TRAY_BOUNDS.minX + b.radius, TRAY_BOUNDS.maxX - b.radius);
          b.mesh.position.y = clamp(b.mesh.position.y + ny * push, TRAY_BOUNDS.minY + b.radius, TRAY_BOUNDS.maxY - b.radius);
        }
      }
    }

    // Highlight brass drop pad when an object rests on it
    const padOccupied = objects.some(item =>
      item !== held &&
      Math.hypot(item.mesh.position.x - padPos.x, item.mesh.position.y - padPos.y) < padRadius - 6 &&
      item.mesh.position.z <= TRAY_Z + item.halfH + 4,
    );
    rimMat.color.setHex(padOccupied ? 0x8ce0a8 : gold);
    padMat.color.setHex(padOccupied ? 0x263a2e : 0x3b3528);

    lastTcp = (lastTcp || vector()).copy(tcp);
  }

  return {reset, update};
}

function handle(group) {
  const glow = texture(128, 128, context => {
    const fade = context.createRadialGradient(64, 64, 6, 64, 64, 64);
    fade.addColorStop(0, '#ffd79348');
    fade.addColorStop(1, '#e6c38400');
    context.fillStyle = fade;
    context.fillRect(0, 0, 128, 128);
  });
  const orb = new Three.Mesh(new Three.SphereGeometry(7.5, 32, 20),
    new Three.MeshBasicMaterial({color: gold, depthTest: false, transparent: true, opacity: 0.92}));
  orb.renderOrder = 4;
  const sprite = new Three.Sprite(new Three.SpriteMaterial({
    map: glow, blending: Three.AdditiveBlending, depthWrite: false, depthTest: false,
  }));
  sprite.scale.set(50, 50, 1);
  orb.add(sprite);
  const foot = new Three.Mesh(new Three.RingGeometry(9, 10.8, 48),
    new Three.MeshBasicMaterial({color: gold, transparent: true, opacity: 0.82}));
  const line = new Three.Line(new Three.BufferGeometry().setFromPoints([vector(), up]),
    new Three.LineDashedMaterial({color: gold, dashSize: 4, gapSize: 4, transparent: true, opacity: 0.8}));
  line.frustumCulled = false;
  group.add(orb, foot, line);

  function update(tcp) {
    orb.position.copy(tcp);
    const overTray = tcp.x >= TRAY_BOUNDS.minX - 22 && tcp.x <= TRAY_BOUNDS.maxX + 22 &&
      tcp.y >= TRAY_BOUNDS.minY - 22 && tcp.y <= TRAY_BOUNDS.maxY + 22;
    const baseZ = overTray ? TRAY_Z + 0.5 : 0.65;
    foot.position.set(tcp.x, tcp.y, baseZ);
    line.position.copy(foot.position);
    line.geometry.attributes.position.setZ(1, Math.max(0, tcp.z - baseZ));
    line.geometry.attributes.position.needsUpdate = true;
    line.computeLineDistances();
  }
  return {orb, update};
}

export async function createScene(canvas) {
  const scene = new Three.Scene();
  const sim = new Three.WebGLRenderer({canvas, antialias: true});
  sim.setClearColor(0x18181b);
  sim.shadowMap.enabled = true;
  sim.shadowMap.type = Three.PCFSoftShadowMap;
  sim.toneMapping = Three.ACESFilmicToneMapping;
  sim.toneMappingExposure = 1.06;

  const camera = new Three.PerspectiveCamera(40, 1, 2, 3500);
  const center = vector(192, 0, 132);
  const clock = new Three.Clock();
  const set = new Three.Group(), robot = new Three.Group();
  const links = Array.from({length: 6}, () => new Three.Group());
  robot.add(...links);
  set.add(robot);
  scene.add(set);

  const {jaw} = hand(links[5]);
  const items = targets(scene, links[5]);
  const cursor = handle(set);
  await buildArm(links);
  studio(set);

  const key = new Three.DirectionalLight(0xfff1dc, 2.35);
  key.position.set(320, -340, 740);
  key.target.position.set(200, 0, 40);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {left: -460, right: 460, bottom: -460, top: 460, near: 20, far: 1500});
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.55;
  key.shadow.bias = -0.00012;

  const fill = new Three.DirectionalLight(0xc9dfff, 1.35);
  fill.position.set(-140, 380, 260);
  const rim = new Three.DirectionalLight(0xffe0b2, 0.75);
  rim.position.set(-280, -240, 420);
  scene.add(new Three.HemisphereLight(0xf6f6ff, 0x3b3c42, 1.15), key, key.target, fill, rim);

  let azimuth = -1.04, elevation = 0.52, aperture = 0.36, resetId;
  const tcp = vector();

  function orbit(horizontal = 0, vertical = 0) {
    azimuth -= horizontal * 0.007;
    elevation = clamp(elevation + vertical * 0.006, 0.12, 1.46);
    const distance = Math.max(700, 710 / camera.aspect);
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
    if (resetId !== state.reset) items.reset();
    resetId = state.reset;
    state.frames.forEach((frame, index) => {
      const joint = links[index + 1];
      joint.matrixAutoUpdate = false;
      joint.matrix.set(...frame, 0, 0, 0, 1);
      joint.matrixWorldNeedsUpdate = true;
    });
    aperture = clamp((state.ticks[5] - 1361) / (2734 - 1361), 0, 1);
    jaw.rotation.y = -1.5 * aperture;
    tcp.fromArray(state.tcp);
    cursor.update(tcp);
    items.update(tcp, aperture, 0);
  }

  function render() {
    items.update(tcp, aperture, Math.min(clock.getDelta(), 0.05));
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
    if (event.button !== 0 || (!pointerRay.intersectObjects([robot, cursor.orb]).length && pointerRay.ray.distanceToPoint(tcp) > 18)) return null;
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
