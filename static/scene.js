import * as Three from './three.module.min.js';

const vector = (...coords) => new Three.Vector3(...coords);
const up = vector(0, 0, 1);
const clamp = Three.MathUtils.clamp;
const solid = (color, roughness = 0.46, metalness = 0.08) => new Three.MeshStandardMaterial({color, roughness, metalness});
const motor = solid(0x242d3a, 0.45, 0.18);
const alloy = solid(0xc5cede, 0.32, 0.52);
const ivory = solid(0xf4f3ed);
const graphite = solid(0x394455);
const shoulder = solid(0xf59e0b);
const elbow = solid(0x0ea5e9);
const wrist = solid(0x7c3aed);
const claw = solid(0x10b981);

function part(group, geometry, material, position = [0, 0, 0]) {
  const mesh = new Three.Mesh(geometry, material);
  mesh.position.set(...position);
  mesh.castShadow = true;
  group.add(mesh);
  return mesh;
}

function box(group, size, position, material) {
  return part(group, new Three.BoxGeometry(...size), material, position);
}

function disk(group, radius, length, position, material, sides = 36) {
  const mesh = part(group, new Three.CylinderGeometry(radius, radius, length, sides), material, position);
  mesh.rotation.x = Math.PI / 2;
  return mesh;
}

function profile(group, points, width, material) {
  const shape = new Three.Shape(points.map(point => new Three.Vector2(...point)));
  const mesh = part(group, new Three.ExtrudeGeometry(shape, {
    depth: width, bevelThickness: 0.45, bevelSize: 0.45, bevelSegments: 3,
  }), material, [0, width / 2, 0]);
  mesh.rotation.x = Math.PI / 2;
  return mesh;
}

function horn(link, face, material) {
  const side = Math.sign(face);
  disk(link, 9.4, 2.6, [0, 0, face], material);
  disk(link, 6.1, 1.3, [0, 0, face + side * 1.9], motor);
  disk(link, 3.3, 1, [0, 0, face + side * 2.8], alloy);
  disk(link, 1.6, 0.6, [0, 0, face + side * 3.5], motor, 6);
}

function cameraBoard(hand) {
  const support = profile(hand, [[17,-7],[27,-7],[35,1],[56,9],[65,9],[65,15],[54,15],[31,7],[17,0]], 18, graphite);
  support.rotation.z = Math.PI / 2;
  support.rotation.order = 'ZXY';
  support.position.set(-6.3, 0, 0);
  const board = new Three.Group();
  hand.add(board);
  board.position.set(2.711747, 71.420501, 2.218447);
  board.rotation.set(2.705260341, 0.000000307, 0, 'ZYX');
  box(board, [38,38,6.2], [0,0,-3.1], graphite);
  box(board, [37.5,37.5,1.6], [0,0,0.8], solid(0x125548));
  box(board, [21,21,5], [0,0,4.1], motor);
  disk(board, 9.5, 7.4, [0,0,10.3], motor);
  disk(board, 8.4, 1, [0,0,14.5], alloy);
  disk(board, 7.3, 1, [0,0,15.5], solid(0x142d53, 0.17, 0.38));
  for (const along of [-15,15]) {
    for (const across of [-15,15]) disk(board, 1.8, 1.4, [along,across,2.3], alloy, 8);
  }
}

function gripper(hand) {
  const hinge = new Three.Group(), jaw = new Three.Group();
  hinge.position.set(20.2, 18.8, -23.4);
  hinge.rotation.set(1.5708, -5.24284e-8, 0, 'ZYX');
  hand.add(hinge);
  hinge.add(jaw);
  horn(jaw, -5.5, claw);
  horn(jaw, 43.3, claw);
  hinge.updateMatrix();
  const moving = new Three.Group();
  moving.applyMatrix4(hinge.matrix.clone().invert());
  jaw.add(moving);
  for (const side of [-1, 1]) {
    const pad = new Three.Group();
    (side === 1 ? moving : hand).add(pad);
    pad.position.set(-0.777061, 0.848136, 0);
    pad.scale.x = side;
    profile(pad, [[1,-106.23],[12,-106.23],[18,-93],[19,-86],[10,-84],[3,-91],[1,-99]], 15, claw);
    for (let tooth = 0; tooth < 4; tooth++) box(pad, [1.1,15,1.4], [0.6,0,-96 - tooth * 3], motor);
  }
  cameraBoard(hand);
  return jaw;
}

async function buildArm(robot) {
  const links = Array.from({length: 6}, () => new Three.Group());
  robot.add(...links);
  for (const link of links.slice(1)) link.matrixAutoUpdate = false;
  const jaw = gripper(links[5]);
  const parts = [...links, jaw];
  const shells = [graphite, shoulder, ivory, elbow, wrist, ivory, ivory];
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
    geometry.computeVertexNormals();
    part(parts[link], geometry, [shells[link], motor, link ? graphite : ivory][style]);
  }
  horn(links[2], -13.5, shoulder);
  horn(links[2], 49.9, shoulder);
  horn(links[3], -12, elbow);
  horn(links[3], 47.8, elbow);
  horn(links[4], -9, wrist);
  horn(links[4], 45.8, wrist);
  return {links, jaw};
}

function texture(width, height, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d'));
  const map = new Three.CanvasTexture(canvas);
  map.colorSpace = Three.SRGBColorSpace;
  map.anisotropy = 4;
  return map;
}

function studio(scene) {
  const map = texture(512, 512, context => {
    context.fillStyle = '#dce3eb';
    context.fillRect(0, 0, 512, 512);
    for (let offset = 0; offset <= 512; offset += 128) {
      context.fillStyle = offset % 256 === 0 ? '#b7c3d0' : '#cbd5df';
      context.fillRect(offset - 1, 0, 2, 512);
      context.fillRect(0, offset - 1, 512, 2);
    }
  });
  map.wrapS = map.wrapT = Three.RepeatWrapping;
  map.repeat.set(48, 48);
  const floor = new Three.Mesh(new Three.PlaneGeometry(9600, 9600), new Three.MeshStandardMaterial({map, depthWrite: false}));
  floor.position.z = -2.4;
  floor.renderOrder = -1;
  floor.receiveShadow = true;
  scene.add(floor);
  const markers = ['FRONT · W','LEFT · A','BACK · S','RIGHT · D'].map(text => {
    const label = texture(384, 72, context => {
      context.fillStyle = '#344861';
      context.font = 'bold 45px system-ui';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillText(text, 192, 36);
    });
    const mesh = new Three.Mesh(new Three.PlaneGeometry(), new Three.MeshBasicMaterial({map: label, transparent: true, depthWrite: false}));
    scene.add(mesh);
    return mesh;
  });
  return (camera, azimuth, elevation, width, height) => {
    const scale = (camera.right - camera.left) / width;
    const radius = width * 0.37;
    const fontScale = clamp(width / 520, 0.93, 1.4);
    const ray = camera.getWorldDirection(vector());
    markers.forEach((marker, index) => {
      const angle = Math.PI * index / 2 - azimuth;
      const offset = Math.min(height * 0.068, radius * Math.sin(elevation));
      marker.position.set(2 * radius * Math.sin(angle) / width, -0.8 - 2 * offset * Math.cos(angle) / height, 0).unproject(camera);
      marker.position.addScaledVector(ray, (marker.position.z + 2) / Math.sin(elevation));
      marker.rotation.z = azimuth + Math.PI / 2;
      marker.scale.set(96 * fontScale * scale, 18 * fontScale * scale / Math.sin(elevation), 1);
    });
  };
}

export async function createScene(canvas) {
  const scene = new Three.Scene();
  scene.background = new Three.Color(0xe6ebf2);
  const renderer = new Three.WebGLRenderer({canvas, antialias: true});
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = Three.PCFSoftShadowMap;
  const camera = new Three.OrthographicCamera(-1, 1, 1, -1, 1, 3500);
  camera.up.copy(up);
  const robot = new Three.Group();
  scene.add(robot);
  const {links, jaw} = await buildArm(robot);
  const markers = studio(scene);
  const tcp = vector();
  const plumb = new Three.Line(
    new Three.BufferGeometry().setFromPoints([vector(), up]),
    new Three.LineDashedMaterial({color: 0x06765e, dashSize: 4, gapSize: 4, transparent: true, opacity: 0.58}),
  );
  plumb.frustumCulled = false;
  plumb.computeLineDistances();
  scene.add(plumb);

  const key = new Three.DirectionalLight(0xfff9ed, 1.95);
  key.position.set(270, -320, 890);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {left: -530, right: 530, bottom: -530, top: 530, near: 50, far: 1650});
  key.shadow.mapSize.set(1536, 1536);
  key.shadow.bias = -0.0002;
  key.shadow.intensity = 0.58;
  const rim = new Three.DirectionalLight(0xd4e6ff, 1.3);
  rim.position.set(-480, 390, 240);
  const sky = new Three.HemisphereLight(0xffffff, 0xb6bfd2, 1.35);
  sky.position.copy(up);
  scene.add(sky, key, rim);

  const bounds = new Three.Box3(), scratch = new Three.Box3(), transform = new Three.Matrix4();
  const center = vector(), size = vector();
  const view = vector(), desired = vector();
  let azimuth = -1.13, elevation = 0.39;
  let width = 0, height = 0, frame = 0, last = 0, ticks;

  function fit(snap) {
    if (!width || !height || !ticks) return;
    robot.updateMatrixWorld();
    bounds.makeEmpty();
    robot.traverse(mesh => {
      if (!mesh.isMesh) return;
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      transform.multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld);
      bounds.union(scratch.copy(mesh.geometry.boundingBox).applyMatrix4(transform));
    });
    bounds.getCenter(center);
    bounds.getSize(size);
    const scale = Math.max(size.x / width, size.y / height) / 0.73;
    desired.set(center.x, center.y - height * scale * 0.065, scale);
    if (snap || scale > view.z * 1.3) view.copy(desired);
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function draw(now) {
    frame = 0;
    if (!width || !height) return;
    view.lerp(desired, 1 - Math.exp(-Math.min(50, now - last) / 80));
    last = now;
    if (view.distanceTo(desired) < 0.02) view.copy(desired);
    else frame = requestAnimationFrame(draw);
    camera.left = view.x - width * view.z / 2;
    camera.right = view.x + width * view.z / 2;
    camera.top = view.y + height * view.z / 2;
    camera.bottom = view.y - height * view.z / 2;
    camera.updateProjectionMatrix();
    markers(camera, azimuth, elevation, width, height);
    renderer.render(scene, camera);
  }

  function orbit(horizontal = 0, vertical = 0) {
    azimuth -= horizontal * 0.007;
    elevation = clamp(elevation + vertical * 0.006, 0.22, 1.35);
    camera.position.set(
      Math.cos(azimuth) * Math.cos(elevation),
      Math.sin(azimuth) * Math.cos(elevation),
      Math.sin(elevation),
    ).multiplyScalar(1400);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    fit(true);
  }

  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(2, devicePixelRatio);
    if (canvas.width !== Math.floor(width * ratio) || canvas.height !== Math.floor(height * ratio)) {
      renderer.setDrawingBufferSize(width, height, ratio);
    }
    fit(true);
  }
  orbit();
  resize();
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener('webglcontextrestored', resize);

  function pose(state, aperture) {
    if (ticks && ticks.every((value, index) => value === state.ticks[index])) return;
    const first = !ticks;
    ticks = state.ticks;
    state.frames.forEach((matrix, index) => {
      const link = links[index + 1];
      link.matrix.set(...matrix, 0, 0, 0, 1);
      link.matrixWorldNeedsUpdate = true;
    });
    jaw.rotation.z = 1.5 * aperture;
    tcp.fromArray(state.tcp);
    plumb.visible = tcp.z > 0;
    plumb.position.set(tcp.x, tcp.y, -2);
    plumb.geometry.attributes.position.setZ(1, tcp.z + 2);
    plumb.geometry.attributes.position.needsUpdate = true;
    plumb.geometry.attributes.lineDistance.setX(1, tcp.z + 2);
    plumb.geometry.attributes.lineDistance.needsUpdate = true;
    fit(first);
  }

  function beginDrag(event) {
    const origin = tcp.clone();
    const right = vector().setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(view.z);
    const vertical = vector().setFromMatrixColumn(camera.matrixWorld, 1).multiplyScalar(view.z);
    const depth = camera.getWorldDirection(vector()).multiplyScalar(view.z);
    return move => {
      const target = origin.clone();
      if (!move.shiftKey) target.addScaledVector(right, move.clientX - event.clientX);
      target.addScaledVector(move.shiftKey ? depth : vertical, event.clientY - move.clientY);
      target.clampScalar(-600, 600);
      target.z = Math.max(44, target.z);
      return target.toArray();
    };
  }
  return {pose, orbit, beginDrag};
}
