import * as Three from './three.module.min.js';

const vector = (...coords) => new Three.Vector3(...coords);
const up = vector(0, 0, 1);
const gold = 0xe6c384;
const clamp = Three.MathUtils.clamp;
const solid = (color, roughness = 0.58, metalness = 0.08) => new Three.MeshStandardMaterial({color, roughness, metalness});
const plastic = solid(0xe1d9c9), motor = solid(0x272829), bracket = solid(0xbfb9af);
const rubber = solid(0x383838), alloy = solid(0xbfbfc0, 0.32, 0.78), brass = solid(gold, 0.36, 0.65);
for (const material of [plastic,motor,bracket]) material.flatShading = true;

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
  box(board, [37,37,2], [0,0,1], solid(0x27504b));
  box(board, [23,23,6], [0,0,4], rubber);
  for (const across of [-15,15]) for (const vertical of [-15,15]) disk(board, 1.8, 3, [across,vertical,2], alloy);
  disk(board, 10, 9, [0,0,10], motor);
  disk(board, 8.5, 2, [0,0,14.5], brass);
  disk(board, 7, 2, [0,0,15], solid(0x13232f,0.15,0.6));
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
  const map = texture(2048,2048, context => {
    const gradient = context.createRadialGradient(1200,1024,120,1024,1024,900);
    gradient.addColorStop(0,'#343437');
    gradient.addColorStop(1,'#19191c');
    context.fillStyle = gradient;
    context.fillRect(0,0,2048,2048);
    for (let index = 24; index < 2048; index += 50) {
      context.fillStyle = '#ffffff20';
      context.fillRect(index,0,1,2048);
      context.fillRect(0,index,2048,1);
      for (let other = 24; other < 2048; other += 50) {
        context.fillStyle = '#ffffff35';
        context.fillRect(index-1,other,3,1);
        context.fillRect(index,other-1,1,3);
      }
    }
  });
  const floor = part(group, new Three.PlaneGeometry(2048,2048), new Three.MeshStandardMaterial({map, roughness:1}));
  floor.castShadow = false;
  for (const [text, along, across] of [['FRONT',408,0], ['LEFT',165,223], ['RIGHT',165,-223]]) {
    const map = texture(384,96, context => {
      context.fillStyle = 'rgba(255,255,255,.55)';
      context.font = '500 50px sans-serif';
      context.textAlign = 'center';
      context.fillText(text.split('').join(' '),192,68);
    });
    const label = part(group, new Three.PlaneGeometry(82,20.5), new Three.MeshBasicMaterial({map, transparent:true, depthWrite:false}), [along,across,0.35]);
    label.castShadow = label.receiveShadow = false;
  }
}

function targets(scene) {
  const objects = [];
  const cube = box(scene,[42,42,42],[268,-72,21],solid(0xde5147));
  cube.rotation.z = 0.22;
  const column = disk(scene,23,58,[343,64,29],solid(0x428ee8));
  const puck = disk(scene,29,22,[155,93,11],solid(0x57b587));
  for (const [mesh, name] of [[cube,'cube'], [column,'cylinder'], [puck,'puck']]) {
    mesh.name = name;
    objects.push({mesh, start:mesh.position.clone(), speed:0});
  }
  const pad = disk(scene,52,2,[161,-130,1],solid(0xe6b74c));
  const rim = new Three.Mesh(new Three.RingGeometry(44,46,64), new Three.MeshBasicMaterial({color:0xffe1a3}));
  rim.position.set(161,-130,2.1);
  scene.add(rim);
  let held = null, previous = 1;
  function reset() {
    held = null;
    for (const item of objects) {
      item.mesh.position.copy(item.start);
      item.speed = 0;
    }
  }
  function update(tcp, aperture, elapsed) {
    if (held && aperture > 0.32) held = null;
    if (!held && previous > 0.18 && aperture <= 0.18) {
      held = objects.find(item => item.mesh.position.distanceTo(tcp) < 35);
    }
    previous = aperture;
    for (const item of objects) {
      const position = item.mesh.position;
      const floor = item.start.z + (Math.hypot(position.x-pad.position.x, position.y-pad.position.y) < 52 ? 2 : 0);
      if (item === held) {
        position.copy(tcp);
        item.speed = 0;
      } else {
        item.speed += 9810 * elapsed;
        position.z -= item.speed * elapsed;
      }
      if (position.z <= floor) {
        position.z = floor;
        item.speed = 0;
      }
    }
  }
  return {reset, update};
}

function handle(group) {
  const glow = texture(128,128, context => {
    const fade = context.createRadialGradient(64,64,6,64,64,64);
    fade.addColorStop(0,'#ffd79348');
    fade.addColorStop(1,'#e6c38400');
    context.fillStyle = fade;
    context.fillRect(0,0,128,128);
  });
  const orb = new Three.Mesh(new Three.SphereGeometry(8,32,20), new Three.MeshBasicMaterial({color:gold,depthTest:false, transparent:true}));
  orb.renderOrder = 4;
  const sprite = new Three.Sprite(new Three.SpriteMaterial({map:glow, blending:Three.AdditiveBlending, depthWrite:false, depthTest:false}));
  sprite.scale.set(55,55,1);
  orb.add(sprite);
  const foot = new Three.Mesh(new Three.RingGeometry(10,11.6,48), new Three.MeshBasicMaterial({color:gold,transparent:true,opacity:.84}));
  const line = new Three.Line(new Three.BufferGeometry().setFromPoints([vector(),up]),
    new Three.LineDashedMaterial({color:gold, dashSize:4, gapSize:4, transparent:true, opacity:.86}));
  line.frustumCulled = false;
  group.add(orb,foot,line);
  function update(tcp) {
    orb.position.copy(tcp);
    foot.position.set(tcp.x,tcp.y,0.65);
    line.position.copy(foot.position);
    line.geometry.attributes.position.setZ(1,Math.max(0,tcp.z));
    line.geometry.attributes.position.needsUpdate = true;
    line.computeLineDistances();
  }
  return {orb,update};
}

export async function createScene(canvas, overlay, video) {
  const scene = new Three.Scene();
  const sim = new Three.WebGLRenderer({canvas, antialias:true});
  const ar = new Three.WebGLRenderer({canvas:overlay, antialias:true, alpha:true});
  sim.setClearColor(0x18181b);
  sim.shadowMap.enabled = true;
  sim.shadowMap.type = Three.PCFSoftShadowMap;
  ar.setClearColor(0,0);
  const camera = new Three.PerspectiveCamera(42,1,2,3500);
  const overlayCamera = new Three.PerspectiveCamera(53,1,1,3500);
  const center = vector(179,0,135);
  const clock = new Three.Clock();
  const set = new Three.Group(), robot = new Three.Group();
  const links = Array.from({length:6},() => new Three.Group());
  robot.add(...links);
  set.add(robot);
  scene.add(set);
  const {jaw,board} = hand(links[5]);
  const items = targets(scene), cursor = handle(set);
  await buildArm(links);
  studio(set);
  set.traverse(node => node.layers.set(1));
  camera.layers.enable(1);
  const key = new Three.DirectionalLight(0xfff2de,2.25);
  key.position.set(290,-360,740);
  key.target.position.set(180,0,0);
  key.castShadow = true;
  Object.assign(key.shadow.camera,{left:-520,right:520,bottom:-520,top:520,near:10,far:1450});
  key.shadow.mapSize.set(1024,1024);
  key.shadow.normalBias = 0.65;
  key.shadow.bias = -0.00015;
  const fill = new Three.DirectionalLight(0xcadfff,1.55);
  fill.position.set(-100,380,210);
  scene.add(new Three.HemisphereLight(0xf6f5ff,0xa4a1a0,1.45), key, key.target, fill);
  let azimuth = -1.12, elevation = 0.49, wrist = false, aperture = .36, resetId;
  const tcp = vector();
  const forward = vector(), lens = vector();
  function orbit(horizontal = 0, vertical = 0) {
    azimuth -= horizontal * .007;
    elevation = clamp(elevation + vertical * .006,.09,1.46);
    const distance = Math.max(740, 742 / camera.aspect);
    camera.position.set(Math.cos(azimuth) * Math.cos(elevation),Math.sin(azimuth) * Math.cos(elevation),Math.sin(elevation));
    camera.position.multiplyScalar(distance).add(center);
    camera.up.copy(up);
    camera.lookAt(center);
    camera.updateMatrixWorld();
  }
  function resize() {
    for (const renderer of [sim, ar]) {
      renderer.setPixelRatio(Math.min(2,devicePixelRatio));
      renderer.setSize(renderer.domElement.clientWidth, renderer.domElement.clientHeight, false);
    }
    camera.aspect = canvas.clientWidth / canvas.clientHeight;
    camera.updateProjectionMatrix();
    orbit();
    const nativeAspect = video.videoWidth / video.videoHeight || 4/3;
    overlayCamera.aspect = overlay.clientWidth / overlay.clientHeight;
    const halfHeight = wrist ? Math.tan(50*Math.PI/180) / Math.hypot(nativeAspect,1) : Math.tan(26*Math.PI/180);
    overlayCamera.fov = 360 / Math.PI * Math.atan(halfHeight * Math.min(1, nativeAspect / overlayCamera.aspect));
    overlayCamera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas.parentElement);
  video.addEventListener('resize',resize);
  function viewpoint(useWrist) {
    wrist = useWrist;
    if (!wrist) {
      overlayCamera.up.copy(up);
      overlayCamera.position.set(775,-145,455);
      overlayCamera.lookAt(200,0,50);
    }
    resize();
  }
  function pose(state) {
    if (resetId !== state.reset) items.reset();
    resetId = state.reset;
    state.frames.forEach((frame,index) => {
      const joint = links[index+1];
      joint.matrixAutoUpdate = false;
      joint.matrix.set(...frame,0,0,0,1);
      joint.matrixWorldNeedsUpdate = true;
    });
    aperture = clamp((state.ticks[5]-1361)/(2734-1361),0,1);
    jaw.rotation.y = -1.5 * aperture;
    tcp.fromArray(state.tcp);
    cursor.update(tcp);
    items.update(tcp,aperture,0);
    if (wrist) {
      board.updateWorldMatrix(true,false);
      lens.set(0,0,14).applyMatrix4(board.matrixWorld);
      forward.set(0,0,1).transformDirection(board.matrixWorld);
      overlayCamera.up.set(1,0,0).transformDirection(board.matrixWorld);
      overlayCamera.position.copy(lens);
      overlayCamera.lookAt(forward.add(lens));
    }
  }
  function render() {
    items.update(tcp,aperture,Math.min(clock.getDelta(),.05));
    sim.render(scene,camera);
    ar.render(scene,overlayCamera);
  }
  viewpoint(false);
  sim.setAnimationLoop(render);
  const ray = new Three.Raycaster();
  ray.layers.enable(1);
  function pointer(event) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new Three.Vector2(2*(event.clientX-rect.left)/rect.width-1, 1-2*(event.clientY-rect.top)/rect.height),camera);
    return ray;
  }
  function beginDrag(event) {
    const pointerRay = pointer(event);
    if (event.button !== 0 || (!pointerRay.intersectObjects([robot,cursor.orb]).length && pointerRay.ray.distanceToPoint(tcp) > 16)) return null;
    const direction = camera.getWorldDirection(vector());
    const plane = new Three.Plane().setFromNormalAndCoplanarPoint(direction,tcp);
    const start = pointerRay.ray.intersectPlane(plane,vector());
    const origin = tcp.clone(), top = event.clientY;
    const scale = 2 * Math.tan(camera.fov * Math.PI / 360) * camera.position.distanceTo(tcp) / canvas.clientHeight;
    return move => {
      const offset = move.shiftKey ? direction.clone().multiplyScalar((top-move.clientY)*scale)
        : pointer(move).ray.intersectPlane(plane,vector()).sub(start);
      const target = offset.add(origin).clampScalar(-600,600);
      target.z = Math.max(21,target.z);
      return target.toArray();
    };
  }
  return {pose, viewpoint, orbit, beginDrag};
}
