import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { report } from "./runtime.js";

const app = document.getElementById("app");

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
app.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1020);
scene.fog = new THREE.Fog(0x0b1020, 16, 42);

const camera = new THREE.PerspectiveCamera(
  48,
  window.innerWidth / window.innerHeight,
  0.1,
  120,
);
camera.position.set(7, 5, 9);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.4, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 4;
controls.maxDistance = 22;
controls.maxPolarAngle = Math.PI * 0.49;

// ── lights ────────────────────────────────────────────────────────────────
scene.add(new THREE.HemisphereLight(0x9fc4ff, 0x1a1f2e, 1.1));

const key = new THREE.DirectionalLight(0xfff0dd, 2.4);
key.position.set(6, 10, 6);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
key.shadow.camera.near = 1;
key.shadow.camera.far = 40;
key.shadow.camera.left = -12;
key.shadow.camera.right = 12;
key.shadow.camera.top = 12;
key.shadow.camera.bottom = -12;
scene.add(key);

const rim = new THREE.DirectionalLight(0x6ea8ff, 1.6);
rim.position.set(-8, 4, -7);
scene.add(rim);

// ── ground ────────────────────────────────────────────────────────────────
const ground = new THREE.Mesh(
  new THREE.CircleGeometry(16, 64),
  new THREE.MeshStandardMaterial({ color: 0x121a2c, roughness: 0.9, metalness: 0.1 }),
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(32, 32, 0x2c3d63, 0x1b2740);
grid.position.y = 0.002;
scene.add(grid);

// ── content ───────────────────────────────────────────────────────────────
const group = new THREE.Group();
scene.add(group);
const palette = [0x5eead4, 0xff8fab, 0xffd166, 0x8ab4ff, 0xc4a7ff];

const knot = new THREE.Mesh(
  new THREE.TorusKnotGeometry(1.1, 0.34, 160, 24),
  new THREE.MeshStandardMaterial({
    color: palette[0],
    roughness: 0.25,
    metalness: 0.65,
  }),
);
knot.position.set(0, 2.1, 0);
knot.castShadow = true;
group.add(knot);

for (let index = 0; index < 5; index += 1) {
  const angle = (index / 5) * Math.PI * 2;
  const radius = 4.1;
  const rock = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.55 + (index % 3) * 0.12, 1),
    new THREE.MeshStandardMaterial({
      color: palette[(index + 1) % palette.length],
      roughness: 0.35,
      metalness: 0.35,
      flatShading: true,
    }),
  );
  rock.position.set(
    Math.cos(angle) * radius,
    1.1 + (index % 2) * 0.9,
    Math.sin(angle) * radius,
  );
  rock.castShadow = true;
  rock.userData.phase = index * 0.8;
  group.add(rock);
}

const pedestal = new THREE.Mesh(
  new THREE.CylinderGeometry(1.5, 1.75, 0.5, 48),
  new THREE.MeshStandardMaterial({ color: 0x243252, roughness: 0.55, metalness: 0.4 }),
);
pedestal.position.y = 0.25;
pedestal.castShadow = true;
pedestal.receiveShadow = true;
scene.add(pedestal);

const ring = new THREE.Mesh(
  new THREE.TorusGeometry(2.2, 0.05, 16, 128),
  new THREE.MeshBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0.45 }),
);
ring.rotation.x = Math.PI / 2;
ring.position.y = 0.55;
scene.add(ring);

// ── loop ──────────────────────────────────────────────────────────────────
const clock = new THREE.Clock();
let reported = false;

function resize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
}

window.addEventListener("resize", resize);

function frame() {
  const elapsed = clock.getElapsedTime();
  knot.rotation.x = elapsed * 0.35;
  knot.rotation.y = elapsed * 0.5;
  knot.position.y = 2.1 + Math.sin(elapsed * 1.3) * 0.16;
  group.rotation.y = elapsed * 0.12;
  ring.rotation.z = elapsed * 0.4;

  for (const child of group.children) {
    if (child.userData.phase !== undefined) {
      child.position.y += Math.sin(elapsed * 1.6 + child.userData.phase) * 0.0016;
      child.rotation.y = elapsed * 0.6 + child.userData.phase;
    }
  }

  controls.update();
  renderer.render(scene, camera);

  window.SILK_INFO = {
    objects: scene.children.length,
    drawCalls: renderer.info.render.calls,
    triangles: renderer.info.render.triangles,
    textures: renderer.info.memory.textures,
    geometries: renderer.info.memory.geometries,
  };

  if (!reported) {
    reported = true;
    window.SILK_FRAMES = Math.max(window.SILK_FRAMES || 0, 1);
    report();
  }

  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
