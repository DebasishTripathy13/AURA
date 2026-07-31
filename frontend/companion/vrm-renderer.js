/**
 * VRM avatar renderer for Aura character packs (open-source 3D avatars).
 *
 * Renders a VRM model (the open VRoid/VTuber standard) with @pixiv/three-vrm,
 * mapping Aura moods → VRM expression presets and adding idle motion, blinking,
 * and a talking mouth. Used when a pack declares `type: 'vrm'`.
 *
 * ES module — loaded via the import map in companion/index.html. Exposes a
 * classic-script-friendly API on window.AuraVRM so companion.js (a classic
 * script) can drive it. three (ESM) here is module-scoped and does NOT clash
 * with the global THREE r128 used by the orb fallback.
 *
 * Libraries (MIT): three, @pixiv/three-vrm. Free models: VRoid Hub / VRoid Studio.
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const VISEMES = ['aa', 'ih', 'ou', 'ee', 'oh'];

const state = {
  renderer: null, scene: null, camera: null, clock: null,
  vrm: null, container: null, raf: null,
  expressions: {}, currentExpr: 'neutral', targetExpr: 'neutral',
  speaking: false, blinkT: 0, nextBlink: 2 + Math.random() * 3,
  ready: false,
};

function _disposeRenderer() {
  if (state.raf) cancelAnimationFrame(state.raf);
  state.raf = null;
  if (state.vrm) { try { VRMUtils.deepDispose(state.vrm.scene); } catch (e) {} state.vrm = null; }
  if (state.renderer) { try { state.renderer.dispose(); } catch (e) {}
    if (state.renderer.domElement && state.renderer.domElement.parentNode)
      state.renderer.domElement.parentNode.removeChild(state.renderer.domElement);
    state.renderer = null;
  }
  state.ready = false;
}

async function init(container, modelUrl, expressions) {
  _disposeRenderer();
  state.container = container;
  state.expressions = expressions || {};

  const w = container.clientWidth || 300, h = container.clientHeight || 300;
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, w / h, 0.1, 20);
  camera.position.set(0, 1.32, 1.05);           // framed on the head/upper body

  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(1, 1.6, 1.4);
  scene.add(key);
  scene.add(new THREE.AmbientLight(0x8899ff, 1.1));

  state.renderer = renderer; state.scene = scene; state.camera = camera;
  state.clock = new THREE.Clock();

  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));

  try {
    const gltf = await loader.loadAsync(modelUrl);
    const vrm = gltf.userData.vrm;
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    vrm.scene.rotation.y = Math.PI;               // face the camera
    scene.add(vrm.scene);
    state.vrm = vrm;
    state.ready = true;
    _animate();
    console.log('✨ VRM avatar loaded:', modelUrl);
    return true;
  } catch (e) {
    console.warn('VRM load failed:', modelUrl, e);
    _disposeRenderer();
    return false;
  }
}

function _setExpr(vrm, name, weight) {
  if (vrm && vrm.expressionManager && name) {
    try { vrm.expressionManager.setValue(name, weight); } catch (e) {}
  }
}

function _animate() {
  state.raf = requestAnimationFrame(_animate);
  const vrm = state.vrm;
  if (!vrm) return;
  const dt = state.clock.getDelta();
  const t = state.clock.elapsedTime;

  // Idle sway + breathing
  vrm.scene.position.y = Math.sin(t * 1.2) * 0.006;
  vrm.scene.rotation.z = Math.sin(t * 0.6) * 0.01;

  // Smoothly cross-fade to the target mood expression
  if (state.currentExpr !== state.targetExpr) {
    _setExpr(vrm, state.currentExpr, Math.max(0, (vrm.expressionManager?.getValue(state.currentExpr) || 0) - dt * 3));
    const tv = Math.min(1, (vrm.expressionManager?.getValue(state.targetExpr) || 0) + dt * 3);
    _setExpr(vrm, state.targetExpr, tv);
    if (tv >= 0.99) state.currentExpr = state.targetExpr;
  }

  // Auto-blink
  state.blinkT += dt;
  if (state.blinkT > state.nextBlink) {
    const p = (state.blinkT - state.nextBlink) / 0.12;
    _setExpr(vrm, 'blink', p < 1 ? Math.sin(p * Math.PI) : 0);
    if (p >= 1) { state.blinkT = 0; state.nextBlink = 2 + Math.random() * 3; }
  }

  // Talking mouth (simple viseme flap; audio-accurate lip-sync is a later add)
  if (state.speaking) {
    const v = VISEMES[Math.floor(t * 8) % VISEMES.length];
    for (const vis of VISEMES) _setExpr(vrm, vis, vis === v ? 0.6 : 0);
  } else {
    for (const vis of VISEMES) _setExpr(vrm, vis, 0);
  }

  vrm.update(dt);
  state.renderer.render(state.scene, state.camera);
}

window.AuraVRM = {
  init,
  isReady: () => state.ready,
  setMood(mood) {
    const expr = state.expressions[mood] || 'neutral';
    state.targetExpr = expr;
  },
  setSpeaking(on) { state.speaking = !!on; },
  resize() {
    if (!state.renderer || !state.container) return;
    const w = state.container.clientWidth, h = state.container.clientHeight;
    state.camera.aspect = w / h; state.camera.updateProjectionMatrix();
    state.renderer.setSize(w, h);
  },
  dispose: _disposeRenderer,
};

window.dispatchEvent(new Event('aura-vrm-ready'));
