/**
 * Aura Companion — Floating bubble with anime video + Three.js orb fallback.
 * Organic, glassy, mood-reactive aesthetic.
 */

// ── Video Mode Setup (pack-driven — see companion/pack-loader.js) ─────────────
// These are populated from the active character pack in applyPack(); the values
// here are safe fallbacks if the pack system fails to load.
let VIDEO_DIR = '../assets/videos';
let MOOD_VIDEO_MAP = {
  idle:       'idle.mp4',
  listening:  'listening.mp4',
  thinking:   'thinking.mp4',
  happy:      'happy.mp4',
  excited:    'excited.mp4',
  empathetic: 'empathetic.mp4',
  alert:      'alert.mp4',
  sleepy:     'sleepy.mp4',
  creative:   'creative.mp4',
  focused:    'focused.mp4',
};

// Mood palettes — [primary, soft glow, particle accent]
let MOOD_PALETTE = {
  idle:       { pri: '#6c9cff', soft: 'rgba(108,156,255,0.12)', glow: 'rgba(108,156,255,0.35)' },
  listening:  { pri: '#00e5ff', soft: 'rgba(0,229,255,0.12)',   glow: 'rgba(0,229,255,0.35)'   },
  thinking:   { pri: '#b388ff', soft: 'rgba(179,136,255,0.12)', glow: 'rgba(179,136,255,0.35)' },
  happy:      { pri: '#69f0ae', soft: 'rgba(105,240,174,0.14)', glow: 'rgba(105,240,174,0.35)' },
  excited:    { pri: '#ffd740', soft: 'rgba(255,215,64,0.14)',  glow: 'rgba(255,215,64,0.40)'  },
  empathetic: { pri: '#ff80ab', soft: 'rgba(255,128,171,0.12)', glow: 'rgba(255,128,171,0.30)' },
  alert:      { pri: '#ff6e40', soft: 'rgba(255,110,64,0.14)',  glow: 'rgba(255,110,64,0.35)'  },
  sleepy:     { pri: '#7986cb', soft: 'rgba(121,134,203,0.10)', glow: 'rgba(121,134,203,0.25)' },
  creative:   { pri: '#ea80fc', soft: 'rgba(234,128,252,0.12)', glow: 'rgba(234,128,252,0.30)' },
  focused:    { pri: '#40c4ff', soft: 'rgba(64,196,255,0.12)',  glow: 'rgba(64,196,255,0.35)'  },
};

// Apply the active character pack (DLC): swaps video set, palette, and name.
let activePack = null;
function applyPack(pack) {
  if (!pack) return;
  activePack = pack;
  VIDEO_DIR = pack.videoBase || VIDEO_DIR;
  if (pack.moods)   MOOD_VIDEO_MAP = pack.moods;
  if (pack.palette) MOOD_PALETTE = pack.palette;
  const nameEl = document.getElementById('name-label');
  if (nameEl && pack.name) nameEl.textContent = pack.name;
  document.title = pack.name || document.title;
}

// True when the active pack is an open-source 3D VRM avatar (not video clips).
function isVrmPack() { return activePack && activePack.type === 'vrm' && activePack.modelUrl; }

// Load the VRM avatar for the active pack (open-source VRoid model).
function initVrmMode() {
  document.body.classList.add('vrm-mode');
  const container = document.getElementById('vrm-container');
  const start = () => window.AuraVRM.init(container, activePack.modelUrl, activePack.expressions)
    .then((ok) => { if (ok) window.AuraVRM.setMood(currentMood); });
  if (window.AuraVRM) start();
  else window.addEventListener('aura-vrm-ready', start, { once: true });
}

let videoMode = false;
let availableVideos = {};
let activeVideo = null;

// DOM refs
const frameEl         = document.getElementById('companion-frame');
const videoContainer  = document.getElementById('video-container');
const orbLayer        = document.getElementById('orb-layer');
const glowBorder      = document.getElementById('glow-border');
const moodDot         = document.getElementById('mood-dot');
const moodLabel       = document.getElementById('mood-label');

// ── Video init ───────────────────────────────────────────────────────────────
async function initVideoMode() {
  const probes = Object.entries(MOOD_VIDEO_MAP).map(([mood, filename]) => {
    return new Promise((resolve) => {
      let resolved = false;
      const done = (ok) => { if (!resolved) { resolved = true; resolve(ok); } };

      const video = document.createElement('video');
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.preload = 'auto';
      video.src = `${VIDEO_DIR}/${filename}`;

      video.onloadeddata = () => {
        availableVideos[mood] = video;
        videoContainer.appendChild(video);
        console.log(`✓ ${mood} video loaded`);
        done(true);
      };
      video.onerror = (e) => { console.warn(`✗ ${mood} video error`, e); done(false); };
      video.load(); // Force the load
      setTimeout(() => { if (!resolved) console.warn(`⏱ ${mood} video timeout`); done(false); }, 6000);
    });
  });

  const results = await Promise.all(probes);
  const loadedCount = results.filter(Boolean).length;
  console.log(`Video probe: ${loadedCount}/${results.length} loaded`);

  if (loadedCount >= 1) {
    videoMode = true;
    document.body.classList.add('video-mode');
    console.log(`✨ Video mode: ${loadedCount} moods loaded`);
    const start = availableVideos['idle'] ? 'idle' : Object.keys(availableVideos)[0];
    switchVideo(start);
  } else {
    console.log('No videos — orb fallback');
    videoContainer.style.display = 'none';
  }
}

function switchVideo(mood) {
  if (!videoMode) return;
  const target = availableVideos[mood] || availableVideos['idle'] || activeVideo;
  if (!target || target === activeVideo) return;

  if (activeVideo) {
    activeVideo.classList.remove('active');
    activeVideo.pause();
  }
  target.currentTime = 0;
  target.play().catch(() => {});
  target.classList.add('active');
  activeVideo = target;
}

// ── Mood glow system ─────────────────────────────────────────────────────────
function updateMoodVisuals(mood) {
  const p = MOOD_PALETTE[mood] || MOOD_PALETTE.idle;

  // CSS custom properties cascade to everything
  document.documentElement.style.setProperty('--aura', p.pri);
  document.documentElement.style.setProperty('--aura-soft', p.soft);
  document.documentElement.style.setProperty('--aura-glow', p.glow);

  // Glow border
  glowBorder.style.borderColor = p.glow;
  glowBorder.style.boxShadow = `
    0 0 30px ${p.soft},
    0 0 60px ${p.soft.replace('0.12', '0.04')},
    inset 0 0 30px ${p.soft}
  `;

  // Mood indicator
  moodDot.style.background = p.pri;
  moodDot.style.boxShadow = `0 0 8px ${p.pri}`;
  moodLabel.textContent = mood;
}

// ── Three.js Orb (fallback) ─────────────────────────────────────────────────
const container = orbLayer;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, container.clientWidth / 260, 0.1, 100);
camera.position.set(0, 0, 5);

const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
renderer.setSize(container.clientWidth, 260);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setClearColor(0x000000, 0);
container.appendChild(renderer.domElement);

// ── Mood config ──────────────────────────────────────────────────────────────
const MOODS = {
  idle:       { color: 0x4a9eff, emissive: 0x1a3a6e, intensity: 0.5, speed: 0.3, bounce: 0,    particles: false, pulseScale: 1.0  },
  listening:  { color: 0x00e5ff, emissive: 0x004d54, intensity: 0.7, speed: 0.6, bounce: 0.02,  particles: false, pulseScale: 1.1  },
  thinking:   { color: 0xb388ff, emissive: 0x4a2d8a, intensity: 0.8, speed: 1.2, bounce: 0,     particles: true,  pulseScale: 1.05 },
  happy:      { color: 0x69f0ae, emissive: 0x1b5e20, intensity: 0.9, speed: 0.8, bounce: 0.04,  particles: true,  pulseScale: 1.08 },
  excited:    { color: 0xffd740, emissive: 0x6d5600, intensity: 1.0, speed: 1.5, bounce: 0.06,  particles: true,  pulseScale: 1.15 },
  empathetic: { color: 0xff80ab, emissive: 0x6a1b4d, intensity: 0.6, speed: 0.2, bounce: 0.01,  particles: false, pulseScale: 1.02 },
  alert:      { color: 0xff6e40, emissive: 0x7a2000, intensity: 1.0, speed: 2.0, bounce: 0,     particles: true,  pulseScale: 1.2  },
  sleepy:     { color: 0x3d5afe, emissive: 0x0d1f6e, intensity: 0.3, speed: 0.1, bounce: 0.005, particles: false, pulseScale: 1.0  },
};

let currentMood = 'idle';
let targetMood = MOODS.idle;
let currentColor = new THREE.Color(0x4a9eff);
let currentEmissive = new THREE.Color(0x1a3a6e);
let animSpeed = 0.3;

// ── Crystal geometry ─────────────────────────────────────────────────────────
const crystalGeo = new THREE.OctahedronGeometry(1, 2);
const crystalMat = new THREE.MeshPhysicalMaterial({
  color: 0x4a9eff,
  emissive: 0x1a3a6e,
  emissiveIntensity: 0.5,
  metalness: 0.1,
  roughness: 0.05,
  transmission: 0.6,
  thickness: 1.5,
  clearcoat: 1.0,
  clearcoatRoughness: 0.1,
  transparent: true,
  opacity: 0.85,
  side: THREE.DoubleSide,
});
const crystal = new THREE.Mesh(crystalGeo, crystalMat);
scene.add(crystal);

// ── Inner glow sphere ────────────────────────────────────────────────────────
const glowGeo = new THREE.SphereGeometry(0.5, 32, 32);
const glowMat = new THREE.MeshBasicMaterial({
  color: 0x4a9eff,
  transparent: true,
  opacity: 0.4,
});
const glowSphere = new THREE.Mesh(glowGeo, glowMat);
scene.add(glowSphere);

// ── Outer glow ring ──────────────────────────────────────────────────────────
const ringGeo = new THREE.RingGeometry(1.3, 1.6, 64);
const ringMat = new THREE.MeshBasicMaterial({
  color: 0x4a9eff,
  transparent: true,
  opacity: 0.15,
  side: THREE.DoubleSide,
});
const ring = new THREE.Mesh(ringGeo, ringMat);
ring.rotation.x = Math.PI / 2;
scene.add(ring);

// Second ring (perpendicular) for richer visual
const ring2Geo = new THREE.RingGeometry(1.1, 1.25, 48);
const ring2Mat = new THREE.MeshBasicMaterial({
  color: 0x4a9eff,
  transparent: true,
  opacity: 0.1,
  side: THREE.DoubleSide,
});
const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
ring2.rotation.x = Math.PI / 3;
ring2.rotation.z = Math.PI / 4;
scene.add(ring2);

// ── Particles ────────────────────────────────────────────────────────────────
const PARTICLE_COUNT = 60;
const particlesGeo = new THREE.BufferGeometry();
const particlePositions = new Float32Array(PARTICLE_COUNT * 3);
const particleSpeeds = new Float32Array(PARTICLE_COUNT);

for (let i = 0; i < PARTICLE_COUNT; i++) {
  particlePositions[i * 3]     = (Math.random() - 0.5) * 4;
  particlePositions[i * 3 + 1] = (Math.random() - 0.5) * 4;
  particlePositions[i * 3 + 2] = (Math.random() - 0.5) * 4;
  particleSpeeds[i] = 0.005 + Math.random() * 0.015;
}
particlesGeo.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));

const particlesMat = new THREE.PointsMaterial({
  color: 0x4a9eff,
  size: 0.05,
  transparent: true,
  opacity: 0,
  blending: THREE.AdditiveBlending,
});
const particles = new THREE.Points(particlesGeo, particlesMat);
scene.add(particles);

// ── Lighting ─────────────────────────────────────────────────────────────────
const ambientLight = new THREE.AmbientLight(0x404060, 0.5);
scene.add(ambientLight);

const pointLight1 = new THREE.PointLight(0x4a9eff, 1, 10);
pointLight1.position.set(2, 3, 2);
scene.add(pointLight1);

const pointLight2 = new THREE.PointLight(0xff80ab, 0.5, 10);
pointLight2.position.set(-2, -1, 3);
scene.add(pointLight2);

// ── Animation loop ───────────────────────────────────────────────────────────
const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();
  const dt = clock.getDelta();

  // Smooth color transitions
  currentColor.lerp(new THREE.Color(targetMood.color), 0.03);
  currentEmissive.lerp(new THREE.Color(targetMood.emissive), 0.03);
  animSpeed += (targetMood.speed - animSpeed) * 0.02;

  crystalMat.color.copy(currentColor);
  crystalMat.emissive.copy(currentEmissive);
  crystalMat.emissiveIntensity += (targetMood.intensity - crystalMat.emissiveIntensity) * 0.05;
  glowMat.color.copy(currentColor);
  ringMat.color.copy(currentColor);
  particlesMat.color.copy(currentColor);
  pointLight1.color.copy(currentColor);

  // Crystal rotation
  crystal.rotation.y += 0.005 * animSpeed;
  crystal.rotation.x = Math.sin(t * 0.3 * animSpeed) * 0.15;

  // Float / bounce
  const bounce = targetMood.bounce;
  crystal.position.y = Math.sin(t * 1.5) * (0.1 + bounce * 3);
  glowSphere.position.y = crystal.position.y;

  // Pulse scale
  const pulse = 1 + Math.sin(t * 2 * animSpeed) * 0.05 * targetMood.pulseScale;
  crystal.scale.setScalar(pulse);

  // Glow pulse
  glowMat.opacity = 0.25 + Math.sin(t * 3 * animSpeed) * 0.15;
  glowSphere.scale.setScalar(0.5 + Math.sin(t * 2) * 0.1);

  // Ring rotation
  ring.rotation.z = t * 0.2 * animSpeed;
  ring.position.y = crystal.position.y;
  ringMat.opacity = 0.08 + Math.sin(t * 1.5) * 0.07;

  // Second ring
  ring2.rotation.z = -t * 0.15 * animSpeed;
  ring2.rotation.x = Math.PI / 3 + Math.sin(t * 0.4) * 0.2;
  ring2.position.y = crystal.position.y;
  ring2Mat.opacity = 0.05 + Math.sin(t * 2 + 1) * 0.05;
  ring2Mat.color.copy(currentColor);

  // Particles
  const showParticles = targetMood.particles;
  particlesMat.opacity += ((showParticles ? 0.6 : 0) - particlesMat.opacity) * 0.05;

  if (showParticles) {
    const positions = particlesGeo.attributes.position.array;
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      positions[i * 3 + 1] += particleSpeeds[i] * animSpeed;
      // Reset particles that float too high
      if (positions[i * 3 + 1] > 2.5) {
        positions[i * 3 + 1] = -2;
        positions[i * 3]     = (Math.random() - 0.5) * 3;
        positions[i * 3 + 2] = (Math.random() - 0.5) * 3;
      }
    }
    particlesGeo.attributes.position.needsUpdate = true;
  }

  renderer.render(scene, camera);
}

animate();

// ── Mood API ─────────────────────────────────────────────────────────────────
function setMood(mood) {
  if (MOODS[mood]) {
    currentMood = mood;
    targetMood = MOODS[mood];
  }
  if (isVrmPack() && window.AuraVRM && window.AuraVRM.isReady()) {
    window.AuraVRM.setMood(mood);
    // Mouth moves while actively interacting (audio-accurate lip-sync is a TODO).
    window.AuraVRM.setSpeaking(mood === 'thinking' || mood === 'listening');
  } else if (videoMode) {
    switchVideo(mood);
  }
  updateMoodVisuals(mood);
}

// ── Speech bubble ────────────────────────────────────────────────────────────
const bubble = document.getElementById('speech-bubble');
const bubbleText = document.getElementById('bubble-text');
let bubbleTimeout = null;

function showBubble(text, duration = 6000) {
  bubbleText.textContent = text.length > 120 ? text.slice(0, 117) + '...' : text;
  bubble.classList.add('visible');
  clearTimeout(bubbleTimeout);
  bubbleTimeout = setTimeout(() => {
    bubble.classList.remove('visible');
  }, duration);
}

// ── Click to toggle chat ─────────────────────────────────────────────────────
frameEl.addEventListener('click', (e) => {
  if (videoMode && activeVideo && activeVideo.paused) {
    activeVideo.play().catch(() => {});
  }
  if (window.aura) window.aura.toggleChat();
});

// ── Message handling (received via IPC from chat window — single WS connection) ──
function handleCompanionMessage(msg) {
  switch (msg.type) {
    case 'mood':
      setMood(msg.mood);
      break;

    case 'status':
      if (msg.status === 'thinking') setMood('thinking');
      if (msg.status === 'listening') setMood('listening');
      break;

    case 'response':
      showBubble(msg.text, 8000);
      if (msg.mood) setMood(msg.mood);
      break;

    case 'proactive':
      showBubble(msg.text, 10000);
      break;

    case 'wake_detected':
      setMood('listening');
      showBubble('🎤 Listening...', 3000);
      break;

    case 'set_mood':
      setMood(msg.mood);
      break;

    case 'set_pack':
      // Switch character pack (DLC) at runtime; fires 'aura-pack-changed'
      // which re-applies the pack and reloads its mood videos.
      if (window.AuraPacks && msg.id) window.AuraPacks.setActive(msg.id);
      break;
  }
}

// ── Init ─────────────────────────────────────────────────────────────────────
// No direct WebSocket — companion receives all updates via IPC from chat window
// This prevents duplicate messages (only chat.js connects to backend WS)

// Resolve the active character pack (DLC) first, then load its mood videos.
// Falls back gracefully to the built-in defaults if the pack system is absent.
function startRenderForActivePack() {
  if (isVrmPack()) initVrmMode();
  else initVideoMode();
}

if (window.AuraPacks && typeof window.AuraPacks.ready === 'function') {
  window.AuraPacks.ready().then((pack) => {
    applyPack(pack);
    startRenderForActivePack();
  });
  // Hot-swap character at runtime when the user picks a different pack.
  window.addEventListener('aura-pack-changed', (e) => {
    if (window.AuraVRM) window.AuraVRM.dispose();
    document.body.classList.remove('vrm-mode');
    applyPack(e.detail);
    availableVideos = {};
    activeVideo = null;
    videoContainer.innerHTML = '';
    startRenderForActivePack();
  });
} else {
  initVideoMode();
}

// Listen for messages from chat window via main process IPC
if (window.aura) {
  window.aura.onMessage((data) => {
    handleCompanionMessage(data);
  });
}
