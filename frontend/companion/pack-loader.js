/**
 * Aura Character-Pack loader (DLC foundation).
 *
 * A "pack" is a swappable character: a set of per-mood videos, a color palette,
 * a display name, an optional greeting/voice/persona. This is the same content
 * model Steam desktop-companion apps (e.g. the Miku mascots) sell as DLC — a
 * pack is just assets + a manifest, no code. Aura ships a built-in "default"
 * pack; extra packs drop into frontend/assets/packs/ and register themselves.
 *
 * We use a script-registry (each pack is a tiny JS file that calls
 * AuraPacks.register) rather than fetch(), because Electron's file:// origin
 * blocks fetch() of local JSON. Pack scripts load like <img>/<video> src —
 * which already works here.
 *
 * Load order (see companion/index.html):
 *   pack-loader.js  →  ../assets/packs/index.js  →  each *.pack.js
 * Then companion.js awaits AuraPacks.ready() and reads AuraPacks.active().
 */
(function () {
  const DEFAULTS = {
    id: 'default',
    name: 'AURA',
    videoDir: 'videos',                 // relative to frontend/assets/
    moods: {
      idle: 'idle.mp4', listening: 'listening.mp4', thinking: 'thinking.mp4',
      happy: 'happy.mp4', excited: 'excited.mp4', empathetic: 'empathetic.mp4',
      alert: 'alert.mp4', sleepy: 'sleepy.mp4', creative: 'creative.mp4',
      focused: 'focused.mp4',
    },
    palette: {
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
    },
    greeting: '',
    voice: null,
    persona: null,
    type: 'video',
    model: null,
    // Aura mood → VRM/Live2D expression preset. VRM standard presets are
    // happy/angry/sad/relaxed/surprised/neutral (+ visemes for lip-sync).
    expressions: {
      idle: 'neutral', listening: 'relaxed', thinking: 'neutral',
      happy: 'happy', excited: 'happy', empathetic: 'sad',
      alert: 'surprised', sleepy: 'relaxed', creative: 'happy',
      focused: 'neutral',
    },
  };

  const ASSET_BASE = '../assets/';   // companion/ → assets/
  const STORAGE_KEY = 'aura.activePack';

  /**
   * Pure merge: overlay a pack manifest onto DEFAULTS. Shallow for scalars,
   * per-mood merge for moods/palette so a pack can override just a few moods.
   * Exported for tests (see tools/pack-merge.test.js).
   */
  function mergePack(manifest, defaults) {
    defaults = defaults || DEFAULTS;
    const m = manifest || {};
    const out = {
      id: m.id || defaults.id,
      name: (m.name || m.displayName || defaults.name),
      // Renderer type: 'video' (mp4 mood clips), 'vrm' (@pixiv/three-vrm 3D
      // avatar), or 'live2d' (pixi-live2d-display 2D avatar). Open-source
      // avatar formats let packs use free VRoid/Live2D models instead of clips.
      type: m.type || defaults.type || 'video',
      model: (m.model != null ? m.model : defaults.model),   // .vrm / .model3.json URL
      videoDir: m.videoDir || defaults.videoDir,
      greeting: (m.greeting != null ? m.greeting : defaults.greeting),
      voice: (m.voice != null ? m.voice : defaults.voice),
      persona: (m.persona != null ? m.persona : defaults.persona),
      // For avatar packs: map Aura moods → the model's expression names.
      expressions: Object.assign({}, defaults.expressions, m.expressions || {}),
      moods: Object.assign({}, defaults.moods, m.moods || {}),
      palette: Object.assign({}, defaults.palette),
    };
    // Deep-merge palette per mood so a pack can recolor selectively.
    if (m.palette) {
      for (const mood of Object.keys(m.palette)) {
        out.palette[mood] = Object.assign({}, defaults.palette[mood] || {}, m.palette[mood]);
      }
    }
    // Absolute video base the companion can concatenate a filename onto.
    out.videoBase = ASSET_BASE + String(out.videoDir).replace(/^\/+|\/+$/g, '');
    // Resolve the avatar model URL (VRM/Live2D). Remote URLs pass through;
    // local paths are relative to frontend/assets/.
    if (out.model) {
      out.modelUrl = /^https?:\/\//.test(out.model) ? out.model
        : ASSET_BASE + String(out.model).replace(/^\/+/, '');
    } else {
      out.modelUrl = null;
    }
    return out;
  }

  const AuraPacks = {
    _registry: {},
    _index: { active: 'default', installed: [{ id: 'default', name: 'Aura' }] },
    _active: null,
    _readyResolve: null,
    _readyPromise: null,

    register(manifest) {
      if (manifest && manifest.id) this._registry[manifest.id] = manifest;
      return this;
    },

    setIndex(idx) {
      if (idx) this._index = Object.assign(this._index, idx);
      return this;
    },

    installed() { return this._index.installed || []; },

    /** Which pack id should be active: user choice → index default → 'default'. */
    activeId() {
      let saved = null;
      try { saved = localStorage.getItem(STORAGE_KEY); } catch (e) {}
      const installedIds = this.installed().map((p) => p.id);
      if (saved && (this._registry[saved] || installedIds.includes(saved))) return saved;
      return this._index.active || 'default';
    },

    active() {
      if (!this._active) this._active = mergePack(this._registry[this.activeId()], DEFAULTS);
      return this._active;
    },

    /** Switch pack at runtime; persists and returns the merged pack. */
    setActive(id) {
      try { localStorage.setItem(STORAGE_KEY, id); } catch (e) {}
      this._active = mergePack(this._registry[id], DEFAULTS);
      window.dispatchEvent(new CustomEvent('aura-pack-changed', { detail: this._active }));
      return this._active;
    },

    /** Resolves once index + the active pack's script have loaded. */
    ready() {
      if (this._readyPromise) return this._readyPromise;
      this._readyPromise = new Promise((res) => { this._readyResolve = res; });
      // index.js registers packs synchronously after this file; give the DOM a
      // tick, then inject the active pack's script if it isn't registered yet.
      const finish = () => this._readyResolve && this._readyResolve(this.active());
      const id = this.activeId();
      if (this._registry[id] || id === 'default') {
        finish();
      } else {
        const s = document.createElement('script');
        s.src = ASSET_BASE + 'packs/' + id + '.pack.js';
        s.onload = finish;
        s.onerror = () => { console.warn('pack script failed:', id); finish(); };
        document.head.appendChild(s);
      }
      return this._readyPromise;
    },

    mergePack, // exposed for reuse/tests
    DEFAULTS,
  };

  if (typeof window !== 'undefined') window.AuraPacks = AuraPacks;

  // Node/test export (no-op in the browser).
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { mergePack, DEFAULTS, AuraPacks };
  }
})();
