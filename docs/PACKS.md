# Aura Character Packs (DLC)

A **character pack** turns Aura into a different companion — new mood videos,
name, colors, greeting, voice, and personality — with **no code changes**. This
is the same content model the Steam Hatsune Miku desktop mascots sell as DLC.

A pack is just **assets + a tiny manifest**. Aura ships one built-in pack
(`default`, the Aura character). Extra packs drop into
`frontend/assets/packs/` and register themselves.

---

## 1. Folder layout

```
frontend/assets/
  videos/                     # the built-in "default" pack's mood clips
  packs/
    index.js                  # lists installed packs (edit this to add one)
    default.pack.js           # built-in Aura manifest
    miku/                     # ← a DLC pack
      miku.pack.js            #    its manifest
      videos/                 #    its mood clips
        idle.mp4  happy.mp4  thinking.mp4  ...
```

Each pack needs one clip per mood it wants to override. Moods:
`idle, listening, thinking, happy, excited, empathetic, alert, sleepy,
creative, focused`. Any mood you don't provide falls back to the default clip.

---

## 2. The manifest

A manifest is a small JS file (not JSON — Electron's `file://` origin blocks
`fetch` of local JSON, so packs register via a `<script>`). Example
`frontend/assets/packs/miku/miku.pack.js`:

```js
window.AuraPacks && window.AuraPacks.register({
  id: 'miku',                       // unique, folder-safe
  name: 'Hatsune Miku',             // shown on the companion
  videoDir: 'packs/miku/videos',    // relative to frontend/assets/
  greeting: 'Miku Miku~ ♪',

  // Optional — override only what you want; the rest inherits the default.
  moods:   { idle: 'idle_dance.mp4' },        // custom clip names in videoDir
  palette: { happy: { pri: '#39c5bb' } },     // recolor selected moods (teal)
  voice:   null,                              // TTS voice id (see TTS_PROVIDER)
  persona: null,                              // a SOUL.md-style persona string
});
```

Field reference:

| Field | Required | Meaning |
|-------|----------|---------|
| `id` | ✓ | Unique pack id (also the URL segment). |
| `name` | ✓ | Display name on the companion. |
| `videoDir` | ✓ | Folder under `assets/` holding the mood clips. |
| `moods` | — | Per-mood filename overrides (defaults to `<mood>.mp4`). |
| `palette` | — | Per-mood colors `{ pri, soft, glow }`; deep-merged. |
| `greeting` | — | First line spoken/shown when the pack activates. |
| `voice` | — | TTS voice id for this character. |
| `persona` | — | Personality text injected into the system prompt. |

---

## 3. Installing a pack

1. Drop the pack folder into `frontend/assets/packs/`.
2. Add it to `frontend/assets/packs/index.js`:

   ```js
   window.AuraPacks && window.AuraPacks.setIndex({
     active: 'default',
     installed: [
       { id: 'default', name: 'Aura' },
       { id: 'miku',    name: 'Hatsune Miku' },
     ],
   });
   ```

That's it — the loader injects the pack's manifest script on demand.

---

## 4. Switching character at runtime

The active pack is persisted in `localStorage` (`aura.activePack`) and can be
changed live. From the chat window (or any renderer with the IPC bridge):

```js
window.aura.toCompanion({ type: 'set_pack', id: 'miku' });
```

The companion re-applies the pack and reloads its mood videos immediately
(via the `aura-pack-changed` event). No restart needed.

---

## 5. Open-source avatar packs (VRM / Live2D)

Instead of hand-made mood clips, a pack can render a **free/open-source avatar
model**. Set `type` and point `model` at the file.

### VRM (3D) — implemented

VRM is the open VTuber/VRoid standard. Aura renders it with
[`@pixiv/three-vrm`](https://github.com/pixiv/three-vrm) (MIT) and maps Aura
moods → VRM expression presets, with idle motion, auto-blink, and a talking
mouth. Get free models from **VRoid Hub** / **VRoid Studio** (permissive
license) or make your own.

```js
window.AuraPacks && window.AuraPacks.register({
  id: 'aria',
  name: 'Aria',
  type: 'vrm',
  model: 'packs/aria/aria.vrm',     // local file under assets/, or an https URL
  greeting: 'hi, I\'m Aria!',
  // Optional: remap a mood to a different VRM preset
  expressions: { excited: 'surprised' },   // presets: happy/angry/sad/relaxed/surprised/neutral
});
```

Drop the `.vrm` in `assets/packs/aria/` and add `{ id:'aria', name:'Aria' }`
to `index.js`. The companion switches to 3D automatically (`body.vrm-mode`).
Reference architecture: `anjaydo/vroid-ai-companion` (Three.js VRM + Gemini +
lip-sync).

### Live2D (2D) — supported type, renderer pending

Set `type: 'live2d'` and `model: 'packs/<id>/<model>.model3.json'`. The renderer
would use [`pixi-live2d-display`](https://github.com/guansss/pixi-live2d-display)
(MIT); the free sample models **Shizuku** and **Haru** ship under Live2D's Free
Material License. (Manifest is accepted today; the Live2D draw path is the next
renderer to wire in — VRM is done.)

---

## 6. Shipping packs as *paid* DLC on Steam

Everything above is free/local. To sell packs as Steam DLC:

1. **Steamworks SDK** in Electron (`steamworks.js`/greenworks). On launch,
   check ownership per pack: `client.apps.isDlcInstalled(<dlcAppId>)`.
2. Gate each pack's `index.js` entry behind that check (only list packs the
   user owns / has installed).
3. **Steam Direct**: one-time $100 app fee, a store page, and Valve review.
4. Each DLC = a Steam **depot** with its own app id; its assets install into
   `assets/packs/<id>/`. Steam handles delivery + updates.

The pack **content system is done and needs no further engineering** — only the
Steamworks entitlement + store setup is custom work, and it's fully optional
(packs work perfectly as free drop-in folders without Steam).
