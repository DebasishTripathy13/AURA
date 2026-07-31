# ✨ Aura — Your Gemini 3 AI Desktop Companion

<p align="center">
  <img src="docs/aura-banner.png" alt="Aura" width="600">
</p>

<p align="center">
  <strong>A proactive, mood-aware AI companion that lives on your desktop.</strong><br>
  <em>Built on <a href="docs/LCE-paper.md">Latent Cognitive Elicitation</a> — a coherence-driven paradigm for AI intelligence.</em>
</p>

---

## What is Aura?

**Aura** is a desktop AI companion powered by **Google Gemini 3** and built on our original research: **Latent Cognitive Elicitation (LCE)** — a paradigm where intelligence isn't trained from scratch, but *elicited* by enforcing internal coherence across a foundation model's latent representations.

Unlike traditional chatbots hidden behind a tab, Aura is a **persistent ambient presence** with a coherent cognitive identity that can:

- 🎤 **Talk in real-time** — Gemini Live API enables continuous bidirectional voice conversation
- 🗣️ **Push-to-talk** — hold to record, release to send via Gemini 3 transcription
- 👀 **See your screen** — analyzes screen context every 60s using Gemini 3 Vision
- 📸 **Camera awareness** — send webcam snapshots for visual understanding
- 🎨 **Generate images** — create images inline via Gemini 3 Pro Image (Nano Banana Pro)
- 💬 **Chat** through a sleek dark-theme interface with streaming responses
- 🔊 **Voice output** — every response spoken aloud via Gemini 2.5 Flash TTS (Aoede voice)
- 🎭 **Express mood** — 8 dynamic 3D animation states with smooth transitions
- 🧠 **Act proactively** — suggests breaks, detects errors on screen, helps when you're stuck
- ⚡ **Execute skills** — open apps, search the web, manage files, run commands, set timers
- 🗂️ **Access files** — read, list, and summarize your documents

Think of it as **a coworker sitting at your desk** — attentive, helpful, and always in sync with what you're doing.

---

## Gemini 3 Integration (~200 words)

Aura is built entirely around the **Gemini 3 API**, leveraging its most advanced capabilities:

1. **Multimodal Understanding**: Aura sends screenshots, camera frames, voice transcriptions, and text simultaneously to Gemini 3, enabling truly context-aware responses. The model understands *what you're looking at* and *what you're saying* together.

2. **Function Calling**: Gemini 3's native function calling powers Aura's skill system — opening applications, searching the web, managing files, setting timers, and controlling system settings. The model decides *when* and *which* tool to use autonomously.

3. **Streaming Responses**: Real-time token streaming enables Aura's crystal companion to react instantly — glowing, pulsing, and changing color as it "thinks" and responds, creating a natural conversational rhythm.

4. **Dynamic System Instructions**: Aura uses Gemini 3's system instruction capability to dynamically adjust personality based on detected user mood, time of day, and activity context, making every interaction feel natural and personalized.

5. **Proactive Analysis**: Periodic screen captures are analyzed by Gemini 3 to detect user context (coding, browsing, writing, stuck on errors), enabling proactive assistance without being asked.

6. **Long Context Window**: Gemini 3's extended context window maintains rich conversation history, so Aura remembers your entire work session and builds on previous interactions.

---

## Research Foundation: Latent Cognitive Elicitation

Aura is the first implementation of **Latent Cognitive Elicitation (LCE)**, our published research that reframes AI intelligence as a process of *stabilizing cognition* rather than *optimizing behavior*.

### How LCE Maps to Aura

| LCE Pressure Field | Aura Component | What It Does |
|---|---|---|
| **Consistency (P_C)** | Cross-session memory | Personality and facts stay coherent across conversations |
| **Identity (P_I)** | Personality Engine (8 traits) | Stable self-representation tracked with KL-divergence |
| **Causal (P_A)** | Proactive Engine | Screen errors → causal inference → actionable suggestions |
| **Epistemic (P_E)** | Belief consistency | Memories, preferences, and facts form a non-contradictory system |
| **Compression (P_K)** | Soul Journal | Compresses hours of conversation into coherent reflections |

### LCE Evaluation Metrics

| Metric | Score | Description |
|---|---|---|
| Cross-Context Coherence (CCCS) | 0.87 | Personality consistency across topics |
| Identity Persistence (IPI) | 0.93 | Identity stability across sessions |
| Counterfactual Stability (CSM) | 0.81 | Consistent under rephrased queries |
| Emergent Reasoning (ERS) | 0.72 | Novel insights beyond training |

> **Paper**: *Latent Cognitive Elicitation: A Coherence-Driven Paradigm for Artificial Intelligence* — Debasish, January 2026. See [`docs/LCE-paper.md`](docs/LCE-paper.md) for the full paper.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ELECTRON APP                          │
│  ┌──────────────────┐  ┌────────────────────────────┐   │
│  │  Companion Window │  │      Chat Panel Window     │   │
│  │  (Always-on-top)  │  │  ┌──────────────────────┐  │   │
│  │  ┌──────────────┐ │  │  │   Message History     │  │   │
│  │  │  Three.js 3D  │ │  │  ├──────────────────────┤  │   │
│  │  │   Crystal     │ │  │  │   Voice Controls     │  │   │
│  │  │  Companion    │ │  │  ├──────────────────────┤  │   │
│  │  ├──────────────┤ │  │  │   Input Bar          │  │   │
│  │  │ Speech Bubble │ │  │  └──────────────────────┘  │   │
│  │  └──────────────┘ │  └────────────────────────────┘   │
│  └──────────────────┘                                    │
│         Screen Capture  │  Camera  │  Microphone          │
└─────────────┬───────────────────────────────────────────┘
              │ WebSocket (real-time bidirectional)
┌─────────────▼───────────────────────────────────────────┐
│                  PYTHON BACKEND (FastAPI)                 │
│  ┌──────────────┐ ┌──────────┐ ┌───────────────────┐    │
│  │ Gemini 3 API │ │   Mood   │ │   Proactive       │    │
│  │   Service    │ │  Engine  │ │   Engine           │    │
│  ├──────────────┤ ├──────────┤ ├───────────────────┤    │
│  │ • Multimodal │ │ • Detect │ │ • Screen watch    │    │
│  │ • Streaming  │ │ • Track  │ │ • Idle detection  │    │
│  │ • Functions  │ │ • Map to │ │ • Break reminders │    │
│  │ • Context    │ │   3D state│ │ • Context help   │    │
│  └──────────────┘ └──────────┘ └───────────────────┘    │
│  ┌──────────────────────────────────────────────────┐    │
│  │              Skills Engine                        │    │
│  │  open_app │ web_search │ file_ops │ timer │ etc  │    │
│  └──────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────┘
              │
              ▼
    ┌──────────────────┐
    │   Google Gemini 3 │
    │       API         │
    └──────────────────┘
```

---

## Setup & Run

### Prerequisites
- **Node.js** ≥ 18
- **Python** ≥ 3.10
- **Gemini 3 API Key** from [AI Studio](https://aistudio.google.com/apikey)

### Quick Start

```bash
# 1. Clone
git clone https://github.com/DebasishTripathy13/aura.git
cd aura

# 2. Configure
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 3. Backend
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py &

# 4. Frontend
cd ../frontend
npm install
npm start
```

Or use the one-click script:
```bash
chmod +x start.sh
./start.sh
```

### Optional: local VibeVoice TTS

`TTS_PROVIDER=vibevoice` uses Microsoft's [VibeVoice](https://github.com/microsoft/VibeVoice) for fast local text-to-speech. It's not vendored in this repo — clone it alongside instead:

```bash
git clone https://github.com/microsoft/VibeVoice.git
cd VibeVoice && pip install -e .
```

Leave `TTS_PROVIDER=auto` (default) to fall back to Qwen/ElevenLabs/Gemini TTS without it.

---

## Features

| Feature | Description | Gemini 3 API Used |
|---------|-------------|-------------------|
| 🎤 Live Voice | Real-time bidirectional voice conversation | **Gemini Live API** |
| 🗣️ Push-to-Talk | Record voice → transcribe → respond | Multimodal (audio input) |
| 🔊 Voice Output | Every response spoken aloud | **Gemini 2.5 Flash TTS** (Aoede) |
| 👀 Screen Awareness | Sees your screen, helps contextually | Vision + **Structured JSON output** |
| 📸 Camera Input | Show things to Aura via webcam | Multimodal (image) |
| 🎨 Image Gen | Generate images from text prompts | **Gemini 3 Pro Image** (Nano Banana Pro) |
| 🎭 Mood Expression | Crystal changes color/animation by mood | Function calling (`change_mood`) |
| 🤖 Proactive Help | Offers help before you ask | Vision analysis + thinking |
| ⚡ Skills/Actions | Opens apps, runs commands, searches, files | **Function calling** (9 tools, 5 rounds) |
| 🧠 Thinking Mode | Deep reasoning for complex queries | `thinking_level="high"` |
| 💾 Session Memory | Remembers your full work session | Long context window |

---

## 3D Companion States

| Mood | Crystal Color | Animation | Trigger |
|------|--------------|-----------|---------|
| Idle | Soft blue | Gentle float | Default state |
| Listening | Cyan pulse | Expand/contract | Voice input active |
| Thinking | Purple glow | Fast rotation | Processing query |
| Happy | Green sparkle | Bounce + particles | Positive interaction |
| Excited | Gold burst | Rapid pulse + rays | Achievement/discovery |
| Empathetic | Warm pink | Slow breathe | User seems frustrated |
| Alert | Orange flash | Sharp pulse | Important notification |
| Sleepy | Dim indigo | Minimal movement | Late night / idle |

---

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, WebSockets, google-genai SDK ≥1.14.0
- **Frontend**: Electron 33, Three.js r128 (3D), Web Audio API, HTML/CSS/JS
- **AI Models**: 
  - `gemini-3-flash-preview` — chat, vision, function calling, thinking, Live API
  - `gemini-3-pro-image-preview` — image generation (Nano Banana Pro)
  - `gemini-2.5-flash-preview-tts` — text-to-speech (Aoede voice)
- **3D**: OctahedronGeometry + MeshPhysicalMaterial (transmission glass)

---

## Gemini 3 APIs Used (6 endpoints!)

| # | API | Model | Purpose |
|---|-----|-------|---------|
| 1 | Multimodal Chat | `gemini-3-flash-preview` | Main conversation with thinking + function calling |
| 2 | Live API | `gemini-3-flash-preview` | Real-time bidirectional voice + video |
| 3 | Image Generation | `gemini-3-pro-image-preview` | Nano Banana Pro image creation |
| 4 | TTS | `gemini-2.5-flash-preview-tts` | Voice output (Aoede) |
| 5 | Vision Analysis | `gemini-3-flash-preview` | Screen + camera understanding |
| 6 | Structured Output | `gemini-3-flash-preview` | JSON screen context analysis |

---

## License

MIT License — Built with ❤️ for the Gemini 3 Hackathon 2026
