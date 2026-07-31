"""
Aura — Gemini 3 Desktop Companion
Main backend entry point: FastAPI + WebSocket server.
"""

import asyncio
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from gemini_service import GeminiService
from hermes_brain import HermesBrain
from lce_engine import LCEEngine
from live_session import GeminiLiveSession
from memory_db import MemoryDB
from mood_engine import MoodEngine
from ollama_vision import OllamaVision
from personality import PersonalityEngine
from proactive_engine import ProactiveEngine
from self_improve import SelfImprovementEngine
from providers import get_provider_config, NvidiaProvider, MistralNvidiaProvider, NVIDIA_MODELS, NVIDIA_REQUESTS_MODELS
from qwen_tts_engine import QwenTTSEngine
from vibevoice_tts_engine import VibeVoiceTTSEngine
from skills import SkillsEngine
from tts_providers import TTSManager
from voice_engine import VoiceEngine

try:
    import whisper_asr
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    log = logging.getLogger("aura")

try:
    import vibevoice_asr
    VIBEVOICE_ASR_AVAILABLE = vibevoice_asr.is_available()
except ImportError:
    VIBEVOICE_ASR_AVAILABLE = False

# ── Load environment ──────────────────────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_KEY = os.getenv("GEMINI_API_KEY", "")
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8765"))
COMPANION_NAME = os.getenv("COMPANION_NAME", "Aura")
AURA_DATA_DIR = Path(os.getenv("AURA_DATA_DIR", Path.home() / ".aura"))
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")  # optional auth for /webhook

if not API_KEY or API_KEY == "your_gemini_api_key_here":
    print("⚠️  Set GEMINI_API_KEY in .env — exiting.")
    sys.exit(1)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("aura")

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(title="Aura Backend", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared state ──────────────────────────────────────────────────────────────
tts_engine = QwenTTSEngine()  # mood-aware expressive TTS
ollama_vision = OllamaVision()
gemini = GeminiService(api_key=API_KEY, companion_name=COMPANION_NAME, tts_engine=tts_engine, ollama_vision=ollama_vision)
tts_manager = TTSManager(qwen_engine=tts_engine, gemini_service=gemini)
mood_engine = MoodEngine()
skills_engine = SkillsEngine()
personality = PersonalityEngine(companion_name=COMPANION_NAME)
voice_engine = VoiceEngine(gemini_service=gemini)
proactive_engine = ProactiveEngine(gemini_service=gemini, mood_engine=mood_engine)
lce_engine = LCEEngine()
memory_db = MemoryDB(data_dir=AURA_DATA_DIR)
# Hermes Agent as an alternate agentic "head" — brings its own tool loop,
# skills, toolsets, memory-graph and provider routing. Aura keeps the face,
# voice, mood, LCE and memory layers on top of whatever Hermes returns.
hermes_brain = HermesBrain(companion_name=COMPANION_NAME)
connected_clients: list[WebSocket] = []
live_session: GeminiLiveSession | None = None
live_task: asyncio.Task | None = None

# ── Multi-model state ─────────────────────────────────────────────────────────
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
nvidia_provider = NvidiaProvider(api_key=NVIDIA_API_KEY, model="deepseek-ai/deepseek-v3.2")
mistral_provider = MistralNvidiaProvider(api_key=NVIDIA_API_KEY, model="mistralai/mistral-large-3-675b-instruct-2512")
active_model: str = "gemini"   # "gemini" | any NVIDIA model id
active_asr: str = os.getenv("ASR_ENGINE", "whisper")  # "whisper" | "vibevoice"
# Simple conversation history for non-Gemini providers (list of {role, content})
nvidia_history: list[dict] = []

# Camera awareness state
last_camera_frame: str | None = None


def _load_soul_and_agents_context() -> str:
    """
    Load SOUL.md and AGENTS.md context files — OpenClaw-inspired structured personality injection.

    Checks (in order):
      1. ~/.aura/SOUL.md        — personal soul/persona overrides
      2. ./SOUL.md              — project-level soul
      3. ./AGENTS.md            — project-specific agent instructions (current working dir)
      4. AURA_DATA_DIR/AGENTS.md
    """
    context_parts = []

    soul_paths = [
        AURA_DATA_DIR / "SOUL.md",
        Path.cwd() / "SOUL.md",
    ]
    for soul_path in soul_paths:
        if soul_path.exists():
            try:
                content = soul_path.read_text(encoding="utf-8").strip()
                if content:
                    context_parts.append(f"\n\n== SOUL OVERRIDE ({soul_path.name}) ==\n{content}")
                    log.info("Loaded SOUL.md from %s (%d chars)", soul_path, len(content))
                    break
            except Exception as e:
                log.warning("Failed to read %s: %s", soul_path, e)

    agents_paths = [
        Path.cwd() / "AGENTS.md",
        AURA_DATA_DIR / "AGENTS.md",
    ]
    for agents_path in agents_paths:
        if agents_path.exists():
            try:
                content = agents_path.read_text(encoding="utf-8").strip()
                if content:
                    context_parts.append(f"\n\n== PROJECT CONTEXT ({agents_path.name}) ==\n{content}")
                    log.info("Loaded AGENTS.md from %s (%d chars)", agents_path, len(content))
                    break
            except Exception as e:
                log.warning("Failed to read %s: %s", agents_path, e)

    return "".join(context_parts)


# ── Helpers ───────────────────────────────────────────────────────────────────
async def broadcast(msg: dict):
    """Send a JSON message to every connected WebSocket client."""
    payload = json.dumps(msg)
    stale = []
    for ws in list(connected_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            stale.append(ws)
    for ws in stale:
        if ws in connected_clients:
            connected_clients.remove(ws)
            log.debug("Removed stale WebSocket client (%d remaining)", len(connected_clients))


async def _repair_skill(skill: dict, error: str) -> str | None:
    """LLM repair function for the self-improvement engine: diagnose a failing
    custom skill and return a corrected shell/python implementation (only)."""
    stype = skill.get("type", "shell")
    impl = skill.get("command") or skill.get("code", "")
    prompt = (
        f"A custom '{stype}' skill named '{skill.get('name')}' keeps failing.\n"
        f"Description: {skill.get('description','')}\n"
        f"Current implementation:\n{impl}\n\n"
        f"Most recent error:\n{error}\n\n"
        f"Return ONLY the corrected {stype} implementation — no markdown fences, "
        f"no explanation. If it cannot be safely fixed, return the single word NOFIX."
    )
    try:
        from google.genai import types
        loop = asyncio.get_event_loop()

        def _call():
            resp = gemini.client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            return (resp.text or "").strip()

        out = await loop.run_in_executor(None, _call)
        out = out.strip().strip("`")
        if out.lower().startswith(("shell", "python", "bash")):
            out = out.split("\n", 1)[-1].strip()
        return None if (not out or "NOFIX" in out) else out
    except Exception as e:
        log.warning("skill repair LLM call failed: %s", e)
        return None


# Autonomous self-healing / self-learning loop (Phase 3). Observes every skill
# outcome; heals failing custom skills, learns recurring commands, and feeds
# success rates back into SYNAPSE skill ranking.
self_improve = SelfImprovementEngine(
    data_dir=AURA_DATA_DIR,
    skills_engine=skills_engine,
    repair_fn=_repair_skill,
    broadcast=broadcast,
    memory_db=memory_db,
)
# Feed learned reliability back into SYNAPSE ranking (Phase 2 ↔ Phase 3 loop).
if gemini.skill_resolver is not None:
    gemini.skill_resolver.set_success_rate_fn(self_improve.success_rate)


def sync_personality_to_gemini():
    """Push personality context, LCE coherence context, soul/agent files, and tools to Gemini."""
    personality_ctx = personality.get_personality_context()
    lce_ctx = lce_engine.get_coherence_context_for_prompt()
    soul_ctx = _load_soul_and_agents_context()
    gemini.update_personality_context(personality_ctx + lce_ctx + soul_ctx)
    # Built-in new tools + custom user-created skills
    extra_tools = (
        skills_engine.get_builtin_extra_declarations()
        + skills_engine.get_custom_skill_declarations()
    )
    gemini.update_extra_tools(extra_tools)


async def handle_chat_pipeline(text: str, images: list[str] | None = None, source: str = "chat"):
    """Shared chat pipeline — used for text, voice, and wake-word activations."""
    mood_engine.update_from_text(text)
    await broadcast({"type": "mood", "mood": mood_engine.current_mood})
    await broadcast({"type": "status", "status": "thinking"})

    # Freshen personality context before each chat
    sync_personality_to_gemini()

    full_reply = ""
    tool_results = []

    async def execute_tool(name, args):
        """Execute a skill and broadcast the result."""
        result = await skills_engine.execute(name, args)
        tool_results.append({"name": name, "result": result})

        # ── Self-improvement loop: observe outcome, heal/learn if warranted ──
        try:
            action = self_improve.record(name, args, result)
            if action and action["type"] == "heal":
                await self_improve.heal(action["skill"], action["error"])
            elif action and action["type"] == "promote":
                await self_improve.promote(action["shape"], action["example"], action["count"])
        except Exception as e:
            log.debug("self-improve hook error: %s", e)

        # Broadcast the tool result to the frontend
        broadcast_msg = {
            "type": "skill",
            "name": name,
            "args": args,
            "result": {k: v for k, v in result.items() if k != "image_b64"},  # Don't send huge b64 to frontend via broadcast
        }
        await broadcast(broadcast_msg)

        # ── Special handling per tool ──

        # Screenshot / Camera: broadcast the image to frontend for display
        if name in ("take_screenshot", "capture_camera") and result.get("image_b64"):
            await broadcast({
                "type": "vision_capture",
                "tool": name,
                "image": result["image_b64"],
                "message": result.get("message", ""),
            })

        # Image generation
        if name == "generate_image":
            prompt = args.get("prompt", "")
            image_b64 = await gemini.generate_image(prompt)
            if image_b64:
                await broadcast({
                    "type": "image_generated",
                    "image": image_b64,
                    "prompt": prompt,
                })
                result["image_generated"] = True

        # Mood change
        if name == "change_mood":
            mood_engine.set_mood(args.get("mood", "idle"))
            await broadcast({"type": "mood", "mood": mood_engine.current_mood})

        # Remember fact — write to BOTH personality engine (journal/context) AND memory_db (searchable FTS)
        if name == "remember_fact":
            fact = args.get("fact", "")
            category = args.get("category", "general")
            if fact:
                personality.remember(fact, category)
                memory_db.add_fact(fact, category=category, source="auto")

        # Learn preference
        if name == "learn_preference":
            key = args.get("key", "")
            value = args.get("value", "")
            if key and value:
                personality.learn_preference(key, value)

        # File write/edit — notify frontend
        if name in ("write_file", "edit_file") and result.get("status") == "ok":
            await broadcast({
                "type": "file_changed",
                "tool": name,
                "file_path": args.get("file_path", ""),
                "message": result.get("message", ""),
            })

        # Command execution — broadcast output
        if name == "run_command" and result.get("status") == "ok":
            await broadcast({
                "type": "command_output",
                "command": args.get("command", ""),
                "stdout": result.get("stdout", "")[:2000],
                "returncode": result.get("returncode"),
            })

        return result

    if active_model == "gemini":
        async for chunk in gemini.chat_stream(text, images=images, tool_executor=execute_tool):
            if chunk["kind"] == "text":
                full_reply = chunk["data"]
                await broadcast({"type": "stream", "text": full_reply})
            elif chunk["kind"] == "done":
                break
    elif active_model == "hermes":
        # Hermes Agent runs its OWN tool loop, so we don't pass execute_tool —
        # it handles files/shell/web/etc. internally and returns the final reply.
        async for chunk in hermes_brain.chat_stream(text, images=images):
            if chunk["kind"] == "text":
                full_reply = chunk["data"]
                await broadcast({"type": "stream", "text": full_reply})
            elif chunk["kind"] == "done":
                break
    else:
        # NVIDIA NIM path — use Gemini as the tool-execution layer.
        # Strategy: NVIDIA generates the reply; if it contains actionable tasks
        # (file creation, commands, etc.) we forward those to Gemini tool_executor.
        # For pure agentic tasks (write_file, run_command) we always fall back to
        # Gemini so tools actually execute — NVIDIA just provides the reasoning.
        AGENTIC_KEYWORDS = (
            "write_file", "run_command", "edit_file", "read_file",
            "create", "mkdir", "folder", "directory", "file", "execute",
            "install", "generate", "build", "make", "script",
        )
        needs_tools = any(kw in text.lower() for kw in AGENTIC_KEYWORDS)

        if needs_tools:
            # Route through Gemini so tools actually fire, but prepend a note
            # telling Gemini which model the user chose for context.
            augmented = (
                f"[User is using {active_model.split('/')[-1]} as their AI — "
                f"execute the following request using your tools]\n\n{text}"
            )
            async for chunk in gemini.chat_stream(augmented, images=images, tool_executor=execute_tool):
                if chunk["kind"] == "text":
                    full_reply = chunk["data"]
                    await broadcast({"type": "stream", "text": full_reply})
                elif chunk["kind"] == "done":
                    break
        else:
            nvidia_history.append({"role": "user", "content": text})
            system_ctx = personality.get_personality_context() + lce_engine.get_coherence_context_for_prompt()

            if active_model in NVIDIA_REQUESTS_MODELS:
                result = await mistral_provider.chat(nvidia_history, system=system_ctx)
            else:
                result = await nvidia_provider.chat(nvidia_history, system=system_ctx)

            full_reply = result.get("text", "")
            if result.get("thinking"):
                await broadcast({"type": "thinking", "text": result["thinking"]})
            nvidia_history.append({"role": "assistant", "content": full_reply})
            if len(nvidia_history) > 200:
                nvidia_history[:] = nvidia_history[-200:]
            await broadcast({"type": "stream", "text": full_reply})

    response_mood = mood_engine.detect_mood(full_reply)
    mood_engine.set_mood(response_mood)

    await broadcast({
        "type": "response",
        "text": full_reply,
        "mood": response_mood,
        "tools": tool_results,
        "source": source,
    })

    # Track interaction in personality (update relationship, affection, etc.)
    personality.on_interaction(text, full_reply)

    # ── Run LCE + TTS concurrently for speed ──
    async def _run_lce():
        """LCE processing (runs in parallel with TTS)."""
        try:
            lce_result = lce_engine.process_interaction(
                user_text=text,
                response_text=full_reply,
                mood=response_mood,
                traits=personality.traits,
                memories=personality.memories,
                inner_state=personality.inner_state,
                tool_results=tool_results,
            )
            await broadcast({
                "type": "lce_status",
                "coherence": lce_result.get("coherence", {}),
                "phase": lce_result.get("phase", {}),
                "metrics": lce_result.get("metrics"),
            })
            if lce_result.get("coherence", {}).get("is_coherent"):
                log.info("🧠 LCE: Cognitive coherence achieved (C=%.3f)",
                         lce_result["coherence"]["coherence_level"])
        except Exception as e:
            log.warning("LCE processing failed: %s", e)

    async def _run_tts():
        """TTS via TTSManager — Qwen3 → ElevenLabs → Gemini fallback chain."""
        try:
            tts_data = await tts_manager.synthesize(full_reply, mood=response_mood)
            if tts_data:
                await broadcast({
                    "type": "tts",
                    "audio": base64.b64encode(tts_data).decode("utf-8"),
                })
        except Exception as e:
            log.warning("TTS failed: %s", e)

    async def _run_memory():
        """Persist exchange to SQLite memory DB (enables cross-session FTS search)."""
        try:
            memory_db.add_exchange(text, full_reply, mood=response_mood)
        except Exception as e:
            log.warning("Memory DB write failed: %s", e)

    # Fire all three concurrently — TTS + LCE + memory write
    await asyncio.gather(_run_lce(), _run_tts(), _run_memory())


# ── WebSocket endpoint ────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global live_session, live_task, last_camera_frame

    await ws.accept()
    connected_clients.append(ws)
    log.info("Client connected (%d total)", len(connected_clients))

    try:
        global active_model, active_asr
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "")

            # ── Chat message (text) ──────────────────────────────────────────
            if msg_type == "chat":
                text = msg.get("text", "")
                images = msg.get("images", [])
                log.info("Chat: %s", text[:80])
                await handle_chat_pipeline(text, images=images, source="chat")

            # ── Voice transcription (push-to-talk) ───────────────────────────
            elif msg_type == "voice":
                audio_b64 = msg.get("audio", "")
                mime = msg.get("mime", "audio/webm")
                log.info("Voice input received (%d bytes b64)", len(audio_b64))
                await broadcast({"type": "status", "status": "listening"})
                if active_asr == "vibevoice" and VIBEVOICE_ASR_AVAILABLE:
                    transcript = await vibevoice_asr.transcribe(audio_b64, mime_type=mime)
                elif WHISPER_AVAILABLE:
                    transcript = await whisper_asr.transcribe(audio_b64, mime_type=mime)
                else:
                    transcript = await gemini.transcribe_audio(audio_b64)
                if transcript:
                    log.info("Voice transcribed: %s", transcript[:80])
                    await broadcast({"type": "transcript", "text": transcript})
                    # Route through chat pipeline so tool invocation works
                    await handle_chat_pipeline(transcript, source="voice")

            # ── Passive audio (always-on mic) ────────────────────────────────
            elif msg_type == "passive_audio":
                audio_b64 = msg.get("audio", "")
                result = await voice_engine.process_passive_audio(audio_b64)
                if result:
                    # Wake word detected!
                    log.info("🎤 Wake word activated: %s", result.get("text", "(empty)")[:80])
                    await broadcast({
                        "type": "wake_detected",
                        "transcript": result.get("transcript", ""),
                    })

                    command_text = result.get("text", "")
                    if command_text:
                        # Voice-ID check — advisory only, never hard-blocks
                        if voice_engine.is_enrolled:
                            is_owner = await voice_engine.verify_speaker(audio_b64)
                            if not is_owner:
                                log.info("Speaker verification: NO_MATCH (advisory — continuing anyway)")

                        await broadcast({"type": "transcript", "text": f"🎤 {command_text}"})
                        mood_engine.set_mood("listening")
                        await broadcast({"type": "mood", "mood": "listening"})
                        await handle_chat_pipeline(command_text, source="wake")
                    else:
                        # Just said "Aura" — acknowledge with text + TTS
                        ack_text = "hey! what's up? ✨"
                        await broadcast({
                            "type": "response",
                            "text": ack_text,
                            "mood": "listening",
                            "tools": [],
                            "source": "wake",
                        })
                        mood_engine.set_mood("listening")
                        await broadcast({"type": "mood", "mood": "listening"})
                        # Speak the acknowledgment
                        tts_data = await tts_manager.synthesize(ack_text, mood="listening")
                        if tts_data:
                            await broadcast({
                                "type": "tts",
                                "audio": base64.b64encode(tts_data).decode("utf-8"),
                            })

            # ── Voice enrollment ─────────────────────────────────────────────
            elif msg_type == "voice_enroll":
                audio_b64 = msg.get("audio", "")
                log.info("Voice enrollment sample received")
                result = await voice_engine.enroll_voice(audio_b64)
                await broadcast({
                    "type": "voice_enrolled",
                    "success": result.get("status") == "ok",
                    "description": result.get("description", ""),
                })
                if result.get("status") == "ok":
                    await broadcast({
                        "type": "response",
                        "text": "got it — I've learned your voice! Now I'll only respond to you when other people are around 🔒",
                        "mood": "happy",
                        "tools": [],
                        "source": "system",
                    })

            # ── Screen capture (explicit, on-demand only) ─────────────────────
            elif msg_type == "screen":
                image_b64 = msg.get("image", "")
                log.info("Screen capture received (stored, no auto-analysis)")
                # Just store for tool use — no automatic analysis
                last_camera_frame = image_b64

            # ── Camera frame (stored for tools, no auto-analysis) ────────
            elif msg_type == "camera_frame":
                last_camera_frame = msg.get("image", "")

            # ── Camera (explicit snap from UI) ───────────────────────────────
            elif msg_type == "camera":
                image_b64 = msg.get("image", "")
                log.info("Camera snap received")
                if live_session and live_session.is_active:
                    img_bytes = base64.b64decode(image_b64)
                    await live_session.send_video_frame(img_bytes)
                else:
                    # Use local Ollama VLM for camera snap analysis (no API cost)
                    analysis = await ollama_vision.analyze_image(
                        image_b64,
                        "Briefly describe what you see from the user's camera. Be helpful and conversational.",
                    )
                    # Fall back to Gemini API if Ollama unavailable
                    if not analysis:
                        analysis = await gemini.analyze_image(
                            image_b64,
                            "Briefly describe what you see from the user's camera. Be helpful and conversational.",
                        )
                    if analysis:
                        await broadcast({"type": "camera_analysis", "text": analysis})

            # ── Mood override ────────────────────────────────────────────────
            elif msg_type == "set_mood":
                mood_engine.set_mood(msg.get("mood", "idle"))
                await broadcast({"type": "mood", "mood": mood_engine.current_mood})

            # ── Generate image (explicit request from UI) ────────────────────
            elif msg_type == "generate_image":
                prompt = msg.get("prompt", "")
                log.info("Image gen request: %s", prompt[:80])
                await broadcast({"type": "status", "status": "thinking"})
                image_b64 = await gemini.generate_image(prompt)
                if image_b64:
                    await broadcast({
                        "type": "image_generated",
                        "image": image_b64,
                        "prompt": prompt,
                    })
                else:
                    await broadcast({
                        "type": "response",
                        "text": "Sorry, I couldn't generate that image. Try a different description!",
                        "mood": "empathetic",
                        "tools": [],
                    })

            # ── Live API: start real-time voice session ──────────────────────
            elif msg_type == "live_start":
                log.info("Starting Gemini Live session")
                if live_session and live_session.is_active:
                    await live_session.stop()

                live_session = GeminiLiveSession(api_key=API_KEY, companion_name=COMPANION_NAME)

                async def on_live_audio(audio_bytes):
                    await broadcast({
                        "type": "live_audio",
                        "audio": base64.b64encode(audio_bytes).decode("utf-8"),
                    })

                async def on_live_text(text):
                    if text == "[turn_complete]":
                        await broadcast({"type": "live_turn_complete"})
                    else:
                        await broadcast({"type": "live_text", "text": text})

                async def on_live_interrupted():
                    await broadcast({"type": "live_interrupted"})

                live_task = asyncio.create_task(
                    live_session.start(on_live_audio, on_live_text, on_live_interrupted)
                )
                await broadcast({"type": "live_started"})
                mood_engine.set_mood("listening")
                await broadcast({"type": "mood", "mood": "listening"})

            # ── Live API: send audio chunk ───────────────────────────────────
            elif msg_type == "live_audio":
                if live_session and live_session.is_active:
                    audio_bytes = base64.b64decode(msg.get("audio", ""))
                    await live_session.send_audio(audio_bytes)

            # ── Live API: stop session ───────────────────────────────────────
            elif msg_type == "live_stop":
                log.info("Stopping Gemini Live session")
                if live_session:
                    await live_session.stop()
                    live_session = None
                await broadcast({"type": "live_stopped"})
                mood_engine.set_mood("idle")
                await broadcast({"type": "mood", "mood": "idle"})

            # ── Model selection ──────────────────────────────────────────────
            elif msg_type == "set_model":
                model_id = msg.get("model", "gemini")
                if model_id == "gemini":
                    active_model = "gemini"
                    log.info("Switched to Gemini provider")
                elif model_id == "hermes":
                    active_model = "hermes"
                    log.info("Switched to Hermes Agent brain (%s)", hermes_brain.model or "hermes default")
                else:
                    if model_id in NVIDIA_REQUESTS_MODELS:
                        mistral_provider.set_model(model_id)
                    else:
                        nvidia_provider.set_model(model_id)
                    active_model = model_id
                    nvidia_history.clear()  # fresh context on model switch
                    log.info("Switched to NVIDIA NIM model: %s", model_id)
                if active_model == "hermes":
                    model_label = "Hermes Agent"
                elif active_model == "gemini":
                    model_label = "Gemini 3 Flash"
                else:
                    model_label = next((m["label"] for m in NVIDIA_MODELS if m["id"] == active_model), active_model)
                await broadcast({
                    "type": "model_changed",
                    "model": active_model,
                    "label": model_label,
                })

            # ── ASR engine selection ─────────────────────────────────────────
            elif msg_type == "set_asr":
                engine = msg.get("engine", "whisper")
                if engine == "vibevoice" and not VIBEVOICE_ASR_AVAILABLE:
                    await broadcast({"type": "asr_changed", "engine": "whisper", "error": "VibeVoice ASR not available"})
                else:
                    active_asr = engine
                    log.info("ASR engine switched to: %s", active_asr)
                    await broadcast({"type": "asr_changed", "engine": active_asr})

    except WebSocketDisconnect:
        log.info("Client disconnected")
    except RuntimeError as e:
        # Starlette raises RuntimeError when WebSocket disconnects mid-operation
        if "not connected" in str(e).lower() or "accept" in str(e).lower():
            log.info("Client disconnected (WebSocket closed)")
        else:
            log.exception("WebSocket error: %s", e)
    except Exception as e:
        log.exception("WebSocket error: %s", e)
    finally:
        if ws in connected_clients:
            connected_clients.remove(ws)


# ── REST health check ────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    provider_cfg = get_provider_config()
    return {
        "status": "ok",
        "version": "3.0.0",
        "companion": COMPANION_NAME,
        "mood": mood_engine.current_mood,
        "connected_clients": len(connected_clients),
        "voice_enrolled": voice_engine.is_enrolled,
        "personality_familiarity": personality.relationship["familiarity"],
        "custom_skills": len(skills_engine.custom_skills),
        "lce": lce_engine.get_status(),
        "synapse": (gemini.skill_resolver.get_status() if gemini.skill_resolver else {"enabled": False}),
        "self_improve": self_improve.get_status(),
        "tts": tts_manager.get_status(),
        "ai_provider": provider_cfg["provider"],
        "ai_model": provider_cfg["model"],
        "active_model": active_model,
        "hermes": hermes_brain.get_status(),
        "available_models": [
            {"id": "gemini", "label": "Gemini 3 Flash"},
            *([{"id": "hermes", "label": "Hermes Agent"}] if hermes_brain.is_available else []),
            *[{"id": m["id"], "label": m["label"]} for m in NVIDIA_MODELS],
        ],
        "asr_engine": active_asr,
        "asr_engines": [
            {"id": "whisper", "label": "Whisper", "available": WHISPER_AVAILABLE},
            {"id": "vibevoice", "label": "VibeVoice ASR", "available": VIBEVOICE_ASR_AVAILABLE},
        ],
    }


@app.get("/lce")
async def lce_status():
    """Detailed LCE (Latent Cognitive Elicitation) engine status."""
    return lce_engine.get_status()


@app.get("/memories/search")
async def search_memories_api(q: str, limit: int = 10, search_type: str = "all"):
    """REST endpoint for searching conversation history and facts."""
    results = {}
    if search_type in ("all", "conversations"):
        results["conversations"] = memory_db.search_conversations(q, limit=limit)
    if search_type in ("all", "facts"):
        results["facts"] = memory_db.search_facts(q, limit=limit)
    return {"query": q, "results": results}


@app.get("/memories/recent")
async def recent_memories(n: int = 20):
    """Return recent conversation exchanges and facts."""
    return {
        "exchanges": memory_db.get_recent(n),
        "facts": memory_db.get_recent_facts(n),
    }


# ── Webhook endpoint (OpenClaw-inspired external triggers) ───────────────────
@app.post("/webhook")
async def webhook(request: Request):
    """
    External trigger endpoint — lets any service send messages to Aura.
    POST JSON: {"text": "...", "source": "github|zapier|custom", "secret": "..."}

    If WEBHOOK_SECRET is set in .env, requests must include the matching secret.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)

    # Auth check
    if WEBHOOK_SECRET and body.get("secret") != WEBHOOK_SECRET:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    text = body.get("text", "").strip()
    source = body.get("source", "webhook")

    if not text:
        return JSONResponse({"error": "text is required"}, status_code=400)

    log.info("Webhook trigger from '%s': %s", source, text[:80])

    # Fire the chat pipeline as a background task so the HTTP response returns immediately
    asyncio.create_task(handle_chat_pipeline(text, source=source))

    return JSONResponse({
        "status": "accepted",
        "message": f"Aura is processing: {text[:100]}",
        "source": source,
    })


# ── Startup ──────────────────────────────────────────────────────────────────
async def _journal_loop():
    """Background task: update soul journal periodically."""
    while True:
        await asyncio.sleep(1800)  # every 30 minutes
        try:
            personality.write_journal()
            log.info("Journal auto-updated")
        except Exception as e:
            log.warning("Journal update failed: %s", e)


async def _preload_tts():
    """Background task: pre-load Qwen3-TTS model so first TTS call is fast."""
    await asyncio.sleep(5)  # Let startup finish first
    try:
        success = await tts_engine.ensure_loaded()
        if success:
            log.info("🔮 Qwen3-TTS pre-loaded — local GPU TTS ready")
        else:
            log.info("🌐 Qwen3-TTS unavailable — using Gemini TTS (API)")
    except Exception as e:
        log.warning("Qwen3-TTS preload failed: %s — using Gemini TTS fallback", e)


@app.on_event("startup")
async def on_startup():
    log.info("🌟 Aura backend v3.0 starting on %s:%d", BACKEND_HOST, BACKEND_PORT)

    # One-time migration: JSON history → SQLite FTS5 memory DB
    history_json = AURA_DATA_DIR / "conversation_history.json"
    facts_json = AURA_DATA_DIR / "memory.json"
    if history_json.exists() or facts_json.exists():
        memory_db.import_from_json(history_json, facts_json)
        log.info("📦 Legacy JSON memories migrated to SQLite")

    # Initialize personality
    personality.on_new_session()
    sync_personality_to_gemini()

    # Load LCE state from previous sessions
    lce_engine.load_state()
    log.info("🧠 LCE Engine loaded — interactions=%d, mode=%s",
             lce_engine.interaction_count, lce_engine.config.update_mode)

    # Inject journal context (conversation continuity) using SQLite recent history
    recent = memory_db.get_recent(5)
    if recent:
        history_ctx = "\n\nRecent conversation history (continue naturally from here):\n"
        for ex in recent:
            history_ctx += f"User: {ex['user'][:200]}\nYou: {ex['aura'][:200]}\n"
        gemini.update_personality_context(
            personality.get_personality_context() + history_ctx
        )
        log.info("📖 Loaded %d recent exchanges from SQLite memory", len(recent))
    else:
        # Fallback: use personality journal context (old system)
        journal_ctx = personality.get_journal_context()
        if journal_ctx:
            gemini.update_personality_context(
                personality.get_personality_context() + journal_ctx
            )
            log.info("📖 Loaded conversation history from journal (legacy)")

    # Write initial journal
    personality.write_journal()

    provider_cfg = get_provider_config()
    log.info("✨ Soul loaded — familiarity: %.0f%%, trust: %.0f%%",
             personality.relationship["familiarity"] * 100,
             personality.relationship["trust"] * 100)
    log.info("🎤 Voice enrolled: %s", voice_engine.is_enrolled)
    log.info("🔧 Custom skills: %d built-in + %d user-created",
             len(skills_engine.get_builtin_extra_declarations()),
             len(skills_engine.custom_skills))
    log.info("🗣️  Whisper ASR: %s", "available" if WHISPER_AVAILABLE else "not available (using Gemini)")
    log.info("🤖 AI provider: %s / %s", provider_cfg["provider"], provider_cfg["model"])
    log.info("🔊 TTS mode: %s", tts_manager.provider_mode)
    log.info("💾 Memory DB: %s", memory_db.db_path)

    # Log SOUL.md / AGENTS.md loaded
    soul_path = AURA_DATA_DIR / "SOUL.md"
    agents_path = Path.cwd() / "AGENTS.md"
    if soul_path.exists():
        log.info("🌟 SOUL.md loaded from %s", soul_path)
    if agents_path.exists():
        log.info("📋 AGENTS.md loaded from %s", agents_path)

    # Webhook info
    log.info("🔗 Webhook endpoint: POST http://%s:%d/webhook%s",
             BACKEND_HOST, BACKEND_PORT,
             " (auth required)" if WEBHOOK_SECRET else " (no auth)")

    # Log LCE phase status
    phase = lce_engine.pressure_fields.check_phase_transition()
    log.info("🧠 LCE Phase: %s (C=%.3f, Φ=%.3f)",
             phase.get("phase", "unknown"),
             phase.get("avg_coherence", 0),
             phase.get("order_parameter", 0))

    # Start background tasks
    asyncio.create_task(proactive_engine.run_loop(broadcast))
    asyncio.create_task(_journal_loop())
    asyncio.create_task(_preload_tts())
    asyncio.create_task(_check_ollama_vision())


async def _check_ollama_vision():
    """Background task: verify Ollama + ministral-3 is available for local vision."""
    await asyncio.sleep(2)
    available = await ollama_vision.check_available()
    if available:
        log.info("👁️  Ollama local VLM ready — vision analysis runs on-device")
    else:
        log.warning("👁️  Ollama VLM not available — vision falls back to Gemini API")


@app.on_event("shutdown")
async def on_shutdown():
    """Save all state and release resources on graceful shutdown."""
    log.info("Saving soul journal, LCE state, and memory DB before shutdown...")
    personality.write_journal()
    personality.save()
    lce_engine.save_state()
    try:
        memory_db.close()
    except Exception:
        pass
    try:
        await tts_engine.unload()
    except Exception:
        pass
    try:
        await ollama_vision.close()
    except Exception:
        pass


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=BACKEND_HOST,
        port=BACKEND_PORT,
        reload=False,
        log_level="info",
    )
