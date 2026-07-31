"""
TTS Provider Manager — Multi-provider text-to-speech for Aura.
Priority: Qwen3-TTS (local GPU) → ElevenLabs → Gemini TTS API

Configure via .env:
  TTS_PROVIDER=auto          # tries in priority order (default)
  TTS_PROVIDER=vibevoice     # VibeVoice-Realtime-0.5B (fastest local, 2.6x faster than qwen)
  TTS_PROVIDER=qwen          # Qwen3-TTS local GPU
  TTS_PROVIDER=elevenlabs    # ElevenLabs (requires ELEVENLABS_API_KEY)
  TTS_PROVIDER=gemini        # Gemini TTS API fallback

  ELEVENLABS_API_KEY=your_key_here
  ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM   # Rachel (default)

Inspired by OpenClaw's multi-TTS provider architecture.
"""

import asyncio
import base64
import logging
import os
from typing import Optional

log = logging.getLogger("aura.tts")

TTS_PROVIDER = os.getenv("TTS_PROVIDER", "auto").lower()  # re-read in TTSManager.__init__ after dotenv
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_turbo_v2_5")  # lowest latency

# Mood → ElevenLabs voice settings (stability/similarity/style)
ELEVENLABS_MOOD_SETTINGS = {
    "idle":       {"stability": 0.6, "similarity_boost": 0.75, "style": 0.3},
    "listening":  {"stability": 0.5, "similarity_boost": 0.75, "style": 0.4},
    "thinking":   {"stability": 0.7, "similarity_boost": 0.80, "style": 0.2},
    "happy":      {"stability": 0.4, "similarity_boost": 0.70, "style": 0.7},
    "excited":    {"stability": 0.3, "similarity_boost": 0.65, "style": 0.9},
    "empathetic": {"stability": 0.7, "similarity_boost": 0.80, "style": 0.5},
    "alert":      {"stability": 0.5, "similarity_boost": 0.75, "style": 0.6},
    "sleepy":     {"stability": 0.8, "similarity_boost": 0.85, "style": 0.1},
}


class ElevenLabsTTSProvider:
    """ElevenLabs streaming TTS — high quality, mood-aware voice settings."""

    def __init__(self):
        # Always read fresh from env at instantiation time
        self.api_key = os.getenv("ELEVENLABS_API_KEY", "")
        self.voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
        self.model = os.getenv("ELEVENLABS_MODEL", "eleven_turbo_v2_5")
        self.available = bool(self.api_key)
        if not self.available:
            log.info("ElevenLabs TTS: no API key — provider disabled")
        else:
            log.info("ElevenLabs TTS: ready (voice=%s, model=%s)", self.voice_id, self.model)

    async def synthesize(self, text: str, mood: str = "idle") -> Optional[bytes]:
        """Convert text to speech using ElevenLabs API. Returns raw audio bytes (MP3)."""
        if not self.available or not text.strip():
            return None

        settings = ELEVENLABS_MOOD_SETTINGS.get(mood, ELEVENLABS_MOOD_SETTINGS["idle"])

        try:
            import aiohttp
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
            headers = {
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            }
            payload = {
                "text": text[:2500],
                "model_id": self.model,
                "voice_settings": settings,
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 200:
                        audio = await resp.read()
                        log.info("ElevenLabs TTS: %d bytes (%s mood)", len(audio), mood)
                        return audio
                    else:
                        body = await resp.text()
                        log.warning("ElevenLabs TTS error %d: %s", resp.status, body[:200])
                        return None
        except ImportError:
            log.warning("ElevenLabs TTS: aiohttp not installed — pip install aiohttp")
            return None
        except Exception as e:
            log.warning("ElevenLabs TTS failed: %s", e)
            return None

    def get_status(self) -> dict:
        return {
            "provider": "elevenlabs",
            "available": self.available,
            "voice_id": ELEVENLABS_VOICE_ID,
            "model": ELEVENLABS_MODEL,
        }


class TTSManager:
    """
    Manages TTS provider selection with automatic fallback chain.
    Priority: Qwen3 (local) → ElevenLabs → Gemini API
    """

    def __init__(self, qwen_engine=None, gemini_service=None):
        self.qwen = qwen_engine
        self.gemini = gemini_service
        self.elevenlabs = ElevenLabsTTSProvider()
        self.provider_mode = os.getenv("TTS_PROVIDER", "auto").lower()
        self._last_provider_used = "none"

    async def synthesize(self, text: str, mood: str = "idle") -> Optional[bytes]:
        """
        Synthesize speech using the configured provider chain.
        Returns raw audio bytes or None.
        """
        if not text or not text.strip():
            return None

        mode = self.provider_mode

        # Explicit provider selection
        if mode == "vibevoice":
            return await self._try_qwen(text, mood)  # VibeVoice engine is passed as qwen_engine

        if mode == "qwen":
            return await self._try_qwen(text, mood)

        if mode == "elevenlabs":
            return await self._try_elevenlabs(text, mood)

        if mode == "gemini":
            return await self._try_gemini(text)

        # Auto mode: VibeVoice → ElevenLabs → Gemini
        result = await self._try_qwen(text, mood)
        if result:
            return result

        # 2. ElevenLabs (best quality, requires API key)
        result = await self._try_elevenlabs(text, mood)
        if result:
            return result

        # 3. Gemini TTS (API fallback)
        return await self._try_gemini(text)

    async def synthesize_chunked(self, text: str, mood: str = "idle"):
        """Yield (index, audio_bytes) chunks for streaming playback."""
        if self.gemini and hasattr(self.gemini, "text_to_speech_chunked"):
            async for chunk in self.gemini.text_to_speech_chunked(text, mood=mood):
                yield chunk
        else:
            audio = await self.synthesize(text, mood)
            if audio:
                yield (0, audio)

    async def _try_qwen(self, text: str, mood: str) -> Optional[bytes]:
        if not self.qwen:
            return None
        try:
            result = await self.qwen.synthesize(text, mood=mood)
            if result:
                self._last_provider_used = "qwen"
            return result
        except Exception as e:
            log.warning("Qwen TTS failed: %s", e)
            return None

    async def _try_elevenlabs(self, text: str, mood: str) -> Optional[bytes]:
        if not self.elevenlabs.available:
            return None
        result = await self.elevenlabs.synthesize(text, mood=mood)
        if result:
            self._last_provider_used = "elevenlabs"
        return result

    async def _try_gemini(self, text: str) -> Optional[bytes]:
        if not self.gemini:
            return None
        try:
            result = await self.gemini._gemini_tts(text)
            if result:
                self._last_provider_used = "gemini"
            return result
        except Exception as e:
            log.warning("Gemini TTS failed: %s", e)
            return None

    def get_status(self) -> dict:
        return {
            "mode": self.provider_mode,
            "last_used": self._last_provider_used,
            "qwen_available": bool(self.qwen),
            "elevenlabs_available": self.elevenlabs.available,
            "gemini_available": bool(self.gemini),
        }
