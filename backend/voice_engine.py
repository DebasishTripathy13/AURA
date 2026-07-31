"""
Voice Engine — Always-on listening with wake word detection and speaker verification.
Handles passive audio processing, wake word extraction, and voice ID enrollment.

Improvements:
- Phonetic matching: Soundex + fuzzy ratio for robust wake word detection
- Expanded wake word variants with common misheard forms
- Word-boundary aware matching to avoid false positives
- Cooldown + debounce to prevent double-triggers
"""

import asyncio
import base64
import json
import logging
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

log = logging.getLogger("aura.voice")

DATA_DIR = Path(os.getenv("AURA_DATA_DIR", Path.home() / ".aura"))
VOICE_PROFILE_FILE = DATA_DIR / "voice_profile.json"

WAKE_WORD = "aura"

# Exact variants (checked first, fast path)
WAKE_VARIANTS = [
    # Phrase variants
    "hey aura", "hey ora", "hey orra", "hey oura", "hey awra",
    "ok aura", "okay aura", "yo aura", "hi aura", "hello aura",
    "aura hey", "oh aura",
    # Single-word variants (Whisper mishears)
    "aura", "ora", "orah", "auro", "oura", "awra", "ara",
    "order", "laura",   # common Whisper substitutions for "aura"
]

# Phonetic targets for fuzzy matching (Soundex-like)
WAKE_PHONETIC_TARGETS = ["aura", "ora"]

# Minimum fuzzy match ratio to consider a word as the wake word
FUZZY_THRESHOLD = 0.70


def _soundex(word: str) -> str:
    """Simple Soundex encoding for phonetic comparison."""
    if not word:
        return ""
    word = word.upper()
    # Keep first letter
    result = word[0]
    # Soundex coding table
    coding = {
        'B': '1', 'F': '1', 'P': '1', 'V': '1',
        'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
        'D': '3', 'T': '3',
        'L': '4',
        'M': '5', 'N': '5',
        'R': '6',
    }
    prev_code = coding.get(word[0], '0')
    for ch in word[1:]:
        code = coding.get(ch, '0')
        if code != '0' and code != prev_code:
            result += code
        prev_code = code if code != '0' else prev_code
    # Pad with zeros
    result = (result + '000')[:4]
    return result


def _fuzzy_ratio(a: str, b: str) -> float:
    """Quick similarity ratio between two strings."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _is_wake_word(word: str) -> bool:
    """Check if a single word matches the wake word using exact + phonetic + fuzzy matching."""
    w = word.lower().strip(".,!?;:'\"")
    if not w or len(w) < 3:
        return False  # Too short — avoids false positives like "are", "or", "ah"

    # 1) Exact match (includes common Whisper substitutions for "aura")
    if w in ("aura", "ora", "orah", "awra", "oura", "auro", "ara", "order", "laura"):
        return True

    # 2) Soundex match — only if word length is similar to target (±1 char)
    word_soundex = _soundex(w)
    for target in WAKE_PHONETIC_TARGETS:
        if word_soundex == _soundex(target) and abs(len(w) - len(target)) <= 1:
            return True

    # 3) Fuzzy match (catches slurred/accented pronunciations)
    for target in WAKE_PHONETIC_TARGETS:
        if _fuzzy_ratio(w, target) >= FUZZY_THRESHOLD:
            return True

    return False


class VoiceEngine:
    """
    Processes always-on audio for wake word detection.
    Flow: frontend sends short audio chunks → Whisper (local) → check wake word → route as text chat.
    """

    def __init__(self, gemini_service):
        self.gemini = gemini_service
        self.is_enrolled = False
        self.voice_description = ""
        self.voice_embedding = None       # np.ndarray d-vector (real speaker ID)
        self.last_active_time = 0.0
        self.cooldown_seconds = 1.5  # min gap between activations
        self.whisper_available = False
        # Real biometric speaker verifier (resemblyzer d-vectors). Degrades
        # gracefully to the legacy Gemini-description method if unavailable.
        try:
            from speaker_id import SpeakerVerifier
            self.speaker = SpeakerVerifier()
        except Exception as e:
            log.warning("SpeakerVerifier unavailable: %s", e)
            self.speaker = None
        self._load_profile()
        self._init_whisper()

    @property
    def _speaker_ready(self) -> bool:
        return self.speaker is not None and self.speaker.available

    def _init_whisper(self):
        """Check if Whisper is available."""
        try:
            import whisper_asr
            self.whisper_available = True
            log.info("Whisper ASR available for offline transcription")
        except Exception:
            log.warning("Whisper ASR not available — falling back to Gemini transcription")
            self.whisper_available = False

    def _load_profile(self):
        """Load voice profile from disk."""
        try:
            if VOICE_PROFILE_FILE.exists():
                data = json.loads(VOICE_PROFILE_FILE.read_text())
                self.is_enrolled = data.get("enrolled", False)
                self.voice_description = data.get("description", "")
                emb = data.get("embedding")
                if emb:
                    import numpy as np
                    self.voice_embedding = np.asarray(emb, dtype=np.float32)
                log.info("Voice profile loaded (enrolled=%s, biometric=%s)",
                         self.is_enrolled, self.voice_embedding is not None)
        except Exception as e:
            log.warning("Failed to load voice profile: %s", e)

    def _save_profile(self):
        """Save voice profile to disk."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            VOICE_PROFILE_FILE.write_text(json.dumps({
                "enrolled": self.is_enrolled,
                "description": self.voice_description,
                "embedding": (self.voice_embedding.tolist()
                              if self.voice_embedding is not None else None),
                "enrolled_at": time.time(),
            }, indent=2))
        except Exception as e:
            log.warning("Failed to save voice profile: %s", e)

    async def enroll_voice(self, audio_b64: str) -> dict:
        """
        Enroll the user's voice from an audio sample.

        Primary path: compute a real d-vector speaker embedding (resemblyzer)
        so verification is genuine biometric matching. The Gemini prose
        description is kept as a human-readable extra, best-effort only.
        Falls back to the legacy description-only method if the biometric
        verifier is unavailable.
        """
        try:
            audio_bytes = base64.b64decode(audio_b64)

            # ── Real biometric embedding (primary) ──
            if self._speaker_ready:
                loop = asyncio.get_event_loop()
                emb = await loop.run_in_executor(None, self.speaker.embed, audio_bytes)
                if emb is None:
                    return {"status": "error",
                            "error": "Could not extract a voice embedding — please record ~5s of clear speech."}
                self.voice_embedding = emb
                self.is_enrolled = True
                # Best-effort human-readable description (never fatal).
                try:
                    self.voice_description = await self._describe_voice(audio_bytes)
                except Exception as e:
                    log.debug("Voice description skipped: %s", e)
                    self.voice_description = "Enrolled via biometric embedding."
                self._save_profile()
                log.info("Voice enrolled (biometric d-vector, dim=%d)", emb.shape[-1])
                return {"status": "ok", "description": self.voice_description, "method": "biometric"}

            # ── Legacy fallback: Gemini prose fingerprint ──
            log.info("Speaker verifier unavailable — enrolling via Gemini description (advisory).")
            self.voice_description = await self._describe_voice(audio_bytes)
            self.is_enrolled = True
            self._save_profile()
            return {"status": "ok", "description": self.voice_description, "method": "description"}
        except Exception as e:
            log.warning("Voice enrollment failed: %s", e)
            return {"status": "error", "error": str(e)}

    async def _describe_voice(self, audio_bytes: bytes) -> str:
        """Ask Gemini for a human-readable description of the voice (best-effort)."""
        from google.genai import types
        loop = asyncio.get_event_loop()

        def _call():
            response = self.gemini.client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=[
                    types.Content(parts=[
                        types.Part(text=(
                            "Analyze this voice sample and provide a detailed description of the speaker's voice characteristics. "
                            "Include: estimated gender, pitch range (high/medium/low), speaking pace, accent if detectable, "
                            "tone quality (warm/sharp/nasal/etc), and any distinguishing features. "
                            "Format as a concise paragraph."
                        )),
                        types.Part(inline_data=types.Blob(
                            mime_type="audio/webm",
                            data=audio_bytes,
                        )),
                    ])
                ],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            return response.text or ""

        return await loop.run_in_executor(None, _call)

    async def process_passive_audio(self, audio_b64: str) -> dict | None:
        """
        Process a passive audio chunk from always-on mic.
        Returns dict with command text if wake word detected, else None.
        
        Uses a multi-stage wake word detection:
        1. Fast exact multi-word variant check ("hey aura", etc.)
        2. Per-word phonetic + fuzzy matching for single-word wake
        """
        # Cooldown check
        now = time.time()
        if now - self.last_active_time < self.cooldown_seconds:
            return None

        try:
            # Use permissive passive transcription so short wake words aren't filtered
            if self.whisper_available:
                import whisper_asr
                transcript = await whisper_asr.transcribe_passive(audio_b64)
            else:
                transcript = await self.gemini.transcribe_audio(audio_b64, mime_type="audio/wav")
            if not transcript:
                return None

            transcript_lower = transcript.lower().strip()
            log.info("Passive transcript: '%s'", transcript_lower[:100])

            # --- Stage 1: Multi-word variant check (fast path) ---
            wake_found = False
            command_text = ""

            for variant in WAKE_VARIANTS:
                if " " not in variant:
                    continue  # single-word variants handled in stage 2
                if variant in transcript_lower:
                    wake_found = True
                    idx = transcript_lower.index(variant) + len(variant)
                    command_text = transcript[idx:].strip().lstrip(",. ")
                    log.debug("Wake word match (exact multi-word): '%s'", variant)
                    break

            # --- Stage 2: Per-word phonetic/fuzzy matching ---
            if not wake_found:
                words = re.split(r'[\s,.\-!?;:]+', transcript_lower)
                for i, word in enumerate(words):
                    if _is_wake_word(word):
                        wake_found = True
                        # Everything after the wake word is the command
                        # Find the position in original transcript
                        # Use word boundary to find the right split point
                        remaining_words = words[i + 1:]
                        command_text = " ".join(remaining_words).strip()
                        log.debug("Wake word match (phonetic/fuzzy): '%s' → '%s'", word, WAKE_WORD)
                        break

            if not wake_found:
                return None

            # Wake word detected!
            self.last_active_time = now
            log.info("🎙 Wake word detected! Command: '%s' (full: '%s')", 
                     command_text[:80], transcript_lower[:80])

            if not command_text:
                return {"wake": True, "text": "", "transcript": transcript}

            return {"wake": True, "text": command_text, "transcript": transcript}

        except Exception as e:
            log.warning("Passive audio processing error: %s", e)
            return None

    async def verify_speaker(self, audio_b64: str) -> bool:
        """
        Verify whether the audio matches the enrolled speaker.

        Primary path: cosine similarity between the enrolled d-vector and the
        sample's embedding (real biometric verification). Falls back to the
        legacy Gemini description comparison only when no embedding exists.
        Fails open (returns True) on any error, for usability.
        """
        if not self.is_enrolled:
            return True  # No enrollment — allow all

        # ── Biometric path ──
        if self.voice_embedding is not None and self._speaker_ready:
            try:
                audio_bytes = base64.b64decode(audio_b64)
                loop = asyncio.get_event_loop()
                sim = await loop.run_in_executor(
                    None, self.speaker.score, self.voice_embedding, audio_bytes
                )
                if sim is None:
                    return True  # couldn't embed — don't block
                is_match = sim >= self.speaker.threshold
                log.info("Speaker verification: %s (cosine=%.3f, thr=%.2f)",
                         "MATCH" if is_match else "NO_MATCH", sim, self.speaker.threshold)
                return is_match
            except Exception as e:
                log.warning("Biometric verification failed, allowing: %s", e)
                return True

        # ── Legacy fallback: Gemini description comparison ──
        if not self.voice_description:
            return True
        try:
            audio_bytes = base64.b64decode(audio_b64)
            from google.genai import types
            loop = asyncio.get_event_loop()

            def _call():
                response = self.gemini.client.models.generate_content(
                    model="gemini-3-flash-preview",
                    contents=[
                        types.Content(parts=[
                            types.Part(text=(
                                f"Compare this audio to the following voice profile and determine if it's likely the same speaker.\n\n"
                                f"Known voice profile: {self.voice_description}\n\n"
                                f"Respond with ONLY 'MATCH' or 'NO_MATCH'."
                            )),
                            types.Part(inline_data=types.Blob(
                                mime_type="audio/webm",
                                data=audio_bytes,
                            )),
                        ])
                    ],
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level="low"),
                    ),
                )
                return (response.text or "").strip().upper()

            result = await loop.run_in_executor(None, _call)
            is_match = "MATCH" in result and "NO_MATCH" not in result
            log.info("Speaker verification (description): %s", "MATCH" if is_match else "NO_MATCH")
            return is_match
        except Exception as e:
            log.warning("Speaker verification failed, allowing: %s", e)
            return True  # Fail open for usability
