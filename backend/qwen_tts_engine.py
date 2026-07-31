"""
Qwen3-TTS Engine — Local high-quality TTS using Qwen3-TTS-12Hz-1.7B-CustomVoice.
Runs on GPU (RTX 3060 6GB) for fast offline speech synthesis.
Falls back gracefully if GPU unavailable or model fails to load.

Speed optimizations:
- torch.compile() on model for ~20-30% speedup on Ampere GPUs
- CUDA: cudnn benchmark + TF32 math for faster matmuls
- Tuned generation params: lower top_k/temperature for faster convergence
- max_new_tokens capped proportional to input text length
- Markdown/emoji stripped before synthesis (less tokens to generate)
"""

import asyncio
import io
import logging
import os
import re
import time
from typing import Optional

log = logging.getLogger("aura.qwen_tts")

# Base voice persona — young, cute, anime-inspired female
VOICE_PERSONA = (
    "Female, early 20s, soprano range, sweet breathy voice with a light airy quality. "
    "Cute and slightly flirty anime girl energy, warm and expressive."
)

# Mood → full voice instruction (persona + mood expression)
MOOD_INSTRUCTIONS = {
    "idle":      f"{VOICE_PERSONA} Relaxed and chill, with a soft playful lilt.",
    "happy":     f"{VOICE_PERSONA} Bright bubbly cheerful energy, smiling while speaking.",
    "excited":   f"{VOICE_PERSONA} Enthusiastic and hyper, adorably energetic with rising intonation.",
    "empathetic": f"{VOICE_PERSONA} Soft tender caring tone, gentle and reassuring like comforting someone dear.",
    "thinking":  f"{VOICE_PERSONA} Thoughtful and curious, with wondering pauses.",
    "alert":     f"{VOICE_PERSONA} Sharp and focused with crisp energetic urgency.",
    "listening": f"{VOICE_PERSONA} Soft attentive warmth, gentle and encouraging.",
    "sleepy":    f"{VOICE_PERSONA} Drowsy breathy adorable murmur, barely awake.",
    "neutral":   f"{VOICE_PERSONA} Natural warm expressive tone with playful charm.",
}

DEFAULT_LANGUAGE = "English"


class QwenTTSEngine:
    """
    Manages Qwen3-TTS model lifecycle and inference.
    Loads lazily on first use, runs on CUDA.
    """

    def __init__(self, language: str = DEFAULT_LANGUAGE):
        self.language = language
        self.model = None
        self.is_loaded = False
        self.is_loading = False
        self.load_error: Optional[str] = None
        self._load_lock = asyncio.Lock()

    async def ensure_loaded(self) -> bool:
        """Lazily load the model on first use. Returns True if ready."""
        if self.is_loaded:
            return True
        if self.load_error:
            return False

        async with self._load_lock:
            # Double-check after acquiring lock
            if self.is_loaded:
                return True
            if self.load_error:
                return False

            self.is_loading = True
            try:
                log.info("Loading Qwen3-TTS model (this may take a moment)...")
                t0 = time.perf_counter()

                # Run model loading in thread pool (it's CPU/IO bound)
                self.model = await asyncio.get_event_loop().run_in_executor(
                    None, self._load_model
                )

                load_time = time.perf_counter() - t0
                self.is_loaded = True
                log.info("Qwen3-TTS loaded in %.1fs", load_time)
                return True

            except Exception as e:
                self.load_error = str(e)
                log.warning("Qwen3-TTS load failed: %s", e)
                return False
            finally:
                self.is_loading = False

    def _load_model(self):
        """Synchronous model loading (run in executor)."""
        import torch
        from qwen_tts import Qwen3TTSModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — Qwen3-TTS requires GPU")

        # Check VRAM — need ~4.2GB for the 1.7B model
        free_mem = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
        if free_mem < 3.5e9:
            raise RuntimeError(f"Insufficient VRAM: {free_mem/1e9:.1f}GB free, need ~4.2GB")

        # ── CUDA speed optimizations ──
        torch.backends.cudnn.benchmark = True        # auto-tune convolution algorithms
        torch.backends.cuda.matmul.allow_tf32 = True # TF32 for faster matmuls on Ampere
        torch.backends.cudnn.allow_tf32 = True
        # Reduce memory fragmentation — helps on 6 GB VRAM
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

        model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )

        # torch.compile — ~20-30% speedup on Ampere (RTX 3060) after warm-up
        try:
            model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
            log.info("torch.compile applied to Qwen3-TTS (reduce-overhead mode)")
        except Exception as e:
            log.warning("torch.compile skipped: %s", e)

        # Warmup — run 2 passes to prime CUDA kernels + compile cache
        log.info("Warming up Qwen3-TTS VoiceDesign...")
        for _ in range(2):
            model.generate_voice_design(
                text="Hello.",
                language="English",
                instruct=MOOD_INSTRUCTIONS["neutral"],
                top_k=10,
                temperature=0.6,
                max_new_tokens=64,
            )

        return model

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """Strip markdown, emojis, and formatting that waste TTS tokens."""
        t = text
        # Remove markdown formatting
        t = re.sub(r'```[\s\S]*?```', ' ', t)    # code blocks
        t = re.sub(r'`[^`]+`', '', t)              # inline code
        t = re.sub(r'#{1,6}\s*', '', t)            # headers
        t = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', t)  # bold/italic
        t = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', t)    # underscore emphasis
        t = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', t)  # links → just text
        t = re.sub(r'^[\s]*[-*+]\s', '', t, flags=re.MULTILINE)  # bullet points
        t = re.sub(r'^[\s]*\d+\.\s', '', t, flags=re.MULTILINE) # numbered lists
        # Remove emojis (Unicode emoji ranges)
        t = re.sub(r'[\U0001F300-\U0001FAD6\U0001F600-\U0001F64F\U0001F680-\U0001F6FF'
                    r'\U0001F900-\U0001F9FF\U00002702-\U000027B0\u2600-\u26FF\u2700-\u27BF'
                    r'\u200d\ufe0f\u2640\u2642✨✓✗★☆♫♪❤️]+', '', t)
        # Collapse whitespace
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    async def synthesize(
        self,
        text: str,
        mood: str = "neutral",
        language: str | None = None,
    ) -> bytes | None:
        """
        Synthesize speech from text. Returns WAV bytes or None on failure.

        Args:
            text: Text to speak
            mood: Aura's current mood (maps to voice instruction)
            language: Override language (default: English)

        Returns:
            WAV audio bytes, or None if synthesis fails
        """
        if not await self.ensure_loaded():
            return None

        # Clean text: strip markdown/emojis
        tts_text = self._clean_for_tts(text)

        if not tts_text or len(tts_text) < 2:
            return None

        # Cap at ~80 words — longer responses are better as text only
        words = tts_text.split()
        if len(words) > 80:
            # Take first ~80 words, end at sentence boundary if possible
            truncated = " ".join(words[:80])
            # Try to end at last sentence-ending punctuation
            for end_char in ['.', '!', '?']:
                last_idx = truncated.rfind(end_char)
                if last_idx > len(truncated) // 2:  # at least halfway through
                    truncated = truncated[:last_idx + 1]
                    break
            tts_text = truncated
            log.info("TTS text truncated: %d → %d words", len(words), len(tts_text.split()))

        if not tts_text or len(tts_text) < 2:
            return None

        # Get mood-based instruction (includes voice persona + mood expression)
        instruct = MOOD_INSTRUCTIONS.get(mood, MOOD_INSTRUCTIONS["neutral"])

        lang = language or self.language

        # Cap max tokens proportional to text length (~12 codec tokens per word)
        word_count = len(tts_text.split())
        max_tokens = min(2048, max(256, word_count * 14))

        try:
            t0 = time.perf_counter()
            wav_bytes = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._generate(tts_text, lang, instruct, max_tokens),
            )
            elapsed = time.perf_counter() - t0
            log.info("TTS generated %d words in %.1fs (%.1f words/s)",
                     word_count, elapsed, word_count / elapsed if elapsed > 0 else 0)
            return wav_bytes

        except Exception as e:
            log.warning("Qwen3-TTS synthesis failed: %s", e)
            return None

    def _generate(self, text: str, language: str, instruct: str, max_tokens: int = 2048) -> bytes:
        """Synchronous generation (run in executor)."""
        import torch
        import soundfile as sf

        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            wavs, sr = self.model.generate_voice_design(
                text=text,
                language=language,
                instruct=instruct,
                top_k=10,              # 50→10: fewer candidates = fewer scoring ops
                temperature=0.6,       # 0.9→0.6: more deterministic, less retries
                repetition_penalty=1.1,
                max_new_tokens=max_tokens,
            )

        # Convert numpy array to WAV bytes
        buf = io.BytesIO()
        sf.write(buf, wavs[0], sr, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.read()

    def get_status(self) -> dict:
        """Return engine status for health/debug endpoints."""
        import torch

        status = {
            "engine": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "loaded": self.is_loaded,
            "loading": self.is_loading,
            "language": self.language,
        }

        if self.load_error:
            status["error"] = self.load_error
        if self.is_loaded and torch.cuda.is_available():
            status["vram_used_gb"] = round(torch.cuda.memory_allocated(0) / 1e9, 2)

        return status

    async def unload(self):
        """Free GPU memory by unloading the model."""
        if self.model is not None:
            import torch
            del self.model
            self.model = None
            self.is_loaded = False
            torch.cuda.empty_cache()
            log.info("Qwen3-TTS model unloaded, VRAM freed")
