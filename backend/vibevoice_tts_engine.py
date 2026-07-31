"""
VibeVoice-Realtime TTS Engine — Ultra-fast local TTS using Microsoft VibeVoice-Realtime-0.5B.
Primary TTS engine for Aura. Falls back to Gemini TTS API if unavailable.

Performance on RTX 3060 (SDPA, bf16):
- First audio chunk: ~688ms
- RTF: 0.50x (generates 2x faster than real-time)
- VRAM: ~2.5 GB (vs 4.2 GB for Qwen3-TTS-1.7B)
- Throughput: ~5.5 words/sec (vs 1.4 for Qwen3-TTS)
"""

import asyncio
import copy
import io
import logging
import os
import re
import threading
import time
from typing import Optional

import numpy as np

log = logging.getLogger("aura.vibevoice_tts")

# Path to voice presets
VIBEVOICE_VOICES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "VibeVoice", "demo", "voices", "streaming_model"
)

# Default voice preset — female English voice
DEFAULT_VOICE = "en-Emma_woman"

# Sample rate for VibeVoice output
SAMPLE_RATE = 24_000


class VibeVoiceTTSEngine:
    """
    Manages VibeVoice-Realtime-0.5B model lifecycle and inference.
    Loads lazily on first use, runs on CUDA with SDPA attention.
    """

    def __init__(self, voice: str = DEFAULT_VOICE):
        self.voice_name = voice
        self.model = None
        self.processor = None
        self.prefilled_outputs = None  # cached voice prompt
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
            if self.is_loaded:
                return True
            if self.load_error:
                return False

            self.is_loading = True
            try:
                log.info("Loading VibeVoice-Realtime-0.5B model...")
                t0 = time.perf_counter()

                await asyncio.get_event_loop().run_in_executor(
                    None, self._load_model
                )

                load_time = time.perf_counter() - t0
                self.is_loaded = True
                log.info("VibeVoice loaded in %.1fs", load_time)
                return True

            except Exception as e:
                self.load_error = str(e)
                log.warning("VibeVoice load failed: %s", e)
                return False
            finally:
                self.is_loading = False

    def _load_model(self):
        """Synchronous model loading (run in executor)."""
        import torch
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_streaming_processor import (
            VibeVoiceStreamingProcessor,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — VibeVoice requires GPU")

        # CUDA speed optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Load processor
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(
            "microsoft/VibeVoice-Realtime-0.5B"
        )

        # Load model — try flash_attention_2 first, fall back to SDPA
        try:
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                "microsoft/VibeVoice-Realtime-0.5B",
                torch_dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation="flash_attention_2",
            )
            log.info("VibeVoice loaded with flash_attention_2")
        except Exception:
            log.info("flash_attention_2 unavailable, using SDPA (still fast)")
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                "microsoft/VibeVoice-Realtime-0.5B",
                torch_dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation="sdpa",
            )

        self.model.eval()
        self.model.set_ddpm_inference_steps(num_steps=5)

        # Load voice preset
        voice_path = os.path.join(VIBEVOICE_VOICES_DIR, f"{self.voice_name}.pt")
        if not os.path.exists(voice_path):
            # Fallback to any available voice
            available = [f for f in os.listdir(VIBEVOICE_VOICES_DIR) if f.endswith(".pt")]
            if not available:
                raise RuntimeError(f"No voice presets found in {VIBEVOICE_VOICES_DIR}")
            voice_path = os.path.join(VIBEVOICE_VOICES_DIR, available[0])
            log.warning("Voice '%s' not found, using: %s", self.voice_name, available[0])

        self.prefilled_outputs = torch.load(voice_path, map_location="cuda", weights_only=False)
        log.info("Voice preset loaded: %s", os.path.basename(voice_path))

        # Warmup — generate a short phrase to prime CUDA kernels
        log.info("Warming up VibeVoice...")
        self._generate_single("Hello.")
        log.info("Warmup complete, VRAM: %.2f GB", torch.cuda.memory_allocated() / 1024**3)

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """Strip markdown, emojis, and formatting that waste TTS tokens."""
        t = text
        t = re.sub(r'```[\s\S]*?```', ' ', t)
        t = re.sub(r'`[^`]+`', '', t)
        t = re.sub(r'#{1,6}\s*', '', t)
        t = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', t)
        t = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', t)
        t = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', t)
        t = re.sub(r'^[\s]*[-*+]\s', '', t, flags=re.MULTILINE)
        t = re.sub(r'^[\s]*\d+\.\s', '', t, flags=re.MULTILINE)
        t = re.sub(
            r'[\U0001F300-\U0001FAD6\U0001F600-\U0001F64F\U0001F680-\U0001F6FF'
            r'\U0001F900-\U0001F9FF\U00002702-\U000027B0\u2600-\u26FF\u2700-\u27BF'
            r'\u200d\ufe0f\u2640\u2642✨✓✗★☆♫♪❤️]+', '', t
        )
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    def _generate_single(self, text: str) -> np.ndarray:
        """
        Generate audio for text. Uses VibeVoice's streaming architecture
        internally, but collects all chunks into one continuous waveform.
        Returns float32 numpy array of audio samples at 24kHz.
        """
        import torch
        from vibevoice.modular.streamer import AudioStreamer

        inputs = self.processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=self.prefilled_outputs,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to("cuda")

        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        chunks = []
        errors = []

        def run_gen():
            try:
                self.model.generate(
                    **inputs,
                    max_new_tokens=None,
                    cfg_scale=1.5,
                    tokenizer=self.processor.tokenizer,
                    generation_config={"do_sample": False},
                    audio_streamer=audio_streamer,
                    verbose=False,
                    all_prefilled_outputs=copy.deepcopy(self.prefilled_outputs),
                )
            except Exception as exc:
                errors.append(exc)
                audio_streamer.end()

        thread = threading.Thread(target=run_gen, daemon=True)
        thread.start()

        for chunk in audio_streamer.get_stream(0):
            if torch.is_tensor(chunk):
                chunk = chunk.detach().cpu().to(torch.float32).numpy()
            else:
                chunk = np.asarray(chunk, dtype=np.float32)
            if chunk.ndim > 1:
                chunk = chunk.reshape(-1)
            # Normalize if clipping
            peak = np.max(np.abs(chunk)) if chunk.size else 0.0
            if peak > 1.0:
                chunk = chunk / peak
            chunks.append(chunk)

        thread.join()
        if errors:
            raise errors[0]

        if not chunks:
            return np.array([], dtype=np.float32)

        return np.concatenate(chunks)

    async def synthesize(
        self,
        text: str,
        mood: str = "neutral",
        language: str | None = None,
    ) -> bytes | None:
        """
        Synthesize speech from text. Returns WAV bytes or None on failure.
        Generates all audio in one pass for natural continuous sound.

        Args:
            text: Text to speak
            mood: Aura's current mood (unused by VibeVoice — fixed voice preset)
            language: Unused (VibeVoice is English-only)

        Returns:
            WAV audio bytes, or None if synthesis fails
        """
        if not await self.ensure_loaded():
            return None

        tts_text = self._clean_for_tts(text)
        if not tts_text or len(tts_text) < 2:
            return None

        # VibeVoice handles long text well, but cap at ~150 words for safety
        words = tts_text.split()
        if len(words) > 150:
            truncated = " ".join(words[:150])
            for end_char in ['.', '!', '?']:
                last_idx = truncated.rfind(end_char)
                if last_idx > len(truncated) // 2:
                    truncated = truncated[:last_idx + 1]
                    break
            tts_text = truncated
            log.info("TTS text truncated: %d → %d words", len(words), len(tts_text.split()))

        if not tts_text or len(tts_text) < 2:
            return None

        word_count = len(tts_text.split())

        try:
            t0 = time.perf_counter()
            audio = await asyncio.get_event_loop().run_in_executor(
                None, self._generate_single, tts_text
            )
            elapsed = time.perf_counter() - t0

            if audio.size == 0:
                log.warning("VibeVoice returned empty audio")
                return None

            duration = audio.size / SAMPLE_RATE
            log.info(
                "TTS: %d words in %.1fs (%.1f w/s, %.1fs audio, RTF=%.2f)",
                word_count, elapsed, word_count / elapsed if elapsed > 0 else 0,
                duration, elapsed / duration if duration > 0 else 0,
            )

            # Convert float32 audio to 16-bit PCM WAV
            import soundfile as sf
            buf = io.BytesIO()
            sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            buf.seek(0)
            return buf.read()

        except Exception as e:
            log.warning("VibeVoice synthesis failed: %s", e)
            return None

    def get_status(self) -> dict:
        """Return engine status for health/debug endpoints."""
        import torch

        status = {
            "engine": "VibeVoice-Realtime-0.5B",
            "voice": self.voice_name,
            "loaded": self.is_loaded,
            "loading": self.is_loading,
            "sample_rate": SAMPLE_RATE,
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
            del self.processor
            del self.prefilled_outputs
            self.model = None
            self.processor = None
            self.prefilled_outputs = None
            self.is_loaded = False
            torch.cuda.empty_cache()
            log.info("VibeVoice model unloaded, VRAM freed")
