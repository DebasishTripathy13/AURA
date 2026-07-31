"""
Whisper ASR — Offline speech-to-text using faster-whisper.
Auto-selects GPU (large-v3-turbo) or CPU (small) based on available hardware.
"""

import asyncio
import base64
import io
import logging
import math
import os
import struct
import tempfile
from difflib import SequenceMatcher

log = logging.getLogger("aura.whisper")

# ── Hardware-aware model selection ───────────────────────────────────────────

def _detect_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

def _free_vram_gb() -> float:
    """Return free CUDA VRAM in GB, or 0 if unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        free, _ = torch.cuda.mem_get_info()
        return free / 1024 ** 3
    except Exception:
        return 0.0

def _pick_model(device: str) -> tuple[str, str]:
    """Return (model_size, compute_type) based on available VRAM."""
    if device != "cuda":
        return "small", "int8"
    free = _free_vram_gb()
    log.info("Whisper model selection: free VRAM = %.1f GB", free)
    if free >= 1.6:
        return "large-v3-turbo", "float16"
    if free >= 1.0:
        return "medium", "float16"
    if free >= 0.5:
        return "small", "float16"
    # GPU too full — fall back to CPU
    log.warning("Whisper: not enough VRAM (%.1fGB free) — using CPU small", free)
    return "small", "int8"

_device       = os.getenv("WHISPER_DEVICE", _detect_device())
_model        = None
_model_size   = "unknown"
_model_device = _device


def _get_model():
    """
    Lazy-load Whisper. Model size is chosen at actual load time (not import time)
    so we measure VRAM after Qwen3-TTS and other models are already resident.
    Falls back through smaller models on CUDA OOM.
    """
    global _model, _model_size, _model_device

    if _model is not None:
        return _model

    from faster_whisper import WhisperModel

    # Decide size/device NOW — at actual load time — so VRAM reading is accurate
    if os.getenv("WHISPER_MODEL"):
        planned = [(os.getenv("WHISPER_MODEL"), "float16" if _device == "cuda" else "int8", _device)]
    elif _device == "cuda":
        planned = _pick_model(_device)  # returns (size, compute_type) — wrap below
        planned = [(planned[0], planned[1], _device)]
    else:
        planned = [("small", "int8", "cpu")]

    # Full fallback chain — broad Exception catch because ctranslate2 raises its own types
    fallbacks = planned + [
        ("small", "float16", "cuda"),
        ("small", "int8",    "cpu"),
    ]
    seen = set()

    for size, ctype, dev in fallbacks:
        key = (size, dev)
        if key in seen:
            continue
        seen.add(key)
        try:
            log.info("Loading Whisper '%s' on %s (free VRAM: %.1fGB) ...",
                     size, dev, _free_vram_gb())
            _model = WhisperModel(
                size,
                device=dev,
                compute_type=ctype,
                cpu_threads=min(os.cpu_count() or 4, 8),
                num_workers=1,
            )
            _model_size   = size
            _model_device = dev
            log.info("Whisper '%s' loaded on %s ✓", size, dev)
            return _model
        except Exception as e:
            err = str(e).lower()
            if any(k in err for k in ("out of memory", "cuda", "memory", "ctranslate")):
                log.warning("Whisper OOM/error on %s '%s': %s — trying fallback...", dev, size, e)
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            raise  # non-OOM error — propagate

    raise RuntimeError("Whisper: all fallback configs failed")


# ── Audio preprocessing ───────────────────────────────────────────────────────

def _preprocess_wav(audio_bytes: bytes) -> bytes:
    """
    Peak-normalize to -3 dB and apply a single-pole 80 Hz high-pass filter.
    Non-WAV or malformed audio is returned unchanged.
    """
    if len(audio_bytes) < 44 or audio_bytes[:4] != b'RIFF':
        return audio_bytes
    try:
        header = audio_bytes[:44]
        pcm    = audio_bytes[44:]

        sample_rate    = struct.unpack_from('<I', header, 24)[0]
        bits           = struct.unpack_from('<H', header, 34)[0]
        if bits != 16:
            return audio_bytes

        n = len(pcm) // 2
        samples = list(struct.unpack(f'<{n}h', pcm[:n * 2]))
        if not samples:
            return audio_bytes

        # 1) Peak-normalize to -3 dB
        peak   = max(abs(s) for s in samples) or 1
        target = int(32767 * 0.707)
        if peak < target * 0.5:
            gain    = target / peak
            samples = [max(-32768, min(32767, int(s * gain))) for s in samples]

        # 2) 80 Hz high-pass (single-pole IIR)
        rc   = 1.0 / (2.0 * math.pi * 80.0)
        dt   = 1.0 / sample_rate
        a    = rc / (rc + dt)
        prev_in = prev_out = 0.0
        filt = []
        for s in samples:
            out     = a * (prev_out + s - prev_in)
            prev_in = s; prev_out = out
            filt.append(max(-32768, min(32767, int(out))))

        pcm_out    = struct.pack(f'<{len(filt)}h', *filt)
        new_header = bytearray(header)
        struct.pack_into('<I', new_header, 4,  36 + len(pcm_out))
        struct.pack_into('<I', new_header, 40, len(pcm_out))
        return bytes(new_header) + pcm_out

    except Exception as e:
        log.debug("Audio preprocess skipped: %s", e)
        return audio_bytes


# ── Hallucination / confidence filtering ─────────────────────────────────────

_HALLUCINATIONS = {
    "thank you", "thanks", "thank you for watching", "thanks for watching",
    "you", "bye", "bye bye", "goodbye", "the end", "hmm",
    "subscribe", "like and subscribe", "please subscribe",
    "thank you for listening", "thanks for listening",
    "see you next time", "see you later", "see you in the next video",
    "i'll see you in the next one", "peace", "so", "okay", "ok",
    "oh", "uh", "um", "ah", "huh", "yeah", "yep", "nope",
    "music", "applause", "laughter", "silence", "...", ".", ",", "!", "?",
    "foreign", "subtitles by", "translated by", "copyright",
    "all rights reserved", "continue", "to be continued",
    "www", "http", "one", "two", "1", "2",
    "i", "i i", "i i i", "he", "she", "it",
    "the", "a", "and", "is", "was",
}

_MIN_AVG_LOGPROB   = -0.65
_MAX_NO_SPEECH     = 0.45
# No word-count floor here — single-word "Aura" must pass for wake detection


# ── Transcription ─────────────────────────────────────────────────────────────

async def transcribe(audio_b64: str, mime_type: str = "audio/wav") -> str | None:
    try:
        audio_bytes = base64.b64decode(audio_b64)

        if "wav" in mime_type:
            audio_bytes = _preprocess_wav(audio_bytes)

        suffix = ".wav" if "wav" in mime_type else ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _transcribe_sync, tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    except Exception as e:
        log.warning("Whisper transcription failed: %s", e)
        return None


def _transcribe_sync(file_path: str) -> str | None:
    model = _get_model()

    # Larger model gets higher beam width for better accuracy
    beam = 5 if "large" in _model_size else 5
    patience = 2.0 if "large" in _model_size else 1.5

    segments, info = model.transcribe(
        file_path,
        language="en",
        beam_size=beam,
        best_of=1,              # best_of>1 only helps when temperature>0 (sampling)
        patience=patience,
        condition_on_previous_text=False,
        initial_prompt="Transcribe exactly what is said.",
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=200,
            speech_pad_ms=400,
            threshold=0.35,
        ),
        word_timestamps=True,
        temperature=0.0,        # greedy decoding — fastest, most deterministic
    )

    parts       = []
    total_lp    = 0.0
    n_segs      = 0

    for seg in segments:
        if seg.no_speech_prob > _MAX_NO_SPEECH:
            log.debug("Dropped (no_speech=%.2f): %s", seg.no_speech_prob, seg.text[:40])
            continue
        if seg.avg_logprob < _MIN_AVG_LOGPROB:
            log.debug("Dropped (logprob=%.2f): %s", seg.avg_logprob, seg.text[:40])
            continue
        txt = seg.text.strip()
        if txt:
            parts.append(txt)
            total_lp += seg.avg_logprob
            n_segs   += 1

    if not parts:
        return None

    full = " ".join(parts).strip()

    # Hallucination exact-match filter
    clean = full.lower().strip(".,!? ")
    if clean in _HALLUCINATIONS:
        log.debug("Filtered hallucination: %s", full)
        return None

    words = full.split()

    # Repetition filter (Whisper loops same phrase on noise)
    if len(words) >= 6:
        half       = len(words) // 2
        first_half = " ".join(words[:half]).lower()
        second_half = " ".join(words[half:half * 2]).lower()
        if SequenceMatcher(None, first_half, second_half).ratio() > 0.75:
            log.info("Filtered repetition: %s", full[:80])
            return None

    avg_conf = total_lp / n_segs if n_segs else 0

    # Low-confidence overall rejection
    if avg_conf < -0.70:
        log.info("Filtered low-confidence (%.2f): %s", avg_conf, full[:80])
        return None

    log.info("Whisper [%s/%s conf=%.2f]: %s", _model_size, _model_device, avg_conf, full[:120])
    return full


async def transcribe_passive(audio_b64: str) -> str | None:
    """
    Permissive transcription for always-on / wake-word audio.
    Looser confidence thresholds and no word-count filtering —
    "Aura" alone must be detectable.
    """
    try:
        audio_bytes = base64.b64decode(audio_b64)
        audio_bytes = _preprocess_wav(audio_bytes)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _transcribe_passive_sync, tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception as e:
        log.warning("Whisper passive transcription failed: %s", e)
        return None


def _transcribe_passive_sync(file_path: str) -> str | None:
    """Permissive sync transcription for wake word detection."""
    model = _get_model()

    segments, _ = model.transcribe(
        file_path,
        language="en",
        beam_size=3,            # fast — latency matters for wake detection
        best_of=1,
        patience=1.0,
        condition_on_previous_text=False,
        initial_prompt="Hey Aura.",   # minimal prompt, just primes the wake phrase
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=150,
            speech_pad_ms=300,
            threshold=0.30,     # very sensitive — catch whispered "Aura"
        ),
        word_timestamps=False,
        temperature=0.0,
    )

    parts = []
    for seg in segments:
        # Very permissive: only drop if nearly certain it's not speech
        if seg.no_speech_prob > 0.75:
            continue
        if seg.avg_logprob < -1.1:
            continue
        txt = seg.text.strip()
        if txt:
            parts.append(txt)

    if not parts:
        return None

    full = " ".join(parts).strip()

    # Still drop known noise hallucinations
    clean = full.lower().strip(".,!? ")
    if clean in {"thank you", "thanks for watching", "bye", "music", "silence",
                 "applause", "foreign", "subtitles by", "...", ".", ","}:
        return None

    if len(full) < 2:
        return None

    log.info("Whisper passive → %r", full[:80])
    return full
