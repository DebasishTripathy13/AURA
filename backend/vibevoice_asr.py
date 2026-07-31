"""
VibeVoice ASR Engine — Long-form speech recognition using microsoft/VibeVoice-ASR-7B.
Drop-in companion to whisper_asr.py — same transcribe(audio_b64, mime_type) interface.

Features:
- 60-minute single-pass processing (vs Whisper's chunked approach)
- Speaker diarization + timestamps in structured output
- Supports 50+ languages natively
- Runs locally on CUDA (bfloat16, SDPA attention)

Requires: pip install transformers torch torchaudio soundfile
Model: microsoft/VibeVoice-ASR-7B (auto-downloaded on first use, ~14 GB)
"""

import asyncio
import base64
import io
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

log = logging.getLogger("aura.vibevoice_asr")

VIBEVOICE_ASR_MODEL = os.getenv("VIBEVOICE_ASR_MODEL", "microsoft/VibeVoice-ASR-7B")
TARGET_SR = 24_000

_model = None
_processor = None
_device = None


def _get_model():
    global _model, _processor, _device
    if _model is not None:
        return _model, _processor, _device

    import torch
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if _device == "cuda" else torch.float32
    attn = "sdpa"

    log.info("Loading VibeVoice ASR model: %s on %s", VIBEVOICE_ASR_MODEL, _device)
    _processor = VibeVoiceASRProcessor.from_pretrained(
        VIBEVOICE_ASR_MODEL,
        language_model_pretrained_name="Qwen/Qwen2.5-7B",
    )
    _model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        VIBEVOICE_ASR_MODEL,
        dtype=dtype,
        attn_implementation=attn,
        trust_remote_code=True,
    ).to(_device)
    _model.eval()
    log.info("VibeVoice ASR ready on %s", _device)
    return _model, _processor, _device


def _decode_audio(audio_b64: str, mime_type: str = "audio/webm") -> np.ndarray:
    """Decode base64 audio → float32 numpy array at TARGET_SR."""
    import soundfile as sf
    import torchaudio

    raw = base64.b64decode(audio_b64)
    with tempfile.NamedTemporaryFile(suffix=_ext(mime_type), delete=False) as f:
        f.write(raw)
        tmp_path = f.name

    try:
        waveform, sr = torchaudio.load(tmp_path)
        if sr != TARGET_SR:
            waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
        # Mix to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.squeeze().numpy().astype(np.float32)
    finally:
        os.unlink(tmp_path)


def _ext(mime: str) -> str:
    mapping = {
        "audio/webm": ".webm",
        "audio/ogg": ".ogg",
        "audio/wav": ".wav",
        "audio/mp3": ".mp3",
        "audio/mpeg": ".mp3",
        "audio/flac": ".flac",
    }
    return mapping.get(mime, ".webm")


def _run_inference(audio: np.ndarray) -> str:
    import torch

    model, processor, device = _get_model()

    inputs = processor(
        audio=[(audio, TARGET_SR)],
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            pad_token_id=processor.pad_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            do_sample=False,
        )

    input_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0, input_len:]
    raw_text = processor.decode(generated_ids, skip_special_tokens=True)

    # Try to extract plain text from structured output
    try:
        segments = processor.post_process_transcription(raw_text)
        if segments:
            return " ".join(s.get("text", "").strip() for s in segments if s.get("text"))
    except Exception:
        pass
    return raw_text.strip()


async def transcribe(audio_b64: str, mime_type: str = "audio/webm") -> str:
    """
    Transcribe base64-encoded audio. Returns plain text transcript.
    Falls back gracefully if model unavailable.
    """
    if not audio_b64:
        return ""

    try:
        loop = asyncio.get_event_loop()
        audio = await loop.run_in_executor(None, _decode_audio, audio_b64, mime_type)
        text = await loop.run_in_executor(None, _run_inference, audio)
        log.info("VibeVoice ASR: %s", text[:80])
        return text
    except Exception as e:
        log.error("VibeVoice ASR error: %s", e)
        return ""


def is_available() -> bool:
    """Quick check — returns True if vibevoice package is importable."""
    try:
        from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
        return True
    except ImportError:
        return False
