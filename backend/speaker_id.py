"""
Speaker ID — real biometric speaker verification via d-vector embeddings.

Replaces the previous "ask Gemini to describe the voice in prose" approach
(which was not actually identity verification) with resemblyzer's pretrained
VoiceEncoder: each utterance maps to a 256-d embedding, and speakers are
compared by cosine similarity of their mean embeddings.

Audio decoding is done with ffmpeg (already a project dependency), so any
container the browser produces (WebM/Opus, WAV, etc.) is accepted and
normalized to 16 kHz mono float32 before embedding.

Gracefully degrades: if resemblyzer/ffmpeg are unavailable, `available` is
False and callers fall back to their previous behavior.
"""

from __future__ import annotations

import logging
import shutil
import subprocess

import numpy as np

log = logging.getLogger("aura.speaker")

# Cosine-similarity threshold for "same speaker". resemblyzer embeddings for
# the same speaker typically score > 0.80; different speakers < 0.70.
DEFAULT_THRESHOLD = 0.75
_TARGET_SR = 16000


class SpeakerVerifier:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        self.threshold = threshold
        self._encoder = None
        self._load_failed = False

    # ── availability ─────────────────────────────────────────────────────────
    @property
    def available(self) -> bool:
        if self._load_failed:
            return False
        if shutil.which("ffmpeg") is None:
            return False
        return self._get_encoder() is not None

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        if self._load_failed:
            return None
        try:
            from resemblyzer import VoiceEncoder
            self._encoder = VoiceEncoder(verbose=False)
            log.info("Speaker verifier: resemblyzer VoiceEncoder loaded on %s", self._encoder.device)
        except Exception as e:
            log.warning("Speaker verifier unavailable (resemblyzer load failed): %s", e)
            self._load_failed = True
            self._encoder = None
        return self._encoder

    # ── audio decode ─────────────────────────────────────────────────────────
    @staticmethod
    def _decode_to_16k_mono(audio_bytes: bytes) -> np.ndarray | None:
        """Decode arbitrary audio bytes → float32 mono waveform at 16 kHz via ffmpeg."""
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0",
                    "-f", "f32le", "-acodec", "pcm_f32le",
                    "-ac", "1", "-ar", str(_TARGET_SR),
                    "pipe:1",
                ],
                input=audio_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            if proc.returncode != 0 or not proc.stdout:
                log.debug("ffmpeg decode failed: %s", proc.stderr.decode("utf-8", "replace")[:200])
                return None
            wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return wav if wav.size else None
        except Exception as e:
            log.debug("Audio decode error: %s", e)
            return None

    # ── embedding ────────────────────────────────────────────────────────────
    def embed(self, audio_bytes: bytes) -> np.ndarray | None:
        """Return a normalized speaker embedding for the utterance, or None."""
        encoder = self._get_encoder()
        if encoder is None:
            return None
        wav = self._decode_to_16k_mono(audio_bytes)
        if wav is None or wav.size < _TARGET_SR // 2:  # need at least ~0.5s
            log.debug("Speaker embed: audio too short or undecodable")
            return None
        try:
            from resemblyzer import preprocess_wav
            # wav is already 16 kHz mono float32 — preprocess normalizes + trims silence.
            processed = preprocess_wav(wav, source_sr=_TARGET_SR)
            if processed.size < _TARGET_SR // 4:
                # VAD trimmed almost everything — embed the raw waveform instead.
                processed = wav
            emb = encoder.embed_utterance(processed)
            return np.asarray(emb, dtype=np.float32)
        except Exception as e:
            log.warning("Speaker embedding failed: %s", e)
            return None

    # ── comparison ───────────────────────────────────────────────────────────
    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def score(self, enrolled: np.ndarray, sample_bytes: bytes) -> float | None:
        """Cosine similarity between an enrolled embedding and a new sample."""
        emb = self.embed(sample_bytes)
        if emb is None:
            return None
        return self.cosine(enrolled, emb)
