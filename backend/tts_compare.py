"""
Offline TTS Benchmark — Qwen3-TTS 1.7B vs VibeVoice-Realtime 0.5B
Measures: time-to-first-audio, total latency, RTF, audio quality proxy.
Run from the backend/ directory with the venv active.
"""

import asyncio
import gc
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

TEST_SENTENCES = [
    ("short",  "Hey! What's up? How's your day going so far?"),
    ("medium", "I've been looking at your code — the architecture is pretty clean. "
               "There are a few spots where we could optimize the database queries. "
               "Want me to take a closer look?"),
    ("long",   "So I was thinking about your project structure and I have some suggestions. "
               "First, we should split the monolithic service into smaller microservices. "
               "The authentication layer could be its own module, and the data processing "
               "pipeline would benefit from being fully async. Also, I noticed you're not "
               "using connection pooling for your database connections, which could explain "
               "the latency spikes you mentioned. Should I draft up a refactoring plan?"),
]

RUNS = 2          # warm-up + measure
OUTPUT_DIR = Path(__file__).parent / "tts_benchmark_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────

def gpu_mem_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    return 0.0


def audio_stats(wav_bytes: bytes) -> dict:
    buf = io.BytesIO(wav_bytes)
    try:
        data, sr = sf.read(buf, dtype="float32")
        duration = len(data) / sr if data.ndim == 1 else data.shape[0] / sr
        rms = float(np.sqrt(np.mean(data ** 2)))
        return {"duration_s": round(duration, 3), "sample_rate": sr, "rms": round(rms, 4)}
    except Exception as e:
        return {"duration_s": 0, "sample_rate": 0, "rms": 0, "error": str(e)}


async def benchmark_engine(name: str, engine, synthesize_fn) -> list[dict]:
    results = []
    for label, text in TEST_SENTENCES:
        row = {"engine": name, "sentence": label, "chars": len(text)}
        timings = []
        audio_info = {}

        for run in range(RUNS):
            mem_before = gpu_mem_mb()
            t0 = time.perf_counter()
            wav_bytes = await synthesize_fn(text)
            elapsed = time.perf_counter() - t0
            mem_after = gpu_mem_mb()

            if wav_bytes:
                audio_info = audio_stats(wav_bytes)
                if run == RUNS - 1:
                    out_path = OUTPUT_DIR / f"{name}_{label}_run{run}.wav"
                    out_path.write_bytes(wav_bytes)
            timings.append(elapsed)

        best = min(timings)
        row["latency_s"]  = round(best, 3)
        row["vram_delta"]  = round(mem_after - mem_before, 1)
        row.update(audio_info)
        if audio_info.get("duration_s", 0) > 0:
            row["rtf"] = round(best / audio_info["duration_s"], 3)  # <1 = faster than realtime
        else:
            row["rtf"] = None
        results.append(row)
        print(f"  [{name}] {label:6s} → {best:.3f}s latency | "
              f"audio {audio_info.get('duration_s', '?')}s | "
              f"RTF {row.get('rtf', '?')}")
    return results


# ─── Qwen3-TTS ───────────────────────────────────────────────────────────────

async def run_qwen():
    print("\n── Qwen3-TTS 1.7B ──────────────────────────────────")
    from qwen_tts_engine import QwenTTSEngine
    engine = QwenTTSEngine()
    ok = await engine.ensure_loaded()
    if not ok:
        print("  SKIP — Qwen3-TTS failed to load (likely OOM). Free VRAM and retry.")
        return []

    async def synth(text):
        return await engine.synthesize(text, mood="idle")

    results = await benchmark_engine("qwen3-tts-1.7b", engine, synth)
    await engine.unload()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ─── VibeVoice-Realtime ───────────────────────────────────────────────────────

async def run_vibevoice():
    print("\n── VibeVoice-Realtime 0.5B ─────────────────────────")
    from vibevoice_tts_engine import VibeVoiceTTSEngine
    engine = VibeVoiceTTSEngine()
    ok = await engine.ensure_loaded()
    if not ok:
        print("  SKIP — VibeVoice failed to load (likely OOM). Free VRAM and retry.")
        return []

    async def synth(text):
        return await engine.synthesize(text, mood="idle")

    results = await benchmark_engine("vibevoice-0.5b", engine, synth)
    await engine.unload()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ─── Report ───────────────────────────────────────────────────────────────────

def print_report(all_results: list[dict]):
    engines = sorted({r["engine"] for r in all_results})
    labels  = [l for l, _ in TEST_SENTENCES]

    col = 22
    head = f"{'Metric':<18}" + "".join(f"{e:>{col}}" for e in engines)
    print("\n" + "═" * (18 + col * len(engines)))
    print("  BENCHMARK RESULTS")
    print("═" * (18 + col * len(engines)))
    print(head)
    print("─" * (18 + col * len(engines)))

    for label in labels:
        rows = {r["engine"]: r for r in all_results if r["sentence"] == label}
        print(f"\n  [{label.upper()}]")
        for metric, key, fmt in [
            ("Latency (s)",   "latency_s",   ".3f"),
            ("Audio dur (s)", "duration_s",  ".3f"),
            ("RTF",           "rtf",         ".3f"),
            ("VRAM delta MB", "vram_delta",  ".1f"),
        ]:
            line = f"  {metric:<16}"
            for e in engines:
                val = rows.get(e, {}).get(key)
                line += f"{format(val, fmt) if val is not None else 'N/A':>{col}}"
            print(line)

    # Winner summary
    print("\n" + "─" * (18 + col * len(engines)))
    print("  WINNER SUMMARY")
    for label in labels:
        rows = {r["engine"]: r for r in all_results if r["sentence"] == label}
        fastest = min(rows, key=lambda e: rows[e].get("latency_s", 9999))
        best_rtf = min(rows, key=lambda e: rows[e].get("rtf") or 9999)
        print(f"  [{label}]  fastest={fastest}  best-RTF={best_rtf}")

    print("═" * (18 + col * len(engines)))
    print(f"\n  Audio samples saved to: {OUTPUT_DIR}")


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main():
    print("=" * 60)
    print("  Offline TTS Benchmark — Qwen3-TTS vs VibeVoice-Realtime")
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    all_results = []
    all_results += await run_qwen()
    all_results += await run_vibevoice()
    print_report(all_results)


if __name__ == "__main__":
    asyncio.run(main())
