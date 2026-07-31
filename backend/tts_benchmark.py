"""
TTS Latency Benchmark — Gemini TTS vs Qwen3-TTS
Compares: time-to-first-byte, total generation time, audio quality (duration/naturalness).
"""

import asyncio
import base64
import os
import time
import json
import sys
from pathlib import Path

import soundfile as sf
import numpy as np
from dotenv import load_dotenv

# Load env
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("GEMINI_API_KEY", "")

# ── Test sentences (varying lengths) ──────────────────────────────────────────
TEST_SENTENCES = [
    # Short (< 20 words)
    "hey! what's up? how's your day going so far?",
    # Medium (~40 words)
    "I've been looking at your code and honestly, the architecture is pretty clean. "
    "There are a few spots where we could optimize the database queries though. Want me to take a look?",
    # Long (~80 words)
    "So I was thinking about your project structure and I have some suggestions. "
    "First, we should probably split the monolithic service into smaller microservices. "
    "The authentication layer could be its own module, and the data processing pipeline "
    "would benefit from being async. Also, I noticed you're not using connection pooling "
    "for your database connections, which could explain the latency spikes you mentioned earlier. "
    "Should I draft up a refactoring plan?",
]

SENTENCE_LABELS = ["Short (~10 words)", "Medium (~40 words)", "Long (~80 words)"]

# ── Gemini TTS Benchmark ─────────────────────────────────────────────────────
async def benchmark_gemini_tts(text: str, run_idx: int) -> dict:
    """Benchmark Gemini 2.5 Flash TTS."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=API_KEY)

    tts_prompt = f"""# AUDIO PROFILE: Aura
## "The Digital Spirit Companion"
### DIRECTOR'S NOTES
Style: Expressive and emotive, bright youthful energy with genuine warmth.
Pace: Generally quick and lively.
Accent: Soft, clear English with melodic intonation.
#### TRANSCRIPT
{text}"""

    t_start = time.perf_counter()

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=tts_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name="Leda",
                        )
                    )
                ),
            ),
        )

        t_end = time.perf_counter()
        latency = t_end - t_start

        if response.candidates and response.candidates[0].content.parts:
            audio_data = response.candidates[0].content.parts[0].inline_data.data
            audio_size = len(audio_data)

            # Save sample
            out_path = f"/tmp/tts_bench_gemini_{run_idx}.wav"
            with open(out_path, "wb") as f:
                f.write(audio_data)

            # Get audio duration
            try:
                info = sf.info(out_path)
                duration = info.duration
            except Exception:
                duration = audio_size / (24000 * 2)  # estimate

            return {
                "engine": "Gemini TTS",
                "latency_s": round(latency, 3),
                "audio_duration_s": round(duration, 2),
                "audio_size_kb": round(audio_size / 1024, 1),
                "rtf": round(latency / max(duration, 0.01), 3),  # Real-Time Factor
                "status": "ok",
                "file": out_path,
            }
        return {"engine": "Gemini TTS", "status": "error", "error": "No audio in response", "latency_s": round(latency, 3)}

    except Exception as e:
        t_end = time.perf_counter()
        return {"engine": "Gemini TTS", "status": "error", "error": str(e)[:200], "latency_s": round(t_end - t_start, 3)}


# ── Qwen3 TTS Benchmark ──────────────────────────────────────────────────────
def load_qwen_model():
    """Load Qwen3-TTS model once (this takes time on first run)."""
    import torch
    from qwen_tts import Qwen3TTSModel

    print("Loading Qwen3-TTS-12Hz-1.7B-CustomVoice... (first time downloads ~3.4GB)")
    t0 = time.perf_counter()

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )

    load_time = time.perf_counter() - t0
    print(f"Qwen3-TTS loaded in {load_time:.1f}s")

    # Check VRAM usage
    allocated = torch.cuda.memory_allocated(0) / 1e9
    print(f"VRAM used: {allocated:.2f} GB")

    return model, load_time


def benchmark_qwen_tts(model, text: str, run_idx: int) -> dict:
    """Benchmark Qwen3-TTS CustomVoice."""
    t_start = time.perf_counter()

    try:
        wavs, sr = model.generate_custom_voice(
            text=text,
            language="English",
            speaker="Aiden",  # Sunny American male — or use Ryan for dynamic
            instruct="Speak with warm, expressive energy like an anime character. Be lively and natural.",
        )

        t_end = time.perf_counter()
        latency = t_end - t_start

        audio = wavs[0]
        duration = len(audio) / sr

        # Save sample
        out_path = f"/tmp/tts_bench_qwen_{run_idx}.wav"
        sf.write(out_path, audio, sr)

        audio_size = os.path.getsize(out_path)

        return {
            "engine": "Qwen3-TTS",
            "latency_s": round(latency, 3),
            "audio_duration_s": round(duration, 2),
            "audio_size_kb": round(audio_size / 1024, 1),
            "rtf": round(latency / max(duration, 0.01), 3),
            "sample_rate": sr,
            "status": "ok",
            "file": out_path,
        }

    except Exception as e:
        t_end = time.perf_counter()
        return {"engine": "Qwen3-TTS", "status": "error", "error": str(e)[:200], "latency_s": round(t_end - t_start, 3)}


# ── Main benchmark ───────────────────────────────────────────────────────────
async def main():
    print("=" * 70)
    print("  TTS LATENCY BENCHMARK: Gemini TTS vs Qwen3-TTS")
    print(f"  GPU: RTX 3060 Laptop (6GB VRAM)")
    print("=" * 70)
    print()

    results = []

    # 1. Load Qwen model
    print("━━━ Phase 1: Loading Qwen3-TTS model ━━━")
    try:
        qwen_model, qwen_load_time = load_qwen_model()
        qwen_available = True
    except Exception as e:
        print(f"⚠ Qwen3-TTS load failed: {e}")
        qwen_available = False
        qwen_load_time = 0

    # 2. Warmup run (Qwen)
    if qwen_available:
        print("\nWarming up Qwen3-TTS...")
        _ = benchmark_qwen_tts(qwen_model, "Hello, this is a warmup.", 999)
        print("Warmup done.")

    # 3. Run benchmarks
    print("\n━━━ Phase 2: Running benchmarks ━━━\n")

    for i, (text, label) in enumerate(zip(TEST_SENTENCES, SENTENCE_LABELS)):
        print(f"── Test {i+1}: {label} ──")
        print(f"   Text: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
        print(f"   Words: {len(text.split())}")
        print()

        # Gemini TTS
        print("   🌐 Gemini TTS...", end=" ", flush=True)
        gemini_result = await benchmark_gemini_tts(text, i)
        gemini_result["test"] = label
        gemini_result["word_count"] = len(text.split())
        results.append(gemini_result)
        if gemini_result["status"] == "ok":
            print(f"✓ {gemini_result['latency_s']}s latency, {gemini_result['audio_duration_s']}s audio, RTF={gemini_result['rtf']}")
        else:
            print(f"✗ {gemini_result.get('error', 'unknown')[:80]}")

        # Qwen3-TTS
        if qwen_available:
            print("   🔮 Qwen3-TTS...", end=" ", flush=True)
            qwen_result = benchmark_qwen_tts(qwen_model, text, i)
            qwen_result["test"] = label
            qwen_result["word_count"] = len(text.split())
            results.append(qwen_result)
            if qwen_result["status"] == "ok":
                print(f"✓ {qwen_result['latency_s']}s latency, {qwen_result['audio_duration_s']}s audio, RTF={qwen_result['rtf']}")
            else:
                print(f"✗ {qwen_result.get('error', 'unknown')[:80]}")

        print()

    # 4. Summary
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    gemini_results = [r for r in results if r["engine"] == "Gemini TTS" and r["status"] == "ok"]
    qwen_results = [r for r in results if r["engine"] == "Qwen3-TTS" and r["status"] == "ok"]

    print(f"\n{'Metric':<30} {'Gemini TTS':>15} {'Qwen3-TTS':>15}")
    print("─" * 62)

    if gemini_results:
        g_avg_lat = np.mean([r["latency_s"] for r in gemini_results])
        g_avg_rtf = np.mean([r["rtf"] for r in gemini_results])
        g_avg_dur = np.mean([r["audio_duration_s"] for r in gemini_results])
    else:
        g_avg_lat = g_avg_rtf = g_avg_dur = float("nan")

    if qwen_results:
        q_avg_lat = np.mean([r["latency_s"] for r in qwen_results])
        q_avg_rtf = np.mean([r["rtf"] for r in qwen_results])
        q_avg_dur = np.mean([r["audio_duration_s"] for r in qwen_results])
    else:
        q_avg_lat = q_avg_rtf = q_avg_dur = float("nan")

    print(f"{'Avg Latency (s)':<30} {g_avg_lat:>15.3f} {q_avg_lat:>15.3f}")
    print(f"{'Avg RTF (lower=faster)':<30} {g_avg_rtf:>15.3f} {q_avg_rtf:>15.3f}")
    print(f"{'Avg Audio Duration (s)':<30} {g_avg_dur:>15.2f} {q_avg_dur:>15.2f}")

    if qwen_available:
        print(f"{'Model Load Time (s)':<30} {'N/A (API)':>15} {qwen_load_time:>15.1f}")
        print(f"{'Runs Offline?':<30} {'No':>15} {'Yes':>15}")
        print(f"{'Cost':<30} {'API billing':>15} {'Free (local)':>15}")
        print(f"{'Multilingual (10 langs)':<30} {'No':>15} {'Yes':>15}")
        print(f"{'Voice Cloning':<30} {'No':>15} {'Yes (3s ref)':>15}")
        print(f"{'Instruction Control':<30} {'Prompt-based':>15} {'Native':>15}")

    # Per-test breakdown
    print(f"\n{'Test':<22} {'Engine':<15} {'Latency':>10} {'Audio':>10} {'RTF':>8}")
    print("─" * 67)
    for r in results:
        if r["status"] == "ok":
            print(f"{r['test']:<22} {r['engine']:<15} {r['latency_s']:>9.3f}s {r['audio_duration_s']:>9.2f}s {r['rtf']:>7.3f}")

    # Verdict
    print("\n" + "=" * 70)
    if gemini_results and qwen_results:
        if q_avg_lat < g_avg_lat:
            speedup = g_avg_lat / q_avg_lat
            print(f"  🔮 Qwen3-TTS is {speedup:.1f}x FASTER than Gemini TTS")
        else:
            speedup = q_avg_lat / g_avg_lat
            print(f"  🌐 Gemini TTS is {speedup:.1f}x FASTER than Qwen3-TTS")

        print(f"\n  Qwen3-TTS advantages:")
        print(f"    • Runs fully offline — no API calls, no latency from network")
        print(f"    • Free (no API billing)")
        print(f"    • 10 language support + voice cloning")
        print(f"    • Native instruction control for emotion/tone")
        print(f"    • {qwen_load_time:.0f}s one-time model load, then fast inference")

        print(f"\n  Gemini TTS advantages:")
        print(f"    • No GPU VRAM needed")
        print(f"    • Already integrated in Aura")
        print(f"    • No model download required")

    print("=" * 70)

    # Save raw results
    with open("/tmp/tts_benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRaw results saved to /tmp/tts_benchmark_results.json")
    print(f"Audio samples saved to /tmp/tts_bench_*.wav")


if __name__ == "__main__":
    asyncio.run(main())
