/**
 * VAD AudioWorklet processor — runs on dedicated high-priority audio thread.
 * Accumulates 128-sample render quanta into 4096-sample chunks, computes RMS,
 * and posts {rms, pcm} to the main thread.
 */
class VADProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunks = [];
    this._buffered = 0;
    this._chunkSize = 4096; // ~256ms at 16kHz
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;

    // Convert float32 quantum → int16
    const int16 = new Int16Array(ch.length);
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      int16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }

    this._chunks.push(int16);
    this._buffered += int16.length;

    if (this._buffered >= this._chunkSize) {
      const merged = new Int16Array(this._buffered);
      let off = 0;
      for (const c of this._chunks) { merged.set(c, off); off += c.length; }
      this._chunks = [];
      this._buffered = 0;

      // RMS over the chunk
      let sum = 0;
      for (let i = 0; i < merged.length; i++) sum += (merged[i] / 32768) ** 2;
      const rms = Math.sqrt(sum / merged.length);

      this.port.postMessage({ rms, pcm: merged.buffer }, [merged.buffer]);
    }

    return true;
  }
}

registerProcessor('vad-processor', VADProcessor);
