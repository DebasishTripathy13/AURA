/**
 * Aura Chat UI — Handles messaging, always-on voice, camera awareness, TTS playback.
 * v2: wake word, VAD, continuous camera, voice enrollment
 */

// ── DOM refs ─────────────────────────────────────────────────────────────────
const messagesEl = document.getElementById('messages');
const inputText = document.getElementById('input-text');
const btnSend = document.getElementById('btn-send');
const btnVoice = document.getElementById('btn-voice');
const btnCamera = document.getElementById('btn-camera');
const btnScreen = document.getElementById('btn-screen');
const btnMinimize = document.getElementById('btn-minimize');
const btnEnroll = document.getElementById('btn-enroll');
const statusDot = document.getElementById('status-dot');
const moodBadge = document.getElementById('mood-badge');
const micIndicator = document.getElementById('mic-indicator');
const typingIndicator = document.getElementById('typing-indicator');
const ttsPlayer = document.getElementById('tts-player');
const cameraPanel = document.getElementById('camera-panel');
const cameraVideo = document.getElementById('camera-video');
const cameraSnap = document.getElementById('camera-snap');
const modelSelect = document.getElementById('model-select');
const asrSelect = document.getElementById('asr-select');

// ── State ────────────────────────────────────────────────────────────────────
let ws = null;
let isRecording = false;    // push-to-talk recording
let mediaRecorder = null;
let audioChunks = [];
let cameraStream = null;
let currentStreamText = '';
let isLiveMode = false;
let liveAudioContext = null;
let liveMediaStream = null;
let liveProcessor = null;
let livePlayQueue = [];

// Always-on mic state
let alwaysOnStream    = null;
let alwaysOnContext   = null;
let alwaysOnWorklet   = null;        // AudioWorkletNode (replaces deprecated ScriptProcessor)
let isAlwaysOnActive  = false;

// VAD state
let vadBuffer         = [];
let isSpeaking        = false;
let silenceFrames     = 0;
let preRollBuffer     = [];

// VAD tuning
let VAD_THRESHOLD         = 0.018;  // updated after adaptive calibration
const SILENCE_FRAMES_TO_STOP = 5;   // ~1.3s at 256ms/frame — snappy cutoff
const MAX_SPEECH_FRAMES      = 75;  // ~19s hard limit
const PRE_ROLL_FRAMES        = 5;   // 5 × 256ms = 1.28s of pre-roll
const MIN_SPEECH_BYTES       = 12800; // 400ms minimum (was 200ms)

// Adaptive calibration
let _calSamples     = [];
const _CAL_FRAMES   = 12;           // calibrate over ~3 seconds
let _calibrated     = false;

// ── WebSocket ────────────────────────────────────────────────────────────────
function connectWebSocket() {
  ws = new WebSocket('ws://127.0.0.1:8765/ws');

  ws.onopen = () => {
    statusDot.classList.remove('disconnected');
    console.log('Chat connected to backend');
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    handleMessage(msg);
  };

  ws.onclose = () => {
    statusDot.classList.add('disconnected');
    setTimeout(connectWebSocket, 3000);
  };

  ws.onerror = () => ws.close();
}

function sendToBackend(data) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(data));
  }
}

// ── Message handling ─────────────────────────────────────────────────────────
function handleMessage(msg) {
  switch (msg.type) {
    case 'mood':
      updateMood(msg.mood);
      forwardToCompanion(msg);
      break;

    case 'status': {
      const typingText = document.getElementById('typing-text');
      if (msg.status === 'thinking') {
        typingIndicator.classList.remove('hidden');
        if (typingText) typingText.textContent = 'Aura is thinking';
      } else if (msg.status === 'listening') {
        typingIndicator.classList.remove('hidden');
        if (typingText) typingText.textContent = 'Listening…';
      }
      forwardToCompanion(msg);
      break;
    }

    case 'stream':
      currentStreamText = msg.text;
      updateStreamMessage(currentStreamText);
      break;

    case 'response':
      typingIndicator.classList.add('hidden');
      finalizeStreamMessage(msg.text);
      currentStreamText = '';
      if (msg.mood) updateMood(msg.mood);
      forwardToCompanion(msg);
      break;

    case 'proactive':
      addMessage('proactive', msg.text);
      forwardToCompanion(msg);
      break;

    case 'skill':
      addMessage('skill', `${msg.name}(${JSON.stringify(msg.args).slice(0, 60)}) → ${msg.result?.message || 'done'}`);
      break;

    // ── Self-improvement loop (Phase 3) surfaced to the user ──
    case 'self_heal':
      addMessage('skill', msg.status === 'healed'
        ? `🩹 Self-healed skill "${msg.skill}" (repair #${msg.heal_count})`
        : `🩹 Tried to repair "${msg.skill}" but couldn't auto-fix it`);
      break;

    case 'self_learn':
      addMessage('skill', msg.auto && msg.created
        ? `🌱 Learned a new skill "${msg.created}" from a command you repeat (×${msg.count})`
        : `🌱 Noticed a repeated command (×${msg.count}) — I can turn it into a skill: ${String(msg.example).slice(0, 60)}`);
      break;

    case 'tts':
      playTTS(msg.audio);
      break;

    case 'tts_chunk':
      if (!msg.done && msg.audio) queueTTSChunk(msg.audio);
      break;

    case 'transcript':
      addMessage('user', `🎤 ${msg.text}`);
      break;

    case 'camera_analysis':
      addMessage('bot', `📸 ${msg.text}`);
      break;

    case 'image_generated':
      addImageMessage(msg.image, msg.prompt);
      break;

    case 'live_started':
      isLiveMode = true;
      addMessage('bot', '🎙️ Live voice mode active — speak freely!');
      btnVoice.classList.add('live-active');
      break;

    case 'live_stopped':
      isLiveMode = false;
      addMessage('bot', '🎙️ Live voice session ended.');
      btnVoice.classList.remove('live-active');
      stopLiveAudioCapture();
      break;

    case 'live_audio':
      playLiveAudio(msg.audio);
      break;

    case 'live_text':
      updateStreamMessage(msg.text);
      break;

    case 'live_turn_complete':
      if (currentStreamText) {
        finalizeStreamMessage(currentStreamText);
        currentStreamText = '';
      }
      break;

    case 'live_interrupted':
      // Gemini was interrupted by user speech — clear playback
      clearLivePlayback();
      break;

    case 'model_changed':
      modelSelect.value = msg.model;
      addMessage('bot', `Switched to ${msg.label}`);
      break;

    case 'asr_changed':
      asrSelect.value = msg.engine;
      if (msg.error) {
        addMessage('bot', `ASR: ${msg.error}`);
      } else {
        addMessage('bot', `ASR switched to ${msg.engine === 'vibevoice' ? 'VibeVoice ASR' : 'Whisper'}`);
      }
      break;

    case 'thinking':
      // Reasoning trace from DeepSeek/GLM — show collapsed
      if (msg.text) {
        addMessage('thinking', msg.text);
      }
      break;

    case 'wake_detected':
      // Wake word detected — show indicator
      micIndicator.classList.add('wake-active');
      setTimeout(() => micIndicator.classList.remove('wake-active'), 3000);
      forwardToCompanion(msg);
      break;

    case 'voice_enrolled':
      if (msg.success) {
        addMessage('bot', '🔐 Voice enrolled! I\'ll recognize your voice now.');
        btnEnroll.classList.add('enrolled');
      } else {
        addMessage('bot', '🔐 Voice enrollment failed — try again in a quieter environment.');
      }
      break;
  }
}

// ── Markdown renderer ────────────────────────────────────────────────────────
function renderMarkdown(text) {
  if (typeof marked === 'undefined') return escapeHtml(text);
  return marked.parse(text, {
    breaks: true,
    gfm: true,
    mangle: false,
    headerIds: false,
  });
}

function escapeHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── Forward relevant messages to companion window for mood/visual updates ────
function forwardToCompanion(msg) {
  if (window.aura) {
    window.aura.toCompanion(msg);
  }
}

// ── UI helpers ───────────────────────────────────────────────────────────────
function addMessage(role, text) {
  // Remove welcome msg on first real message
  const welcome = messagesEl.querySelector('.welcome-msg');
  if (welcome) welcome.remove();

  const div = document.createElement('div');
  div.className = `message ${role}`;

  if (role === 'bot' || role === 'proactive' || role === 'thinking') {
    const avatar = document.createElement('div');
    avatar.className = 'aura-avatar';
    avatar.textContent = '✦';
    div.appendChild(avatar);
  }

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  // Bot/proactive messages get full markdown rendering; others stay plain text
  if (role === 'bot' || role === 'proactive') {
    bubble.innerHTML = renderMarkdown(text);
  } else if (role === 'thinking') {
    bubble.textContent = text;
    bubble.addEventListener('click', () => bubble.classList.toggle('expanded'));
  } else {
    // user, skill — plain text (trust no HTML)
    bubble.textContent = text;
  }

  div.appendChild(bubble);
  messagesEl.appendChild(div);
  scrollToBottom();
}

let streamMsgEl = null;
let _streamRenderTimer = null;

function updateStreamMessage(text) {
  if (!streamMsgEl) {
    const welcome = messagesEl.querySelector('.welcome-msg');
    if (welcome) welcome.remove();

    streamMsgEl = document.createElement('div');
    streamMsgEl.className = 'message bot';
    const avatar = document.createElement('div');
    avatar.className = 'aura-avatar';
    avatar.textContent = '✦';
    streamMsgEl.appendChild(avatar);
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    streamMsgEl.appendChild(bubble);
    messagesEl.appendChild(streamMsgEl);
  }

  // Throttle markdown rendering during streaming to avoid layout thrash
  const bubble = streamMsgEl.querySelector('.bubble');
  bubble.dataset.rawText = text;
  if (_streamRenderTimer) return;
  _streamRenderTimer = setTimeout(() => {
    _streamRenderTimer = null;
    if (bubble.dataset.rawText) {
      bubble.innerHTML = renderMarkdown(bubble.dataset.rawText);
    }
    scrollToBottom();
  }, 80);
}

function finalizeStreamMessage(text) {
  if (_streamRenderTimer) { clearTimeout(_streamRenderTimer); _streamRenderTimer = null; }
  if (streamMsgEl) {
    streamMsgEl.querySelector('.bubble').innerHTML = renderMarkdown(text);
    streamMsgEl = null;
  } else {
    addMessage('bot', text);
  }
  scrollToBottom();
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function updateMood(mood) {
  moodBadge.textContent = mood;
  // Update companion window
  if (window.aura) {
    window.aura.toCompanion({ type: 'set_mood', mood });
  }
}

// ── Send message ─────────────────────────────────────────────────────────────
function sendMessage() {
  const text = inputText.value.trim();
  if (!text) return;

  addMessage('user', text);
  sendToBackend({ type: 'chat', text });
  inputText.value = '';
  inputText.style.height = 'auto';
  currentStreamText = '';
  streamMsgEl = null;
}

btnSend.addEventListener('click', sendMessage);

inputText.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Auto-resize textarea
inputText.addEventListener('input', () => {
  inputText.style.height = 'auto';
  inputText.style.height = Math.min(inputText.scrollHeight, 120) + 'px';
});

// ── Voice recording ──────────────────────────────────────────────────────────
btnVoice.addEventListener('mousedown', startRecording);
btnVoice.addEventListener('mouseup', stopRecording);
btnVoice.addEventListener('mouseleave', stopRecording);
// Touch support
btnVoice.addEventListener('touchstart', (e) => { e.preventDefault(); startRecording(); });
btnVoice.addEventListener('touchend', (e) => { e.preventDefault(); stopRecording(); });

async function startRecording() {
  if (isRecording) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    audioChunks = [];

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      if (audioChunks.length === 0) return;

      const blob = new Blob(audioChunks, { type: 'audio/webm' });
      const reader = new FileReader();
      reader.onloadend = () => {
        const b64 = reader.result.split(',')[1];
        sendToBackend({ type: 'voice', audio: b64 });
      };
      reader.readAsDataURL(blob);
    };

    mediaRecorder.start();
    isRecording = true;
    btnVoice.classList.add('recording');
  } catch (e) {
    console.error('Mic access denied:', e);
  }
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) return;
  mediaRecorder.stop();
  isRecording = false;
  btnVoice.classList.remove('recording');
}

// ── Camera ───────────────────────────────────────────────────────────────────
// ── Screen share (one-time, on-demand) ───────────────────────────────────────
btnScreen.addEventListener('click', async () => {
  if (window.aura) {
    const image = await window.aura.captureScreen();
    if (image) {
      sendToBackend({ type: 'screen', image });
      addMessage('user', '🖥️ [Shared screen with Aura]');
    }
  }
});

btnCamera.addEventListener('click', toggleCamera);

async function toggleCamera() {
  if (cameraPanel.classList.contains('hidden')) {
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });
      cameraVideo.srcObject = cameraStream;
      cameraPanel.classList.remove('hidden');
    } catch (e) {
      console.error('Camera access denied:', e);
    }
  } else {
    if (cameraStream) {
      cameraStream.getTracks().forEach(t => t.stop());
      cameraStream = null;
    }
    cameraPanel.classList.add('hidden');
  }
}

cameraSnap.addEventListener('click', () => {
  if (!cameraStream) return;
  const b64 = captureCameraFrame();
  if (b64) {
    sendToBackend({ type: 'camera', image: b64 });
    addMessage('user', '📸 [Sent camera snapshot]');
  }
});

function captureCameraFrame() {
  if (!cameraStream || !cameraVideo.videoWidth) return null;
  const canvas = document.createElement('canvas');
  canvas.width = cameraVideo.videoWidth;
  canvas.height = cameraVideo.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(cameraVideo, 0, 0);
  return canvas.toDataURL('image/jpeg', 0.5).split(',')[1];
}

// ── Always-on microphone with AudioWorklet VAD ───────────────────────────────

// Inline worklet source as a Blob URL — avoids file:// protocol issues in Electron
const _VAD_WORKLET_SRC = `
class VADProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunks = [];
    this._buffered = 0;
    this._chunkSize = 4096;
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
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
      let sum = 0;
      for (let i = 0; i < merged.length; i++) sum += (merged[i] / 32768) ** 2;
      const rms = Math.sqrt(sum / merged.length);
      this.port.postMessage({ rms, pcm: merged.buffer }, [merged.buffer]);
    }
    return true;
  }
}
registerProcessor('vad-processor', VADProcessor);
`;

async function startAlwaysOnMic() {
  if (isAlwaysOnActive) return;
  try {
    alwaysOnContext = new AudioContext({ sampleRate: 16000 });

    alwaysOnStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: 16000,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    // Blob URL works in Electron regardless of contextIsolation / file:// protocol
    const blob      = new Blob([_VAD_WORKLET_SRC], { type: 'application/javascript' });
    const workletUrl = URL.createObjectURL(blob);
    await alwaysOnContext.audioWorklet.addModule(workletUrl);
    URL.revokeObjectURL(workletUrl);
    alwaysOnWorklet = new AudioWorkletNode(alwaysOnContext, 'vad-processor');

    alwaysOnWorklet.port.onmessage = ({ data }) => {
      if (!isAlwaysOnActive || isLiveMode || isRecording) return;
      _handleVADChunk(data.rms, new Uint8Array(data.pcm));
    };

    const source = alwaysOnContext.createMediaStreamSource(alwaysOnStream);
    source.connect(alwaysOnWorklet);
    // Don't connect to destination — we don't want to play back the mic

    isAlwaysOnActive = true;
    _calibrated      = false;
    _calSamples      = [];
    micIndicator.classList.add('active');
    console.log('Always-on mic started (AudioWorklet VAD, adaptive threshold)');
  } catch (e) {
    console.error('Failed to start always-on mic:', e);
    micIndicator.classList.add('error');
  }
}

function _handleVADChunk(rms, chunk) {
  // ── Adaptive calibration: measure ambient noise floor for first N frames ──
  if (!_calibrated) {
    _calSamples.push(rms);
    if (_calSamples.length >= _CAL_FRAMES) {
      // Sort and take 90th percentile of ambient noise
      const sorted = [..._calSamples].sort((a, b) => a - b);
      const p90    = sorted[Math.floor(sorted.length * 0.9)];
      // Threshold = 3× ambient noise floor, clamped to [0.010, 0.045]
      VAD_THRESHOLD = Math.max(0.010, Math.min(0.045, p90 * 3.5));
      _calibrated   = true;
      console.log(`VAD calibrated: ambient_p90=${p90.toFixed(4)}  threshold=${VAD_THRESHOLD.toFixed(4)}`);
    }
    // During calibration still fill pre-roll
    preRollBuffer.push(chunk);
    if (preRollBuffer.length > PRE_ROLL_FRAMES) preRollBuffer.shift();
    return;
  }

  // ── VAD decision ──────────────────────────────────────────────────────────
  if (rms > VAD_THRESHOLD) {
    if (!isSpeaking) {
      isSpeaking    = true;
      vadBuffer     = [...preRollBuffer]; // include pre-roll so first word isn't clipped
      silenceFrames = 0;
      micIndicator.classList.add('listening');
    }
    silenceFrames = 0;
    vadBuffer.push(chunk);

    if (vadBuffer.length >= MAX_SPEECH_FRAMES) {
      finishPassiveRecording();
    }
  } else if (isSpeaking) {
    silenceFrames++;
    vadBuffer.push(chunk); // include trailing silence for natural word endings

    if (silenceFrames >= SILENCE_FRAMES_TO_STOP) {
      finishPassiveRecording();
    }
  }

  // Maintain pre-roll regardless
  preRollBuffer.push(chunk);
  if (preRollBuffer.length > PRE_ROLL_FRAMES) preRollBuffer.shift();
}

function finishPassiveRecording() {
  if (!isSpeaking || vadBuffer.length === 0) return;
  isSpeaking    = false;
  silenceFrames = 0;
  preRollBuffer = [];
  micIndicator.classList.remove('listening');

  const totalBytes = vadBuffer.reduce((acc, c) => acc + c.length, 0);
  if (totalBytes < MIN_SPEECH_BYTES) {
    vadBuffer = [];
    return;
  }

  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of vadBuffer) { merged.set(chunk, offset); offset += chunk.length; }
  vadBuffer = [];

  const wavBlob = pcmToWav(merged, 16000, 1, 16);
  const reader  = new FileReader();
  reader.onloadend = () => {
    const b64 = reader.result.split(',')[1];
    sendToBackend({ type: 'passive_audio', audio: b64 });
  };
  reader.readAsDataURL(wavBlob);
}

function stopAlwaysOnMic() {
  isAlwaysOnActive = false;
  isSpeaking       = false;
  vadBuffer        = [];
  _calSamples      = [];
  _calibrated      = false;
  if (alwaysOnWorklet) {
    alwaysOnWorklet.disconnect();
    alwaysOnWorklet = null;
  }
  if (alwaysOnStream) {
    alwaysOnStream.getTracks().forEach(t => t.stop());
    alwaysOnStream = null;
  }
  if (alwaysOnContext) {
    alwaysOnContext.close();
    alwaysOnContext = null;
  }
  micIndicator.classList.remove('active', 'listening');
}

// ── Voice enrollment ─────────────────────────────────────────────────────────
btnEnroll.addEventListener('click', startVoiceEnrollment);

async function startVoiceEnrollment() {
  addMessage('bot', '🔐 Starting voice enrollment — please speak naturally for 5 seconds so I can learn your voice...');
  btnEnroll.classList.add('enrolling');

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    const chunks = [];

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };

    recorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      btnEnroll.classList.remove('enrolling');
      if (chunks.length === 0) return;

      const blob = new Blob(chunks, { type: 'audio/webm' });
      const reader = new FileReader();
      reader.onloadend = () => {
        const b64 = reader.result.split(',')[1];
        sendToBackend({ type: 'voice_enroll', audio: b64 });
      };
      reader.readAsDataURL(blob);
      addMessage('user', '🎤 [Voice sample recorded]');
    };

    recorder.start();
    // Record for 5 seconds
    setTimeout(() => {
      if (recorder.state === 'recording') recorder.stop();
    }, 5000);
  } catch (e) {
    console.error('Voice enrollment failed:', e);
    btnEnroll.classList.remove('enrolling');
    addMessage('bot', '🔐 Could not access microphone for enrollment.');
  }
}

// ── TTS playback (with mic muting to prevent audio feedback) ─────────────────
const ttsQueue = [];       // audio chunk queue for sequential playback
let ttsPlaying = false;    // is a chunk currently playing?

// Shared AudioContext for TTS playback — avoids autoplay policy issues
let _ttsCtx = null;
async function _getTTSContext() {
  if (!_ttsCtx || _ttsCtx.state === 'closed') {
    _ttsCtx = new AudioContext({ sampleRate: 24000 });
  }
  if (_ttsCtx.state === 'suspended') {
    await _ttsCtx.resume();
  }
  return _ttsCtx;
}

function muteAlwaysOnMic() {
  if (alwaysOnWorklet) alwaysOnWorklet.port.onmessage = null;
}

function unmuteAlwaysOnMic() {
  if (alwaysOnWorklet) {
    alwaysOnWorklet.port.onmessage = ({ data }) => {
      if (!isAlwaysOnActive || isLiveMode || isRecording) return;
      _handleVADChunk(data.rms, new Uint8Array(data.pcm));
    };
  }
  isSpeaking = false;
  silenceFrames = 0;
  vadBuffer = [];
  preRollBuffer = [];
}

async function playTTS(audioB64) {
  try {
    muteAlwaysOnMic();
    const bytes = Uint8Array.from(atob(audioB64), c => c.charCodeAt(0));
    console.log('[TTS] Received audio bytes:', bytes.length, 'header:', bytes.slice(0,4));
    const ctx = await _getTTSContext();
    console.log('[TTS] AudioContext state:', ctx.state);
    ctx.decodeAudioData(bytes.buffer.slice(0), (buffer) => {
      console.log('[TTS] Decoded OK, duration:', buffer.duration.toFixed(2), 's');
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.onended = () => setTimeout(unmuteAlwaysOnMic, 500);
      src.start(0);
    }, (e) => {
      console.warn('[TTS] decodeAudioData error:', e);
      unmuteAlwaysOnMic();
    });
  } catch (e) {
    console.warn('[TTS] playTTS error:', e);
    unmuteAlwaysOnMic();
  }
}

// Chunked TTS: queue audio chunks and play them sequentially
function queueTTSChunk(audioB64) {
  ttsQueue.push(audioB64);
  if (!ttsPlaying) playNextChunk();
}

async function playNextChunk() {
  if (ttsQueue.length === 0) {
    ttsPlaying = false;
    setTimeout(unmuteAlwaysOnMic, 500);
    return;
  }
  ttsPlaying = true;
  muteAlwaysOnMic();
  const audioB64 = ttsQueue.shift();
  try {
    const bytes = Uint8Array.from(atob(audioB64), c => c.charCodeAt(0));
    const ctx = await _getTTSContext();
    ctx.decodeAudioData(bytes.buffer.slice(0), (buffer) => {
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      src.onended = () => playNextChunk();
      src.start(0);
    }, (e) => {
      console.warn('[TTS] chunk decodeAudioData error:', e);
      playNextChunk();
    });
  } catch (e) {
    console.warn('[TTS] playNextChunk error:', e);
    playNextChunk();
  }
}

function pcmToWav(pcmData, sampleRate, channels, bitsPerSample) {
  const byteRate = sampleRate * channels * (bitsPerSample / 8);
  const blockAlign = channels * (bitsPerSample / 8);
  const dataSize = pcmData.length;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  // RIFF header
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);             // PCM
  view.setUint16(20, 1, true);              // Audio format
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeString(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  // PCM data
  const output = new Uint8Array(buffer, 44);
  output.set(pcmData);

  return new Blob([buffer], { type: 'audio/wav' });
}

function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

// ── Model selector ───────────────────────────────────────────────────────────
modelSelect.addEventListener('change', () => {
  const model = modelSelect.value;
  sendToBackend({ type: 'set_model', model });
});

// ── ASR engine selector ──────────────────────────────────────────────────────
asrSelect.addEventListener('change', () => {
  sendToBackend({ type: 'set_asr', engine: asrSelect.value });
});

// ── Minimize ─────────────────────────────────────────────────────────────────
btnMinimize.addEventListener('click', () => {
  // In Electron we hide; in browser, minimize
  if (window.aura) {
    window.aura.toggleChat();
  }
});

// ── Image display ────────────────────────────────────────────────────────────
function addImageMessage(b64Image, prompt) {
  const welcome = messagesEl.querySelector('.welcome-msg');
  if (welcome) welcome.remove();

  const div = document.createElement('div');
  div.className = 'message bot';

  const bubble = document.createElement('div');
  bubble.className = 'bubble image-bubble';

  if (prompt) {
    const caption = document.createElement('p');
    caption.className = 'image-caption';
    caption.textContent = `🎨 ${prompt}`;
    bubble.appendChild(caption);
  }

  const img = document.createElement('img');
  img.src = `data:image/png;base64,${b64Image}`;
  img.className = 'generated-image';
  img.alt = prompt || 'Generated image';
  img.addEventListener('click', () => {
    // Open full-size in new window
    const win = window.open();
    win.document.write(`<img src="${img.src}" style="max-width:100%;background:#111">`);
  });

  bubble.appendChild(img);
  div.appendChild(bubble);
  messagesEl.appendChild(div);
  scrollToBottom();
}

// ── Gemini Live API (real-time voice) ────────────────────────────────────────
btnVoice.addEventListener('dblclick', toggleLiveMode);

async function toggleLiveMode() {
  if (isLiveMode) {
    sendToBackend({ type: 'live_stop' });
  } else {
    sendToBackend({ type: 'live_start' });
    await startLiveAudioCapture();
  }
}

async function startLiveAudioCapture() {
  try {
    liveAudioContext = new AudioContext({ sampleRate: 16000 });
    liveMediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true },
    });

    const source = liveAudioContext.createMediaStreamSource(liveMediaStream);
    // Use ScriptProcessor for PCM access (AudioWorklet preferred but more complex)
    liveProcessor = liveAudioContext.createScriptProcessor(4096, 1, 1);

    liveProcessor.onaudioprocess = (e) => {
      if (!isLiveMode) return;
      const float32 = e.inputBuffer.getChannelData(0);
      // Convert float32 to int16 PCM
      const int16 = new Int16Array(float32.length);
      for (let i = 0; i < float32.length; i++) {
        const s = Math.max(-1, Math.min(1, float32[i]));
        int16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
      }
      // Send as base64
      const b64 = btoa(String.fromCharCode(...new Uint8Array(int16.buffer)));
      sendToBackend({ type: 'live_audio', audio: b64 });
    };

    source.connect(liveProcessor);
    liveProcessor.connect(liveAudioContext.destination);
  } catch (e) {
    console.error('Live audio capture failed:', e);
  }
}

function stopLiveAudioCapture() {
  if (liveProcessor) {
    liveProcessor.disconnect();
    liveProcessor = null;
  }
  if (liveMediaStream) {
    liveMediaStream.getTracks().forEach(t => t.stop());
    liveMediaStream = null;
  }
  if (liveAudioContext) {
    liveAudioContext.close();
    liveAudioContext = null;
  }
}

// Play audio chunks from Live API (PCM 24kHz mono)
let livePlayContext = null;
let liveNextPlayTime = 0;

function playLiveAudio(audioB64) {
  try {
    if (!livePlayContext) {
      livePlayContext = new AudioContext({ sampleRate: 24000 });
      liveNextPlayTime = livePlayContext.currentTime;
    }

    const bytes = Uint8Array.from(atob(audioB64), c => c.charCodeAt(0));
    // Assume 16-bit PCM
    const samples = new Float32Array(bytes.length / 2);
    const view = new DataView(bytes.buffer);
    for (let i = 0; i < samples.length; i++) {
      samples[i] = view.getInt16(i * 2, true) / 32768;
    }

    const buffer = livePlayContext.createBuffer(1, samples.length, 24000);
    buffer.getChannelData(0).set(samples);

    const source = livePlayContext.createBufferSource();
    source.buffer = buffer;
    source.connect(livePlayContext.destination);

    const startAt = Math.max(livePlayContext.currentTime, liveNextPlayTime);
    source.start(startAt);
    liveNextPlayTime = startAt + buffer.duration;
  } catch (e) {
    console.warn('Live audio play error:', e);
  }
}

function clearLivePlayback() {
  if (livePlayContext) {
    livePlayContext.close();
    livePlayContext = null;
    liveNextPlayTime = 0;
  }
}

// ── Init ─────────────────────────────────────────────────────────────────────
connectWebSocket();

// Start always-on microphone after a short delay (let app settle)
setTimeout(() => {
  startAlwaysOnMic();
}, 2000);

