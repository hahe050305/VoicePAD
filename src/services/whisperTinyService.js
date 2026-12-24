// src/services/whisperTinyService.js
import { Capacitor, registerPlugin } from "@capacitor/core";
import { voiceAdapter } from "./voiceAdapter.js";

const OfflineWhisper =
  Capacitor.isNativePlatform() && Capacitor.getPlatform() === "android"
    ? registerPlugin("OfflineWhisper")
    : null;

export function hasNativeOfflineWhisper() {
  return Boolean(OfflineWhisper);
}

export function getNativeOfflineWhisperPlugin() {
  return OfflineWhisper;
}

// Client service for on-device Whisper Tiny Speech-to-Text.
// Captures 16kHz mono PCM audio via Web Audio API and runs transcription in an offline Web Worker.

let whisperTinyStatus = { state: "idle", progress: null, error: null };
const statusListeners = new Set();

export function isWhisperTinyReady() {
  return whisperTinyStatus.state === "ready";
}

export function subscribeWhisperTinyStatus(callback) {
  statusListeners.add(callback);
  callback(whisperTinyStatus);
  return () => statusListeners.delete(callback);
}

function updateStatus(status) {
  whisperTinyStatus = { ...whisperTinyStatus, ...status };
  statusListeners.forEach((listener) => listener(whisperTinyStatus));
}

// ---------------------------------------------------------------------------
// Worker management
let worker = null;
let requestId = 0;
const pendingRequests = new Map();

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("../workers/whisperTinyWorker.js", import.meta.url), {
    type: "module",
  });

  worker.onmessage = ({ data }) => {
    if (data.type === "STATUS") {
      updateStatus({
        state: data.state,
        progress: data.progress ?? null,
        error: data.error ?? null,
      });
      return;
    }

    const request = pendingRequests.get(data.id);
    if (!request) return;
    pendingRequests.delete(data.id);

    if (data.error) {
      request.reject(new Error(data.error));
    } else {
      request.resolve(data.result);
    }
  };

  const handleError = (event) => {
    const error = new Error(event.message || "Whisper Tiny worker crashed.");
    updateStatus({ state: "error", progress: null, error: error.message });
    for (const req of pendingRequests.values()) req.reject(error);
    pendingRequests.clear();
    worker?.terminate();
    worker = null;
  };

  worker.onerror = handleError;
  worker.onmessageerror = handleError;
  return worker;
}

let whisperTinyWarmupPromise = null;
let nativePrewarmListenerAttached = false;

export function prewarmWhisperTiny(delay = 0) {
  if (typeof window === "undefined") return Promise.resolve(null);
  if (!whisperTinyWarmupPromise) {
    updateStatus({ state: "loading", progress: 0, error: null });
    whisperTinyWarmupPromise = new Promise((resolve) => setTimeout(resolve, delay))
      .then(async () => {
        if (OfflineWhisper) {
          if (!nativePrewarmListenerAttached && typeof OfflineWhisper.addListener === "function") {
            nativePrewarmListenerAttached = true;
            void OfflineWhisper.addListener("prewarmProgress", (ev) => {
              const pct = Number(ev?.progress);
              if (Number.isFinite(pct) && whisperTinyStatus.state === "loading") {
                updateStatus({ state: "loading", progress: Math.max(0, Math.min(99, Math.round(pct))), error: null });
              }
            }).catch(() => {});
          }
          const res = await OfflineWhisper.prewarm();
          updateStatus({ state: "ready", progress: 100, error: null });
          return res;
        }
        return runTask("warmup");
      })
      .catch((error) => {
        whisperTinyWarmupPromise = null;
        if (OfflineWhisper) {
          updateStatus({ state: "error", progress: null, error: error?.message || String(error) });
        }
        console.warn("[WhisperTiny] Background model pre-warming skipped:", error);
        return null;
      });
  }
  return whisperTinyWarmupPromise;
}

function runTask(type, payload, timeoutMs = 0) {
  const w = getWorker();
  const id = ++requestId;
  return new Promise((resolve, reject) => {
    let timer = null;
    const cleanup = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
    };
    pendingRequests.set(id, {
      resolve: (val) => {
        cleanup();
        resolve(val);
      },
      reject: (err) => {
        cleanup();
        reject(err);
      },
    });
    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        if (pendingRequests.has(id)) {
          pendingRequests.delete(id);
          reject(new Error("Voice transcription timed out. Please try again."));
        }
      }, timeoutMs);
    }
    if (type === "transcribe") {
      w.postMessage({ id, type, audioData: payload });
    } else {
      w.postMessage({ id, type });
    }
  });
}

// ---------------------------------------------------------------------------
// Audio Recording & 16kHz PCM Float32 Extraction
let activeAudioContext = null;
let activeMediaStream = null;
let activeProcessor = null;
let activeMuteGain = null;
let activeMaxDurationTimer = null;
let activeNoSpeechTimer = null;
let recordedAudioChunks = [];
let capturedSampleRate = 16000;
let liveSnapshotInFlight = false;
let usingNativeRecorder = false;
let stopTranscribePromise = null;

export function resampleTo16k(audioBuffer, sourceSampleRate) {
  if (!sourceSampleRate || sourceSampleRate === 16000) return audioBuffer;
  const ratio = sourceSampleRate / 16000;
  const newLength = Math.max(1, Math.round(audioBuffer.length / ratio));
  const result = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const originIdx = i * ratio;
    const idx0 = Math.floor(originIdx);
    const idx1 = Math.min(idx0 + 1, audioBuffer.length - 1);
    const weight = originIdx - idx0;
    result[i] = audioBuffer[idx0] * (1 - weight) + audioBuffer[idx1] * weight;
  }
  return result;
}

function mergeChunks(chunks) {
  const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
  const audioData = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    audioData.set(chunk, offset);
    offset += chunk.length;
  }
  return audioData;
}

/**
 * Removes DC offset, trims leading/trailing silence using 50ms RMS energy windows,
 * rejects pure ambient noise/hum, and gently normalizes quiet microphone speech
 * for Whisper Tiny's raw-waveform frontend.
 * Returns null if the buffer contains only silence/hum or is too short.
 */
export function preparePcmForWhisperTiny(pcm16k, minSamples = 16000 * 0.2) {
  if (!pcm16k || pcm16k.length < minSamples) return null;

  // 1. Remove DC offset and find peak amplitude
  let sum = 0;
  for (let i = 0; i < pcm16k.length; i++) {
    sum += pcm16k[i];
  }
  const mean = sum / pcm16k.length;

  const centered = new Float32Array(pcm16k.length);
  let peak = 0;
  for (let i = 0; i < pcm16k.length; i++) {
    const v = pcm16k[i] - mean;
    centered[i] = v;
    const abs = Math.abs(v);
    if (abs > peak) peak = abs;
  }

  // Pure silence / dead mic
  if (peak < 0.002) return null;

  // 2. Windowed RMS energy trimming (50ms windows = 800 samples at 16kHz)
  // Prevents brief clicks or reverb tails from preserving seconds of trailing noise.
  const winSize = 800;
  const numWindows = Math.max(1, Math.ceil(centered.length / winSize));
  const winRms = new Float32Array(numWindows);
  let maxRms = 0;
  for (let w = 0; w < numWindows; w++) {
    const startIdx = w * winSize;
    const endIdx = Math.min(centered.length, startIdx + winSize);
    let sq = 0;
    for (let i = startIdx; i < endIdx; i++) {
      sq += centered[i] * centered[i];
    }
    const rms = Math.sqrt(sq / (endIdx - startIdx));
    winRms[w] = rms;
    if (rms > maxRms) maxRms = rms;
  }

  // Reject flat low-level ambient hum (below minimum speech energy)
  if (maxRms < 0.005) return null;

  const startRmsThreshold = Math.max(0.004, maxRms * 0.08);
  const endRmsThreshold = Math.max(0.004, maxRms * 0.08);

  let firstWin = 0;
  while (firstWin < numWindows && winRms[firstWin] < startRmsThreshold) {
    firstWin++;
  }
  let lastWin = numWindows - 1;
  while (lastWin > firstWin && winRms[lastWin] < endRmsThreshold) {
    lastWin--;
  }

  if (firstWin >= numWindows || lastWin < firstWin) return null;

  const padSamples = 4000; // 250ms padding at 16kHz preserves initial plosives and trailing consonants
  const trimStart = Math.max(0, firstWin * winSize - padSamples);
  const trimEnd = Math.min(centered.length, (lastWin + 1) * winSize + padSamples);
  const trimmed = centered.subarray(trimStart, trimEnd);

  if (trimmed.length < minSamples) return null;

  // 3. Gently normalize quiet speech without amplifying background hiss
  const gain = peak < 0.35 ? Math.min(8, 0.5 / peak) : 1;
  if (gain === 1) {
    return new Float32Array(trimmed);
  }

  const normalized = new Float32Array(trimmed.length);
  for (let i = 0; i < trimmed.length; i++) {
    const scaled = trimmed[i] * gain;
    normalized[i] = scaled > 1 ? 1 : scaled < -1 ? -1 : scaled;
  }
  return normalized;
}

/**
 * Starts recording audio from the user's microphone with hardware noise suppression,
 * echo cancellation, auto-gain, and optional end-of-speech silence auto-stop.
 */
export async function startAudioCapture({
  onSpeechEnd = null,
  silenceDurationMs = 900,
  noSpeechTimeoutMs = 4000,
  maxDurationMs = 7000,
} = {}) {
  usingNativeRecorder = false;
  stopTranscribePromise = null;

  // Create AudioContext synchronously during the user gesture before awaiting permissions/mic
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  let ctx = null;
  if (AudioCtx) {
    try {
      ctx = new AudioCtx({ sampleRate: 16000 });
    } catch {
      ctx = new AudioCtx();
    }
  }

  let ended = false;
  const triggerEnd = () => {
    if (ended) return;
    ended = true;
    if (activeMaxDurationTimer) {
      clearTimeout(activeMaxDurationTimer);
      activeMaxDurationTimer = null;
    }
    if (activeNoSpeechTimer) {
      clearTimeout(activeNoSpeechTimer);
      activeNoSpeechTimer = null;
    }
    if (typeof onSpeechEnd === "function") {
      onSpeechEnd();
    }
  };

  try {
    if (Capacitor.isNativePlatform()) {
      try {
        const alreadyGranted = await voiceAdapter.hasPermission();
        if (!alreadyGranted) {
          const granted = await voiceAdapter.requestPermission();
          if (granted) {
            // Brief pause so the Android permission dialog finishes dismissing before capture starts
            await new Promise((resolve) => setTimeout(resolve, 350));
          }
        }
      } catch (e) {
        console.warn("[WhisperTiny] Native mic permission check:", e);
      }
    }

    let stream = null;
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        // Hardware-level constraints for noise reduction
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: { ideal: true },
            noiseSuppression: { ideal: true },
            autoGainControl: { ideal: true },
            channelCount: 1,
            sampleRate: { ideal: 16000 },
          },
        });
      } catch (gumErr) {
        if (!Capacitor.isNativePlatform()) {
          throw gumErr;
        }
        console.warn("[WhisperTiny] WebView getUserMedia unavailable, using native VoiceRecorder:", gumErr);
      }
    } else if (!Capacitor.isNativePlatform()) {
      throw new Error("Microphone capture is not supported in this browser.");
    }

    // Native fallback when WebView getUserMedia is unavailable/blocked
    if (!stream && Capacitor.isNativePlatform()) {
      if (ctx && ctx.state !== "closed") {
        try { await ctx.close(); } catch { /* ignore */ }
      }
      usingNativeRecorder = true;
      await voiceAdapter.startRecording();
      if (typeof onSpeechEnd === "function" && maxDurationMs > 0) {
        activeMaxDurationTimer = setTimeout(triggerEnd, Math.min(maxDurationMs, 5000));
      }
      return null;
    }

    activeMediaStream = stream;
    recordedAudioChunks = [];

    if (!ctx) {
      ctx = new AudioCtx();
    }
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    activeAudioContext = ctx;
    capturedSampleRate = ctx.sampleRate || 16000;

    const source = ctx.createMediaStreamSource(stream);

    // Gentle high-pass filter cuts sub-60Hz fan vibration / desk rumble without altering speech formants
    const highPass = ctx.createBiquadFilter();
    highPass.type = "highpass";
    highPass.frequency.value = 60;
    highPass.Q.value = 0.7;

    // Buffer chunk collector (4096 samples per chunk = ~256ms intervals at 16kHz)
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    activeProcessor = processor;

    let speechDetected = false;
    let silenceStartMs = null;
    let noiseFloorRms = 0.004;
    let peakSpeechRms = 0;
    const captureStartedAt = Date.now();

    if (typeof onSpeechEnd === "function" && maxDurationMs > 0) {
      activeMaxDurationTimer = setTimeout(triggerEnd, maxDurationMs);
    }
    if (typeof onSpeechEnd === "function" && noSpeechTimeoutMs > 0) {
      activeNoSpeechTimer = setTimeout(() => {
        if (!speechDetected) {
          triggerEnd();
        }
      }, noSpeechTimeoutMs);
    }

    processor.onaudioprocess = (e) => {
      const inputData = e.inputBuffer.getChannelData(0);
      // Clone buffer
      recordedAudioChunks.push(new Float32Array(inputData));

      if (typeof onSpeechEnd !== "function" || ended) return;

      // Compute chunk RMS for Voice Activity Detection (VAD)
      let sq = 0;
      for (let i = 0; i < inputData.length; i++) {
        sq += inputData[i] * inputData[i];
      }
      const rms = Math.sqrt(sq / inputData.length);

      if (!speechDetected) {
        // Slowly adapt ambient noise floor before speech starts (capped at 0.015
        // so room noise never pushes speechThreshold out of reach of soft speech).
        noiseFloorRms = noiseFloorRms * 0.85 + Math.min(rms, 0.015) * 0.15;
        const speechThreshold = Math.max(0.008, noiseFloorRms * 1.8);
        // Ignore the first 200ms in case of a mic-tap click
        if (Date.now() - captureStartedAt > 200 && rms > speechThreshold) {
          speechDetected = true;
          peakSpeechRms = rms;
          silenceStartMs = null;
          if (activeNoSpeechTimer) {
            clearTimeout(activeNoSpeechTimer);
            activeNoSpeechTimer = null;
          }
        }
      } else {
        if (rms > peakSpeechRms) peakSpeechRms = rms;
        const silenceThreshold = Math.max(
          0.005,
          noiseFloorRms * 1.35,
          Math.min(0.025, peakSpeechRms * 0.22)
        );
        if (rms < silenceThreshold) {
          const now = Date.now();
          if (silenceStartMs === null) {
            silenceStartMs = now;
          } else if (now - silenceStartMs >= silenceDurationMs) {
            triggerEnd();
          }
        } else {
          silenceStartMs = null;
        }
      }
    };

    source.connect(highPass);
    highPass.connect(processor);
    // Keep ScriptProcessor callbacks alive without playing the microphone back.
    const muteGain = ctx.createGain();
    muteGain.gain.value = 0;
    processor.connect(muteGain);
    muteGain.connect(ctx.destination);
    activeMuteGain = muteGain;

    return stream;
  } catch (err) {
    if (activeMaxDurationTimer) {
      clearTimeout(activeMaxDurationTimer);
      activeMaxDurationTimer = null;
    }
    if (activeNoSpeechTimer) {
      clearTimeout(activeNoSpeechTimer);
      activeNoSpeechTimer = null;
    }
    if (ctx && ctx.state !== "closed") {
      try { await ctx.close(); } catch { /* ignore */ }
    }
    throw err;
  }
}

const STT_SILENCE_HALLUCINATION =
  /^(thank you|thanks for watching|thanks for listening|bye|goodbye|you|the end|subtitles by.*|transcribed by.*|\.+)$/i;

/**
 * Strips non-speech tokens, silence hallucinations, and trailing sentence punctuation
 * so single words and short search phrases pass cleanly into fastSearch.
 */
export function sanitizeTranscript(rawText) {
  if (!rawText || typeof rawText !== "string") return "";
  const cleaned = rawText
    .replace(/\[[^\]]*\]|\([^)]*\)|♪/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[.,!?;:\s]+|[.,!?;:\s]+$/g, "")
    .trim();

  if (!cleaned || STT_SILENCE_HALLUCINATION.test(cleaned)) {
    return "";
  }
  return cleaned;
}

/**
 * Non-destructive live transcription of the audio recorded so far.
 * Used while the mic is active so filtering works even when Web Speech API is unavailable.
 */
export async function transcribeCurrentAudioSnapshot() {
  if (liveSnapshotInFlight || recordedAudioChunks.length === 0) {
    return "";
  }
  const chunksSnapshot = recordedAudioChunks.slice();
  const sampleRate = capturedSampleRate || activeAudioContext?.sampleRate || 16000;
  const audioData = mergeChunks(chunksSnapshot);
  const pcm16k = resampleTo16k(audioData, sampleRate);
  const prepared = preparePcmForWhisperTiny(pcm16k, 16000 * 0.3);
  if (!prepared) return "";

  liveSnapshotInFlight = true;
  try {
    const result = await runTask("transcribe", prepared, 45000);
    return sanitizeTranscript(result?.text || "");
  } catch {
    return "";
  } finally {
    liveSnapshotInFlight = false;
  }
}

function cleanupCaptureTimersAndNodes() {
  if (activeMaxDurationTimer) {
    clearTimeout(activeMaxDurationTimer);
    activeMaxDurationTimer = null;
  }
  if (activeNoSpeechTimer) {
    clearTimeout(activeNoSpeechTimer);
    activeNoSpeechTimer = null;
  }
  if (activeProcessor) {
    try {
      activeProcessor.disconnect();
    } catch { /* The processor may already be disconnected. */ }
    activeProcessor = null;
  }
  if (activeMuteGain) {
    try { activeMuteGain.disconnect(); } catch { /* The output node may already be disconnected. */ }
    activeMuteGain = null;
  }
  if (activeMediaStream) {
    try {
      activeMediaStream.getTracks().forEach((track) => track.stop());
    } catch { /* Tracks can already be stopped by the browser. */ }
    activeMediaStream = null;
  }
}

/**
 * Stops recording, merges captured PCM frames into a single Float32Array,
 * and transcribes using the offline Whisper Tiny Web Worker.
 */
export async function stopAudioCaptureAndTranscribe() {
  if (stopTranscribePromise) {
    return stopTranscribePromise;
  }

  stopTranscribePromise = (async () => {
    cleanupCaptureTimersAndNodes();

    let audioData = null;
    let sampleRate = capturedSampleRate || activeAudioContext?.sampleRate || 16000;

    if (usingNativeRecorder) {
      usingNativeRecorder = false;
      try {
        const recording = await voiceAdapter.stopRecording();
        const decoded = await voiceAdapter.decodeRecordingToPcm(recording);
        if (decoded?.pcm) {
          audioData = decoded.pcm;
          sampleRate = decoded.sampleRate;
        }
      } catch (err) {
        console.warn("[WhisperTiny] Native VoiceRecorder stop/decode failed:", err);
        return "";
      }
    } else {
      if (activeAudioContext) {
        try {
          if (activeAudioContext.state !== "closed") {
            await activeAudioContext.close();
          }
        } catch { /* The audio context may already be closed. */ }
        activeAudioContext = null;
      }

      if (recordedAudioChunks.length === 0) {
        return "";
      }

      // Flatten collected chunks into a contiguous Float32Array
      audioData = mergeChunks(recordedAudioChunks);
      recordedAudioChunks = [];
    }

    if (!audioData || audioData.length === 0) {
      return "";
    }

    // Resample from hardware rate to 16kHz for Whisper Tiny
    const pcm16k = resampleTo16k(audioData, sampleRate);
    const prepared = preparePcmForWhisperTiny(pcm16k, 16000 * 0.2);
    if (!prepared) {
      return "";
    }

    const result = await runTask("transcribe", prepared, 45000);
    return sanitizeTranscript(result?.text || "");
  })();

  try {
    return await stopTranscribePromise;
  } finally {
    stopTranscribePromise = null;
  }
}

export function cancelAudioCapture() {
  cleanupCaptureTimersAndNodes();
  if (usingNativeRecorder) {
    usingNativeRecorder = false;
    void voiceAdapter.stopRecording().catch(() => {});
  }
  if (activeAudioContext) {
    try {
      if (activeAudioContext.state !== "closed") activeAudioContext.close();
    } catch { /* The audio context may already be closed. */ }
    activeAudioContext = null;
  }
  recordedAudioChunks = [];
  stopTranscribePromise = null;
}
