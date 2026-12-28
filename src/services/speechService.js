// src/services/speechService.js
// Hybrid Speech-to-Text orchestrator:
// 1. Mobile (Capacitor Android/iOS): Native OS SpeechRecognizer via @capacitor-community/speech-recognition (headless, popup: false)
// 2. Web (Desktop/Mobile Browser): Web Speech API (SpeechRecognition / webkitSpeechRecognition)
// 3. Offline Fallback: On-device Whisper (onnx-community/whisper-tiny.en) via whisperTinyService

import { Capacitor } from "@capacitor/core";
import {
  prewarmWhisperTiny,
  subscribeWhisperTinyStatus,
  hasNativeOfflineWhisper,
  getNativeOfflineWhisperPlugin,
  startAudioCapture,
  stopAudioCaptureAndTranscribe,
  cancelAudioCapture,
  sanitizeTranscript,
} from "./whisperTinyService.js";

let speechStatus = { state: "idle", progress: null, error: null };
const statusListeners = new Set();
let whisperUnsubscribe = null;
let prewarmPromise = null;

function updateStatus(next) {
  speechStatus = { ...speechStatus, ...next };
  statusListeners.forEach((listener) => listener(speechStatus));
}

export function subscribeSpeechStatus(callback) {
  statusListeners.add(callback);
  callback(speechStatus);
  return () => statusListeners.delete(callback);
}

export function getWebSpeechConstructor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

let cachedSpeechRecognition = null;
let cachedNativeAvailable = null;
let cachedNativePermissionGranted = false;

async function getNativeSpeechRecognition() {
  if (cachedSpeechRecognition) return { plugin: cachedSpeechRecognition };
  const { SpeechRecognition } = await import("@capacitor-community/speech-recognition");
  cachedSpeechRecognition = SpeechRecognition;
  return { plugin: cachedSpeechRecognition };
}

async function withTimeout(promise, ms, fallbackValue) {
  let timer = null;
  try {
    return await Promise.race([
      promise,
      new Promise((resolve) => {
        timer = setTimeout(() => resolve(fallbackValue), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function isNativeSpeechAvailable() {
  if (!Capacitor.isNativePlatform()) return false;
  if (cachedNativeAvailable !== null) return cachedNativeAvailable;
  try {
    const { plugin: SpeechRecognition } = await getNativeSpeechRecognition();
    const res = await withTimeout(SpeechRecognition.available(), 1500, { available: false });
    cachedNativeAvailable = Boolean(res?.available);
    if (cachedNativeAvailable) {
      try {
        const perm = await withTimeout(SpeechRecognition.checkPermissions(), 1200, null);
        cachedNativePermissionGranted = perm?.speechRecognition === "granted";
      } catch {
        cachedNativePermissionGranted = false;
      }
    }
    return cachedNativeAvailable;
  } catch {
    cachedNativeAvailable = false;
    return false;
  }
}

function isDeviceOffline() {
  return typeof navigator !== "undefined" && navigator.onLine === false;
}

export function prewarmSpeech() {
  if (typeof window === "undefined") return Promise.resolve(null);
  if (prewarmPromise && speechStatus.state !== "error") return prewarmPromise;
  if (speechStatus.state === "error") {
    prewarmPromise = null;
  }

  prewarmPromise = (async () => {
    const hasNative = await isNativeSpeechAvailable();
    const hasWeb = Boolean(getWebSpeechConstructor());

    // Always track the real Whisper fallback download/cache state so the app
    // never marks offline speech as "ready" before whisper-tiny.en is cached.
    if (!whisperUnsubscribe) {
      whisperUnsubscribe = subscribeWhisperTinyStatus((s) => updateStatus(s));
    }

    if (hasNative || hasWeb) {
      // Warm Offline Whisper in the background so fallback is instant when
      // offline or if online SpeechRecognition fails.
      await prewarmWhisperTiny(isDeviceOffline() ? 0 : 1500);
      return { engine: hasNative ? "native" : "web" };
    }

    // Neither native nor Web Speech API is available — warm up on-device Whisper immediately.
    await prewarmWhisperTiny(0);
    return { engine: "whisper" };
  })().catch((err) => {
    prewarmPromise = null;
    updateStatus({ state: "error", progress: null, error: err?.message || String(err) });
    return null;
  });

  return prewarmPromise;
}

function isNativeNoSpeechOrCancelError(err) {
  const msg = String(err?.message || err || "").toLowerCase().trim();
  return (
    msg === "0" ||
    msg.includes("cancel") ||
    msg.includes("dismiss") ||
    msg.includes("no match") ||
    msg.includes("no speech")
  );
}
// Active capture session state
let activeEngine = null; // "native" | "web" | "whisper" | null
let activeWebRecognition = null;
let activeNativeListener = null;
let activeSession = null;
let activeStopTimeout = null;

function clearActiveStopTimeout() {
  if (activeStopTimeout) {
    clearTimeout(activeStopTimeout);
    activeStopTimeout = null;
  }
}

function detachWebRecognition(recognition) {
  if (!recognition) return;
  recognition.onresult = null;
  recognition.onerror = null;
  recognition.onend = null;
  recognition.onstart = null;
}

function cleanupNativeListener() {
  const listener = activeNativeListener;
  activeNativeListener = null;
  if (listener && typeof listener.remove === "function") {
    listener.remove().catch(() => {});
  }
}

function sanitizeMatches(rawMatches) {
  if (!Array.isArray(rawMatches)) return [];
  const seen = new Set();
  const out = [];
  for (const item of rawMatches) {
    const clean = sanitizeTranscript(item);
    if (clean && !seen.has(clean.toLowerCase())) {
      seen.add(clean.toLowerCase());
      out.push(clean);
    }
  }
  return out;
}

function isNativePermissionError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return msg.includes("permission") || msg.includes("denied");
}

/**
 * Starts hybrid voice capture and automatically invokes `onResult(matches)`
 * as soon as the speaker finishes talking.
 */
export async function startHybridSpeechCapture({
  language,
  maxResults = 3,
  onListeningStart,
  onResult,
  onProcessingStart,
  onError,
} = {}) {
  const resolvedLanguage = language || (typeof navigator !== "undefined" && navigator.language) || "en-US";
  cancelHybridSpeechCapture();

  const session = {
    cancelled: false,
    completed: false,
    processingStarted: false,
    onListeningStart,
    onProcessingStart,
    complete: null,
  };
  activeSession = session;

  const triggerProcessingStart = () => {
    if (session.cancelled || session.completed || session.processingStarted) return;
    session.processingStarted = true;
    if (typeof onProcessingStart === "function") {
      onProcessingStart();
    }
  };

  const complete = (rawMatches) => {
    if (session.cancelled || session.completed) return;
    session.completed = true;
    session.processingStarted = true;
    clearActiveStopTimeout();
    activeEngine = null;
    detachWebRecognition(activeWebRecognition);
    activeWebRecognition = null;
    cleanupNativeListener();
    if (activeSession === session) {
      activeSession = null;
    }
    const matches = sanitizeMatches(rawMatches);
    if (typeof onResult === "function") {
      onResult(matches);
    }
  };
  session.complete = complete;

  const fail = (err) => {
    if (session.cancelled || session.completed) return;
    session.completed = true;
    session.processingStarted = true;
    clearActiveStopTimeout();
    activeEngine = null;
    detachWebRecognition(activeWebRecognition);
    activeWebRecognition = null;
    cleanupNativeListener();
    if (activeSession === session) {
      activeSession = null;
    }
    if (typeof onError === "function") {
      onError(err);
    }
  };

  // 0. If the device is explicitly offline, go straight to on-device Offline Whisper
  if (isDeviceOffline()) {
    await startWhisperFallback(session, complete, fail, triggerProcessingStart);
    return;
  }

  // 1. Native Mobile (Capacitor Android/iOS) — fire online SpeechRecognition 1st,
  // falling back automatically to OfflineWhisper on any non-permission failure.
  if (Capacitor.isNativePlatform()) {
    try {
      const { plugin: SpeechRecognition } = await getNativeSpeechRecognition();
      if (cachedNativeAvailable === null) {
        const res = await withTimeout(SpeechRecognition.available(), 1500, { available: false });
        cachedNativeAvailable = Boolean(res?.available);
      }
      if (cachedNativeAvailable) {
        if (!cachedNativePermissionGranted) {
          let perm = await SpeechRecognition.checkPermissions();
          let promptedPermission = false;
          if (perm.speechRecognition !== "granted") {
            promptedPermission = true;
            perm = await SpeechRecognition.requestPermissions();
          }
          if (perm.speechRecognition !== "granted") {
            throw new Error("Microphone speech permission was denied.");
          }
          cachedNativePermissionGranted = true;
          if (promptedPermission) {
            // Brief pause so the Android permission dialog finishes dismissing before recording starts
            await new Promise((resolve) => setTimeout(resolve, 350));
          }
        }
        if (session.cancelled) return;

        activeEngine = "native";
        cleanupNativeListener();
        // Register listener without blocking SpeechRecognition.start() so the native
        // recognizer binds immediately when the user taps the mic orb.
        SpeechRecognition.addListener("listeningState", (state) => {
          if (session.cancelled || session.completed) return;
          if (state?.status === "stopped") {
            triggerProcessingStart();
          }
        })
          .then((listener) => {
            if (session.cancelled || session.completed) {
              listener?.remove?.().catch(() => {});
            } else {
              activeNativeListener = listener;
            }
          })
          .catch(() => {});

        const nativeStartAt = Date.now();
        if (typeof onListeningStart === "function") onListeningStart();
        // popup: false binds directly to Android's default RecognitionService (Google Speech
        // Service on GMS devices) without showing the system voice sheet popup, so VoicePad's
        // own Voice Orb handles the listening/thinking UI while keeping Google STT accuracy.
        SpeechRecognition.start({
          language: resolvedLanguage,
          maxResults,
          partialResults: false,
          popup: false,
        })
          .then((res) => {
            if (session.cancelled || session.completed) return;
            const matches = sanitizeMatches(res?.matches || []);
            if (matches.length > 0) {
              triggerProcessingStart();
              complete(matches);
            } else {
              complete([]);
            }
          })
          .catch((err) => {
            if (session.cancelled || session.completed) return;
            const elapsedMs = Date.now() - nativeStartAt;
            if (isNativePermissionError(err)) {
              cachedNativePermissionGranted = false;
              fail(err);
            } else if (isNativeNoSpeechOrCancelError(err) && elapsedMs >= 2000) {
              complete([]);
            } else {
              console.warn("[Speech] Native STT failed, falling back to on-device Whisper:", err);
              activeEngine = null;
              cleanupNativeListener();
              void startWhisperFallback(session, complete, fail, triggerProcessingStart);
            }
          });
        return;
      }
    } catch (err) {
      if (isNativePermissionError(err)) {
        cachedNativePermissionGranted = false;
        fail(err);
        return;
      }
      console.warn("[Speech] Native SpeechRecognition unavailable, falling back:", err);
    }
  }

  // 2. Web Speech API (Desktop/Mobile browser testing)
  const WebSpeech = getWebSpeechConstructor();
  if (WebSpeech) {
    try {
      const recognition = new WebSpeech();
      recognition.lang = resolvedLanguage;
      recognition.interimResults = false;
      recognition.continuous = false;
      recognition.maxAlternatives = maxResults;

      activeEngine = "web";
      activeWebRecognition = recognition;

      recognition.onresult = (event) => {
        if (session.cancelled || session.completed) return;
        triggerProcessingStart();
        const resultList = event.results?.[0];
        const matches = [];
        if (resultList) {
          for (let i = 0; i < resultList.length; i++) {
            if (resultList[i]?.transcript) {
              matches.push(resultList[i].transcript);
            }
          }
        }
        complete(matches);
      };

      recognition.onerror = (event) => {
        if (session.cancelled || session.completed) return;
        const code = event?.error;
        if (code === "no-speech" || code === "aborted") {
          complete([]);
        } else if (code === "network" || code === "service-not-allowed" || code === "audio-capture") {
          console.warn("[Speech] Web Speech error, falling back to on-device Whisper:", code);
          detachWebRecognition(recognition);
          activeEngine = null;
          activeWebRecognition = null;
          void startWhisperFallback(session, complete, fail, triggerProcessingStart);
        } else {
          fail(new Error(`Web Speech error: ${code || "unknown"}`));
        }
      };

      recognition.onend = () => {
        if (!session.cancelled && !session.completed && activeEngine === "web") {
          complete([]);
        }
      };

      recognition.onstart = () => {
        if (!session.cancelled && !session.completed && typeof onListeningStart === "function") {
          onListeningStart();
        }
      };

      recognition.start();
      return;
    } catch (err) {
      console.warn("[Speech] Web Speech start failed, falling back to Whisper:", err);
    }
  }

  // 3. Offline On-Device Whisper Fallback
  await startWhisperFallback(session, complete, fail, triggerProcessingStart);
}

async function startWhisperFallback(session, complete, fail, onProcessingStart) {
  if (session.cancelled || session.completed) return;
  try {
    if (!whisperUnsubscribe) {
      whisperUnsubscribe = subscribeWhisperTinyStatus((s) => updateStatus(s));
    }

    // Native Android path: whisper.cpp (ARM64 NEON) + Silero VAD
    if (hasNativeOfflineWhisper()) {
      const OfflineWhisper = getNativeOfflineWhisperPlugin();
      if (speechStatus.state !== "ready") {
        await prewarmWhisperTiny(0);
      }
      if (session.cancelled || session.completed || session.processingStarted) return;
      activeEngine = "native-whisper";

      cleanupNativeListener();
      let startedEmitted = false;
      OfflineWhisper.addListener("listeningState", (state) => {
        if (session.cancelled || session.completed) return;
        if (state?.status === "started" && !startedEmitted) {
          startedEmitted = true;
          if (typeof session.onListeningStart === "function") {
            session.onListeningStart();
          }
        } else if (state?.status === "stopped") {
          if (typeof onProcessingStart === "function") {
            onProcessingStart();
          }
        }
      })
        .then((listener) => {
          if (session.cancelled || session.completed) {
            listener?.remove?.().catch(() => {});
          } else {
            activeNativeListener = listener;
          }
        })
        .catch(() => {});

      if (typeof session.onListeningStart === "function") {
        startedEmitted = true;
        session.onListeningStart();
      }

      OfflineWhisper.startListening()
        .then((res) => {
          if (session.cancelled || session.completed) return;
          if (res?.noSpeech || !res?.text) {
            complete([]);
          } else {
            complete([res.text]);
          }
        })
        .catch((err) => {
          if (session.cancelled || session.completed) return;
          fail(err instanceof Error ? err : new Error(String(err || "Offline Whisper failed.")));
        });
      return;
    }

    // Verify Whisper is ready/cached before starting audio capture when offline,
    // so we never flicker into "Listening..." and fail after recording.
    const isOffline = typeof navigator !== "undefined" && navigator.onLine === false;
    if (isOffline && speechStatus.state !== "ready") {
      const warmed = await prewarmWhisperTiny(0);
      if (!warmed || speechStatus.state !== "ready") {
        throw new Error("Offline voice model is not cached yet. Connect to the internet briefly to finish setup.");
      }
    } else {
      void prewarmWhisperTiny();
    }
    if (session.cancelled || session.completed || session.processingStarted) return;
    activeEngine = "whisper";

    await startAudioCapture({
      silenceDurationMs: 800,
      noSpeechTimeoutMs: 4000,
      maxDurationMs: 5000,
      onSpeechEnd: async () => {
        if (session.cancelled || session.completed) return;
        if (typeof onProcessingStart === "function") {
          onProcessingStart();
        }
        try {
          const text = await stopAudioCaptureAndTranscribe();
          complete(text ? [text] : []);
        } catch (err) {
          fail(err instanceof Error ? err : new Error(String(err || "Offline voice transcription failed.")));
        }
      },
    });
    if (session.cancelled || session.completed || session.processingStarted) {
      cancelAudioCapture();
      return;
    }
    if (typeof session.onListeningStart === "function") {
      session.onListeningStart();
    }
  } catch (err) {
    fail(err);
  }
}

/**
 * Manually stops an active recording early and lets the engine finalize.
 */
export async function stopHybridSpeechCapture() {
  const session = activeSession;
  if (!session || session.cancelled || session.completed) return null;

  if (!activeEngine) {
    // Capture is still in pre-flight permission/availability checks; cancel it
    // so it does not start listening in the background after the user tapped stop.
    session.cancelled = true;
    activeSession = null;
    cleanupNativeListener();
    return null;
  }

  if (activeEngine === "native") {
    if (typeof session.onProcessingStart === "function" && !session.processingStarted) {
      session.processingStarted = true;
      session.onProcessingStart();
    }
    clearActiveStopTimeout();
    // Safety fallback in case Android SpeechRecognizer.stop() neither resolves nor rejects
    activeStopTimeout = setTimeout(() => {
      activeStopTimeout = null;
      if (!session.cancelled && !session.completed && typeof session.complete === "function") {
        session.complete([]);
      }
    }, 2500);
    try {
      const { SpeechRecognition } = await import("@capacitor-community/speech-recognition");
      // SpeechRecognition.stop() on Android does not resolve its PluginCall; fire-and-forget
      // so the pending start() promise resolves via onResults/onError.
      SpeechRecognition.stop().catch(() => {});
    } catch { /* ignore */ }
    return undefined;
  }

  if (activeEngine === "web" && activeWebRecognition) {
    if (typeof session.onProcessingStart === "function" && !session.processingStarted) {
      session.processingStarted = true;
      session.onProcessingStart();
    }
    clearActiveStopTimeout();
    activeStopTimeout = setTimeout(() => {
      activeStopTimeout = null;
      if (!session.cancelled && !session.completed && typeof session.complete === "function") {
        session.complete([]);
      }
    }, 2500);
    try {
      activeWebRecognition.stop();
    } catch { /* ignore */ }
    return undefined;
  }

  if (activeEngine === "native-whisper") {
    if (typeof session.onProcessingStart === "function" && !session.processingStarted) {
      session.processingStarted = true;
      session.onProcessingStart();
    }
    clearActiveStopTimeout();
    activeStopTimeout = setTimeout(() => {
      activeStopTimeout = null;
      if (!session.cancelled && !session.completed && typeof session.complete === "function") {
        session.complete([]);
      }
    }, 6500);
    try {
      const OfflineWhisper = getNativeOfflineWhisperPlugin();
      OfflineWhisper?.stopListening().catch(() => {});
    } catch { /* ignore */ }
    return undefined;
  }

  if (activeEngine === "whisper") {
    if (typeof session.onProcessingStart === "function") session.onProcessingStart();
    try {
      const text = await stopAudioCaptureAndTranscribe();
      if (!session.cancelled && !session.completed) {
        session.completed = true;
        activeEngine = null;
        return sanitizeMatches(text ? [text] : []);
      }
      return null;
    } catch (err) {
      if (!session.cancelled && !session.completed) {
        session.completed = true;
        activeEngine = null;
      }
      throw err;
    }
  }

  return null;
}

/**
 * Immediately aborts any active speech capture without emitting results.
 */
export function cancelHybridSpeechCapture() {
  clearActiveStopTimeout();
  if (activeSession) {
    activeSession.cancelled = true;
    activeSession = null;
  }

  const engine = activeEngine;
  activeEngine = null;

  if (engine === "native") {
    cleanupNativeListener();
    import("@capacitor-community/speech-recognition")
      .then(({ SpeechRecognition }) => {
        SpeechRecognition.stop().catch(() => {});
        SpeechRecognition.removeAllListeners().catch(() => {});
      })
      .catch(() => {});
  } else if (engine === "web" && activeWebRecognition) {
    const rec = activeWebRecognition;
    activeWebRecognition = null;
    detachWebRecognition(rec);
    try {
      rec.abort();
    } catch { /* ignore */ }
  } else if (engine === "native-whisper") {
    cleanupNativeListener();
    try {
      const OfflineWhisper = getNativeOfflineWhisperPlugin();
      OfflineWhisper?.cancel().catch(() => {});
    } catch { /* ignore */ }
  } else if (engine === "whisper") {
    cancelAudioCapture();
  }
}
