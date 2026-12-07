// src/services/speechService.js
// Hybrid Speech-to-Text orchestrator:
// 1. Mobile (Capacitor Android/iOS): Native OS SpeechRecognizer via @capacitor-community/speech-recognition
// 2. Web (Desktop/Mobile Browser): Web Speech API (SpeechRecognition / webkitSpeechRecognition)
// 3. Offline Fallback: On-device Whisper (onnx-community/whisper-base.en) via moonshineService

import { Capacitor } from "@capacitor/core";
import {
  prewarmMoonshine,
  subscribeMoonshineStatus,
  startAudioCapture,
  stopAudioCaptureAndTranscribe,
  cancelAudioCapture,
  sanitizeTranscript,
} from "./moonshineService.js";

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

async function isNativeSpeechAvailable() {
  if (!Capacitor.isNativePlatform()) return false;
  try {
    const { SpeechRecognition } = await import("@capacitor-community/speech-recognition");
    const { available } = await SpeechRecognition.available();
    return Boolean(available);
  } catch {
    return false;
  }
}

export function prewarmSpeech() {
  if (typeof window === "undefined") return Promise.resolve(null);
  if (prewarmPromise) return prewarmPromise;

  prewarmPromise = (async () => {
    const hasNative = await isNativeSpeechAvailable();
    const hasWeb = Boolean(getWebSpeechConstructor());

    if (hasNative || hasWeb) {
      updateStatus({ state: "ready", progress: 100, error: null });
      // Silently pre-cache the offline Whisper fallback in the background while online
      // (without changing speechStatus) so offline voice search is guaranteed even if
      // the device lacks an OS offline speech pack.
      if (typeof navigator === "undefined" || navigator.onLine !== false) {
        setTimeout(() => {
          void prewarmMoonshine();
        }, 5000);
      }
      return { engine: hasNative ? "native" : "web" };
    }

    // Neither native nor Web Speech API is available — warm up on-device Whisper fallback.
    if (!whisperUnsubscribe) {
      whisperUnsubscribe = subscribeMoonshineStatus((s) => updateStatus(s));
    }
    await prewarmMoonshine();
    return { engine: "whisper" };
  })().catch((err) => {
    prewarmPromise = null;
    updateStatus({ state: "error", progress: null, error: err?.message || String(err) });
    return null;
  });

  return prewarmPromise;
}

// ---------------------------------------------------------------------------
// Active capture session state
let activeEngine = null; // "native" | "web" | "whisper" | null
let activeWebRecognition = null;
let activeSession = null;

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

function isNoMatchNativeError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return (
    msg.includes("no match") ||
    msg.includes("no speech") ||
    msg.includes("speech timeout") ||
    msg.includes("didn't catch") ||
    msg.includes("code 7") ||
    msg.includes("code 6")
  );
}

function isNativeOfflineOrUnavailableError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return (
    msg.includes("network") ||
    msg.includes("server") ||
    msg.includes("not available") ||
    msg.includes("unavailable") ||
    msg.includes("language") ||
    msg.includes("client side error")
  );
}

/**
 * Starts hybrid voice capture and automatically invokes `onResult(matches)`
 * as soon as the speaker finishes talking.
 */
export async function startHybridSpeechCapture({
  language,
  maxResults = 3,
  onResult,
  onError,
} = {}) {
  const resolvedLanguage = language || (typeof navigator !== "undefined" && navigator.language) || "en-US";
  cancelHybridSpeechCapture();

  const session = { cancelled: false, completed: false };
  activeSession = session;

  const complete = (rawMatches) => {
    if (session.cancelled || session.completed) return;
    session.completed = true;
    activeEngine = null;
    activeWebRecognition = null;
    const matches = sanitizeMatches(rawMatches);
    if (typeof onResult === "function") {
      onResult(matches);
    }
  };

  const fail = (err) => {
    if (session.cancelled || session.completed) return;
    session.completed = true;
    activeEngine = null;
    activeWebRecognition = null;
    if (typeof onError === "function") {
      onError(err);
    }
  };

  const isOffline = typeof navigator !== "undefined" && navigator.onLine === false;

  // 0. When offline, start on-device Whisper upfront from t=0 so we never lose
  // the user's speech waiting for a cloud-dependent recognizer to fail.
  if (isOffline) {
    await startWhisperFallback(session, complete, fail);
    return;
  }

  // 1. Native Mobile (Capacitor Android/iOS)
  if (Capacitor.isNativePlatform()) {
    try {
      const { SpeechRecognition } = await import("@capacitor-community/speech-recognition");
      const { available } = await SpeechRecognition.available();
      if (available) {
        let perm = await SpeechRecognition.checkPermissions();
        if (perm.speechRecognition !== "granted") {
          perm = await SpeechRecognition.requestPermissions();
        }
        if (perm.speechRecognition !== "granted") {
          throw new Error("Microphone speech permission was denied.");
        }
        if (session.cancelled) return;

        activeEngine = "native";
        // partialResults: false lets the OS endpointer stop automatically when speech ends
        // and resolve with top-N ranked hypotheses.
        SpeechRecognition.start({
          language: resolvedLanguage,
          maxResults,
          partialResults: false,
          popup: false,
        })
          .then((res) => {
            complete(res?.matches || []);
          })
          .catch((err) => {
            if (isNativeOfflineOrUnavailableError(err)) {
              console.warn("[Speech] Native STT offline/unavailable, falling back to on-device Whisper:", err);
              activeEngine = null;
              void startWhisperFallback(session, complete, fail);
            } else if (isNoMatchNativeError(err)) {
              complete([]);
            } else {
              fail(err);
            }
          });
        return;
      }
    } catch (err) {
      if (err?.message?.includes("permission")) {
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
        const code = event?.error;
        if (code === "no-speech" || code === "aborted") {
          complete([]);
        } else if (code === "network") {
          // If browser is offline, fall back seamlessly to on-device Whisper
          console.warn("[Speech] Web Speech network error, falling back to on-device Whisper");
          activeEngine = null;
          activeWebRecognition = null;
          void startWhisperFallback(session, complete, fail);
        } else {
          fail(new Error(`Web Speech error: ${code || "unknown"}`));
        }
      };

      recognition.onend = () => {
        if (!session.cancelled && !session.completed && activeEngine === "web") {
          complete([]);
        }
      };

      recognition.start();
      return;
    } catch (err) {
      console.warn("[Speech] Web Speech start failed, falling back to Whisper:", err);
    }
  }

  // 3. Offline On-Device Whisper Fallback
  await startWhisperFallback(session, complete, fail);
}

async function startWhisperFallback(session, complete, fail) {
  if (session.cancelled || session.completed) return;
  try {
    activeEngine = "whisper";
    if (!whisperUnsubscribe) {
      whisperUnsubscribe = subscribeMoonshineStatus((s) => updateStatus(s));
    }
    void prewarmMoonshine();
    await startAudioCapture({
      silenceDurationMs: 1000,
      maxDurationMs: 6000,
      onSpeechEnd: async () => {
        if (session.cancelled || session.completed) return;
        try {
          const text = await stopAudioCaptureAndTranscribe();
          complete(text ? [text] : []);
        } catch (err) {
          fail(err);
        }
      },
    });
  } catch (err) {
    fail(err);
  }
}

/**
 * Manually stops an active recording early and lets the engine finalize.
 */
export async function stopHybridSpeechCapture() {
  const session = activeSession;
  if (!session || session.cancelled || session.completed) return;

  if (activeEngine === "native") {
    try {
      const { SpeechRecognition } = await import("@capacitor-community/speech-recognition");
      await SpeechRecognition.stop();
    } catch { /* ignore */ }
    return;
  }

  if (activeEngine === "web" && activeWebRecognition) {
    try {
      activeWebRecognition.stop();
    } catch { /* ignore */ }
    return;
  }

  if (activeEngine === "whisper") {
    try {
      const text = await stopAudioCaptureAndTranscribe();
      if (!session.cancelled && !session.completed) {
        session.completed = true;
        activeEngine = null;
        return sanitizeMatches(text ? [text] : []);
      }
    } catch {
      return [];
    }
  }
}

/**
 * Immediately aborts any active speech capture without emitting results.
 */
export function cancelHybridSpeechCapture() {
  if (activeSession) {
    activeSession.cancelled = true;
    activeSession = null;
  }

  const engine = activeEngine;
  activeEngine = null;

  if (engine === "native") {
    import("@capacitor-community/speech-recognition")
      .then(({ SpeechRecognition }) => {
        SpeechRecognition.stop().catch(() => {});
        SpeechRecognition.removeAllListeners().catch(() => {});
      })
      .catch(() => {});
  } else if (engine === "web" && activeWebRecognition) {
    try {
      activeWebRecognition.abort();
    } catch { /* ignore */ }
    activeWebRecognition = null;
  } else if (engine === "whisper") {
    cancelAudioCapture();
  }
}
