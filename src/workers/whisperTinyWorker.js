// src/workers/whisperTinyWorker.js
// 100% Offline Speech-to-Text Fallback Worker using Whisper (onnx-community/whisper-tiny.en).
// Supports both bundled APK local models (/models/...) and Browser Cache API.

let pipelinePromise = null;

function postStatus(status) {
  self.postMessage({ type: "STATUS", ...status });
}

async function hasLocalModelFiles(modelId) {
  try {
    const res = await fetch(`/models/${modelId}/config.json`, { method: "GET" });
    if (!res.ok) return false;
    // Parse JSON to guard against Vite SPA fallback returning index.html with 200 OK
    // without relying on strict Content-Type headers in Capacitor WebView.
    const cfg = await res.json();
    return Boolean(cfg && typeof cfg === "object");
  } catch {
    return false;
  }
}

async function hasLocalOrtWasm() {
  try {
    const res = await fetch("/ort/ort-wasm-simd-threaded.asyncify.mjs", { method: "HEAD" });
    if (!res.ok) return false;
    const contentType = res.headers.get("content-type") || "";
    return !contentType.includes("text/html");
  } catch {
    return false;
  }
}

async function getTranscriber() {
  if (!pipelinePromise) {
    postStatus({ state: "loading", progress: null });
    pipelinePromise = (async () => {
      const { pipeline, env } = await import("@huggingface/transformers");

      let isCacheAvailable = false;
      try {
        isCacheAvailable = typeof caches !== "undefined" && typeof caches.open === "function";
      } catch {
        // Cache API unavailable in this context
      }

      const modelId = "onnx-community/whisper-tiny.en";
      const [localBundled, localOrt] = await Promise.all([
        hasLocalModelFiles(modelId),
        hasLocalOrtWasm(),
      ]);

      env.useBrowserCache = true;
      env.useWasmCache = isCacheAvailable;
      env.localModelPath = "/models/";
      env.allowLocalModels = localBundled;
      env.allowRemoteModels = !localBundled;

      if (env.backends?.onnx?.wasm) {
        if (localOrt) {
          env.backends.onnx.wasm.wasmPaths = {
            mjs: "/ort/ort-wasm-simd-threaded.asyncify.mjs",
            wasm: "/ort/ort-wasm-simd-threaded.asyncify.wasm",
          };
        }
        if (!self.crossOriginIsolated) {
          env.backends.onnx.wasm.numThreads = 1;
        }
      }

      let encoderPct = 0;
      let decoderPct = 0;
      let lastPublishedPct = -1;

      const progress_callback = (progress) => {
        const file = String(progress.file || "");
        if (progress.status === "progress_total") {
          const pct = Math.min(99, Math.round(progress.progress ?? 0));
          if (pct > lastPublishedPct) {
            lastPublishedPct = pct;
            postStatus({ state: "loading", progress: pct });
          }
          return;
        }
        if ((progress.status === "progress" || progress.status === "done") && file.endsWith(".onnx")) {
          const pct = progress.status === "done" ? 100 : Math.max(0, Math.min(100, Number(progress.progress) || 0));
          if (file.includes("encoder")) {
            encoderPct = Math.max(encoderPct, pct);
          } else {
            decoderPct = Math.max(decoderPct, pct);
          }
          // Weight encoder (~25%) and decoder (~75%) proportionally to their sizes
          const combined = Math.min(99, Math.round(encoderPct * 0.25 + decoderPct * 0.75));
          if (combined > lastPublishedPct) {
            lastPublishedPct = combined;
            postStatus({ state: "loading", progress: combined });
          }
        }
      };

      const transcriber = await pipeline("automatic-speech-recognition", modelId, {
        dtype: "q8",
        device: "wasm",
        progress_callback,
      });

      postStatus({ state: "ready", progress: 100 });
      return transcriber;
    })().catch((err) => {
      pipelinePromise = null;
      postStatus({ state: "error", error: err?.message || String(err) });
      throw err;
    });
  }
  return pipelinePromise;
}

self.onmessage = async ({ data }) => {
  const { id, type, audioData } = data;

  try {
    if (type === "warmup") {
      await getTranscriber();
      self.postMessage({ id, result: { warmed: true } });
      return;
    }

    if (type === "transcribe") {
      const transcriber = await getTranscriber();

      if (!audioData || audioData.length === 0) {
        self.postMessage({ id, result: { text: "" } });
        return;
      }

      const durationSec = audioData.length / 16000;
      const max_new_tokens = Math.max(64, Math.ceil(durationSec * 24));

      const output = await transcriber(audioData, {
        max_new_tokens,
        no_repeat_ngram_size: 3,
        repetition_penalty: 1.1,
        return_timestamps: false,
      });
      const rawText = Array.isArray(output)
        ? output[0]?.text || ""
        : typeof output === "string"
          ? output
          : output?.text || "";
      self.postMessage({ id, result: { text: rawText.trim() } });
      return;
    }

    self.postMessage({ id, error: `Unknown task type: ${type}` });
  } catch (error) {
    self.postMessage({ id, error: error?.message || "Whisper transcription failed." });
  }
};
