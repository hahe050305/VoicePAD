// src/workers/moonshineWorker.js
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
    const contentType = res.headers.get("content-type") || "";
    // Guard against Vite SPA fallback returning index.html with 200 OK
    return contentType.includes("application/json") || contentType.includes("text/plain");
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
        isCacheAvailable = false;
      }

      const modelId = "onnx-community/whisper-tiny.en";
      const localBundled = await hasLocalModelFiles(modelId);

      env.useBrowserCache = true;
      env.useWasmCache = isCacheAvailable;
      env.localModelPath = "/models/";
      env.allowLocalModels = localBundled;
      env.allowRemoteModels = !localBundled;

      const progress_callback = (progress) => {
        if (progress.status === "progress_total" || progress.status === "progress") {
          postStatus({
            state: "loading",
            progress: Math.round(progress.progress ?? 0),
          });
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
