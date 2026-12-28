// tests/voice-pipeline-stress.test.js
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-web";

import {
  resampleTo16k,
  preparePcmForWhisperTiny,
  sanitizeTranscript,
} from "../src/services/whisperTinyService.js";
import {
  startHybridSpeechCapture,
  stopHybridSpeechCapture,
  cancelHybridSpeechCapture,
} from "../src/services/speechService.js";

test("Silero VAD v5 ONNX model handles 120 consecutive 512-sample frames with 64-sample context and scalar sr", async () => {
  const modelPath = path.resolve("android/app/src/main/assets/models/silero_vad.onnx");
  const modelBytes = fs.readFileSync(modelPath);
  const session = await ort.InferenceSession.create(modelBytes);

  assert.deepEqual(session.inputNames, ["input", "state", "sr"]);
  assert.deepEqual(session.outputNames, ["output", "stateN"]);

  const srMeta = session.inputMetadata.find((m) => m.name === "sr");
  assert.deepEqual(srMeta.shape, []);

  let state = new ort.Tensor("float32", new Float32Array(2 * 1 * 128), [2, 1, 128]);
  let context = new Float32Array(64);
  const sr = new ort.Tensor("int64", BigInt64Array.from([16000n]), []);

  for (let frameIdx = 0; frameIdx < 120; frameIdx++) {
    const frame512 = new Float32Array(512);
    const amp = frameIdx >= 30 && frameIdx <= 80 ? 0.25 : 0.001;
    for (let i = 0; i < 512; i++) {
      const t = (frameIdx * 512 + i) / 16000;
      frame512[i] =
        amp *
        (0.5 * Math.sin(2 * Math.PI * 190 * t) +
          0.3 * Math.sin(2 * Math.PI * 420 * t) +
          0.2 * Math.sin(2 * Math.PI * 1150 * t));
    }

    const input576 = new Float32Array(64 + 512);
    input576.set(context, 0);
    input576.set(frame512, 64);
    context = frame512.slice(512 - 64);

    const out = await session.run({
      input: new ort.Tensor("float32", input576, [1, 576]),
      state,
      sr,
    });
    state = out.stateN;
    const prob = out.output.data[0];
    assert.ok(Number.isFinite(prob) && prob >= 0 && prob <= 1, `Invalid VAD prob at frame ${frameIdx}: ${prob}`);
  }
});

test("Whisper DSP pipeline stress: multi-rate resampling, quiet speech boost, and 8s buffer", () => {
  const rates = [8000, 16000, 44100, 48000, 96000];
  for (const rate of rates) {
    const len = Math.round(rate * 1.2);
    const buf = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      buf[i] = Math.sin((2 * Math.PI * 280 * i) / rate) * 0.015;
    }
    const pcm16k = resampleTo16k(buf, rate);
    assert.ok(Math.abs(pcm16k.length - 19200) <= 2, `Unexpected resampled length for ${rate}Hz: ${pcm16k.length}`);

    const prepared = preparePcmForWhisperTiny(pcm16k);
    assert.ok(prepared instanceof Float32Array, `Quiet speech at ${rate}Hz should not be dropped`);
    for (let i = 0; i < prepared.length; i++) {
      assert.ok(prepared[i] >= -1 && prepared[i] <= 1, "Normalized sample out of [-1, 1]");
    }
  }

  // 8-second stress buffer (128,000 samples at 16kHz) repeated 25 times
  const longBuf = new Float32Array(16000 * 8);
  for (let i = 32000; i < 96000; i++) {
    longBuf[i] = Math.sin((2 * Math.PI * 350 * i) / 16000) * 0.12;
  }
  const t0 = Date.now();
  for (let iter = 0; iter < 25; iter++) {
    const out = preparePcmForWhisperTiny(longBuf);
    assert.ok(out && out.length >= 64000 && out.length < longBuf.length);
  }
  assert.ok(Date.now() - t0 < 2000, "25x 8s PCM prep should complete well under 2s");
});

test("sanitizeTranscript stress: rejects hallucinations & noise, preserves valid queries", () => {
  const rejected = [
    "",
    "   ",
    "...",
    "[BLANK_AUDIO]",
    "(inaudible)",
    "♪ ♪",
    "Thank you.",
    "Thanks for watching!",
    "Thanks for listening.",
    "Goodbye.",
    "Subtitles by Amara.org",
  ];
  for (const sample of rejected) {
    assert.equal(sanitizeTranscript(sample), "", `Expected empty for hallucination: ${sample}`);
  }

  const valid = [
    ["  find my passport! ", "find my passport"],
    ["[Music] red car number plate?", "red car number plate"],
    ["  (cough)   grocery receipt. ", "grocery receipt"],
  ];
  for (const [raw, expected] of valid) {
    assert.equal(sanitizeTranscript(raw), expected);
  }
});

test("speechService stress: online-first Web Speech, rapid cancel isolation, and clean stop", async () => {
  const origWindow = globalThis.window;
  const origNavigator = globalThis.navigator;

  const instances = [];
  class MockSpeechRecognition {
    constructor() {
      this.lang = "en-US";
      this.interimResults = false;
      this.continuous = false;
      this.maxAlternatives = 3;
      this.onresult = null;
      this.onerror = null;
      this.onend = null;
      this.onstart = null;
      this.started = false;
      this.aborted = false;
      this.stopped = false;
      instances.push(this);
    }
    start() {
      this.started = true;
      queueMicrotask(() => this.onstart?.());
    }
    stop() {
      this.stopped = true;
      queueMicrotask(() => this.onend?.());
    }
    abort() {
      this.aborted = true;
    }
  }

  try {
    globalThis.window = {
      SpeechRecognition: MockSpeechRecognition,
      addEventListener: () => {},
    };
    Object.defineProperty(globalThis, "navigator", {
      value: { onLine: true, language: "en-US" },
      configurable: true,
    });

    // 1. Online-first: fires SpeechRecognition and returns sanitized matches
    let resultMatches = null;
    let listeningStarted = false;
    await startHybridSpeechCapture({
      onListeningStart: () => {
        listeningStarted = true;
      },
      onResult: (m) => {
        resultMatches = m;
      },
    });
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(listeningStarted, true);
    assert.equal(instances.length, 1);

    instances[0].onresult?.({
      results: [[{ transcript: "  Car keys! " }, { transcript: "car keys" }, { transcript: "Car key" }]],
    });
    assert.deepEqual(resultMatches, ["Car keys", "Car key"]);

    // 2. Rapid 30-cycle start -> cancel stress: stale callbacks must never leak
    let leakedResults = 0;
    for (let i = 0; i < 30; i++) {
      const idxBefore = instances.length;
      await startHybridSpeechCapture({
        onResult: () => {
          leakedResults++;
        },
      });
      const rec = instances[idxBefore];
      cancelHybridSpeechCapture();
      rec?.onresult?.({ results: [[{ transcript: `stale ${i}` }]] });
      rec?.onerror?.({ error: "network" });
    }
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(leakedResults, 0, "Cancelled sessions must never emit stale results");

    // 3. Manual stop resolves cleanly without hanging
    let stoppedResult = null;
    await startHybridSpeechCapture({
      onResult: (m) => {
        stoppedResult = m;
      },
    });
    await stopHybridSpeechCapture();
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(stoppedResult, []);
  } finally {
    cancelHybridSpeechCapture();
    globalThis.window = origWindow;
    if (origNavigator !== undefined) {
      Object.defineProperty(globalThis, "navigator", {
        value: origNavigator,
        configurable: true,
      });
    }
  }
});

test("Short-query offline STT phrases pass sanitizeTranscript cleanly", async () => {
  const { sanitizeTranscript } = await import("../src/services/whisperTinyService.js");
  const queries = [
    "my bike",
    "my license plate",
    "wifi password",
    "passport",
    "car keys",
  ];
  for (const q of queries) {
    assert.equal(sanitizeTranscript(q), q);
    assert.equal(sanitizeTranscript(`  ${q}  `), q);
  }
  assert.equal(sanitizeTranscript(""), "");
  assert.equal(sanitizeTranscript("[BLANK_AUDIO]"), "");
});
