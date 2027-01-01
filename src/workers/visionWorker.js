// src/workers/visionWorker.js
// 100% Offline Vector Embedding Engine via CLIP (Xenova/clip-vit-base-patch32)
// Generates unified 512-dimensional multimodal embeddings for zero-tag visual search.

let clipPromise = null;
let candidatePromptEmbeddingsPromise = null;

const LOW_MEMORY_DEVICE =
  typeof navigator !== "undefined" &&
  Number.isFinite(navigator.deviceMemory) &&
  navigator.deviceMemory <= 4;

function publishModelStatus(status) {
  self.postMessage({ type: "MODEL_STATUS", ...status });
}

function normalizeVector(data) {
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    sum += data[i] * data[i];
  }
  const norm = Math.sqrt(sum) || 1e-12;
  const normalized = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) {
    normalized[i] = data[i] / norm;
  }
  return Array.from(normalized);
}

async function hasLocalClipFiles(modelId) {
  try {
    const res = await fetch(`/models/${modelId}/config.json`, { method: "GET" });
    if (!res.ok) return false;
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

async function hasLocalMobileClipFiles() {
  try {
    const [vRes, tRes] = await Promise.all([
      fetch("/models/mobileclip-s0/vision_model_quantized.onnx", { method: "HEAD" }),
      fetch("/models/mobileclip-s0/text_model_quantized.onnx", { method: "HEAD" }),
    ]);
    const vType = vRes.headers.get("content-type") || "";
    const tType = tRes.headers.get("content-type") || "";
    return vRes.ok && tRes.ok && !vType.includes("text/html") && !tType.includes("text/html");
  } catch {
    return false;
  }
}

async function preprocessImageForMobileClip(blob) {
  const bitmap = await createImageBitmap(blob, {
    resizeWidth: 256,
    resizeHeight: 256,
    resizeQuality: "high",
  });
  try {
    const canvas = new OffscreenCanvas(256, 256);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, 256, 256);
    const { data } = ctx.getImageData(0, 0, 256, 256);
    const planeSize = 256 * 256;
    const tensorData = new Float32Array(3 * planeSize);
    for (let i = 0; i < planeSize; i++) {
      const idx = i * 4;
      tensorData[i] = data[idx] / 255.0;
      tensorData[planeSize + i] = data[idx + 1] / 255.0;
      tensorData[2 * planeSize + i] = data[idx + 2] / 255.0;
    }
    return tensorData;
  } finally {
    bitmap.close();
  }
}

async function getClipModels() {
  if (!clipPromise) {
    publishModelStatus({ state: "loading", progress: null });
    clipPromise = (async () => {
      const [hasMobileClip, localOrt] = await Promise.all([
        hasLocalMobileClipFiles(),
        hasLocalOrtWasm(),
      ]);

      if (hasMobileClip) {
        const ort = await import("onnxruntime-web");
        if (localOrt) {
          ort.env.wasm.wasmPaths = {
            mjs: "/ort/ort-wasm-simd-threaded.asyncify.mjs",
            wasm: "/ort/ort-wasm-simd-threaded.asyncify.wasm",
          };
        }
        if (!self.crossOriginIsolated) {
          ort.env.wasm.numThreads = 1;
        }
        publishModelStatus({ state: "loading", progress: 15 });

        const { AutoTokenizer, env } = await import("@huggingface/transformers");
        env.localModelPath = "/models/";
        env.allowLocalModels = true;
        env.allowRemoteModels = false;
        env.useBrowserCache = true;
        const tokenizer = await AutoTokenizer.from_pretrained("mobileclip-s0/tokenizer");
        publishModelStatus({ state: "loading", progress: 35 });

        const sessionOptions = { executionProviders: ["wasm"] };
        const visionSession = await ort.InferenceSession.create(
          "/models/mobileclip-s0/vision_model_quantized.onnx",
          sessionOptions
        );
        publishModelStatus({ state: "loading", progress: 65 });

        const textSession = await ort.InferenceSession.create(
          "/models/mobileclip-s0/text_model_quantized.onnx",
          sessionOptions
        );
        publishModelStatus({ state: "loading", progress: 95 });

        const padTo77 = (texts) => {
          const encoded = tokenizer(texts, {
            padding: "max_length",
            max_length: 77,
            truncation: true,
          });
          const raw = encoded.input_ids.data;
          const batch = texts.length;
          const out = new BigInt64Array(batch * 77);
          for (let i = 0; i < out.length; i++) {
            out[i] = BigInt(raw[i] ?? 0);
          }
          return new ort.Tensor("int64", out, [batch, 77]);
        };

        const visionModel = async (pixelFloat32) => {
          const inputTensor = new ort.Tensor("float32", pixelFloat32, [1, 3, 256, 256]);
          const results = await visionSession.run({ pixel_values: inputTensor });
          return { image_embeds: results.image_embeds };
        };

        const textModel = async (texts) => {
          const inputIds = padTo77(texts);
          const results = await textSession.run({ input_ids: inputIds });
          return { text_embeds: results.text_embeds };
        };

        publishModelStatus({ state: "ready", progress: 100 });
        return {
          isMobileClip: true,
          processor: preprocessImageForMobileClip,
          visionModel,
          tokenizer: (texts) => texts,
          textModel,
        };
      }

      const {
        AutoTokenizer,
        AutoProcessor,
        CLIPTextModelWithProjection,
        CLIPVisionModelWithProjection,
        env,
      } = await import("@huggingface/transformers");

      // Always persist downloaded model files so they are only fetched once.
      // The Cache API is available in Capacitor's WebView (capacitor://localhost),
      // so we unconditionally enable both caches. If the Cache API is somehow
      // unavailable we fall back gracefully — the model will re-download that
      // session but will work correctly.
      let isCacheAvailable = false;
      try {
        isCacheAvailable = typeof caches !== "undefined" && typeof caches.open === "function";
      } catch {
        // Cache API unavailable in this context
      }

      const modelId = "Xenova/clip-vit-base-patch32";
      const localBundled = await hasLocalClipFiles(modelId);

      env.useBrowserCache = true;        // always try Cache API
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
      let textPct = 0;
      let visionPct = 0;
      let lastPublishedPct = -1;

      const publishCombinedProgress = () => {
        // Weight text (~42%) and vision (~58%) models proportionally to their file sizes
        const combined = Math.min(99, Math.round(textPct * 0.42 + visionPct * 0.58));
        if (combined > lastPublishedPct) {
          lastPublishedPct = combined;
          publishModelStatus({ state: "loading", progress: combined });
        }
      };

      const makeProgressCallback = (setter) => (progress) => {
        const isWeightsFile = !progress.file || progress.file.endsWith(".onnx");
        if (progress.status === "progress_total") {
          const pct = Math.max(0, Math.min(100, Number(progress.progress) || 0));
          setter(pct);
          publishCombinedProgress();
        } else if (progress.status === "progress" && isWeightsFile) {
          const pct = Math.max(0, Math.min(100, Number(progress.progress) || 0));
          setter(pct);
          publishCombinedProgress();
        } else if (progress.status === "done" && isWeightsFile) {
          setter(100);
          publishCombinedProgress();
        }
      };

      const loadForDevice = async (device) => {
        textPct = 0;
        visionPct = 0;
        lastPublishedPct = -1;
        return Promise.all([
          AutoTokenizer.from_pretrained(modelId),
          AutoProcessor.from_pretrained(modelId),
          CLIPTextModelWithProjection.from_pretrained(modelId, {
            device,
            dtype: "q8",
            progress_callback: makeProgressCallback((p) => { textPct = Math.max(textPct, p); }),
          }),
          CLIPVisionModelWithProjection.from_pretrained(modelId, {
            device,
            dtype: "q8",
            progress_callback: makeProgressCallback((p) => { visionPct = Math.max(visionPct, p); }),
          }),
        ]);
      };

      let hasWebGpu = false;
      try {
        if (typeof navigator !== "undefined" && navigator.gpu?.requestAdapter) {
          const adapter = await navigator.gpu.requestAdapter();
          hasWebGpu = Boolean(adapter);
        }
      } catch {
        hasWebGpu = false;
      }

      let tokenizer, processor, textModel, visionModel;
      if (hasWebGpu) {
        try {
          [tokenizer, processor, textModel, visionModel] = await loadForDevice("webgpu");
        } catch (webGpuErr) {
          console.warn("[VisionWorker] WebGPU CLIP init failed, falling back to WASM:", webGpuErr);
          [tokenizer, processor, textModel, visionModel] = await loadForDevice("wasm");
        }
      } else {
        [tokenizer, processor, textModel, visionModel] = await loadForDevice("wasm");
      }

      publishModelStatus({ state: "ready", progress: 100 });
      // Pre-compute category prompt embeddings in background (cached in IndexedDB)
      void getCandidateEmbeddings(tokenizer, textModel).catch(() => {});
      return { tokenizer, processor, textModel, visionModel };
    })().catch((error) => {
      clipPromise = null;
      publishModelStatus({ state: "error", error: error?.message || String(error) });
      throw error;
    });
  }
  return clipPromise;
}

// Curated dictionary of everyday real-world visual concepts for automatic offline tag extraction
const VISUAL_CATEGORIES = [
  // Drinks & Food
  { prompt: "a photo of a cup of coffee, tea, or mug", tags: ["#cup", "#tea", "#coffee"] },
  { prompt: "a photo of a water bottle or drink", tags: ["#bottle", "#drink"] },
  { prompt: "a photo of food, meal, or cooked dish on a plate", tags: ["#food", "#meal"] },
  { prompt: "a photo of snacks, cake, or bakery dessert", tags: ["#food", "#snack"] },
  { prompt: "a photo of fresh fruits or vegetables", tags: ["#fruit", "#food"] },

  // Tech & Desk
  { prompt: "a photo of a computer mouse or trackpad", tags: ["#mouse", "#tech"] },
  { prompt: "a photo of a laptop computer", tags: ["#laptop", "#tech"] },
  { prompt: "a photo of a computer keyboard", tags: ["#keyboard", "#tech"] },
  { prompt: "a photo of a smartphone or mobile phone", tags: ["#phone", "#mobile"] },
  { prompt: "a photo of a computer monitor or television screen", tags: ["#screen", "#tech"] },
  { prompt: "a photo of headphones or earphones", tags: ["#headphones", "#audio"] },
  { prompt: "a photo of a wristwatch or smartwatch", tags: ["#watch"] },

  // Vehicles
  { prompt: "a photo of a motorcycle, scooter, or motorbike", tags: ["#motorcycle", "#vehicle"] },
  { prompt: "a photo of a car or automobile", tags: ["#car", "#vehicle"] },
  { prompt: "a photo of a vehicle license plate", tags: ["#vehicle", "#licenseplate"] },
  { prompt: "a photo of a bicycle", tags: ["#bicycle"] },
  { prompt: "a photo of a parking spot, garage, or vehicle parking lot", tags: ["#parking", "#vehicle"] },

  // Personal items & apparel
  { prompt: "a photo of shoes or sneakers", tags: ["#shoes"] },
  { prompt: "a photo of a backpack, shoulder bag, or handbag", tags: ["#bag"] },
  { prompt: "a photo of eyeglasses or sunglasses", tags: ["#glasses"] },
  { prompt: "a photo of house keys or car keys", tags: ["#keys"] },
  { prompt: "a photo of a wallet or purse", tags: ["#wallet"] },
  { prompt: "a photo of clothes, shirt, jacket, or apparel", tags: ["#clothing"] },
  { prompt: "a photo of a book, textbook, novel, or thick bound notebook", tags: ["#book", "#notes"] },
  { prompt: "a photo of an ID card, driver's license, credit card, or passport", tags: ["#idcard", "#document"] },
  { prompt: "a photo of medicine, pills, tablets, or prescription bottle", tags: ["#medicine", "#health"] },
  { prompt: "a photo of a cardboard delivery box, parcel, or shipping package", tags: ["#package", "#delivery"] },
  { prompt: "a photo of a phone charger, power adapter, or charging cable", tags: ["#charger", "#tech"] },
  { prompt: "a photo of a chair, desk, table, sofa, or indoor furniture", tags: ["#furniture"] },

  // Paper, Documents & Signatures
  { prompt: "a photo of a handwritten signature, sign, or autograph on a piece of paper", tags: ["#signature", "#document"] },
  { prompt: "a photo of handwriting or handwritten note on paper", tags: ["#notes", "#document"] },
  { prompt: "a photo of a paper retail cash receipt, store checkout invoice, or payment slip with price totals", tags: ["#receipt", "#bill"] },
  { prompt: "a photo of an official printed paper document, ID card, or certificate", tags: ["#document"] },

  // Logos, Graphics & Branding
  { prompt: "a digital graphic logo, company brand emblem, symbol, icon, or typography on a plain background", tags: ["#logo", "#brand", "#graphic"] },

  // Badges, Events, Tickets & Illustrations
  { prompt: "a photo of a conference badge, event pass, ticket, or participant lanyard card", tags: ["#badge", "#ticket", "#event"] },
  { prompt: "a digital artwork, fantasy illustration, halloween painting, or artistic poster", tags: ["#artwork", "#illustration", "#event"] },

  // People & Nature
  { prompt: "a photo of a human hand holding an item", tags: ["#hand"] },
  { prompt: "a photo of a portrait of a person", tags: ["#person"] },
  { prompt: "a photo of a pet dog or puppy", tags: ["#dog", "#pet"] },
  { prompt: "a photo of a pet cat or kitten", tags: ["#cat", "#pet"] },
  { prompt: "a photo of green plants or flowers", tags: ["#plants", "#nature"] },
  { prompt: "a photo of outdoor landscape, trees, or scenery", tags: ["#scenery", "#nature"] },

  // Home Appliances & Electronics
  { prompt: "a photo of an air conditioner, AC unit, or wall-mounted cooling appliance", tags: ["#appliance", "#ac"] },
  { prompt: "a photo of a ceiling fan, table fan, or air cooler", tags: ["#appliance", "#fan"] },
  { prompt: "a photo of a refrigerator, washing machine, microwave, or kitchen appliance", tags: ["#appliance", "#kitchen"] },
  { prompt: "a photo of a television, TV screen, or remote control", tags: ["#tv", "#appliance"] },
  { prompt: "a photo of a phone charger, USB cable, power adapter, or power bank", tags: ["#charger", "#cable"] },
  { prompt: "a photo of a Wi-Fi router, modem, or network device", tags: ["#router", "#tech"] },

  // Personal Items & Accessories
  { prompt: "a photo of house keys, car keys, bike keys, or a keychain", tags: ["#keys"] },
  { prompt: "a photo of a leather wallet, purse, or cardholder", tags: ["#wallet"] },
  { prompt: "a photo of a backpack, handbag, or luggage bag", tags: ["#bag"] },
  { prompt: "a photo of a wristwatch or smartwatch", tags: ["#watch"] },
  { prompt: "a photo of eyeglasses, sunglasses, or spectacles", tags: ["#glasses"] },
  { prompt: "a photo of sneakers, shoes, sandals, or footwear", tags: ["#shoes"] },
  { prompt: "a photo of clothing, shirt, jacket, or outfit", tags: ["#clothes"] },

  // Furniture, Rooms & Buildings
  { prompt: "a photo of a chair, sofa, table, bed, or indoor furniture", tags: ["#furniture", "#room"] },
  { prompt: "a photo of a building, house exterior, rooftop, or street", tags: ["#building", "#outdoor"] },
  { prompt: "a photo of a door, lock, gate, or window", tags: ["#door", "#home"] },

  // Tools, Medicine & Everyday Objects
  { prompt: "a photo of hand tools, screwdriver, wrench, or hardware", tags: ["#tools", "#hardware"] },
  { prompt: "a photo of medicine, pill bottle, tablet strip, or medical kit", tags: ["#medicine", "#health"] },
  { prompt: "a photo of groceries, fruits, vegetables, or packaged food", tags: ["#food", "#groceries"] },
];

let candidatePromptEmbeddings = null;

function getCategoriesSignature() {
  const joined = VISUAL_CATEGORIES.map((c) => c.prompt).join("|");
  let hash = 2166136261;
  for (let i = 0; i < joined.length; i++) {
    hash ^= joined.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return `mobileclip_s0_v1_${VISUAL_CATEGORIES.length}_${hash >>> 0}`;
}

function openEmbeddingCacheDb() {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open("voicepad_clip_cache", 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("embeddings")) {
          db.createObjectStore("embeddings");
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function loadCachedCandidateEmbeddings(signature) {
  const db = await openEmbeddingCacheDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction("embeddings", "readonly");
      const req = tx.objectStore("embeddings").get(signature);
      req.onsuccess = () => {
        const val = req.result;
        if (Array.isArray(val) && val.length === VISUAL_CATEGORIES.length) {
          resolve(val.map((arr) => (arr instanceof Float32Array ? arr : new Float32Array(arr))));
        } else {
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function saveCachedCandidateEmbeddings(signature, rows) {
  const db = await openEmbeddingCacheDb();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction("embeddings", "readwrite");
      tx.objectStore("embeddings").put(rows, signature);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function getCandidateEmbeddings(tokenizer, textModel) {
  if (candidatePromptEmbeddings) return candidatePromptEmbeddings;
  if (!candidatePromptEmbeddingsPromise) {
    candidatePromptEmbeddingsPromise = (async () => {
      const signature = getCategoriesSignature();
      const cachedRows = await loadCachedCandidateEmbeddings(signature);
      if (cachedRows) {
        candidatePromptEmbeddings = cachedRows;
        return cachedRows;
      }

      const prompts = VISUAL_CATEGORIES.map((c) => c.prompt);
      const inputs = tokenizer(prompts, { padding: true, truncation: true });
      const { text_embeds } = await textModel(inputs);
      const dim = 512;
      const data = text_embeds.data;
      const rows = [];
      for (let i = 0; i < VISUAL_CATEGORIES.length; i++) {
        const offset = i * dim;
        const row = new Float32Array(dim);
        let sum = 0;
        for (let j = 0; j < dim; j++) {
          const v = data[offset + j];
          row[j] = v;
          sum += v * v;
        }
        const norm = Math.sqrt(sum) || 1e-12;
        for (let j = 0; j < dim; j++) {
          row[j] /= norm;
        }
        rows.push(row);
      }
      candidatePromptEmbeddings = rows;
      void saveCachedCandidateEmbeddings(signature, rows);
      return rows;
    })().catch((error) => {
      candidatePromptEmbeddingsPromise = null;
      throw error;
    });
  }
  return candidatePromptEmbeddingsPromise;
}

function extractVisualTags(imageEmbedding, candidateEmbeddings, threshold = 0.235) {
  if (!imageEmbedding || !candidateEmbeddings || candidateEmbeddings.length === 0) return [];
  const scored = [];
  for (let i = 0; i < VISUAL_CATEGORIES.length; i++) {
    const catEmbed = candidateEmbeddings[i];
    let dot = 0;
    for (let j = 0; j < 512; j++) {
      dot += imageEmbedding[j] * catEmbed[j];
    }
    scored.push({ index: i, tags: VISUAL_CATEGORIES[i].tags, score: dot });
  }

  scored.sort((a, b) => b.score - a.score);

  if (scored.length === 0 || scored[0].score < threshold) {
    return [];
  }

  const topScore = scored[0].score;
  const tags = new Set();

  for (const item of scored) {
    if (item.score >= threshold && item.score >= topScore - 0.02) {
      for (const t of item.tags) {
        if (tags.size < 4) tags.add(t);
      }
    }
    if (tags.size >= 3) break;
  }

  // Cross-category semantic disambiguation:
  // 1. If photo is primarily of a person, don't label as a paper document, receipt, or webcam screen/tech
  if (tags.has("#person")) {
    tags.delete("#document");
    tags.delete("#receipt");
    tags.delete("#bill");
    if (scored[0].tags.includes("#person") && !tags.has("#laptop") && !tags.has("#phone") && !tags.has("#keyboard")) {
      tags.delete("#screen");
      tags.delete("#tech");
    }
  }

  // 2. If photo is a brand logo or vector graphic, don't label as a receipt or document or vehicle
  if (tags.has("#logo") || tags.has("#brand") || tags.has("#graphic")) {
    tags.delete("#receipt");
    tags.delete("#bill");
    tags.delete("#document");
    tags.delete("#vehicle");
  }

  // 3. If artwork / illustration, don't label as receipt / bill / vehicle
  if (tags.has("#artwork") || tags.has("#illustration")) {
    tags.delete("#receipt");
    tags.delete("#bill");
    tags.delete("#vehicle");
  }

  return Array.from(tags);
}

async function toBlob(imageSource) {
  return imageSource instanceof Blob ? imageSource : (await fetch(imageSource)).blob();
}

async function embedImage(imageSource) {
  const { isMobileClip, processor, visionModel, tokenizer, textModel } = await getClipModels();
  const blob = await toBlob(imageSource);
  let url = null;
  try {
    let inputs;
    if (isMobileClip) {
      inputs = await processor(blob);
    } else {
      const { load_image } = await import("@huggingface/transformers");
      url = URL.createObjectURL(blob);
      const img = await load_image(url);
      inputs = await processor(img);
    }
    const { image_embeds } = await visionModel(inputs);
    const embedding = normalizeVector(image_embeds.data);
    let visualTags = [];
    try {
      const candidates = await getCandidateEmbeddings(tokenizer, textModel);
      visualTags = extractVisualTags(embedding, candidates, isMobileClip ? 0.17 : 0.235);
    } catch (tagErr) {
      console.warn("[VisionWorker] Visual tag extraction skipped:", tagErr);
    }
    return { embedding, visualTags };
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}

async function embedText(text) {
  const clean = (text || "").trim();
  if (!clean) return null;
  const { tokenizer, textModel } = await getClipModels();
  const inputs = tokenizer([clean], { padding: true, truncation: true });
  const { text_embeds } = await textModel(inputs);
  return normalizeVector(text_embeds.data);
}

async function createThumbnail(imageSource) {
  const bitmap = await createImageBitmap(await toBlob(imageSource));
  try {
    const maxDim = LOW_MEMORY_DEVICE ? 320 : 480;
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not prepare image preview.");
    context.drawImage(bitmap, 0, 0, width, height);
    return await canvas.convertToBlob({ type: "image/jpeg", quality: 0.78 });
  } finally {
    bitmap.close();
  }
}

self.onmessage = async ({ data }) => {
  try {
    let result;
    if (data.type === "warmup") {
      const { tokenizer, textModel } = await getClipModels();
      await getCandidateEmbeddings(tokenizer, textModel);
      result = { warmed: true };
    } else if (data.type === "embedImage") {
      result = await embedImage(data.imageSource);
    } else if (data.type === "embedText") {
      result = await embedText(data.text);
    } else if (data.type === "thumbnail") {
      result = await createThumbnail(data.imageSource);
    } else {
      result = null;
    }
    self.postMessage({ id: data.id, result });
  } catch (error) {
    self.postMessage({ id: data.id, error: error?.message || "Vision task failed." });
  }
};
