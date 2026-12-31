// src/App.jsx
import { useEffect, useState, useRef, useCallback } from "react";
import { Capacitor } from "@capacitor/core";
import { db, seedDemoData } from "./db.js";
import { rankedSearch, fastSearch, lexicalSearch, refreshCache, getImageThumbnailUrl, setImageThumbnailUrl, getImageSource } from "./search.js";
import { performOCR, recognizeVehiclePlate, isPureImageText, extractVehiclePlate } from "./ocr.js";
import { deriveTags } from "./tagger.js";
import {
  createImageThumbnail,
  prepareImageForStorage,
  embedImage,
  isVisionModelReady,
  subscribeVisionModelStatus,
  prewarmVisionModel,
} from "./services/visionService.js";
import { prewarmOCR, subscribeOcrStatus } from "./services/tesseractService.js";
import {
  prewarmSpeech,
  subscribeSpeechStatus,
  startHybridSpeechCapture,
  stopHybridSpeechCapture,
  cancelHybridSpeechCapture,
} from "./services/speechService.js";
import { capturePhotoNativeOrWeb, pickPhotoNativeOrWeb } from "./services/cameraAdapter.js";
import { createId } from "./id.js";

// Map detected containers and scenes to high-probability occluded objects
const CONTAINER_AFFORDANCES = { "#licenseplate": [ { label: "Plate No.", tag: "#vehicle", icon: "🚗", isInputTrigger: true }, { label: "Parking spot", tag: "#parking", icon: "🅿️" }, { label: "Car keys", tag: "#keys", icon: "🔑" }, { label: "Parking ticket", tag: "#receipt", icon: "🧾" }, ], "#vehicle": [ { label: "Plate No.", tag: "#vehicle", icon: "🚗", isInputTrigger: true }, { label: "Parking spot", tag: "#parking", icon: "🅿️" }, { label: "Car keys", tag: "#keys", icon: "🔑" }, { label: "In glovebox", tag: "#glovebox", icon: "🗄️" }, { label: "Parking ticket", tag: "#receipt", icon: "🧾" }, ], "#bag": [ { label: "Keys in bag", tag: "#keys", icon: "🔑" }, { label: "Wallet in bag", tag: "#wallet", icon: "👛" }, { label: "Charger in bag", tag: "#charger", icon: "🔌" }, { label: "Passport", tag: "#passport", icon: "🛂" }, { label: "Earphones", tag: "#headphones", icon: "🎧" }, ], "#clothing": [ { label: "Keys in pocket", tag: "#keys", icon: "🔑" }, { label: "Wallet in pocket", tag: "#wallet", icon: "👛" }, { label: "Card / ID", tag: "#idcard", icon: "🪪" }, { label: "Inside jacket", tag: "#jacket", icon: "🧥" }, ], "#tech": [ { label: "Cables / Hub", tag: "#cables", icon: "🔌" }, { label: "Work notes", tag: "#notes", icon: "📝" }, { label: "USB drive", tag: "#drive", icon: "💾" }, { label: "Glasses", tag: "#glasses", icon: "👓" }, ], "#document": [ { label: "Receipt / Bill", tag: "#receipt", icon: "🧾" }, { label: "ID / License", tag: "#idcard", icon: "🪪" }, { label: "Warranty doc", tag: "#document", icon: "📄" }, { label: "Medical report", tag: "#health", icon: "🩺" }, ], "#food": [ { label: "Pills / Meds", tag: "#medicine", icon: "💊" }, { label: "Groceries", tag: "#groceries", icon: "🛒" }, { label: "Snack / Treat", tag: "#snack", icon: "🍫" }, ], "#bottle": [ { label: "Pills / Meds", tag: "#medicine", icon: "💊" }, { label: "Water bottle", tag: "#bottle", icon: "🥤" }, ], };

const DEFAULT_OCCLUDED_CHIPS = [
{ label: "Keys", tag: "#keys", icon: "🔑" }, { label: "Wallet", tag: "#wallet", icon: "👛" }, { label: "Pills / Meds", tag: "#medicine", icon: "💊" }, { label: "Glasses", tag: "#glasses", icon: "👓" }, { label: "Charger", tag: "#charger", icon: "🔌" }, { label: "Important doc", tag: "#document", icon: "📄" }, ];

export function getPredictiveChips(entry) {
  const tags = entry?.tags || [];
for (const [containerTag, chips] of Object.entries(CONTAINER_AFFORDANCES)) { if (tags.includes(containerTag)) return chips;
  }
  return DEFAULT_OCCLUDED_CHIPS;
}

// Set of tags that are either generic, containers, or text-dependent targets where // recognition is incomplete unless OCR succeeded or the user labeled it.
const GENERIC_UNSPECIFIC_TAGS = new Set(["#photo", "#image", "#picture"]);
const INCOMPLETE_WITHOUT_TEXT_OR_LABEL = GENERIC_UNSPECIFIC_TAGS;

// Determines if an image detection / OCR extraction had LOW confidence // (e.g., occluded objects, missing tags, or container scenes like a bag/coat where contents are hidden)
export function isLowConfidenceDetection(entry) { // Existing low-confidence logic.
// Determines if an image detection / OCR extraction had LOW confidence // (e.g., occluded objects, missing tags, or container scenes like a bag/coat where contents are hidden)
if (!entry || entry.type !== "image" || entry.label) return false;

  // 1. Confident OCR extraction:
// If OCR read a license plate or meaningful document text -> NOT low confidence
const hasPlate = Boolean(entry.ocr && extractVehiclePlate(entry.ocr));
  const hasConfidentOcr = Boolean(
    entry.ocr &&
    !isPureImageText(entry.ocr) &&
(entry.ocr.trim().length > 3 || hasPlate) );
  if (hasConfidentOcr) return false;

  const tags = entry.tags || [];

  // 2. Confident non-text standalone objects:
  // Standalone items that don't need text or contain hidden objects:
// (e.g. #dog, #cat, #laptop, #shoes, #bicycle, #bottle, #cup, #plant)
const hasConfidentStandaloneObject = tags.some( (t) => !INCOMPLETE_WITHOUT_TEXT_OR_LABEL.has(t) );
  if (hasConfidentStandaloneObject) return false;

// 3. Otherwise: OCR failed or only container / text-dependent tags found // (e.g. #licenseplate with no OCR text, #document with no OCR text, #bag, or generic #photo) // Low confidence -> SHOW LABEL PILLS!
  return true;
}

// Additional helper to decide when to display predictive labeling UI.
// Shows UI for low-confidence detections *or* when OCR is empty/whitespace.
export function shouldShowPredictive(entry) {
  if (!entry || entry.type !== "image" || entry.label) return false;
  // Wait for the OCR/CLIP pass to finish before showing suggestions. New images
  // start with generic placeholder tags, which are not a low-confidence result.
  return entry.clipFailed === true && isLowConfidenceDetection(entry);
}

// Smoothly interpolates a raw progress value (0-100) using rAF-based lerping
// so progress bars glide between sparse worker events instead of snapping.
// `speed` controls how fast the displayed value catches up: higher = faster.
function extractOcrHighlight(searchQuery, ocrText) {
  const q = (searchQuery || "").toLowerCase();
  const text = (ocrText || "").trim();
  if (!q || !text) return null;

  if (/\b(aadhar|aadhaar|uid)\b/.test(q)) {
    const m = text.match(/\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b/);
    if (m) return { label: "Aadhaar", value: m[0].replace(/\s+/g, " ").trim() };
  }
  if (/\b(plate|license|number\s*plate|bike|car|vehicle|rc)\b/.test(q)) {
    const m = text.match(/\b[A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{1,3}[\s-]?\d{1,4}\b/i);
    if (m) return { label: "Plate", value: m[0].toUpperCase().replace(/\s+/g, " ").trim() };
  }
  if (/\bpan\b/.test(q)) {
    const m = text.match(/\b[A-Z]{5}\d{4}[A-Z]\b/i);
    if (m) return { label: "PAN", value: m[0].toUpperCase() };
  }
  if (/\b(number|id|code|pin)\b/.test(q)) {
    const m = text.match(/\b[A-Z0-9]{2,}[- ]?\d{4,}\b/i);
    if (m) return { label: "ID", value: m[0].trim() };
  }
  return null;
}

function useSmoothedProgress(target, speed = 0.07, paused = false) {
  const [display, setDisplay] = useState(target);
  const rafRef = useRef(null);
  const displayRef = useRef(target);

  useEffect(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (paused) return undefined;

    if (target >= 100) {
      displayRef.current = 100;
      setDisplay(100);
      return undefined;
    }

    function tick() {
      const diff = target - displayRef.current;
      if (Math.abs(diff) < 0.3) {
        displayRef.current = target;
        setDisplay(Math.round(target));
        rafRef.current = null;
        return;
      }
      displayRef.current += diff * speed;
      setDisplay(Math.round(displayRef.current));
      rafRef.current = requestAnimationFrame(tick);
    }

    rafRef.current = requestAnimationFrame(tick);
    return () => { if (rafRef.current) cancelAnimationFrame(rafRef.current); };
  }, [target, speed, paused]);

  return display;
}

export default function App() {
  const [query, setQuery] = useState("");
  const [voiceTranscript, setVoiceTranscript] = useState("");
  const [voiceError, setVoiceError] = useState("");
const [searchMode, setSearchMode] = useState("all"); // "voice" | "text" | "all"
const [filteredEntries, setFilteredEntries] = useState([]);
  const [allEntries, setAllEntries] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [whisperTinyStatus, setWhisperTinyStatus] = useState({ state: "idle", progress: null, error: null });
  const [visionModelStatus, setVisionModelStatus] = useState({ state: "idle", progress: null, error: null });
  // OCR starts as "queued" because it is intentionally delayed 4 s behind
  // CLIP + Voice to allow progressive loading on mobile.
  const [ocrStatus, setOcrStatus] = useState({ state: "queued", progress: null, error: null });
  const [ocrQueued, setOcrQueued] = useState(true);
  const [modelsPreviouslyCached, setModelsPreviouslyCached] = useState(() => {
    try {
      return typeof window !== "undefined" && localStorage.getItem("voicepad_models_cached_v2") === "true";
    } catch {
      return false;
    }
  });
  const [clipPreviouslyCached, setClipPreviouslyCached] = useState(() => {
    try {
      return (
        typeof window !== "undefined" &&
        (localStorage.getItem("voicepad_clip_cached_v1") === "true" ||
          localStorage.getItem("voicepad_models_cached_v2") === "true")
      );
    } catch {
      return false;
    }
  });
  const [ocrPreviouslyCached, setOcrPreviouslyCached] = useState(() => {
    try {
      return (
        typeof window !== "undefined" &&
        (localStorage.getItem("voicepad_ocr_cached_v1") === "true" ||
          localStorage.getItem("voicepad_models_cached_v2") === "true")
      );
    } catch {
      return false;
    }
  });
  const [voicePreviouslyCached, setVoicePreviouslyCached] = useState(() => {
    try {
      return (
        typeof window !== "undefined" &&
        (localStorage.getItem("voicepad_voice_cached_v1") === "true" ||
          localStorage.getItem("voicepad_models_cached_v2") === "true")
      );
    } catch {
      return false;
    }
  });
  const [showModelsPopup, setShowModelsPopup] = useState(false);
  const modelsPopupDismissedRef = useRef(false);
  const bestVoiceHitsRef = useRef([]);
  const [showAiReadyBadge, setShowAiReadyBadge] = useState(false);
  const [isOnline, setIsOnline] = useState(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true
  );
  const [manualNote, setManualNote] = useState("");
  const [autoTags, setAutoTags] = useState([]);
  const prevLoadingRef = useRef(false);

  useEffect(() => {
    const syncOnline = () => setIsOnline(typeof navigator !== "undefined" ? navigator.onLine : true);
    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    const handleVisibility = () => {
      if (document.visibilityState === "visible") syncOnline();
    };
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    window.addEventListener("focus", syncOnline);
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
      window.removeEventListener("focus", syncOnline);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, []);

  const isVisionLoading = visionModelStatus.state === "loading";
  const isOcrLoading = ocrStatus.state === "loading";
  const isWhisperTinyLoading = whisperTinyStatus.state === "loading";
  const isClipEffectivelyReady = clipPreviouslyCached || visionModelStatus.state === "ready";
  const isOcrEffectivelyReady = ocrPreviouslyCached || ocrStatus.state === "ready";
  const isVoiceEffectivelyReady = voicePreviouslyCached || whisperTinyStatus.state === "ready";
  // While offline, a remote model download error is treated as paused (not a hard error)
  // so the UI shows "Paused (Offline)" instead of "AI Offline" and auto-resumes online.
  const hasAnyModelError =
    !modelsPreviouslyCached &&
    isOnline &&
    ((!isClipEffectivelyReady && visionModelStatus.state === "error") ||
      (!isOcrEffectivelyReady && ocrStatus.state === "error") ||
      (!isVoiceEffectivelyReady && whisperTinyStatus.state === "error"));
  // Treat as "ready" once all workers report ready, OR if models were previously
  // cached (they warm up silently from cache — no need to wait for workers).
  const allModelsReady =
    modelsPreviouslyCached ||
    (isClipEffectivelyReady &&
      isOcrEffectivelyReady &&
      isVoiceEffectivelyReady);
  // OCR may still be in its "queued" delay window — treat that as loading too
  // so the status badge and popup reflect the full download in progress.
  const isAnyModelLoading =
    !modelsPreviouslyCached &&
    !allModelsReady &&
    ((!isClipEffectivelyReady && isVisionLoading) ||
      (!isOcrEffectivelyReady && (isOcrLoading || ocrQueued)) ||
      (!isVoiceEffectivelyReady && isWhisperTinyLoading));
  const isDownloadPausedOffline =
    !modelsPreviouslyCached &&
    !clipPreviouslyCached &&
    !isOnline &&
    !allModelsReady;

  // Automatically retry any failed remote model downloads when connectivity returns
  useEffect(() => {
    if (!isOnline || modelsPreviouslyCached) return;
    const retryFailed = () => {
      if (!navigator.onLine) return;
      if (visionModelStatus.state === "error") {
        void Promise.resolve(prewarmVisionModel()).finally(() => {
          setOcrQueued(false);
          void prewarmOCR();
        });
      }
      if (whisperTinyStatus.state === "error") void prewarmSpeech();
      if (ocrStatus.state === "error" && visionModelStatus.state === "ready") void prewarmOCR();
    };
    retryFailed();

    // Android WebView can fire `online` before the network stack is ready;
    // retry once after 4s if a model is still in error state while online.
    const needsRetry =
      visionModelStatus.state === "error" ||
      whisperTinyStatus.state === "error" ||
      (ocrStatus.state === "error" && visionModelStatus.state === "ready");
    if (!needsRetry) return undefined;
    const retryTimer = setTimeout(retryFailed, 4000);
    return () => clearTimeout(retryTimer);
  }, [isOnline, modelsPreviouslyCached, visionModelStatus.state, whisperTinyStatus.state, ocrStatus.state]);

  // Smooth out the raw progress values with rAF lerping so the bars glide
  // between sparse worker events rather than snapping to each reported value.
  // Freeze immediately when offline or errored so bars never keep climbing without internet.
  const rawVisionPct  = (modelsPreviouslyCached || isClipEffectivelyReady) ? 100 : Math.max(0, Math.min(100, visionModelStatus.progress ?? 0));
  const rawOcrPct     = (modelsPreviouslyCached || isOcrEffectivelyReady) ? 100 : Math.max(0, Math.min(100, ocrStatus.progress ?? 0));
  const rawVoicePct   = (modelsPreviouslyCached || isVoiceEffectivelyReady) ? 100 : Math.max(0, Math.min(100, whisperTinyStatus.progress ?? 0));
  const freezeRemoteBars = !modelsPreviouslyCached && !isOnline;
  const smoothVisionPct = useSmoothedProgress(rawVisionPct, 0.12, freezeRemoteBars || visionModelStatus.state === "error");
  const smoothOcrPct    = useSmoothedProgress((modelsPreviouslyCached || isOcrEffectivelyReady) ? 100 : (ocrQueued ? 0 : rawOcrPct), 0.12, ocrStatus.state === "error");
  const smoothVoicePct  = useSmoothedProgress(rawVoicePct, 0.12, freezeRemoteBars || whisperTinyStatus.state === "error");

  // Compute overall progress across all 3 models so finishing Voice or CLIP
  // never causes the overall percentage to drop backward, and clamp monotonically.
  const rawOverallPct = Math.round((smoothVisionPct + (ocrQueued ? 0 : smoothOcrPct) + smoothVoicePct) / 3);
  const maxOverallPctRef = useRef(0);
  if (allModelsReady) {
    maxOverallPctRef.current = 100;
  } else if (rawOverallPct > maxOverallPctRef.current) {
    maxOverallPctRef.current = rawOverallPct;
  }
  const overallLoadingPct = allModelsReady ? 100 : maxOverallPctRef.current;

  useEffect(() => {
    if (visionModelStatus.state === "ready" && !clipPreviouslyCached) {
      setClipPreviouslyCached(true);
      try {
        localStorage.setItem("voicepad_clip_cached_v1", "true");
      } catch { /* ignore storage errors */ }
    }
  }, [visionModelStatus.state, clipPreviouslyCached]);

  useEffect(() => {
    if (ocrStatus.state === "ready" && !ocrPreviouslyCached) {
      setOcrPreviouslyCached(true);
      try {
        localStorage.setItem("voicepad_ocr_cached_v1", "true");
      } catch { /* ignore storage errors */ }
    }
  }, [ocrStatus.state, ocrPreviouslyCached]);

  useEffect(() => {
    if (whisperTinyStatus.state === "ready" && !voicePreviouslyCached) {
      setVoicePreviouslyCached(true);
      try {
        localStorage.setItem("voicepad_voice_cached_v1", "true");
      } catch { /* ignore storage errors */ }
    }
  }, [whisperTinyStatus.state, voicePreviouslyCached]);

  useEffect(() => {
    if (allModelsReady && !modelsPreviouslyCached) {
      setModelsPreviouslyCached(true);
      try {
        localStorage.setItem("voicepad_models_cached_v2", "true");
      } catch { /* ignore storage errors */ }
      const closeTimer = setTimeout(() => setShowModelsPopup(false), 2200);
      return () => clearTimeout(closeTimer);
    }
  }, [allModelsReady, modelsPreviouslyCached]);

  useEffect(() => {
    if (allModelsReady && !hasAnyModelError && !prevLoadingRef.current) {
      prevLoadingRef.current = true;
      setShowAiReadyBadge(true);
      const timer = setTimeout(() => setShowAiReadyBadge(false), 3500);
      return () => clearTimeout(timer);
    }
    if (!allModelsReady || hasAnyModelError) {
      prevLoadingRef.current = false;
      setShowAiReadyBadge(false);
    }
  }, [allModelsReady, hasAnyModelError]);

  // In-card editing state
  const [editingId, setEditingId] = useState(null);
  const [editText, setEditText] = useState("");
  const [editLabel, setEditLabel] = useState("");
  const [editingError, setEditingError] = useState("");

// Card-level Voice Note & Quick Manual Labeling Fallback state
  const [recordingCardId, setRecordingCardId] = useState(null);
  const cardRecognizerRef = useRef(null);
  const [quickLabelingId, setQuickLabelingId] = useState(null);
  const [quickLabelInput, setQuickLabelInput] = useState("");

// Ephemeral Quick Anchor Toast (triggered right upon photo snap)
  const [quickAnchorToast, setQuickAnchorToast] = useState(null);

  // Zoom modal state — entry selected by clicking a card
  const [selectedEntry, setSelectedEntry] = useState(null);
  const [selectedImage, setSelectedImage] = useState(null);
  const [ocrExpandedId, setOcrExpandedId] = useState(null);
  const [revealedOcrIds, setRevealedOcrIds] = useState(() => new Set());

  // Web live camera viewfinder modal state
  const [isWebCameraOpen, setIsWebCameraOpen] = useState(false);
  const [webCameraFacingMode, setWebCameraFacingMode] = useState("environment");
  const [webCameraError, setWebCameraError] = useState("");
  const [webCameraReady, setWebCameraReady] = useState(false);
  const webCameraVideoRef = useRef(null);
  const webCameraStreamRef = useRef(null);

  const toggleOcrRevealed = useCallback((id, e) => {
    if (e) e.stopPropagation();
    setRevealedOcrIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

// Quick First-Time Onboarding Screen state (persisted to avoid annoying repeat visits)
  const [showOnboarding, setShowOnboarding] = useState(() => { try { if (typeof window === "undefined") return true;
      return localStorage.getItem("voicepad_onboarding_seen") !== "true";
    } catch {
      return true;
    }
  });

  const [onboardingSlide, setOnboardingSlide] = useState(0);
  const touchStartXRef = useRef(null);

const dismissOnboarding = useCallback(() => { setShowOnboarding(false);
    setOnboardingSlide(0);
    try {
      localStorage.setItem("voicepad_onboarding_seen", "true");
    } catch {}
  }, []);

  const handleTouchStart = (e) => {
    if (e.touches && e.touches[0]) {
      touchStartXRef.current = e.touches[0].clientX;
    }
  };

  const handleTouchEnd = (e) => {
    if (touchStartXRef.current === null) return;
    const diff = touchStartXRef.current - e.changedTouches[0].clientX;
    if (diff > 45 && onboardingSlide < 2) {
      setOnboardingSlide((prev) => prev + 1);
} else if (diff < -45 && onboardingSlide > 0) { setOnboardingSlide((prev) => prev - 1);
    }
    touchStartXRef.current = null;
  };

  // Keep the feed at the same viewport position while a card is zoomed.
  useEffect(() => {
    if (!selectedEntry) return undefined;

const scrollY = window.scrollY;
const root = document.documentElement;
const body = document.body;
const previousRootOverflow = root.style.overflow;
const previousBodyOverflow = body.style.overflow;
const previousBodyPaddingRight = body.style.paddingRight;
const scrollbarWidth = window.innerWidth - root.clientWidth;

root.style.overflow = "hidden";
body.style.overflow = "hidden";
if (scrollbarWidth > 0) {
  body.style.paddingRight = `${scrollbarWidth}px`;
}
const closeOnEscape = (event) => {
  if (event.key === "Escape") setSelectedEntry(null);
};
window.addEventListener("keydown", closeOnEscape);

    return () => {
      window.removeEventListener("keydown", closeOnEscape);
      root.style.overflow = previousRootOverflow;
      body.style.overflow = previousBodyOverflow;
      body.style.paddingRight = previousBodyPaddingRight;
      if (window.scrollY !== scrollY) {
        window.scrollTo(0, scrollY);
      }
    };
  }, [selectedEntry]);

  useEffect(() => {
    if (selectedEntry?.type !== "image") return undefined;

let cancelled = false;
let imageUrl;
getImageSource(selectedEntry.id)
  .then((url) => {
    imageUrl = url;
    if (cancelled) {
      if (url.startsWith("blob:")) URL.revokeObjectURL(url);
    } else {
      setSelectedImage({ id: selectedEntry.id, url });
    }
  })
  .catch((error) => {
    console.error("[Image] Could not load full-size image:", error);
  });

    return () => {
      cancelled = true;
      if (imageUrl?.startsWith("blob:")) URL.revokeObjectURL(imageUrl);
    };
  }, [selectedEntry?.id, selectedEntry?.type]);

  const listeningRef = useRef(false);
  const voiceSessionIdRef = useRef(0);
  const audioStreamRef = useRef(null);
  const audioContextRef = useRef(null);
  const audioAnalyserRef = useRef(null);
  const fileInputRef = useRef(null);
  const searchDebounceRef = useRef(null);
  const searchRequestIdRef = useRef(0);
  const imageProcessingQueueRef = useRef(Promise.resolve());
  const thumbnailJobsRef = useRef(new Set());

  const cameraInputRef = useRef(null);

const enqueueThumbnailBackfill = useCallback((entries) => { const candidates = entries.filter((entry) => entry.type === "image" && !entry.thumbnailUrl && !entry.thumbnailFailed && !thumbnailJobsRef.current.has(entry.id) );
    if (candidates.length === 0) return;
    candidates.forEach((entry) => thumbnailJobsRef.current.add(entry.id));

const task = imageProcessingQueueRef.current.then(async () => { for (const entry of candidates) { try { const record = await db.images.get(entry.id);
          const source = record?.imageBlob || record?.blobUrl;
          if (!source) throw new Error("Image source is unavailable.");
          const thumbnail = await createImageThumbnail(source);
          if (thumbnail) {
            await db.images.update(entry.id, { thumbnailBlob: thumbnail });
          } else {
            await db.images.update(entry.id, { thumbnailFailed: true });
          }
          const thumbnailUrl = thumbnail ? getImageThumbnailUrl(entry.id, thumbnail) : null;
const updatePreview = (image) => image.id === entry.id ? { ...image, thumbnailUrl, thumbnailFailed: !thumbnail } : image;
          setFilteredEntries((current) => current.map(updatePreview));
          setSelectedEntry((current) => current?.id === entry.id ? updatePreview(current) : current);
        } catch (error) {
          console.warn("[Vision] Could not prepare saved image preview:", error);
          await db.images.update(entry.id, { thumbnailFailed: true });
setFilteredEntries((current) => current.map((image) => image.id === entry.id ? { ...image, thumbnailFailed: true } : image ));
        } finally {
          thumbnailJobsRef.current.delete(entry.id);
        }
      }
      const refreshed = await refreshCache();
      setAllEntries([...refreshed].sort((a, b) => b.timestamp - a.timestamp));
    });
imageProcessingQueueRef.current = task.catch((error) => { console.error("[Vision] Saved image preview backfill failed:", error);
      candidates.forEach((entry) => thumbnailJobsRef.current.delete(entry.id));
    });
  }, []);

  // Load initial entries
const loadEntries = useCallback(async () => { await seedDemoData();
    const entries = await refreshCache();
    const sorted = [...entries].sort((a, b) => b.timestamp - a.timestamp);
    setAllEntries(sorted);
    setFilteredEntries(sorted.slice(0, 20));
  }, []);

  useEffect(() => {
    void Promise.resolve()
      .then(loadEntries)
      .catch((err) => console.error("Failed to load memories:", err));
    const unsubscribeVisionStatus = subscribeVisionModelStatus(setVisionModelStatus);
    const unsubscribeOcrStatus = subscribeOcrStatus(setOcrStatus);
    const unsubscribeWhisperTiny = subscribeSpeechStatus(setWhisperTinyStatus);

    // Progressive model loading — pre-warm CLIP (Xenova) first, then start OCR
    // (Google ML Kit / Tesseract) after CLIP warmup settles so OCR never races
    // ahead of visual tagging.
    //
    // Both phases are deferred via setTimeout(0) so the prewarm calls are
    // enqueued after the current render/paint cycle, keeping the main thread
    // free for scrolling, taps, and other UI interactions during download.
    let cancelled = false;
    let ocrFallbackTimer = null;
    const startOcr = () => {
      if (cancelled) return;
      if (ocrFallbackTimer) {
        clearTimeout(ocrFallbackTimer);
        ocrFallbackTimer = null;
      }
      setOcrQueued(false);
      void prewarmOCR();
    };
    const phase1Timer = setTimeout(() => {
      void prewarmSpeech();
      if (typeof navigator !== "undefined" && navigator.onLine === false && !clipPreviouslyCached) {
        // Offline with uncached CLIP: start local OCR immediately instead of waiting on remote CLIP.
        startOcr();
      } else {
        ocrFallbackTimer = setTimeout(startOcr, 4000);
        void Promise.resolve(prewarmVisionModel()).finally(startOcr);
      }
    }, 0);

    return () => {
      cancelled = true;
      clearTimeout(phase1Timer);
      if (ocrFallbackTimer) clearTimeout(ocrFallbackTimer);
      unsubscribeVisionStatus();
      unsubscribeOcrStatus();
      unsubscribeWhisperTiny();
    };
  }, [loadEntries]);

  useEffect(() => {
    enqueueThumbnailBackfill(filteredEntries);
  }, [filteredEntries, enqueueThumbnailBackfill]);

// ── Laptop Microphone Noise-Suppression & Audio Pre-Filtering ──────────────
const stopAudioPipeline = useCallback(() => { if (audioStreamRef.current) { try { audioStreamRef.current.getTracks().forEach((track) => track.stop());
      } catch (err) {
        console.debug("[AudioPipeline] Error stopping stream tracks:", err);
      }
      audioStreamRef.current = null;
    }
    if (audioContextRef.current) {
      try {
if (audioContextRef.current.state !== "closed") { audioContextRef.current.close().catch(() => {});
        }
      } catch (err) {
        console.debug("[AudioPipeline] Error closing AudioContext:", err);
      }
      audioContextRef.current = null;
    }
    audioAnalyserRef.current = null;
  }, []);

const startAudioPipeline = useCallback(async () => { if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { return null;
    }
    try {
// Hardware-level constraints: Acoustic Echo Cancellation, Noise Suppression, Auto Gain
const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: { ideal: true }, noiseSuppression: { ideal: true }, autoGainControl: { ideal: true }, channelCount: 1, sampleRate: { ideal: 16000 }, }, });
      audioStreamRef.current = stream;

const AudioCtx = window.AudioContext || window.webkitAudioContext;
if (AudioCtx) {
  const ctx = new AudioCtx({ sampleRate: 16000 });
  audioContextRef.current = ctx;

        const source = ctx.createMediaStreamSource(stream);

// 1. High-Pass Filter: cuts fan vibration, desk rumble, and electrical hum below 85Hz
const highPass = ctx.createBiquadFilter();
highPass.type = "highpass";
highPass.frequency.value = 85;
highPass.Q.value = 0.7;

// 2. Vocal Peaking Filter: boosts human voice presence band (1.5kHz - 3.5kHz)
const vocalPresence = ctx.createBiquadFilter();
vocalPresence.type = "peaking";
vocalPresence.frequency.value = 2000;
vocalPresence.Q.value = 1.0;
vocalPresence.gain.value = 3.0;

// 3. Analyser for Voice Activity Detection (VAD) / Noise floor gating
const analyser = ctx.createAnalyser();
analyser.fftSize = 512;
audioAnalyserRef.current = analyser;

        source.connect(highPass);
        highPass.connect(vocalPresence);
        vocalPresence.connect(analyser);
      }
      return stream;
    } catch (err) {
      console.warn("[AudioPipeline] Could not start hardware audio filter:", err);
      return null;
    }
  }, []);

// Voice Activity Detection: ensures input contains genuine speech energy above ambient noise floor
const hasVoiceEnergy = useCallback(() => { const analyser = audioAnalyserRef.current;
    if (!analyser) return true;
    const buffer = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteTimeDomainData(buffer);
    let sum = 0;
for (let i = 0; i < buffer.length; i++) { const normalized = (buffer[i] - 128) / 128;
      sum += normalized * normalized;
    }
    const rms = Math.sqrt(sum / buffer.length);
// Cuts laptop fan noise/idle hum while catching natural speech
return rms > 0.012;
  }, []);

  // Clean up audio capture and pipelines on unmount
  useEffect(() => {
    return () => {
      listeningRef.current = false;
      cancelHybridSpeechCapture();
      stopAudioPipeline();
    };
  }, [stopAudioPipeline]);

  const runVoiceSearch = useCallback(async (matches, sessionId = voiceSessionIdRef.current) => {
    if (sessionId !== voiceSessionIdRef.current) return;
    listeningRef.current = false;
    setIsListening(false);
    setIsTranscribing(true);

    try {
      const candidates = Array.isArray(matches)
        ? matches.map((m) => (m || "").trim()).filter(Boolean)
        : [];

      if (candidates.length > 0) {
        setSearchMode("voice");
        setIsSearching(true);
        try {
          let matchedHits = [];
          let matchedQuery = candidates[0];
          for (const candidate of candidates) {
            if (sessionId !== voiceSessionIdRef.current) return;
            const bestHit = await fastSearch(candidate, { allowAllOnEmpty: false, vectorTimeout: 600 });
            if (sessionId !== voiceSessionIdRef.current) return;
            const hits = Array.isArray(bestHit) ? bestHit : bestHit ? [bestHit] : [];
            if (hits.length > 0) {
              matchedHits = hits;
              matchedQuery = candidate;
              break;
            }
          }
          if (sessionId !== voiceSessionIdRef.current) return;
          setVoiceTranscript(matchedQuery);
          bestVoiceHitsRef.current = matchedHits;
          setFilteredEntries(matchedHits);
        } finally {
          if (sessionId === voiceSessionIdRef.current) {
            setIsSearching(false);
          }
        }
      } else {
        if (sessionId !== voiceSessionIdRef.current) return;
        bestVoiceHitsRef.current = [];
        setVoiceTranscript("");
        setFilteredEntries([]);
      }
    } catch (err) {
      if (sessionId !== voiceSessionIdRef.current) return;
      console.warn("[Speech] STT search error:", err);
      bestVoiceHitsRef.current = [];
      setFilteredEntries([]);
    } finally {
      if (sessionId === voiceSessionIdRef.current) {
        setIsTranscribing(false);
      }
    }
  }, []);

  const toggleListening = async () => {
    if (listeningRef.current) {
      const activeSessionId = voiceSessionIdRef.current;
      listeningRef.current = false;
      setIsListening(false);
      setIsTranscribing(true);
      try {
        const manualMatches = await stopHybridSpeechCapture();
        if (activeSessionId !== voiceSessionIdRef.current) return;
        if (Array.isArray(manualMatches)) {
          await runVoiceSearch(manualMatches, activeSessionId);
        } else if (manualMatches === null) {
          // Session already completed or was cancelled before an engine started —
          // don't leave UI stuck in Thinking or showing stale memories as "matched".
          setIsTranscribing(false);
          if (!voiceTranscript && !voiceError && bestVoiceHitsRef.current.length === 0) {
            setSearchMode("all");
            setFilteredEntries(allEntries.slice(0, 20));
          }
        }
      } catch (err) {
        if (activeSessionId !== voiceSessionIdRef.current) return;
        console.warn("[Speech] Stop recognition error:", err);
        setVoiceError(err?.message || "Voice recognition failed.");
        setIsTranscribing(false);
      }
    } else {
      const sessionId = ++voiceSessionIdRef.current;
      listeningRef.current = true;
      bestVoiceHitsRef.current = [];
      setFilteredEntries([]);
      setVoiceTranscript("");
      setVoiceError("");
      try {
        await startHybridSpeechCapture({
          maxResults: 3,
          onListeningStart: () => {
            if (!listeningRef.current || sessionId !== voiceSessionIdRef.current) return;
            setIsListening(true);
            // Clear the previous feed so old results are not shown as voice matches
            // while this recording is still waiting for speech.
            setFilteredEntries([]);
            setSearchMode("voice");
          },
          onProcessingStart: () => {
            if (sessionId !== voiceSessionIdRef.current) return;
            listeningRef.current = false;
            setIsListening(false);
            setIsTranscribing(true);
          },
          onResult: (matches) => {
            void runVoiceSearch(matches, sessionId);
          },
          onError: (err) => {
            if (sessionId !== voiceSessionIdRef.current) return;
            console.warn("[Speech] Recognition error:", err);
            listeningRef.current = false;
            setIsListening(false);
            setIsTranscribing(false);
            setSearchMode("voice");
            setFilteredEntries([]);
            setVoiceError(err?.message || "Voice recognition failed.");
          },
        });
      } catch (err) {
        if (sessionId !== voiceSessionIdRef.current) return;
        console.error("[Speech] Failed to activate microphone:", err);
        listeningRef.current = false;
        setIsListening(false);
        setIsTranscribing(false);
        setSearchMode("voice");
        setFilteredEntries([]);
        setVoiceError(err?.message || "Could not access microphone.");
        cancelHybridSpeechCapture();
      }
    }
  };

  const clearVoiceSearch = () => {
    voiceSessionIdRef.current += 1;
    listeningRef.current = false;
    setIsListening(false);
    setIsTranscribing(false);
    bestVoiceHitsRef.current = [];
    setVoiceTranscript("");
    setVoiceError("");
    setSearchMode("all");
    setFilteredEntries(allEntries.slice(0, 20));
    cancelHybridSpeechCapture();
  };

// ── Live feed filtering for manual text search (Instant zero-wait + non-blocking refinement)
const handleLiveFilter = useCallback( (q) => { if (searchDebounceRef.current) clearTimeout(searchDebounceRef.current);
      const reqId = ++searchRequestIdRef.current;
      if (!q || !q.trim()) {
        setIsSearching(false);
        setSearchMode("all");
        setFilteredEntries(allEntries.slice(0, 20));
        return;
      }
      setSearchMode("text");

// 1. Instant local search filtering: 0ms latency, never waits for model downloads
const instantHits = lexicalSearch(q);
setFilteredEntries(instantHits.slice(0, 20));
setIsSearching(false);

// 2. Non-blocking vector re-ranking if model is ready
searchDebounceRef.current = setTimeout(async () => { try { const ranked = await rankedSearch(q);
          if (reqId !== searchRequestIdRef.current) return;
          if (Array.isArray(ranked)) {
            setFilteredEntries(ranked.slice(0, 20));
          }
        } catch (err) {
          console.debug("[Search] Vector enhancement skipped:", err);
        }
      }, 75);
    },
    [allEntries]
  );

  const handleQueryChange = (e) => {
    const val = e.target.value;
    setQuery(val);
    handleLiveFilter(val);
  };

  const handleSearchSubmit = async (e) => {
    if (e) e.preventDefault();
    if (!query.trim()) return;
    if (searchDebounceRef.current) clearTimeout(searchDebounceRef.current);
    const reqId = ++searchRequestIdRef.current;
    setSearchMode("text");

// Immediate instant results
const instantHits = lexicalSearch(query);
setFilteredEntries(instantHits.slice(0, 20));
setIsSearching(false);

    try {
      const ranked = await rankedSearch(query);
      if (reqId !== searchRequestIdRef.current) return;
      if (Array.isArray(ranked)) {
        setFilteredEntries(ranked.slice(0, 20));
      }
    } catch (err) {
      console.debug("[Search] Submit fallback:", err);
    }
  };

// ── Quick note with semantic auto-tagging ───────────────────────────────────
const handleNoteChange = (e) => { const val = e.target.value;
    setManualNote(val);
    setAutoTags(deriveTags(val));
  };

  const handleAddQuickNote = async (e) => {
    e.preventDefault();
    if (!manualNote.trim()) return;

const tags = deriveTags(manualNote);
const newEntry = {
  id: createId(),
  type: "text",
  content: manualNote.trim(),
  tags,
  timestamp: Date.now(),
};

    await db.notes.add(newEntry);
    setManualNote("");
    setAutoTags([]);
    const updated = await refreshCache();
    const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
    setAllEntries(sorted);
    if (query.trim()) {
      const ranked = await rankedSearch(query);
      setFilteredEntries(ranked.slice(0, 20));
    } else {
      setFilteredEntries(sorted.slice(0, 20));
    }
  };

// ── In-card editing ─────────────────────────────────────────────────────────
const startEditing = (entry, e) => { if (e) e.stopPropagation();
    setEditingId(entry.id);
    setEditText(entry.type === "text" ? entry.content || "" : entry.ocr || "");
    setEditLabel(entry.label || "");
    setEditingError("");
  };

  const cancelEditing = (e) => {
    if (e) e.stopPropagation();
    setEditingId(null);
    setEditText("");
    setEditLabel("");
    setEditingError("");
  };

const handleSaveEdit = async (entry, e) => { if (e) e.stopPropagation();
    const updatedText = editText.trim();
    const updatedLabel = editLabel.trim();

if (!updatedText && !updatedLabel) {
  setEditingError("Text or label cannot be empty.");
  return;
}
setEditingError("");

if (entry.type === "text") {
  const updatedTags = deriveTags(updatedText);
  await db.notes.update(entry.id, {
    content: updatedText,
    tags: updatedTags,
  });
} else {
  const autoTags = extractTagsFromText(updatedText);
  let labelTags = [];
  if (updatedLabel) {
    const normalized = updatedLabel.toLowerCase().replace(/[^a-z0-9]/g, "_");
    const derived = deriveTags(updatedLabel);
    labelTags = [`#label_${normalized}`, `#${normalized}`, ...derived];
  }
  const combinedTags = Array.from(new Set([...labelTags, ...autoTags]));

  await db.images.update(entry.id, {
    ocr: updatedText,
    label: updatedLabel,
    tags: combinedTags,
  });
}

const updated = await refreshCache();
const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
setAllEntries(sorted);

if (query.trim()) {
  const ranked = await rankedSearch(query);
  setFilteredEntries(ranked.slice(0, 20));
} else {
  setFilteredEntries(sorted.slice(0, 20));
}

    setEditingId(null);
    setEditText("");
    setEditLabel("");
  };

// ── Card Voice Note & Quick Labeling Secondary Fallback ─────────────────────
const stopCardVoiceLabel = useCallback(() => { if (cardRecognizerRef.current) { try { cardRecognizerRef.current.stop();
      } catch {}
      cardRecognizerRef.current = null;
    }
    setRecordingCardId(null);
  }, []);

const handleStartVoiceLabel = useCallback((entry, e) => { if (e) e.stopPropagation();

if (recordingCardId === entry.id) {
  stopCardVoiceLabel();
  return;
}

    stopCardVoiceLabel();

const SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition;

if (!SpeechRecognition) {
  setQuickLabelingId(entry.id);
  setQuickLabelInput(entry.label || "");
  return;
}

try {
  const recognizer = new SpeechRecognition();
  // Keep the recognizer alive for the whole card‑level recording session.
  // This prevents the short‑silence auto‑stop that occurs when continuous is false.
  recognizer.continuous = true;
  recognizer.interimResults = false;
  recognizer.lang = "en-US";

recognizer.onstart = () => {
  setRecordingCardId(entry.id);
};

recognizer.onerror = (event) => {
  console.warn("[VoiceLabel] Speech recognition error:", event.error);
  stopCardVoiceLabel();
};

recognizer.onend = () => {
  setRecordingCardId(null);
};

recognizer.onresult = async (event) => {
  let transcript = "";
  for (let i = 0; i < event.results.length; i++) {
    transcript += event.results[i][0].transcript + " ";
  }
  transcript = transcript.trim();
  if (!transcript) return;

const normalized = transcript.toLowerCase().replace(/[^a-z0-9]/g, "_");
const derived = deriveTags(transcript);
const labelTags = [`#label_${normalized}`, `#${normalized}`, ...derived];
const existingTags = entry.tags || [];
const combinedTags = Array.from(new Set([...existingTags, ...labelTags, "#photo"]));

await db.images.update(entry.id, {
  label: transcript,
  tags: combinedTags,
  clipFailed: false,
});

  const updated = await refreshCache();
  const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
  setAllEntries(sorted);
  setFilteredEntries((curr) =>
    curr.map((item) =>
      item.id === entry.id
        ? { ...item, label: transcript, tags: combinedTags, clipFailed: false }
        : item
    )
  );
  if (selectedEntry?.id === entry.id) {
    setSelectedEntry((curr) =>
      curr ? { ...curr, label: transcript, tags: combinedTags, clipFailed: false } : curr
    );
  }
  stopCardVoiceLabel();
};

      cardRecognizerRef.current = recognizer;
      recognizer.start();
    } catch (err) {
      console.warn("[VoiceLabel] Could not start speech recognizer:", err);
      setQuickLabelingId(entry.id);
      setQuickLabelInput(entry.label || "");
    }
  }, [recordingCardId, stopCardVoiceLabel, selectedEntry?.id]);

const handle1TapAnchor = useCallback(async (entry, chipOrText, e) => { if (e) e.stopPropagation();

// If the chip is an interactive input trigger (like "Plate No."), open manual input immediately!
if (typeof chipOrText === "object" && chipOrText?.isInputTrigger) {
  setQuickLabelingId(entry.id);
  setQuickLabelInput("");
  return;
}

const labelText = typeof chipOrText === "string" ? chipOrText : chipOrText?.label;
const chipTag = typeof chipOrText === "object" && chipOrText?.tag ? chipOrText.tag : null;
const cleanLabel = (labelText !== undefined ? labelText : quickLabelInput).trim();

if (!cleanLabel) {
  if (entry.label) {
    const oldNormalized = entry.label.toLowerCase().replace(/[^a-z0-9]/g, "_");
    const remainingTags = (entry.tags || []).filter(
      (t) => t !== `#label_${oldNormalized}` && t !== `#${oldNormalized}`
    );
    if (entry.type === "text") {
      await db.notes.update(entry.id, { label: "", tags: remainingTags });
    } else {
      await db.images.update(entry.id, { label: "", tags: remainingTags });
    }
    const updated = await refreshCache();
    const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
    setAllEntries(sorted);
    setFilteredEntries((curr) =>
      curr.map((item) =>
        item.id === entry.id ? { ...item, label: "", tags: remainingTags } : item
      )
    );
    if (selectedEntry?.id === entry.id) {
      setSelectedEntry((curr) =>
        curr ? { ...curr, label: "", tags: remainingTags } : curr
      );
    }
  }
  setQuickLabelingId(null);
  setQuickLabelInput("");
  return;
}

const normalized = cleanLabel.toLowerCase().replace(/[^a-z0-9]/g, "_");
const derived = deriveTags(cleanLabel);
const labelTags = [
  ...(chipTag ? [chipTag] : []),
  `#label_${normalized}`,
  `#${normalized}`,
  ...derived,
];
const oldNormalized = entry.label ? entry.label.toLowerCase().replace(/[^a-z0-9]/g, "_") : null;
const existingTags = (entry.tags || []).filter(
  (t) => !oldNormalized || (t !== `#label_${oldNormalized}` && t !== `#${oldNormalized}`)
);
const combinedTags = Array.from(new Set([...existingTags, ...labelTags, "#photo"]));

if (entry.type === "text") {
  await db.notes.update(entry.id, {
    label: cleanLabel,
    tags: combinedTags,
  });
} else {
  await db.images.update(entry.id, {
    label: cleanLabel,
    tags: combinedTags,
    clipFailed: false,
  });
}

const updated = await refreshCache();
const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
setAllEntries(sorted);
setFilteredEntries((curr) =>
  curr.map((item) =>
    item.id === entry.id
      ? { ...item, label: cleanLabel, tags: combinedTags, clipFailed: false }
      : item
  )
);
if (selectedEntry?.id === entry.id) {
  setSelectedEntry((curr) =>
    curr ? { ...curr, label: cleanLabel, tags: combinedTags, clipFailed: false } : curr
  );
}

setQuickAnchorToast((prev) => {
  if (prev?.entryId === entry.id) {
    if (prev.timerId) clearTimeout(prev.timerId);
    return {
      ...prev,
      savedLabel: cleanLabel,
      timerId: setTimeout(() => setQuickAnchorToast(null), 1200),
    };
  }
  return prev;
});

    setQuickLabelingId(null);
    setQuickLabelInput("");
  }, [quickLabelInput, selectedEntry?.id]);

  const handleSaveQuickLabel = handle1TapAnchor;

// ── Image Capture / Vision & OCR Pipeline ────────────────────────────────────
const extractTagsFromText = (text) => { if (!text || !text.trim()) return ["#image", "#photo"];
    const tags = deriveTags(text);
    return tags.length > 0 ? Array.from(new Set([...tags, "#image"])) : ["#image", "#photo"];
  };

  const processAndStoreImages = async (rawFiles) => {
    if (!rawFiles || rawFiles.length === 0) return;

    try {
      const now = Date.now();
      const newEntries = rawFiles.map((file, i) => {
        const id = createId();
        // Create a blob URL immediately so the card renders on the very next frame;
        // DB write, off-thread resize, CLIP, and OCR follow in the background.
        const thumbUrl = getImageThumbnailUrl(id, file);
        return {
          id,
          type: "image",
          imageBlob: file,
          thumbnailBlob: null,
          thumbnailUrl: thumbUrl,
          label: "",
          ocr: "",
          isPureImage: true,
          tags: ["#image", "#photo"],
          timestamp: now + i,
        };
      });
      newEntries.forEach((entry) => thumbnailJobsRef.current.add(entry.id));

      // Render immediately on UI without waiting for IndexedDB or full-DB refreshCache()
      const uiEntries = newEntries.map(({ imageBlob: _img, thumbnailBlob: _thumb, ...meta }) => meta);
      const prependSorted = [...uiEntries].sort((a, b) => b.timestamp - a.timestamp);
      setAllEntries((prev) => [...prependSorted, ...prev]);
      if (!query.trim()) {
        setFilteredEntries((prev) => [...prependSorted, ...prev].slice(0, 20));
      }

      // Run DB persistence, off-thread image prep, CLIP & OCR silently in background
      const processingTask = (async () => {
        // Yield a frame so the UI paints the snapped photo before background I/O starts
        await new Promise((resolve) => {
          if (typeof requestAnimationFrame === "function") {
            requestAnimationFrame(() => resolve());
          } else {
            setTimeout(resolve, 0);
          }
        });

        await db.images.bulkAdd(newEntries);

        for (let i = 0; i < newEntries.length; i++) {
          const entry = newEntries[i];
          const file = entry.imageBlob;
          if (!file) continue;

          try {
            console.log(`[Vision] Processing image ${i + 1}/${newEntries.length}...`);

            const isValidTag = (tag) => {
              const clean = tag.replace("#", "").toLowerCase();
              if (clean.length < 3 || !/[aeiou0-9]/.test(clean) || /(.)\1\1/.test(clean)) return false;
              return !["npn", "wwn", "broic", "ji", "er", "te"].includes(clean);
            };

            let currentCardTags = ["#photo"];

            const syncCard = async (patch) => {
              if (patch.tags && Array.isArray(patch.tags)) {
                const set = new Set([...currentCardTags, ...patch.tags]);
                currentCardTags = Array.from(set)
                  .filter(isValidTag)
                  .sort((a, b) => (a === "#photo" ? 1 : b === "#photo" ? -1 : 0));
                patch.tags = currentCardTags;
              }
              await db.images.update(entry.id, patch);
              const updateEntry = (item) => item.id === entry.id ? { ...item, ...patch } : item;
              setFilteredEntries((curr) => curr.map(updateEntry));
              setAllEntries((curr) => curr.map(updateEntry));
              setSelectedEntry((curr) => curr?.id === entry.id ? updateEntry(curr) : curr);
            };

            let currentOcrText = "";
            let currentPlate = null;
            let generatedThumbnail = null;
            let optimizedForOcr = null;

            const updateConfidenceUi = async () => {
              const updatedRecord = await db.images.get(entry.id);
              const isLowConfidence = isLowConfidenceDetection(updatedRecord);

              if (isLowConfidence) {
                await db.images.update(entry.id, { clipFailed: true });
                const markFailed = (item) => item.id === entry.id ? { ...item, clipFailed: true } : item;
                setFilteredEntries((curr) => curr.map(markFailed));
                setAllEntries((curr) => curr.map(markFailed));

                // ONLY fire the ephemeral quick-anchor toast for genuinely unclassified images
                if (i === 0) {
                  setQuickAnchorToast((prev) => {
                    if (prev?.timerId) clearTimeout(prev.timerId);
                    return {
                      entryId: entry.id,
                      timerId: setTimeout(() => {
                        setQuickAnchorToast((curr) => (curr?.entryId === entry.id ? null : curr));
                      }, 8000),
                    };
                  });
                }
              } else {
                await db.images.update(entry.id, { clipFailed: false });
                const markSuccess = (item) => item.id === entry.id ? { ...item, clipFailed: false } : item;
                setFilteredEntries((curr) => curr.map(markSuccess));
                setAllEntries((curr) => curr.map(markSuccess));
                // High confidence! If any toast was queued for this image, dismiss it
                setQuickAnchorToast((prev) => (prev?.entryId === entry.id ? null : prev));
              }
            };

            // 1. Storage preparation & thumbnail generation runs in parallel with native OCR
            const storagePrepTask = prepareImageForStorage(file)
              .then(async ({ optimizedBlob, thumbnailBlob }) => {
                generatedThumbnail = thumbnailBlob;
                optimizedForOcr = optimizedBlob;
                const patch = { imageBlob: optimizedBlob };
                if (thumbnailBlob && thumbnailBlob !== file) {
                  patch.thumbnailBlob = thumbnailBlob;
                  const thumbnailUrl = URL.createObjectURL(thumbnailBlob);
                  setImageThumbnailUrl(entry.id, thumbnailUrl);
                  setSelectedImage((current) => current?.id === entry.id
                    ? { ...current, url: thumbnailUrl, preview: true }
                    : current);
                  const updatePreview = (item) => item.id === entry.id
                    ? { ...item, thumbnailUrl }
                    : item;
                  setFilteredEntries((current) => current.map(updatePreview));
                  setAllEntries((current) => current.map(updatePreview));
                  setSelectedEntry((current) => current?.id === entry.id
                    ? updatePreview(current)
                    : current);
                }
                await db.images.update(entry.id, patch);
              })
              .catch((optimizationError) => {
                console.warn("[Vision] Image optimization skipped:", optimizationError);
              });

            // 2. Run CLIP embedding first (ensuring CLIP is warmed up before OCR runs)
            const runClipEnrichment = async () => {
              try {
                await storagePrepTask;
                const imageForClip = generatedThumbnail || file;
                const embedResult = await embedImage(imageForClip);
                const embedding = Array.isArray(embedResult)
                  ? embedResult
                  : embedResult?.embedding;
                const visualTags = Array.isArray(embedResult?.visualTags)
                  ? embedResult.visualTags
                  : [];

                const patch = {};
                if (embedding && Array.isArray(embedding)) {
                  patch.embedding = embedding;
                }
                if (visualTags.length > 0) {
                  patch.tags = visualTags;
                }
                if (Object.keys(patch).length > 0) {
                  await syncCard(patch);
                }
              } catch (embedErr) {
                console.warn("[Vision] CLIP embedding pass failed:", embedErr);
              }
            };

            const clipTask = (async () => {
              if (!isVisionModelReady()) {
                await prewarmVisionModel(0);
              }
              if (isVisionModelReady()) {
                await runClipEnrichment();
              }
            })();

            // 3. Run OCR after CLIP finishes so pure images already have visual tags
            // before confidence / predictive popup state is evaluated.
            const ocrTask = (async () => {
              await clipTask;
              try {
                let ocrInput = file;
                if (!file?._nativePath) {
                  await storagePrepTask;
                  ocrInput = optimizedForOcr || file;
                }
                const ocrResult = await performOCR(ocrInput);
                const extractedText = typeof ocrResult === "string" ? ocrResult : (ocrResult?.text || "");
                currentPlate = typeof ocrResult === "object" && ocrResult?.plate ? ocrResult.plate : null;
                const structuredIds = typeof ocrResult === "object" && Array.isArray(ocrResult?.structuredIds) ? ocrResult.structuredIds : [];
                const cleanText = extractedText.trim();
                currentOcrText = currentPlate && !cleanText.includes(currentPlate)
                  ? `${currentPlate}\n${cleanText}`.trim()
                  : cleanText;

                const textTags = cleanText ? deriveTags(cleanText) : [];
                const idTags = structuredIds.map((id) => `#${id.value.toLowerCase()}`);
                const plateTags = currentPlate ? ["#vehicle", `#${currentPlate.replace(/\s+/g, "").toLowerCase()}`] : [];
                const docTags = structuredIds.length > 0 ? ["#document"] : [];

                const ocrTags = Array.from(new Set([
                  ...textTags,
                  ...plateTags,
                  ...docTags,
                  ...idTags,
                  "#photo",
                ])).filter(isValidTag);

                // Update the UI card once OCR is ready
                await syncCard({
                  ocr: currentOcrText,
                  isPureImage: !currentPlate && structuredIds.length === 0 && (currentOcrText.length === 0 || isPureImageText(currentOcrText)),
                  tags: ocrTags.length > 0 ? ocrTags : ["#photo"],
                });
              } catch (ocrErr) {
                console.warn("[Vision] OCR detection pass failed:", ocrErr);
              }
            })();

            await Promise.all([storagePrepTask, clipTask, ocrTask]);
            await updateConfidenceUi();
          } catch (err) {
            console.error("[Vision] Image processing failed:", err);
          } finally {
            thumbnailJobsRef.current.delete(entry.id);
          }
        }

        const refreshed = await refreshCache();
        const refreshedSorted = [...refreshed].sort((a, b) => b.timestamp - a.timestamp);
        setAllEntries(refreshedSorted);

        try {
          if (query.trim()) {
            const ranked = await rankedSearch(query);
            setFilteredEntries(ranked.slice(0, 20));
          } else {
            setFilteredEntries(refreshedSorted.slice(0, 20));
          }
        } catch (err) {
          console.error("[Vision] Search refresh failed:", err);
        }
      })();

      imageProcessingQueueRef.current = processingTask.catch((err) => {
        console.error("[Vision] Background image processing queue failed:", err);
        newEntries.forEach((entry) => thumbnailJobsRef.current.delete(entry.id));
      });
    } catch (err) {
      console.error("Real-time image upload failed:", err);
      alert("Error adding images. Please try again.");
    }
  };

  const handleImageCapture = async (e) => {
    const rawFiles = Array.from(e.target.files || []);
    if (rawFiles.length === 0) return;

    if (fileInputRef.current) fileInputRef.current.value = "";
    if (cameraInputRef.current) cameraInputRef.current.value = "";

    await processAndStoreImages(rawFiles);
  };

  const stopWebCameraStream = useCallback(() => {
    if (webCameraStreamRef.current) {
      webCameraStreamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors during teardown
        }
      });
      webCameraStreamRef.current = null;
    }
    if (webCameraVideoRef.current) {
      webCameraVideoRef.current.srcObject = null;
    }
    setWebCameraReady(false);
  }, []);

  const closeWebCamera = useCallback(() => {
    stopWebCameraStream();
    setIsWebCameraOpen(false);
    setWebCameraError("");
  }, [stopWebCameraStream]);

  const startWebCamera = useCallback(
    async (facingMode = "environment") => {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        return false;
      }
      stopWebCameraStream();
      setWebCameraError("");
      setWebCameraReady(false);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facingMode },
            width: { ideal: 1600 },
            height: { ideal: 1200 },
          },
          audio: false,
        });
        webCameraStreamRef.current = stream;
        if (webCameraVideoRef.current) {
          webCameraVideoRef.current.srcObject = stream;
          await webCameraVideoRef.current.play().catch(() => {});
        }
        setWebCameraReady(true);
        return true;
      } catch (err) {
        console.warn("[Camera] Live web camera unavailable:", err);
        setWebCameraError(err?.message || "Camera access unavailable");
        stopWebCameraStream();
        return false;
      }
    },
    [stopWebCameraStream]
  );

  useEffect(() => {
    return () => {
      stopWebCameraStream();
    };
  }, [stopWebCameraStream]);

  const handleFlipWebCamera = async () => {
    const nextFacing = webCameraFacingMode === "environment" ? "user" : "environment";
    setWebCameraFacingMode(nextFacing);
    await startWebCamera(nextFacing);
  };

  const handleSnapWebCamera = async () => {
    const video = webCameraVideoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const maxDim = 1600;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, width, height);
    const blob = await new Promise((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.88)
    );
    closeWebCamera();
    if (blob) {
      await processAndStoreImages([blob]);
    }
  };

  const handleTakePhotoClick = async () => {
    if (Capacitor.isNativePlatform()) {
      const blob = await capturePhotoNativeOrWeb(cameraInputRef);
      if (blob) {
        await processAndStoreImages([blob]);
      }
    } else if (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia) {
      setIsWebCameraOpen(true);
      const started = await startWebCamera(webCameraFacingMode);
      if (!started) {
        closeWebCamera();
        cameraInputRef.current?.click();
      }
    } else {
      cameraInputRef.current?.click();
    }
  };

  const handlePickPhotoClick = async () => {
    if (Capacitor.isNativePlatform()) {
      const blob = await pickPhotoNativeOrWeb(fileInputRef);
      if (blob) {
        await processAndStoreImages([blob]);
      }
    } else {
      fileInputRef.current?.click();
    }
  };

const handleDeleteEntry = async (entry, e) => { if (e) e.stopPropagation();

if (entry.type === "image") await db.images.delete(entry.id);
else await db.notes.delete(entry.id);

    const updated = await refreshCache();
    const sorted = [...updated].sort((a, b) => b.timestamp - a.timestamp);
    setAllEntries(sorted);
    if (query.trim()) {
      const ranked = await rankedSearch(query);
      setFilteredEntries(ranked.slice(0, 20));
    } else {
      setFilteredEntries(sorted.slice(0, 20));
    }
  };

  const formatTime = (ts) =>
    new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

// ── Render ──────────────────────────────────────────────────────────────────
if (showOnboarding) {

  return (
    <div onTouchStart={handleTouchStart} onTouchEnd={handleTouchEnd} className="fixed inset-0 z-[100] bg-[#07090e] text-slate-100 flex flex-col justify-between p-6 sm:p-8 select-none overflow-hidden animate-in fade-in duration-300"
      >
        {/* Ambient Glow Orbs */}
<div className="fixed top-[-100px] left-1/2 -translate-x-1/2 w-[520px] h-[360px] bg-indigo-600/20 blur-[130px] pointer-events-none rounded-full" /> <div className="fixed bottom-[-80px] right-[-80px] w-[360px] h-[360px] bg-violet-600/15 blur-[120px] pointer-events-none rounded-full" />

{/* Top Bar: Brand + Skip */}
<div className="relative z-10 w-full max-w-md mx-auto flex items-center justify-between pt-2">
  <div className="flex items-center gap-2">
    <img src="/voicepad-icon.png" alt="" className="w-10 h-10 object-contain rounded-xl shrink-0" />
    <span className="text-sm font-semibold tracking-tight text-white/95">VoicePAD</span>
  </div>
  <button
    type="button"
    onClick={dismissOnboarding}
    className="text-xs font-semibold text-slate-400 hover:text-white px-3.5 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] transition active:scale-95"
  >
    Skip
  </button>
</div>

{/* Slide Content */}
<div className="relative z-10 w-full max-w-md mx-auto flex-1 flex flex-col items-center justify-center py-6 text-center">
  {onboardingSlide === 0 && (
    <div className="flex flex-col items-center animate-in fade-in zoom-in-95 duration-200">
      <div className="relative my-6">
        <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-indigo-600/25 to-violet-600/10 border border-indigo-500/30 flex items-center justify-center shadow-2xl shadow-indigo-500/20">
          <div className="w-20 h-20 rounded-2xl bg-indigo-600 flex items-center justify-center shadow-lg shadow-indigo-500/40">
            <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 0 1-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
            </svg>
          </div>
        </div>
        <span className="absolute -bottom-2 left-1/2 -translate-x-1/2 px-3 py-1 bg-indigo-500/20 border border-indigo-400/40 rounded-full text-[10px] font-semibold text-indigo-300 backdrop-blur-md whitespace-nowrap">
          Instant Voice Recall
        </span>
      </div>
      <h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
        Speak Naturally, <br />
        <span className="bg-gradient-to-r from-indigo-400 to-violet-300 bg-clip-text text-transparent">Find in Milliseconds</span>
      </h2>
      <p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
        In a rush or panic moment? Just tap the orb and speak. VoicePAD pinpoints vehicle plates, keys, and important notes in milliseconds.
      </p>
      <div className="flex items-center gap-2 flex-wrap justify-center">
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">⚡ Zero Search Delay</span>
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">🎙️ Accent & Slang Tolerant</span>
      </div>
    </div>
  )}
  {onboardingSlide === 1 && (
    <div className="flex flex-col items-center animate-in fade-in zoom-in-95 duration-200">
      <div className="relative my-6">
        <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-purple-600/25 to-pink-600/10 border border-purple-500/30 flex items-center justify-center shadow-2xl shadow-purple-500/20">
          <div className="w-20 h-20 rounded-2xl bg-gradient-to-tr from-purple-600 to-pink-600 flex items-center justify-center shadow-lg shadow-purple-500/40">
            <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
          </div>
        </div>
        <span className="absolute -bottom-2 left-1/2 -translate-x-1/2 px-3 py-1 bg-purple-500/20 border border-purple-400/40 rounded-full text-[10px] font-semibold text-purple-300 backdrop-blur-md whitespace-nowrap">
          Smart Vision & Text
        </span>
      </div>
      <h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
        Snap Anything, <br />
        <span className="bg-gradient-to-r from-purple-400 to-pink-300 bg-clip-text text-transparent">Forget Nothing</span>
      </h2>
      <p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
        Snap vehicle registration plates, doctor notes, or receipts. Visual AI tags objects automatically. Small hidden item? Add a 2-sec voice note.
      </p>
      <div className="flex items-center gap-2 flex-wrap justify-center">
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">📷 Smart Text Extraction</span>
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">🏷️ 2-Sec Voice Note Fallback</span>
      </div>
    </div>
  )}
  {onboardingSlide === 2 && (
    <div className="flex flex-col items-center animate-in fade-in zoom-in-95 duration-200">
      <div className="relative my-6">
        <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-emerald-600/25 to-teal-600/10 border border-emerald-500/30 flex items-center justify-center shadow-2xl shadow-emerald-500/20">
          <div className="w-20 h-20 rounded-2xl bg-gradient-to-tr from-emerald-600 to-teal-600 flex items-center justify-center shadow-lg shadow-emerald-500/40">
            <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
        </div>
        <span className="absolute -bottom-2 left-1/2 -translate-x-1/2 px-3 py-1 bg-emerald-500/20 border border-emerald-400/40 rounded-full text-[10px] font-semibold text-emerald-300 backdrop-blur-md whitespace-nowrap">
          100% On-Device
        </span>
      </div>
      <h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
        Air-Gapped Privacy, <br />
        <span className="bg-gradient-to-r from-emerald-400 to-teal-300 bg-clip-text text-transparent">Zero Cloud Delay</span>
      </h2>
      <p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
        Your memories, photos, and voice notes stay completely on your phone. No logins, no tracking, and fully functional without internet.
      </p>
      <div className="flex items-center gap-2 flex-wrap justify-center">
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">🔒 Never Leaves Device</span>
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">📶 Works Fully Offline</span>
      </div>
    </div>
  )}
</div>

        {/* Bottom Controls */}
<div className="relative z-10 w-full max-w-md mx-auto space-y-4 pb-2"> <div className="flex items-center justify-center gap-2"> {[0, 1, 2].map((idx) => ( <button key={idx} type="button" onClick={() => setOnboardingSlide(idx)} 
className={`h-1.5 rounded-full transition-all duration-300 ${onboardingSlide === idx ? "w-8 bg-indigo-500 shadow-md shadow-indigo-500/50" : "w-2 bg-white/20 hover:bg-white/40"}`} aria-label={`Go to slide ${idx + 1}`} /> ))} 
          </div>
          {onboardingSlide < 2 ? (
            <button
              type="button"
onClick={() => setOnboardingSlide((prev) => prev + 1)} 
              className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:brightness-110 text-white text-sm font-semibold shadow-xl shadow-indigo-500/25 transition active:scale-95 flex items-center justify-center gap-2"
            >
              <span>Continue</span>
<span className="text-base">➔</span> </button> ) : ( <button type="button" onClick={dismissOnboarding} className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-indigo-500 via-indigo-600 to-violet-600 hover:brightness-110 text-white text-sm font-bold shadow-xl shadow-indigo-500/30 transition active:scale-95 flex items-center justify-center gap-2"
            >
              <span>Get Started</span>
<span className="text-base">🚀</span> </button> )} 
        </div>
      </div>
    );
  }

  return (
<>
<div className="min-h-screen bg-[#07090e] text-slate-100 flex flex-col items-center px-4 py-6 antialiased selection:bg-indigo-500 selection:text-white relative overflow-x-hidden"> {/* Ambient background glows */} <div className="fixed top-[-140px] left-1/2 -translate-x-1/2 w-[520px] h-[360px] bg-gradient-to-b from-indigo-600/20 via-violet-600/10 to-transparent blur-[110px] pointer-events-none rounded-full" /> <div className="fixed bottom-[-120px] right-[-100px] w-[360px] h-[360px] bg-sky-500/10 blur-[130px] pointer-events-none rounded-full" />

{/* Clean Mobile App Header */}
<header className="w-full max-w-md flex items-center justify-between pb-3 mb-4 z-20">
  <div className="flex items-center gap-2.5">
    <img src="/voicepad-icon.png" alt="" className="w-10 h-10 object-contain rounded-xl shrink-0" />
    <div>
      <h1 className="text-base font-semibold tracking-tight text-white/95">
        VoicePAD
      </h1>
      <p className="text-[11px] text-slate-400 font-normal">
        Instant memory capture
      </p>
    </div>
  </div>
  <div className="relative flex items-center gap-2">
    <button
      type="button"
      onClick={() => {
        setShowModelsPopup((prev) => {
          const next = !prev;
          if (!next) modelsPopupDismissedRef.current = true;
          return next;
        });
      }}
      className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-medium border transition ${
        isDownloadPausedOffline || hasAnyModelError
          ? "bg-amber-500/10 border-amber-500/25 text-amber-300"
          : isAnyModelLoading
            ? "bg-indigo-500/15 border-indigo-500/30 text-indigo-300"
            : allModelsReady
              ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300"
              : "bg-white/[0.04] hover:bg-white/[0.08] border-white/[0.08] text-slate-300"
      }`}
      title="View on-device AI model status"
      aria-label="AI Models status"
    >
      <span
        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
          isDownloadPausedOffline || hasAnyModelError
            ? "bg-amber-400"
            : isAnyModelLoading
              ? "bg-indigo-400 animate-ping"
              : allModelsReady
                ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]"
                : "bg-amber-400"
        }`}
      />
      <span className="tracking-tight">
        {isDownloadPausedOffline
          ? "Paused (Offline)"
          : isAnyModelLoading
            ? `AI Models ${overallLoadingPct}%`
            : hasAnyModelError
              ? "AI Offline"
              : allModelsReady
                ? "On-Device AI Active"
                : "AI Models"}
      </span>
    </button>

    {showModelsPopup && (
      <>
        {/* Backdrop for outside tap/click dismiss */}
        <div
          className="fixed inset-0 z-40"
          onClick={() => {
            modelsPopupDismissedRef.current = true;
            setShowModelsPopup(false);
          }}
        />
        <div className="absolute top-full right-0 mt-2 w-52 p-2.5 rounded-2xl bg-[#0c1017]/95 backdrop-blur-xl border border-white/10 shadow-2xl shadow-black/80 z-50 space-y-2 animate-in fade-in zoom-in-95 duration-150">
          <div className="flex items-center justify-between pb-1 border-b border-white/5">
            <span className="text-[10px] font-semibold text-white/90 tracking-tight">
              On-Device AI Models
            </span>
            <button
              type="button"
              onClick={() => {
                modelsPopupDismissedRef.current = true;
                setShowModelsPopup(false);
              }}
              className="text-slate-400 hover:text-white text-xs px-1 rounded transition"
              aria-label="Close AI models popup"
            >
              ✕
            </button>
          </div>

          {[
            { key: "clip",  label: "CLIP Vision", status: visionModelStatus, smoothPct: smoothVisionPct, barClass: "bg-indigo-400", trackClass: "bg-indigo-950/80", isRemote: true },
            { key: "ocr",   label: "OCR Text",    status: ocrStatus,         smoothPct: smoothOcrPct,    barClass: "bg-sky-400",    trackClass: "bg-sky-950/80",    isQueued: ocrQueued, isRemote: false },
            { key: "voice", label: "Voice STT",   status: whisperTinyStatus,   smoothPct: smoothVoicePct,  barClass: "bg-violet-400", trackClass: "bg-violet-950/80", isRemote: !(Capacitor.isNativePlatform() && Capacitor.getPlatform() === "android") },
          ].map(({ key, label, status, smoothPct, barClass, trackClass, isQueued, isRemote }) => {
            const isCached =
              modelsPreviouslyCached ||
              (key === "clip" && clipPreviouslyCached) ||
              (key === "ocr" && ocrPreviouslyCached) ||
              (key === "voice" && voicePreviouslyCached);
            const isReady = status.state === "ready" || isCached;
            const isError = status.state === "error";
            const isPausedOffline = !isReady && !isError && !isQueued && isRemote && !isOnline;
            // Use the smoothed value for display so the number increments
            // gradually rather than jumping to each raw progress event.
            const displayPct = isReady ? 100 : smoothPct;
            return (
              <div key={key} className="space-y-0.5">
                <div className="flex items-center justify-between text-[10px]">
                  <span className="text-slate-300 font-medium">{label}</span>
                  <span
                    className={
                      isReady
                        ? "text-emerald-400 font-semibold"
                        : isError || isPausedOffline
                          ? "text-amber-400"
                          : isQueued
                            ? "text-slate-500"
                            : "text-slate-400"
                    }
                  >
                    {isReady ? "Ready ✓" : isError ? "Offline" : isPausedOffline ? "Paused" : isQueued ? "Queued…" : `${displayPct}%`}
                  </span>
                </div>
                <div className={`w-full h-1 rounded-full ${trackClass} overflow-hidden`}>
                  <div
                    className={`h-full transition-[width] duration-700 ease-out ${isReady ? "bg-emerald-400" : isError || isPausedOffline ? "bg-amber-400/60" : isQueued ? "bg-slate-600" : barClass}`}
                    style={{ width: `${isReady ? 100 : isQueued ? 0 : Math.max(status.state === "loading" ? 4 : 0, displayPct)}%` }}
                  />
                </div>
                {isError && status.error && (
                  <p className="text-[9px] text-amber-300/80 truncate" title={status.error}>
                    {status.error}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </>
    )}
    <button
      type="button"
      onClick={() => setShowOnboarding(true)}
      className="w-6 h-6 rounded-full bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.06] text-slate-400 hover:text-white text-xs flex items-center justify-center transition"
      title="App guide"
      aria-label="App guide"
    >
      ?
    </button>
  </div>
</header>

<main className="w-full max-w-md flex flex-col items-center z-10">
  {/* Soft Ambient Voice Orb */}
  <div className="relative my-4 flex flex-col items-center">
    {/* Conversational Floater Bubble — skip raw transcription, let semantic search speak */}
    {(isListening || searchMode === "voice") && (
      <div className="absolute -top-11 z-20 flex flex-col items-center animate-in fade-in zoom-in-95 duration-200">
        <div className="px-3.5 py-1.5 bg-slate-900/90 text-white rounded-full shadow-2xl border border-white/10 flex items-center gap-2 backdrop-blur-xl">
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              isListening ? "bg-indigo-400 animate-pulse" : "bg-emerald-400"
            }`}
          />
          <span className="text-xs font-medium tracking-tight truncate max-w-[200px]">
            {isListening
              ? filteredEntries.length > 0
                ? "Matching memories..."
                : "Listening..."
              : isTranscribing
                ? "Thinking..."
                : filteredEntries.length > 0
                  ? `${filteredEntries.length} ${filteredEntries.length === 1 ? "memory" : "memories"} matched`
                  : "Voice search"}
          </span>
          <button
            onClick={clearVoiceSearch}
            className="text-slate-400 hover:text-white text-xs px-1 hover:bg-white/10 rounded-full transition"
            title="Clear voice search"
            aria-label="Clear voice search"
          >
            ✕
          </button>
        </div>
      </div>
    )}

{/* Organic Glow */}
<div
  className={`absolute inset-0 rounded-full blur-2xl transition-all duration-500 pointer-events-none ${
    isListening
      ? "bg-rose-500/40 scale-125 animate-pulse"
      : isTranscribing
      ? "bg-amber-500/30 scale-110"
      : "bg-indigo-500/20 scale-100"
  }`}
/>

  {/* Glowing Voice Button */}
  <button
    onClick={toggleListening}
    disabled={isTranscribing}
    className={`relative z-10 w-24 h-24 rounded-full flex flex-col items-center justify-center transition-all duration-300 shadow-2xl active:scale-95 select-none ${
      isTranscribing
        ? "bg-gradient-to-tr from-amber-600 to-amber-500 shadow-amber-500/30 ring-2 ring-white/20"
        : isListening
        ? "bg-gradient-to-tr from-rose-600 to-pink-600 shadow-rose-500/40 ring-4 ring-rose-400/30 scale-105"
        : "bg-gradient-to-tr from-indigo-600 via-indigo-500 to-violet-500 hover:brightness-110 shadow-indigo-500/30 ring-1 ring-white/20"
    }`}
    aria-label={isTranscribing ? "Processing voice" : isListening ? "Stop listening" : "Tap to speak"}
  >
    {isListening ? (
      <div className="flex items-center gap-1 my-1">
        <span className="w-1 h-3.5 bg-white rounded-full animate-[bounce_1s_infinite_100ms]" />
        <span className="w-1 h-5 bg-white rounded-full animate-[bounce_1s_infinite_200ms]" />
        <span className="w-1 h-3 bg-white rounded-full animate-[bounce_1s_infinite_300ms]" />
      </div>
    ) : isTranscribing ? (
      <span className="text-xs font-medium text-white/95 my-1">Thinking</span>
    ) : (
      <svg className="w-6 h-6 text-white my-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 0 1-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
      </svg>
    )}
    <span className="text-[10px] font-medium text-white/80">
      {isTranscribing ? "Resolving" : isListening ? "Tap to finish" : "Tap to speak"}
    </span>
  </button>
</div>

{/* Ambient Action Pills */}
<div className="w-full flex items-center justify-center gap-2.5 my-2">
  <input
    ref={fileInputRef}
    type="file"
    accept="image/*"
    multiple
    className="hidden"
    onChange={handleImageCapture}
  />
  <input
    ref={cameraInputRef}
    type="file"
    accept="image/*"
    capture="environment"
    className="hidden"
    onChange={handleImageCapture}
  />
  <button
    type="button"
    onClick={handleTakePhotoClick}
    className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-2xl text-xs font-medium bg-white/[0.05] hover:bg-white/[0.08] border border-white/[0.08] text-white/90 backdrop-blur-md transition active:scale-95 shadow-sm"
  >
    <svg className="w-4 h-4 text-indigo-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
    </svg>
    <span>Capture Photo</span>
  </button>
  <button
    type="button"
    onClick={handlePickPhotoClick}
    className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-2xl text-xs font-medium bg-white/[0.03] hover:bg-white/[0.06] border border-white/[0.06] text-slate-300 backdrop-blur-md transition active:scale-95 shadow-sm"
  >
    <svg className="w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
    </svg>
    <span>From Library</span>
  </button>
</div>

{/* Ambient Search Bar */}
<form onSubmit={handleSearchSubmit} className="w-full mt-2">
  <div className="relative flex items-center">
    <span className="absolute left-3.5 text-slate-400 pointer-events-none">
      <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
      </svg>
    </span>
    <input
      type="text"
      placeholder="Search memories, photos, notes..."
      value={query}
      onChange={handleQueryChange}
      className="w-full pl-10 pr-9 py-2.5 bg-white/[0.04] border border-white/[0.08] hover:border-white/[0.12] rounded-2xl text-xs text-slate-100 placeholder-slate-400 focus:outline-none focus:ring-1 focus:ring-indigo-500/50 focus:border-indigo-500/50 backdrop-blur-xl transition shadow-inner"
    />
    {query && (
      <button
        type="button"
        onClick={() => {
          setQuery("");
          setSearchMode("all");
          setFilteredEntries(allEntries.slice(0, 20));
        }}
        className="absolute right-3 text-slate-400 hover:text-white text-xs transition"
        aria-label="Clear search"
      >
        ✕
      </button>
    )}
  </div>
  {query.trim() && searchMode === "text" && (
    <p className="text-[11px] text-slate-400 mt-1.5 ml-2">
      {filteredEntries.length} {filteredEntries.length === 1 ? "match" : "matches"} found
    </p>
  )}
</form>

{/* Quick Note Input */}
<form onSubmit={handleAddQuickNote} className="w-full mt-2">
  <div className="flex gap-2">
    <input
      type="text"
      placeholder="Remember a quick thought..."
      value={manualNote}
      onChange={handleNoteChange}
      className="flex-1 px-3.5 py-2 bg-white/[0.03] border border-white/[0.06] rounded-xl text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500/40 transition"
    />
    <button
      type="submit"
      className="px-3.5 py-2 bg-white/[0.06] hover:bg-white/[0.1] text-slate-200 rounded-xl text-xs font-medium border border-white/[0.08] transition whitespace-nowrap active:scale-95"
    >
      Save
    </button>
  </div>
  {manualNote.trim() && autoTags.length > 0 && (
    <div className="flex items-center gap-1.5 mt-2 flex-wrap animate-in fade-in duration-150">
      {autoTags.map((tag) => (
        <span
          key={tag}
          className="text-[10px] px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 font-medium"
        >
          {tag}
        </span>
      ))}
    </div>
  )}
</form>

{/* Ambient Feed */}
<section className="w-full mt-6">
  <div className="flex items-center justify-between mb-3 px-1">
    <h2 className="text-xs font-medium text-slate-400">
      {searchMode === "voice" ? (
        <span className="flex items-center gap-1.5 text-white/90">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
          Voice Match
        </span>
      ) : query.trim() ? (
        `${filteredEntries.length} ${filteredEntries.length === 1 ? "match" : "matches"}`
      ) : (
        "Recent Memories"
      )}
    </h2>
    {searchMode === "voice" ? (
      <button
        onClick={clearVoiceSearch}
        className="text-[11px] text-indigo-400 hover:text-indigo-300 transition"
      >
        Show all
      </button>
    ) : null}
  </div>

{isListening ? (
  <div className="py-12 text-center">
    <p className="text-rose-300 text-sm font-medium animate-pulse">
      Listening… speak your search
    </p>
    <p className="text-slate-500 text-xs mt-1">
      Stops automatically when you finish speaking, or tap the mic to finish.
    </p>
  </div>
) : isTranscribing || isSearching ? (
  <div className="space-y-2.5 animate-pulse" aria-label="Loading search results">
    {[1, 2, 3].map((i) => (
      <div
        key={i}
        className="p-3.5 bg-white/[0.02] border border-white/[0.04] rounded-2xl flex items-start justify-between gap-3"
      >
        <div className="flex-1 space-y-2">
          <div className="h-3.5 bg-white/[0.06] rounded w-3/4" />
          <div className="h-3 bg-white/[0.04] rounded w-1/2" />
        </div>
        <div className="w-10 h-3 bg-white/[0.04] rounded shrink-0" />
      </div>
    ))}
  </div>
) : filteredEntries.length === 0 && (query.trim() || searchMode === "voice") ? (
  <div className="py-12 text-center">
    <p className="text-slate-400 text-sm">
      {searchMode === "voice"
        ? voiceError
          ? voiceError
          : voiceTranscript
            ? `No memories matched "${voiceTranscript}"`
            : "No speech detected"
        : `No memories found for "${query}"`}
    </p>
    <p className="text-slate-500 text-xs mt-1">
      {searchMode === "voice"
        ? voiceError
          ? "Check microphone permissions or internet connection for first-time model download."
          : voiceTranscript
            ? "Try speaking a different phrase or keyword."
            : "Speak clearly near the microphone and try again."
        : "Try a different phrase or add a label to your photo."}
    </p>
  </div>
) : (
  <div className="space-y-2.5">
    {filteredEntries.map((entry) => {
      const isEditing = editingId === entry.id;
      const isPureImage =
        entry.type === "image" &&
        (entry.isPureImage === true || (!entry.ocr && !entry.label) || isPureImageText(entry.ocr));

    return (
      <div
        key={entry.id}
        onClick={() => {
          if (!isEditing && quickLabelingId !== entry.id) {
            setOcrExpandedId(null);
            setSelectedImage(
              entry.type === "image" && entry.thumbnailUrl
                ? { id: entry.id, url: entry.thumbnailUrl, preview: true }
                : null
            );
            setSelectedEntry(entry);
          }
        }}
        className="p-3.5 bg-white/[0.03] hover:bg-white/[0.05] border border-white/[0.06] hover:border-white/[0.12] rounded-2xl transition flex flex-col gap-2.5 shadow-sm cursor-pointer backdrop-blur-md"
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex-1 min-w-0">
            <div className="w-full mb-1">
              {quickLabelingId === entry.id ? (
                <div
                  className="flex items-center gap-1.5 my-0.5"
                  onClick={(e) => e.stopPropagation()}
                >
                  <div className="relative flex items-center">
                    <span className="absolute left-2 text-[11px] pointer-events-none select-none">🏷️</span>
                    <input
                      type="text"
                      value={quickLabelInput}
                      onChange={(e) => setQuickLabelInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          handle1TapAnchor(entry, quickLabelInput, e);
                        } else if (e.key === "Escape") {
                          e.preventDefault();
                          setQuickLabelingId(null);
                          setQuickLabelInput("");
                        }
                      }}
                      placeholder="Add label..."
                      className="pl-6 pr-2 py-0.5 bg-slate-900 border border-indigo-500/50 rounded-lg text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 w-36 sm:w-48"
                      autoFocus
                    />
                  </div>
                  <button
                    type="button"
                    onClick={(e) => handle1TapAnchor(entry, quickLabelInput, e)}
                    className="text-[10px] px-2.5 py-1 bg-indigo-600 hover:bg-indigo-500 text-white font-medium rounded-lg transition active:scale-95 shadow"
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setQuickLabelingId(null);
                      setQuickLabelInput("");
                    }}
                    className="text-[10px] px-2 py-1 bg-white/[0.06] hover:bg-white/[0.1] text-slate-300 hover:text-white rounded-lg transition"
                    title="Cancel"
                  >
                    ✕
                  </button>
                </div>
              ) : (
                <div className="flex items-center justify-between w-full gap-2">
                  <div className="flex items-center gap-1.5">
                    {entry.label ? (
                      <span className="text-[10px] font-medium px-2.5 py-0.5 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setQuickLabelingId(entry.id);
                            setQuickLabelInput(entry.label);
                          }}
                          className="hover:underline flex items-center gap-1 text-indigo-300 text-left"
                          title="Click to edit label"
                        >
                          <span>🏷️</span>
                          <span>{entry.label}</span>
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setQuickLabelingId(entry.id);
                            setQuickLabelInput(entry.label);
                          }}
                          className="text-[9px] px-1 py-0.5 rounded bg-white/[0.08] hover:bg-white/[0.15] text-slate-300 hover:text-white transition"
                          title="Edit label"
                        >
                          Edit
                        </button>
                      </span>
                    ) : entry.type === "image" ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setQuickLabelingId(entry.id);
                          setQuickLabelInput("");
                        }}
                        className="text-[10px] font-medium px-2.5 py-0.5 rounded-full bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-slate-300 hover:text-white transition"
                        title="Add label"
                      >
                        + Label
                      </button>
                    ) : null}
                  </div>

                  {entry.type === "image" && entry.ocr?.trim() && (
                    <button
                      type="button"
                      onClick={(e) => toggleOcrRevealed(entry.id, e)}
                      className={`text-[10px] font-medium px-2 py-0.5 rounded-full border transition flex items-center gap-1 shrink-0 ${
                        revealedOcrIds.has(entry.id)
                          ? "bg-indigo-500/20 text-indigo-300 border-indigo-500/40"
                          : "bg-white/[0.04] hover:bg-white/[0.08] text-slate-300 border-white/[0.08]"
                      }`}
                      title={revealedOcrIds.has(entry.id) ? "Hide extracted text" : "Reveal extracted text"}
                    >
                      <span>📄 Text</span>
                      <span className="text-[8px] opacity-70">
                        {revealedOcrIds.has(entry.id) ? "▲" : "▼"}
                      </span>
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Inline Edit Form OR Card Content */}
            {isEditing ? (
              <div className="mt-1 space-y-2">
                {entry.type === "image" && (
                  <div>
                    <label className="text-[10px] text-slate-400 block mb-1 font-medium">
                      Label:
                    </label>
                    <input
                      type="text"
                      value={editLabel}
                      onChange={(e) => setEditLabel(e.target.value)}
                      className="w-full px-3 py-1.5 bg-slate-900 border border-white/10 rounded-xl text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 mb-2"
                      placeholder="e.g. Blue bag with keys, ID Card..."
                      autoFocus
                    />
                  </div>
                )}
                <textarea
                  value={editText}
                  onChange={(e) => setEditText(e.target.value)}
                  rows={isPureImage ? 2 : 3}
                  className="w-full p-2.5 bg-slate-900 border border-white/10 rounded-xl text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                  placeholder={
                    isPureImage
                      ? "Description or notes..."
                      : entry.type === "image"
                      ? "Extracted text..."
                      : "Edit memory content..."
                  }
                />
                <div className="flex items-center gap-2 pt-1">
                  <button
                    onClick={(e) => handleSaveEdit(entry, e)}
                    className="px-3.5 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl text-xs font-medium transition shadow"
                  >
                    Save
                  </button>
                  <button
                    onClick={cancelEditing}
                    className="px-3.5 py-1.5 bg-white/[0.06] hover:bg-white/[0.1] text-slate-300 rounded-xl text-xs font-medium transition"
                  >
                    Cancel
                  </button>
                </div>
                {editingError && (
                  <p className="text-[11px] text-rose-400 mt-1 font-medium">
                    {editingError}
                  </p>
                )}
              </div>
            ) : entry.type === "image" ? (
              <div className="mt-1 space-y-2">
                <div className="w-full aspect-[4/3] max-h-80 rounded-2xl overflow-hidden bg-black/40 border border-white/[0.06] flex items-center justify-center p-1">
                  {entry.thumbnailUrl ? (
                    <img
                      src={entry.thumbnailUrl}
                      alt={entry.label || "Memory photo"}
                      loading="eager"
                      decoding="auto"
                      className="max-h-72 max-w-full object-contain rounded-xl"
                    />
                  ) : (
                    <span className="px-4 text-center text-xs text-slate-500">
                      {entry.thumbnailFailed ? "Tap to open photo" : "Loading..."}
                    </span>
                  )}
                </div>
                {entry.ocr?.trim() && revealedOcrIds.has(entry.id) && (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="rounded-xl bg-white/[0.025] border border-white/[0.05] px-2.5 py-2 animate-in fade-in duration-150"
                  >
                    <div className="flex items-center justify-between mb-1">
                      <p className="text-[10px] uppercase tracking-wide text-slate-500 font-medium">Text detected</p>
                      <button
                        type="button"
                        onClick={(e) => toggleOcrRevealed(entry.id, e)}
                        className="text-[10px] text-slate-400 hover:text-slate-200 transition"
                      >
                        Hide ✕
                      </button>
                    </div>
                    <p
                      id={`ocr-text-${entry.id}`}
                      className="text-xs text-slate-300 leading-relaxed whitespace-pre-wrap break-words"
                    >
                      {entry.ocr.trim()}
                    </p>
                  </div>
                )}
                <div className="flex items-center gap-1.5 mt-1.5 flex-wrap">
                  {(() => {
                    const activeQ = searchMode === "voice" ? voiceTranscript : query;
                    const highlight = extractOcrHighlight(activeQ, entry.ocrText);
                    if (!highlight) return null;
                    return (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          navigator.clipboard?.writeText(highlight.value);
                        }}
                        title="Tap to copy"
                        className="text-[10px] px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-400/30 font-semibold hover:bg-emerald-500/25 transition"
                      >
                        {highlight.label}: {highlight.value}
                      </button>
                    );
                  })()}
                  {!entry.embedding && !entry.clipFailed ? (
                    <span className="text-[10px] px-2.5 py-0.5 rounded-full bg-indigo-500/10 text-indigo-300/80 border border-indigo-400/20 font-medium animate-pulse">
                      Tagging...
                    </span>
                  ) : (
                    entry.tags?.map((tag) => (
                      <span
                        key={tag}
                        className="text-[10px] px-2.5 py-0.5 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.06] font-medium"
                      >
                        {tag}
                      </span>
                    ))
                  )}
                </div>

                {/* Contextual 1-Tap Predictive Ribbon & Manual Option (ONLY for low confidence / occluded images) */}
                {shouldShowPredictive(entry) && (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="p-2.5 rounded-2xl bg-white/[0.02] border border-indigo-500/20 flex flex-col gap-2 mt-2 transition"
                  >
                    <div>
                      <div className="flex items-center justify-between mb-1.5">
                        <p className="text-[11px] text-slate-300 font-medium flex items-center gap-1">
                          <span>✨</span> What's inside or hidden?
                        </p>
                      </div>

                      <div className="flex items-center gap-1.5 flex-wrap">
                        {getPredictiveChips(entry).map((chip) => (
                          <button
                            key={chip.label}
                            type="button"
                            onClick={(e) => handle1TapAnchor(entry, chip, e)}
                            className="text-[11px] px-2.5 py-1 rounded-full bg-white/[0.04] hover:bg-indigo-500/20 text-slate-200 hover:text-indigo-200 border border-white/[0.08] hover:border-indigo-500/30 transition active:scale-95 flex items-center gap-1 font-medium shadow-sm"
                          >
                            <span>{chip.icon}</span>
                            <span>{chip.label}</span>
                          </button>
                        ))}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setQuickLabelingId(entry.id);
                            setQuickLabelInput("");
                          }}
                          className="text-[10px] px-2 py-1 rounded-full bg-white/[0.02] hover:bg-white/[0.06] text-slate-400 hover:text-white border border-dashed border-white/[0.1] transition font-medium"
                        >
                          ✏️ Other...
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <>
                <p className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
                  {entry.content}
                </p>
                <div className="flex items-center gap-1.5 mt-2 flex-wrap">
                  {entry.tags?.map((tag) => (
                    <span
                      key={tag}
                      className="text-[10px] px-2.5 py-0.5 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.06] font-medium"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </>
            )}
          </div>

                {!isEditing && (
                  <div className="flex flex-col items-end gap-1.5 shrink-0">
                    <span className="text-[10px] text-slate-500">
                      {formatTime(entry.timestamp)}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        onClick={(e) => startEditing(entry, e)}
                        className="text-[11px] text-slate-400 hover:text-white px-1.5 py-0.5 rounded-lg hover:bg-white/[0.06] transition"
                        title="Edit memory"
                        aria-label="Edit memory"
                      >
                        Edit
                      </button>
                      <button
                        onClick={(e) => handleDeleteEntry(entry, e)}
                        className="text-[11px] text-slate-400 hover:text-rose-400 px-1.5 py-0.5 rounded-lg hover:bg-white/[0.06] transition"
                        title="Delete memory"
                        aria-label="Delete memory"
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    )}
  </section>
</main>

{/* Quick-Anchor Ephemeral Toast (Triggered right upon photo snap) */}
{quickAnchorToast && (() => {
  const targetEntry =
    allEntries.find((e) => e.id === quickAnchorToast.entryId) ||
    filteredEntries.find((e) => e.id === quickAnchorToast.entryId);
  if (!targetEntry) return null;

const chips = getPredictiveChips(targetEntry);
const isManualInputOpen = quickLabelingId === targetEntry.id;

return (
  <aside
    aria-label="Quick label memory"
    className="fixed bottom-5 z-50 w-full max-w-md px-4 pointer-events-auto animate-in slide-in-from-bottom-5 fade-in duration-200"
  >
    <div className="p-3 bg-[#0d121d]/95 border border-indigo-500/30 rounded-2xl shadow-2xl shadow-indigo-950/60 backdrop-blur-xl flex flex-col gap-2">
      {quickAnchorToast.savedLabel ? (
        <div className="flex items-center justify-between text-xs text-emerald-300 font-medium py-1 px-1">
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
            ✓ Anchored as "{quickAnchorToast.savedLabel}"
          </span>
          <span className="text-[10px] text-slate-400">Saved</span>
        </div>
      ) : (
        <>
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-slate-200 flex items-center gap-1.5">
              <span>✨</span>
              <span>Did you store something here?</span>
            </span>
            <button
              type="button"
              onClick={() => setQuickAnchorToast(null)}
              className="text-slate-400 hover:text-white text-xs px-1 hover:bg-white/[0.08] rounded-full transition"
              aria-label="Dismiss quick anchor"
            >
              ✕
            </button>
          </div>

            {isManualInputOpen ? (
              <div className="flex gap-1.5 mt-1">
                <input
                  type="text"
                  value={quickLabelInput}
                  onChange={(e) => setQuickLabelInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handle1TapAnchor(targetEntry, quickLabelInput, e);
                    }
                  }}
                  placeholder={
                    targetEntry.tags?.some((t) => t === "#licenseplate" || t === "#vehicle")
                      ? "e.g. 22 BH 6517 A, KA 01 AB 1234..."
                      : "e.g. Spare keys, passport, prescription..."
                  }
                  className="flex-1 px-3 py-1.5 bg-slate-900 border border-white/10 rounded-xl text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                  autoFocus
                />
                <button
                  type="button"
                  onClick={(e) => handle1TapAnchor(targetEntry, quickLabelInput, e)}
                  className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white font-medium rounded-xl text-xs transition active:scale-95 shadow"
                >
                  Save
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setQuickLabelingId(null);
                    setQuickLabelInput("");
                  }}
                  className="px-2.5 py-1.5 bg-white/[0.06] hover:bg-white/[0.1] text-slate-300 rounded-xl text-xs transition"
                >
                  Back
                </button>
              </div>
            ) : (
              <div className="flex items-center gap-1.5 flex-wrap pt-0.5">
                {chips.map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={(e) => handle1TapAnchor(targetEntry, chip, e)}
                    className="text-[11px] px-2.5 py-1 rounded-full bg-white/[0.05] hover:bg-indigo-500/20 text-slate-200 hover:text-indigo-200 border border-white/[0.08] hover:border-indigo-500/30 transition active:scale-95 flex items-center gap-1 font-medium shadow-sm"
                  >
                    <span>{chip.icon}</span>
                    <span>{chip.label}</span>
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => {
                    setQuickLabelingId(targetEntry.id);
                    setQuickLabelInput("");
                  }}
                  className="text-[11px] px-2.5 py-1 rounded-full bg-white/[0.03] hover:bg-white/[0.08] text-slate-300 hover:text-white border border-dashed border-white/[0.15] transition font-medium"
                >
                  ✏️ Other...
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
})()}

{/* Centered zoomed memory modal */}
{selectedEntry && (() => {
  const modalEntry = selectedEntry;
  const modalTags = modalEntry.tags || [];

return (
  <div
    className="fixed inset-0 z-50 bg-black/80 backdrop-blur-2xl flex items-center justify-center p-4 animate-in fade-in duration-150"
    onClick={() => setSelectedEntry(null)}
  >
    <div
      className="w-full max-w-2xl max-h-[90vh] overflow-y-auto p-4 bg-slate-900/90 border border-white/10 rounded-3xl shadow-2xl animate-in zoom-in-95 duration-150"
      onClick={(e) => e.stopPropagation()}
    >
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          {quickLabelingId === modalEntry.id ? (
            <div
              className="flex items-center gap-1.5 my-0.5"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="relative flex items-center">
                <span className="absolute left-2 text-[11px] pointer-events-none select-none">🏷️</span>
                <input
                  type="text"
                  value={quickLabelInput}
                  onChange={(e) => setQuickLabelInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handle1TapAnchor(modalEntry, quickLabelInput, e);
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      setQuickLabelingId(null);
                      setQuickLabelInput("");
                    }
                  }}
                  placeholder="Add label..."
                  className="pl-6 pr-2 py-0.5 bg-slate-900 border border-indigo-500/50 rounded-lg text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 w-36 sm:w-48"
                  autoFocus
                />
              </div>
              <button
                type="button"
                onClick={(e) => handle1TapAnchor(modalEntry, quickLabelInput, e)}
                className="text-[10px] px-2.5 py-1 bg-indigo-600 hover:bg-indigo-500 text-white font-medium rounded-lg transition active:scale-95 shadow"
              >
                Save
              </button>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setQuickLabelingId(null);
                  setQuickLabelInput("");
                }}
                className="text-[10px] px-2 py-1 bg-white/[0.06] hover:bg-white/[0.1] text-slate-300 hover:text-white rounded-lg transition"
                title="Cancel"
              >
                ✕
              </button>
            </div>
          ) : modalEntry.label ? (
            <span className="text-[10px] font-medium px-2.5 py-0.5 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setQuickLabelingId(modalEntry.id);
                  setQuickLabelInput(modalEntry.label);
                }}
                className="hover:underline flex items-center gap-1 text-indigo-300 text-left"
                title="Click to edit label"
              >
                <span>🏷️</span>
                <span>{modalEntry.label}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setQuickLabelingId(modalEntry.id);
                  setQuickLabelInput(modalEntry.label);
                }}
                className="text-[9px] px-1 py-0.5 rounded bg-white/[0.08] hover:bg-white/[0.15] text-slate-200 transition"
                title="Edit label"
              >
                Edit
              </button>
            </span>
          ) : modalEntry.type === "image" ? (
            <div className="flex items-center gap-1.5 flex-wrap">
              {shouldShowPredictive(modalEntry) &&
                getPredictiveChips(modalEntry).slice(0, 3).map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={(e) => handle1TapAnchor(modalEntry, chip, e)}
                    className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-white/[0.05] hover:bg-indigo-500/20 text-slate-300 hover:text-indigo-200 border border-white/[0.08] transition"
                  >
                    {chip.icon} {chip.label}
                  </button>
                ))}
              <button
                type="button"
                onClick={() => {
                  setQuickLabelingId(modalEntry.id);
                  setQuickLabelInput("");
                }}
                className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-slate-300 transition"
              >
                + Manual Label
              </button>
            </div>
          ) : null}

          {modalEntry.type === "image" && modalEntry.ocr?.trim() && (
            <button
              type="button"
              onClick={(e) => toggleOcrRevealed(modalEntry.id, e)}
              className={`text-[10px] font-medium px-2 py-0.5 rounded-full border transition flex items-center gap-1 ${
                revealedOcrIds.has(modalEntry.id)
                  ? "bg-indigo-500/20 text-indigo-300 border-indigo-500/40"
                  : "bg-white/[0.04] hover:bg-white/[0.08] text-slate-300 border-white/[0.08]"
              }`}
              title={revealedOcrIds.has(modalEntry.id) ? "Hide extracted text" : "Reveal extracted text"}
            >
              <span>📄 Text</span>
              <span className="text-[8px] opacity-70">
                {revealedOcrIds.has(modalEntry.id) ? "▲" : "▼"}
              </span>
            </button>
          )}
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-slate-500">
            {formatTime(modalEntry.timestamp)}
          </span>
          <button
            onClick={() => setSelectedEntry(null)}
            className="text-slate-400 hover:text-white text-sm p-1 rounded-full hover:bg-white/10 transition"
            aria-label="Close modal"
          >
            ✕
          </button>
        </div>
      </div>

  {modalEntry.type === "image" ? (
    <div className="mt-2 space-y-2">
      <div className="w-full max-h-[70vh] rounded-2xl overflow-hidden bg-black/60 border border-white/[0.08] flex items-center justify-center p-1">
        {selectedImage?.id === modalEntry.id ? (
          <img
            src={selectedImage.url}
            alt={modalEntry.label || "Memory photo"}
            loading="eager"
            decoding="auto"
            className="max-h-[68vh] w-full object-contain rounded-xl"
          />
        ) : (
          <span className="text-sm text-slate-400 py-8">Loading image...</span>
        )}
      </div>
      {modalEntry.ocr?.trim() && revealedOcrIds.has(modalEntry.id) && (
        <div className="rounded-2xl bg-white/[0.03] border border-white/[0.06] p-3 animate-in fade-in duration-150">
          <div className="flex items-center justify-between mb-1.5">
            <p className="text-[10px] uppercase tracking-wide text-slate-500 font-medium">Text detected</p>
            <button
              type="button"
              onClick={(e) => toggleOcrRevealed(modalEntry.id, e)}
              className="text-[10px] text-slate-400 hover:text-slate-200 transition"
            >
              Hide ✕
            </button>
          </div>
          <p className="max-h-60 overflow-y-auto text-xs text-slate-300 leading-relaxed whitespace-pre-wrap break-words">
            {modalEntry.ocr.trim()}
          </p>
        </div>
      )}
    </div>
  ) : (
    <div className="mt-2">
      <p className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
        {modalEntry.content}
      </p>
    </div>
  )}

        {modalTags?.length > 0 && (
          <div className="flex items-center gap-1.5 mt-3 flex-wrap">
            {modalTags.map((tag) => (
              <span
                key={tag}
                className="text-[10px] px-2.5 py-0.5 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.06] font-medium"
              >
                {tag}
              </span>
            ))}
          </div>
        )}
      </div>
      {isWebCameraOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Live camera viewfinder"
          className="fixed inset-0 z-[95] bg-black/95 backdrop-blur-md flex flex-col items-center justify-between p-4 sm:p-6"
        >
          <div className="w-full max-w-lg flex items-center justify-between text-slate-200">
            <span className="text-xs font-semibold tracking-wide uppercase text-slate-300">
              Camera
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleFlipWebCamera}
                className="px-3 py-1.5 rounded-full text-xs font-medium bg-white/10 hover:bg-white/20 text-white transition active:scale-95"
              >
                Flip
              </button>
              <button
                type="button"
                onClick={closeWebCamera}
                className="px-3 py-1.5 rounded-full text-xs font-medium bg-white/10 hover:bg-white/20 text-white transition active:scale-95"
              >
                Cancel
              </button>
            </div>
          </div>

          <div className="relative w-full max-w-lg flex-1 my-4 rounded-2xl overflow-hidden bg-slate-950 border border-white/10 flex items-center justify-center">
            <video
              ref={webCameraVideoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-contain"
            />
            {!webCameraReady && !webCameraError && (
              <span className="absolute text-xs text-slate-400">Starting camera...</span>
            )}
            {webCameraError && (
              <span className="absolute text-xs text-rose-400 px-4 text-center">
                {webCameraError}
              </span>
            )}
          </div>

          <div className="pb-2 flex items-center justify-center">
            <button
              type="button"
              disabled={!webCameraReady}
              onClick={handleSnapWebCamera}
              aria-label="Snap photo"
              className="w-16 h-16 rounded-full border-4 border-white/90 bg-white/20 hover:bg-white/30 disabled:opacity-40 flex items-center justify-center transition active:scale-90 shadow-xl"
            >
              <span className="w-12 h-12 rounded-full bg-white block" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
})()}

{showOnboarding && (
  <div
    onTouchStart={handleTouchStart}
    onTouchEnd={handleTouchEnd}
    className="fixed inset-0 z-[100] bg-[#07090e] text-slate-100 flex flex-col justify-between p-6 sm:p-8 animate-in fade-in duration-300 select-none overflow-hidden"
  >
    {/* Ambient Glow Orbs */}
    <div className="fixed top-[-100px] left-1/2 -translate-x-1/2 w-[520px] h-[360px] bg-indigo-600/20 blur-[130px] pointer-events-none rounded-full" />
    <div className="fixed bottom-[-80px] right-[-80px] w-[360px] h-[360px] bg-violet-600/15 blur-[120px] pointer-events-none rounded-full" />

{/* Top Bar: Brand + Skip */}
<div className="relative z-10 w-full max-w-md mx-auto flex items-center justify-between pt-2">
  <div className="flex items-center gap-2">
    <img src="/voicepad-icon.png" alt="" className="w-10 h-10 object-contain rounded-xl shrink-0" />
    <span className="text-sm font-semibold tracking-tight text-white/95">
      VoicePAD
    </span>
  </div>
  <button
    type="button"
    onClick={dismissOnboarding}
    className="text-xs font-semibold text-slate-400 hover:text-white px-3.5 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] transition active:scale-95"
  >
    Skip
  </button>
</div>

{/* Slide Content Area (3 Consumer-Grade Story Slides) */}
<div className="relative z-10 w-full max-w-md mx-auto flex-1 flex flex-col items-center justify-center py-6">
  {onboardingSlide === 0 && (
    <div className="flex flex-col items-center text-center animate-in fade-in zoom-in-95 duration-200">
      {/* Visual Hero Badge */}
      <div className="relative my-6 flex items-center justify-center">
        <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-indigo-600/25 to-violet-600/10 border border-indigo-500/30 flex items-center justify-center shadow-2xl shadow-indigo-500/20 backdrop-blur-xl">
          <div className="w-20 h-20 rounded-2xl bg-indigo-600 flex items-center justify-center shadow-lg shadow-indigo-500/40">
            <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 0 1-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
            </svg>
          </div>
        </div>
        <span className="absolute -bottom-2 px-3 py-1 bg-indigo-500/20 border border-indigo-400/40 rounded-full text-[10px] font-semibold text-indigo-300 backdrop-blur-md">
          Instant Voice Recall
        </span>
      </div>

<h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
  Speak Naturally, <br />
  <span className="bg-gradient-to-r from-indigo-400 to-violet-300 bg-clip-text text-transparent">
    Find in Milliseconds
  </span>
</h2>
<p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
  In a rush or panic moment? Just tap the orb and speak. VoicePAD pinpoints the info you are looking for.
</p>

    <div className="flex items-center gap-2 flex-wrap justify-center">
      <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">
        ⚡ Instant Search retrieval
      </span>
     
    </div>
  </div>
)}

{onboardingSlide === 1 && (
  <div className="flex flex-col items-center text-center animate-in fade-in zoom-in-95 duration-200">
    {/* Visual Hero Badge */}
    <div className="relative my-6 flex items-center justify-center">
      <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-purple-600/25 to-pink-600/10 border border-purple-500/30 flex items-center justify-center shadow-2xl shadow-purple-500/20 backdrop-blur-xl">
        <div className="w-20 h-20 rounded-2xl bg-gradient-to-tr from-purple-600 to-pink-600 flex items-center justify-center shadow-lg shadow-purple-500/40">
          <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
          </svg>
        </div>
      </div>
      <span className="absolute -bottom-2 px-3 py-1 bg-purple-500/20 border border-purple-400/40 rounded-full text-[10px] font-semibold text-purple-300 backdrop-blur-md">
        Smart Vision & Text
      </span>
    </div>

<h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
  Snap Anything, <br />
  <span className="bg-gradient-to-r from-purple-400 to-pink-300 bg-clip-text text-transparent">
    Forget Nothing
  </span>
</h2>
<p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
  Snap vehicle registration plates, doctor notes, or receipts. Visual AI tags objects automatically. Small hidden item? Add a 2-sec voice note.
</p>

    <div className="flex items-center gap-2 flex-wrap justify-center">
      <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">
        📷 Smart Text Extraction
      </span>
      <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">
        🏷️ 2-Sec Voice Note Fallback
      </span>
    </div>
  </div>
)}

{onboardingSlide === 2 && (
  <div className="flex flex-col items-center text-center animate-in fade-in zoom-in-95 duration-200">
    {/* Visual Hero Badge */}
    <div className="relative my-6 flex items-center justify-center">
      <div className="w-32 h-32 rounded-3xl bg-gradient-to-tr from-emerald-600/25 to-teal-600/10 border border-emerald-500/30 flex items-center justify-center shadow-2xl shadow-emerald-500/20 backdrop-blur-xl">
        <div className="w-20 h-20 rounded-2xl bg-gradient-to-tr from-emerald-600 to-teal-600 flex items-center justify-center shadow-lg shadow-emerald-500/40">
          <svg className="w-10 h-10 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
          </svg>
        </div>
      </div>
      <span className="absolute -bottom-2 px-3 py-1 bg-emerald-500/20 border border-emerald-400/40 rounded-full text-[10px] font-semibold text-emerald-300 backdrop-blur-md">
        100% On-Device
      </span>
    </div>

<h2 className="text-2xl font-bold tracking-tight text-white mb-2 leading-tight">
  Air-Gapped Privacy, <br />
  <span className="bg-gradient-to-r from-emerald-400 to-teal-300 bg-clip-text text-transparent">
    Zero Cloud Delay
  </span>
</h2>
<p className="text-xs text-slate-400 max-w-xs leading-relaxed mb-6">
  Your memories, photos, and voice notes stay completely on your phone. No logins, no tracking, and fully functional without internet.
</p>

      <div className="flex items-center gap-2 flex-wrap justify-center">
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">
          🔒 Never Leaves your Device
        </span>
        <span className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-white/[0.04] text-slate-300 border border-white/[0.08]">
          📶 Works Fully Offline
        </span>
      </div>
    </div>
  )}
</div>

{/* Bottom Controls: Swiggy / Flipkart style Indicators + Full-Width CTA */}
<div className="relative z-10 w-full max-w-md mx-auto space-y-4 pb-2">
  {/* Story / Carousel Indicators */}
  <div className="flex items-center justify-center gap-2">
    {[0, 1, 2].map((idx) => (
      <button
        key={idx}
        type="button"
        onClick={() => setOnboardingSlide(idx)}
        className={`h-1.5 rounded-full transition-all duration-300 ${
          onboardingSlide === idx
            ? "w-8 bg-indigo-500 shadow-md shadow-indigo-500/50"
            : "w-2 bg-white/20 hover:bg-white/40"
        }`}
        aria-label={`Go to slide ${idx + 1}`}
      />
    ))}
  </div>

            {/* Navigation CTA Button */}
            {onboardingSlide < 2 ? (
              <button
                type="button"
onClick={() => setOnboardingSlide((prev) => prev + 1)} 
                className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:brightness-110 text-white text-sm font-semibold shadow-xl shadow-indigo-500/25 transition active:scale-95 flex items-center justify-center gap-2"
              >
                <span>Continue</span>
<span className="text-base">➔</span> </button> ) : ( <button type="button" onClick={dismissOnboarding} className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-indigo-500 via-indigo-600 to-violet-600 hover:brightness-110 text-white text-sm font-bold shadow-xl shadow-indigo-500/30 transition active:scale-95 flex items-center justify-center gap-2"
              >
                <span>Get Started</span>
<span className="text-base">🚀</span> </button> )} 
          </div>
        </div>
      )}
      {isWebCameraOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Live camera viewfinder"
          className="fixed inset-0 z-[95] bg-black/95 backdrop-blur-md flex flex-col items-center justify-between p-4 sm:p-6"
        >
          <div className="w-full max-w-lg flex items-center justify-between text-slate-200">
            <span className="text-xs font-semibold tracking-wide uppercase text-slate-300">
              Camera
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleFlipWebCamera}
                className="px-3 py-1.5 rounded-full text-xs font-medium bg-white/10 hover:bg-white/20 text-white transition active:scale-95"
              >
                Flip
              </button>
              <button
                type="button"
                onClick={closeWebCamera}
                className="px-3 py-1.5 rounded-full text-xs font-medium bg-white/10 hover:bg-white/20 text-white transition active:scale-95"
              >
                Cancel
              </button>
            </div>
          </div>

          <div className="relative w-full max-w-lg flex-1 my-4 rounded-2xl overflow-hidden bg-slate-950 border border-white/10 flex items-center justify-center">
            <video
              ref={webCameraVideoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-contain"
            />
            {!webCameraReady && !webCameraError && (
              <span className="absolute text-xs text-slate-400">Starting camera...</span>
            )}
            {webCameraError && (
              <span className="absolute text-xs text-rose-400 px-4 text-center">
                {webCameraError}
              </span>
            )}
          </div>

          <div className="pb-2 flex items-center justify-center">
            <button
              type="button"
              disabled={!webCameraReady}
              onClick={handleSnapWebCamera}
              aria-label="Snap photo"
              className="w-16 h-16 rounded-full border-4 border-white/90 bg-white/20 hover:bg-white/30 disabled:opacity-40 flex items-center justify-center transition active:scale-90 shadow-xl"
            >
              <span className="w-12 h-12 rounded-full bg-white block" />
            </button>
          </div>
        </div>
      )}
    </div>
</>
  );
}
