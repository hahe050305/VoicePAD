// src/search.js
import { db } from "./db.js";
import aliasMap from "./aliasMap.json" with { type: "json" };
import { deriveTags } from "./tagger.js";
import { isPureImageText } from "./ocr.js";
import { embedText, isVisionModelReady } from "./services/visionService.js";
import { phoneticCode, phoneticSimilarity } from "./phonetic.js";
import { applyAcousticBridges, SINGLE_WORD_ACOUSTIC_BRIDGES } from "./acousticBridges.js";

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "at", "did", "do", "does", "for", "from", "give",
  "have", "help", "i", "in", "is", "it", "me", "my", "of", "on", "please",
  "show", "that", "the", "this", "to", "want", "was", "what", "where", "which",
  "who", "with", "you", "your", "find", "search", "look", "get", "tell", "about",
  "save", "saved", "store", "stored", "memory", "remember", "can", "could", "would",
  "should", "how", "when", "why", "any", "all", "upload", "uploaded", "put", "leave", "left",
  "keep", "kept", "take", "taken", "add", "added",
]);

const SPECIFIC_VEHICLE_GROUPS = {
  car: "car",
  automobile: "car",
  suv: "car",
  fourwheeler: "car",
  bike: "twowheeler",
  motorcycle: "twowheeler",
  scooter: "twowheeler",
  scooty: "twowheeler",
  moped: "twowheeler",
  twowheeler: "twowheeler",
  bicycle: "bicycle",
  cycle: "bicycle",
  truck: "truck",
  bus: "bus",
  van: "van",
};

const VEHICLE_GROUP_TAGS = {
  car: new Set(["#car", "#automobile", "#suv", "#fourwheeler"]),
  twowheeler: new Set(["#bike", "#motorcycle", "#scooter", "#scooty", "#moped", "#twowheeler"]),
  bicycle: new Set(["#bicycle", "#cycle"]),
  truck: new Set(["#truck"]),
  bus: new Set(["#bus"]),
  van: new Set(["#van"]),
};

const ALL_SPECIFIC_VEHICLE_TAGS = new Set(
  Object.values(VEHICLE_GROUP_TAGS).flatMap((set) => Array.from(set))
);

function getVehicleConflict(queryTerms, entryTags, fullText) {
  const requestedGroups = new Set();
  for (const term of queryTerms) {
    const group = SPECIFIC_VEHICLE_GROUPS[term];
    if (group) requestedGroups.add(group);
  }
  if (requestedGroups.size === 0) return false;

  // If the entry has explicit text/tags matching a requested vehicle group, no conflict.
  for (const group of requestedGroups) {
    const groupTags = VEHICLE_GROUP_TAGS[group];
    if (Array.from(groupTags).some((t) => entryTags.has(t))) return false;
    const words = Array.from(groupTags).map((t) => t.slice(1));
    if (words.some((w) => new RegExp(`\\b${w}s?\\b`, "i").test(fullText))) return false;
  }

  // Otherwise, if the entry is explicitly tagged with a DIFFERENT specific vehicle group, it conflicts.
  for (const tag of entryTags) {
    if (ALL_SPECIFIC_VEHICLE_TAGS.has(tag)) {
      return true;
    }
  }
  return false;
}

const CATEGORY_TAGS = new Set([
  "#vehicle", "#document", "#contact", "#travel", "#bill", "#health", "#finance",
  "#shopping", "#security", "#reminder", "#photo", "#image", "#picture",
  "#signature", "#sports", "#event", "#keys", "#bag", "#wallet",
]);
const TERM_SYNONYMS = {
  sign: ["sign", "signature", "autograph", "signed"],
  signature: ["signature", "sign", "autograph", "signed"],
  autograph: ["autograph", "signature", "sign"],
  cricket: ["cricket", "match", "sports", "game"],
  match: ["match", "cricket", "game", "sports", "tournament"],
  sport: ["sport", "sports", "game", "match", "cricket"],
  sports: ["sports", "sport", "game", "match", "cricket"],
  tmrw: ["tmrw", "tomorrow", "reminder"],
  tomorrow: ["tomorrow", "tmrw", "reminder"],
  bike: ["bike", "motorcycle", "bicycle", "scooty", "scooter", "twowheeler"],
  bicycle: ["bicycle", "bike", "cycle"],
  cycle: ["bicycle", "cycle"],
  motorcycle: ["motorcycle", "bike", "scooter", "scooty", "twowheeler"],
  scooter: ["scooter", "motorcycle", "scooty", "bike"],
  scooty: ["scooty", "motorcycle", "scooter", "bike", "twowheeler"],
  car: ["car", "automobile", "fourwheeler", "suv"],
  automobile: ["automobile", "car"],
  truck: ["truck"],
  vehicle: ["vehicle", "car", "truck", "motorcycle", "bicycle", "bike", "scooty", "scooter", "bus", "plate", "numberplate"],
  plate: ["plate", "numberplate", "license", "registration", "vehicle"],
  numberplate: ["numberplate", "plate", "license", "registration", "vehicle", "bike", "car"],
  phone: ["phone", "cellphone", "cell phone", "mobile"],
  cell: ["cell", "cellphone", "cell phone", "phone"],
  cellphone: ["cellphone", "cell phone", "phone", "mobile"],
  mobile: ["mobile", "phone", "cellphone", "cell phone"],
  key: ["key", "keys", "keychain"],
  keys: ["keys", "key", "keychain"],
  keychain: ["keychain", "keys", "key"],
  bag: ["bag", "backpack", "handbag", "suitcase", "zip", "zipper"],
  backpack: ["backpack", "bag", "handbag"],
  wallet: ["wallet", "purse", "moneyclip"],
  purse: ["purse", "wallet", "bag"],
  book: ["book"],
  bottle: ["bottle"],
  laptop: ["laptop"],
  dog: ["dog", "puppy"],
  puppy: ["puppy", "dog"],
  cat: ["cat", "kitten"],
  kitten: ["kitten", "cat"],
  photo: ["photo", "picture", "pic", "image", "selfie", "portrait", "snap", "face"],
  selfie: ["selfie", "person", "portrait", "face", "photo", "picture"],
  portrait: ["portrait", "person", "selfie", "face", "photo"],
  person: ["person", "selfie", "portrait", "face"],
  plant: ["plant", "plants", "potted plant", "nature"],
  shoe: ["shoe", "shoes", "sneakers"],
  glasses: ["glasses", "sunglasses", "eyeglasses"],
  sunglasses: ["sunglasses", "glasses", "eyeglasses"],
  headphone: ["headphone", "headphones", "earphones", "audio"],
  earphone: ["earphone", "earphones", "headphones", "audio"],
  note: ["note", "notes", "handwriting", "book"],
  clothing: ["clothing", "clothes", "shirt", "jacket", "apparel"],
  clothes: ["clothes", "clothing", "shirt", "jacket", "apparel"],
  shirt: ["shirt", "clothing", "clothes"],
  jacket: ["jacket", "clothing", "clothes"],
  pill: ["pill", "pills", "medicine", "tablet"],
  tablet: ["tablet", "tablets", "medicine", "pills"],
  medicine: ["medicine", "pills", "tablet", "health"],
  diwali: ["diwali", "deepavali", "festival", "festive"],
  festival: ["festival", "diwali", "celebration"],
};

function normalizeWord(word) {
  if (["news", "series", "species", "glasses", "sunglasses", "clothes"].includes(word)) return word;
  const irregularPlurals = {
    photos: "photo",
    pictures: "picture",
    selfies: "selfie",
    images: "image",
    buses: "bus",
    boxes: "box",
    bikes: "bike",
    cars: "car",
    plates: "plate",
  };
  if (irregularPlurals[word]) return irregularPlurals[word];
  if (word.length > 4 && word.endsWith("ies")) return `${word.slice(0, -3)}y`;
  if (word.length > 3 && word.endsWith("s") && !/(ss|us|is)$/.test(word)) return word.slice(0, -1);
  return word;
}

function wordsIn(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || []).map(normalizeWord);
}

function editDistanceAtMost(a, b, limit) {
  if (Math.abs(a.length - b.length) > limit) return limit + 1;
  let previous = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const current = [i];
    let rowMin = i;
    for (let j = 1; j <= b.length; j++) {
      current[j] = Math.min(
        current[j - 1] + 1,
        previous[j] + 1,
        previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)
      );
      rowMin = Math.min(rowMin, current[j]);
    }
    if (rowMin > limit) return limit + 1;
    previous = current;
  }
  return previous[b.length];
}

let cachedEntries = [];
let cacheLoaded = false;
const imageThumbnailUrls = new Map();

let corpusVocabularyCache = null;
let lastCorpusEntriesLength = -1;
let lastCorpusEntriesRef = null;

/**
 * Builds or retrieves the active closed-world vocabulary from the user's stored entries.
 * Maps words, tags, detected objects, and their phonetic signatures for instant offline biasing.
 */
export function getCorpusVocabulary(entries = cachedEntries) {
  const currentEntries = Array.isArray(entries) ? entries : cachedEntries;
  if (
    corpusVocabularyCache &&
    currentEntries === lastCorpusEntriesRef &&
    currentEntries.length === lastCorpusEntriesLength
  ) {
    return corpusVocabularyCache;
  }

  const termMap = new Map();
  const phoneticMap = new Map();
  const allTags = new Set();
  const allDetected = new Set();

  for (const entry of currentEntries) {
    const label = (entry.label || "").toLowerCase();
    const content = (entry.type === "text" ? entry.content || "" : entry.ocr || "").toLowerCase();
    const tags = Array.isArray(entry.tags) ? entry.tags : [];
    const detected = Array.isArray(entry.detectedObjects) ? entry.detectedObjects : [];

    tags.forEach((t) => allTags.add(t.toLowerCase()));
    detected.forEach((d) => {
      const dLow = d.toLowerCase();
      allDetected.add(dLow);
      wordsIn(dLow).forEach((w) => {
        if (!STOP_WORDS.has(w) && w.length >= 2) {
          if (!termMap.has(w)) termMap.set(w, new Set());
          tags.forEach((t) => termMap.get(w).add(t));
        }
      });
    });

    wordsIn(`${label} ${content}`).forEach((w) => {
      if (!STOP_WORDS.has(w) && w.length >= 2) {
        if (!termMap.has(w)) termMap.set(w, new Set());
        tags.forEach((t) => termMap.get(w).add(t));
      }
    });
  }

  for (const word of termMap.keys()) {
    const code = phoneticCode(word);
    if (code) {
      if (!phoneticMap.has(code)) phoneticMap.set(code, new Set());
      phoneticMap.get(code).add(word);
    }
  }

  corpusVocabularyCache = {
    terms: termMap,
    phoneticMap,
    allTags,
    allDetected,
  };
  lastCorpusEntriesLength = currentEntries.length;
  lastCorpusEntriesRef = currentEntries;
  return corpusVocabularyCache;
}

function fuzzyWordMatch(queryWord, candidateWord) {
  if (queryWord === candidateWord) return 2;
  if (queryWord.length >= 4 && candidateWord.includes(queryWord)) return 1.5;
  if (candidateWord.length >= 4 && queryWord.includes(candidateWord)) return 1.5;

  const maxLen = Math.max(queryWord.length, candidateWord.length);
  const minLen = Math.min(queryWord.length, candidateWord.length);
  if (minLen >= 4) {
    const limit = maxLen >= 7 ? 2 : 1;
    if (editDistanceAtMost(queryWord, candidateWord, limit) <= limit) return 1;

    // Double Metaphone phonetic similarity
    const sim = phoneticSimilarity(queryWord, candidateWord);
    if (sim >= 0.85) return 1.25;
  }
  return 0;
}

function wordMatch(queryWord, candidateWords) {
  if (candidateWords.has(queryWord)) return 2;
  let best = 0;
  for (const candidate of candidateWords) {
    best = Math.max(best, fuzzyWordMatch(queryWord, candidate));
  }
  return best;
}

/**
 * Normalizes a search query with Acoustic Bridge expansion, Phonetic Matching,
 * and Closed-World Corpus Biasing.
 */
export function normalizeQuery(query, options = {}) {
  if (!query) return [];

  // 1. Acoustic Bridges (both compound phrase and single-word STT confusions)
  const acoustic = applyAcousticBridges(query);
  const effectiveQuery = acoustic.interpretedQuery || query;

  const rawWords = [
    ...wordsIn(query),
    ...wordsIn(effectiveQuery),
    ...acoustic.expandedTerms.flatMap(wordsIn),
  ];
  const initialTerms = [...new Set(rawWords.filter((word) => (word.length > 1 || /^\d+$/.test(word)) && !STOP_WORDS.has(word)))];

  // 2. Closed-World Corpus Biasing & Phonetic Expansion
  const corpus = getCorpusVocabulary(options.entries || cachedEntries);
  const corpusExpanded = new Set();

  for (const term of initialTerms) {
    const bridgeTargets = SINGLE_WORD_ACOUSTIC_BRIDGES[term];
    if (bridgeTargets) {
      bridgeTargets.forEach((bt) => corpusExpanded.add(bt));
    }

    // Phonetic match against active corpus
    let matchedPhonetic = false;
    if (corpus.phoneticMap.size > 0 && term.length >= 3) {
      const code = phoneticCode(term);
      if (code && corpus.phoneticMap.has(code)) {
        for (const matchedWord of corpus.phoneticMap.get(code)) {
          corpusExpanded.add(matchedWord);
          matchedPhonetic = true;
        }
      }
    }

    // Soft corpus fuzzy fallback for longer STT-mangled words (>= 5 chars)
    if (!matchedPhonetic && !corpus.terms.has(term) && term.length >= 5 && corpus.terms.size > 0) {
      let bestCorpusTerm = null;
      let bestDist = 3;
      for (const candidate of corpus.terms) {
        if (candidate.length < 4) continue;
        const d = editDistanceAtMost(term, candidate, 2);
        if (d < bestDist) {
          bestDist = d;
          bestCorpusTerm = candidate;
          if (d === 1) break;
        }
      }
      if (bestCorpusTerm) {
        corpusExpanded.add(bestCorpusTerm);
      }
    }
  }

  const terms = [...new Set([...initialTerms, ...corpusExpanded])];
  const explicitTags = (query.toLowerCase().match(/#[a-z0-9_]+/g) || []);
  const semanticTags = deriveTags(`${query} ${effectiveQuery}`).filter((tag) => tag !== "#note" || terms.includes("note"));
  const aliasTags = terms.map((term) => aliasMap[term]).filter(Boolean);
  const categoryTags = terms.filter((t) => CATEGORY_TAGS.has(t)).map((t) => `#${t}`);
  const bridgeTags = acoustic.expandedTerms.filter((t) => t.startsWith("#"));

  return Array.from(new Set([
    ...terms,
    ...explicitTags,
    ...semanticTags,
    ...aliasTags,
    ...categoryTags,
    ...bridgeTags,
  ]));
}

/**
 * Resolves a voice query to its best human-readable intent using Acoustic Bridges
 * and Corpus Phonetic Alignment.
 */
export function resolveVoiceIntent(query, options = {}) {
  if (!query || typeof query !== "string") {
    return { original: "", interpreted: "", tokens: [], wasInterpreted: false };
  }

  const acoustic = applyAcousticBridges(query);
  let interpreted = acoustic.interpretedQuery || query;
  let wasInterpreted = interpreted.toLowerCase().trim() !== query.toLowerCase().trim();

  if (!wasInterpreted) {
    const corpus = getCorpusVocabulary(options.entries || cachedEntries);
    const words = wordsIn(query);
    const fixedWords = [];
    let changedAny = false;

    for (const w of words) {
      if (STOP_WORDS.has(w) || corpus.terms.has(w)) {
        fixedWords.push(w);
        continue;
      }
      const code = phoneticCode(w);
      if (code && corpus.phoneticMap.has(code)) {
        const matches = Array.from(corpus.phoneticMap.get(code));
        if (matches.length > 0) {
          fixedWords.push(matches[0]);
          changedAny = true;
          continue;
        }
      }
      fixedWords.push(w);
    }

    if (changedAny) {
      interpreted = fixedWords.join(" ");
      wasInterpreted = true;
    }
  }

  const tokens = normalizeQuery(query, options);

  return {
    original: query,
    interpreted,
    tokens,
    wasInterpreted,
  };
}

export function getImageThumbnailUrl(imageId, thumbnailBlob) {
  let url = imageThumbnailUrls.get(imageId);
  if (!url) {
    url = URL.createObjectURL(thumbnailBlob);
    imageThumbnailUrls.set(imageId, url);
  }
  return url;
}

export function setImageThumbnailUrl(imageId, url) {
  const previousUrl = imageThumbnailUrls.get(imageId);
  if (previousUrl && previousUrl !== url && previousUrl.startsWith("blob:")) {
    // Delay revocation by 4 seconds so the browser can finish painting the new thumbnail
    // before the old blob URL is invalidated, avoiding broken image fallbacks ("Memory photo").
    setTimeout(() => {
      try {
        URL.revokeObjectURL(previousUrl);
      } catch {}
    }, 4000);
  }
  imageThumbnailUrls.set(imageId, url);
}

export async function refreshCache() {
  const notes = await db.notes.toArray();
  const images = [];
  const liveImageIds = new Set();
  await db.images.each((image) => {
    liveImageIds.add(image.id);
    const metadata = { ...image };
    const rawThumb = metadata.thumbnailBlob || metadata.imageBlob;
    delete metadata.imageBlob;
    delete metadata.blobUrl;
    delete metadata.thumbnailBlob;
    let thumbnailUrl;
    const isBlobLike = rawThumb instanceof Blob || (rawThumb && typeof rawThumb === "object" && "size" in rawThumb);
    if (isBlobLike) {
      const blob = rawThumb instanceof Blob ? rawThumb : new Blob([rawThumb], { type: "image/jpeg" });
      thumbnailUrl = getImageThumbnailUrl(image.id, blob);
    } else if (imageThumbnailUrls.has(image.id)) {
      thumbnailUrl = imageThumbnailUrls.get(image.id);
    }
    images.push({ ...metadata, thumbnailUrl });
  });

  for (const [id, url] of imageThumbnailUrls) {
    if (!liveImageIds.has(id)) {
      try {
        URL.revokeObjectURL(url);
      } catch {}
      imageThumbnailUrls.delete(id);
    }
  }

  cachedEntries = [...notes, ...images];
  cacheLoaded = true;
  corpusVocabularyCache = null;
  getCorpusVocabulary(cachedEntries);
  return cachedEntries;
}

export async function getImageSource(imageId) {
  const image = await db.images.get(imageId);
  if (!image) throw new Error("Image was not found in storage.");
  if (image.imageBlob instanceof Blob) return URL.createObjectURL(image.imageBlob);
  if (image.thumbnailBlob instanceof Blob) return URL.createObjectURL(image.thumbnailBlob);
  if (image.imageBlob && typeof image.imageBlob === "object" && "size" in image.imageBlob) {
    return URL.createObjectURL(new Blob([image.imageBlob], { type: "image/jpeg" }));
  }
  if (typeof image.blobUrl === "string" && (image.blobUrl.startsWith("data:") || image.blobUrl.startsWith("blob:"))) return image.blobUrl;
  throw new Error("Image data is unavailable.");
}

export function getCachedEntries() {
  return cachedEntries;
}

/**
 * Scores an entry against query tokens with Priority Boosting for real images on visual queries.
 */
export function scoreEntry(entry, tokens, rawQuery = "") {
  let score = 0;
  const matchedTerms = new Set();
  const queryTerms = tokens.filter((token) => !token.startsWith("#"));
  const queryTags = tokens.filter((token) => token.startsWith("#"));
  const coreTerms = rawQuery
    ? [...new Set(wordsIn(rawQuery).filter((w) => (w.length > 1 || /^\d+$/.test(w)) && !STOP_WORDS.has(w)))]
    : queryTerms;
  const coreTermSet = new Set(coreTerms);
  const labelText = (entry.label || "").trim();
  const mainText = (
    entry.type === "text" ? entry.content || "" : entry.ocr || ""
  ).trim();
  const fullText = `${labelText} ${mainText}`.toLowerCase();
  const labelWords = new Set(wordsIn(labelText));
  const mainWords = new Set(wordsIn(mainText));
  const allWords = wordsIn(fullText);
  const normalizedFullText = allWords.join(" ");
  const compactText = allWords.join("");

  const isPure =
    entry.type === "image" &&
    (entry.isPureImage === true || (!entry.ocr && !entry.label) || isPureImageText(entry.ocr));

  const rawTags = entry.tags || [];
  const effectiveTags = new Set(
    rawTags.filter((t) => {
      if (!isPure && (t === "#photo" || t === "#selfie") && !fullText.includes("photo") && !fullText.includes("selfie")) {
        return false;
      }
      return true;
    })
  );

  if (isPure) {
    effectiveTags.add("#photo");
    effectiveTags.add("#image");
    effectiveTags.add("#picture");
  }

  // Reject cross-vehicle mismatches (e.g., searching "car" against a "#motorcycle" image)
  if (getVehicleConflict(queryTerms, effectiveTags, fullText)) {
    return 0;
  }

  // Detect generic plate/vehicle intent (excludes specific vehicle types so "car" won't boost a motorcycle)
  const isGenericPlateOrVehicleQuery = queryTerms.some((term) =>
    ["numberplate", "plate", "license", "registration", "vehicle"].includes(term)
  );

  for (const term of queryTerms) {
    const variants = TERM_SYNONYMS[term] || [term];
    const isSpecificVehicleTerm = Boolean(SPECIFIC_VEHICLE_GROUPS[term]);

    const matchVariantWords = (variant, wordSet) => {
      const vWords = wordsIn(variant);
      if (vWords.length === 0) return wordMatch(variant, wordSet);
      let minScore = Infinity;
      for (const vw of vWords) {
        const s = wordMatch(vw, wordSet);
        if (s === 0) return 0;
        minScore = Math.min(minScore, s);
      }
      return minScore === Infinity ? 0 : minScore;
    };

    const labelScore = Math.max(...variants.map((v) => matchVariantWords(v, labelWords)), 0);
    const textScore = Math.max(...variants.map((v) => matchVariantWords(v, mainWords)), 0);

    if (labelScore > 0) {
      matchedTerms.add(term);
      score += labelScore >= 2 ? 80 : 55;
    } else if (textScore > 0) {
      matchedTerms.add(term);
      score += textScore >= 2 ? 50 : 35;
    }

    const mappedAlias = aliasMap[term];
    const tagsToCheck = new Set([
      `#${term}`,
      `#label_${term}`,
      // Do not widen a specific vehicle search (e.g. "car") to the generic parent tag "#vehicle"
      ...(mappedAlias && !(isSpecificVehicleTerm && mappedAlias === "#vehicle") ? [mappedAlias] : []),
      ...variants.map((variant) => `#${variant.replace(/\s+/g, "_")}`),
    ]);
    for (const tag of tagsToCheck) {
      if (!effectiveTags.has(tag)) continue;
      matchedTerms.add(term);
      score += tag === `#label_${term}` ? 65 : 40;
      break;
    }

    if (term.length >= 4 && compactText.includes(term)) {
      matchedTerms.add(term);
      score += 45;
    }

    if (term === "note" && entry.type === "text") {
      matchedTerms.add(term);
      score += 25;
    }

    if (entry.type === "image" && Array.isArray(entry.detectedObjects)) {
      const objects = entry.detectedObjects.map((object) => wordsIn(object).join(" "));
      if (variants.some((variant) => objects.includes(wordsIn(variant).join(" ")))) {
        matchedTerms.add(term);
        score += 75;
      }
    }
  }

  const phraseTerms = coreTerms.length > 0 ? coreTerms : queryTerms;
  const spacedQuery = phraseTerms.join(" ");
  const compactQuery = phraseTerms.join("");
  if (phraseTerms.length > 1 && compactQuery.length >= 3) {
    if (normalizedFullText.includes(spacedQuery)) {
      score += 65;
      phraseTerms.forEach((term) => matchedTerms.add(term));
    } else if (compactText.includes(compactQuery)) {
      score += 50;
      phraseTerms.forEach((term) => matchedTerms.add(term));
    } else if (compactQuery.length >= 5 && editDistanceAtMost(compactQuery, compactText, 1) <= 1) {
      score += 35;
      phraseTerms.forEach((term) => matchedTerms.add(term));
    }
  }

  for (const tag of queryTags) {
    if (effectiveTags.has(tag) && !CATEGORY_TAGS.has(tag)) {
      score += 25;
      matchedTerms.add(tag.replace("#", ""));
    }
  }

  // KEY BOOST: If the user searches for a generic plate/vehicle query (or already matched a specific vehicle),
  // boost vehicle images with a plate over plain text notes so they rank #1.
  if (entry.type === "image" && isGenericPlateOrVehicleQuery) {
    const hasPlate = effectiveTags.has("#vehicle") || /vehicle plate|br01|dl\d|mh\d/i.test(fullText);
    if (hasPlate) {
      score += 150;
      phraseTerms.forEach((t) => matchedTerms.add(t));
    }
  }

  // Count matches against the user's core terms when available so acoustic/corpus
  // expansions never inflate requiredMatches for spaced phrases.
  const matchedCoreCount = coreTerms.length > 0
    ? Array.from(matchedTerms).filter((t) => coreTermSet.has(t)).length
    : matchedTerms.size;
  const effectiveMatchedCount = Math.max(matchedCoreCount, matchedTerms.size > 0 && coreTerms.length === 0 ? matchedTerms.size : 0);
  const basisLength = coreTerms.length > 0 ? coreTerms.length : queryTerms.length;
  const requiredMatches = Math.max(1, Math.ceil(basisLength * 0.5));
  if (Math.max(effectiveMatchedCount, matchedTerms.size >= requiredMatches && coreTerms.length === 0 ? matchedTerms.size : 0) < requiredMatches && matchedTerms.size === 0) {
    return 0;
  }
  if (coreTerms.length > 0) {
    // Allow tag/synonym matches to satisfy a query even if the exact core word wasn't in text
    // (e.g. "number plate" matching #licenseplate), as long as at least one term matched
    // and for multi-word queries we didn't fall below half of coreTerms.
    if (matchedTerms.size === 0) return 0;
    if (coreTerms.length >= 2 && matchedCoreCount < requiredMatches && matchedTerms.size < requiredMatches) {
      return 0;
    }
  } else if (matchedTerms.size < requiredMatches) {
    return 0;
  }
  return score;
}

export function lexicalSearch(rawQuery, options = {}) {
  const allowAllOnEmpty = options.allowAllOnEmpty ?? true;
  if (!rawQuery || !rawQuery.trim()) {
    return allowAllOnEmpty ? [...cachedEntries].sort((a, b) => b.timestamp - a.timestamp) : [];
  }

  const tokens = normalizeQuery(rawQuery, options);
  if (tokens.length === 0) return [];

  const rawHits = [];
  for (let i = 0; i < cachedEntries.length; i++) {
    const entry = cachedEntries[i];
    const score = scoreEntry(entry, tokens, rawQuery);
    if (score > 0) {
      rawHits.push({ ...entry, _score: score });
    }
  }

  return filterBestOrSimilarMatches(rawHits);
}

export async function rankedSearch(rawQuery, options = {}) {
  if (!cacheLoaded || cachedEntries.length === 0) {
    await refreshCache();
  }

  const allowAllOnEmpty = options.allowAllOnEmpty ?? true;
  if (!rawQuery || !rawQuery.trim()) {
    return allowAllOnEmpty ? [...cachedEntries].sort((a, b) => b.timestamp - a.timestamp) : [];
  }

  const tokens = normalizeQuery(rawQuery, options);

  // If the vision model is not ready (still downloading, idle, or errored),
  // do NOT stall the user — skip vector embed and return instant lexical results!
  let queryVector = null;
  if (isVisionModelReady()) {
    const vectorTimeout = options.vectorTimeout ?? 150;
    queryVector = await embedText(rawQuery, { timeout: vectorTimeout }).catch(() => null);
  }

  const topMatches = [];
  const compareMatches = (a, b) =>
    b.score !== a.score
      ? b.score - a.score
      : b.entry.timestamp - a.entry.timestamp;

  let sliceStartedAt = performance.now();
  const queryTermsForConflict = tokens.filter((t) => !t.startsWith("#"));
  for (let index = 0; index < cachedEntries.length; index++) {
    const entry = cachedEntries[index];
    const entryTags = new Set(entry.tags || []);
    const entryFullText = `${entry.label || ""} ${entry.type === "text" ? entry.content || "" : entry.ocr || ""}`.toLowerCase();
    if (getVehicleConflict(queryTermsForConflict, entryTags, entryFullText)) {
      continue;
    }
    let score = tokens.length > 0 ? scoreEntry(entry, tokens, rawQuery) : 0;

    // Vector Similarity Scoring (CLIP Open-World Match)
    if (
      queryVector &&
      Array.isArray(entry.embedding) &&
      entry.embedding.length === queryVector.length
    ) {
      const sim = cosineSimilarity(queryVector, entry.embedding);
      // If there's already lexical/tag relevance (score > 0), boost with moderate sim >= 0.20.
      // If purely visual discovery (score === 0), require sim >= 0.24 and scale by 550
      // so confident visual matches (>= 0.286) clear MIN_SCORE = 25.
      const threshold = score > 0 ? 0.20 : 0.24;
      if (sim >= threshold) {
        const vectorScale = score > 0 ? 450 : 550;
        const vectorPoints = Math.round((sim - threshold) * vectorScale);
        score += vectorPoints;
      }
    }

    if (score > 0) {
      const match = { entry, score };
      if (topMatches.length < 15) {
        topMatches.push(match);
        topMatches.sort(compareMatches);
      } else if (compareMatches(match, topMatches[topMatches.length - 1]) < 0) {
        topMatches[topMatches.length - 1] = match;
        topMatches.sort(compareMatches);
      }
    }

    if (
      index + 1 < cachedEntries.length &&
      performance.now() - sliceStartedAt >= 8
    ) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      sliceStartedAt = performance.now();
    }
  }

  const scoredMatches = topMatches.map((item) => ({ ...item.entry, _score: item.score }));
  return filterBestOrSimilarMatches(scoredMatches);
}

/**
 * Filters search results to show only the best match unless other matches have similar confidence,
 * in which case they are shown ranked from high to low scoring.
 */
export function filterBestOrSimilarMatches(matches) {
  if (!matches || matches.length === 0) return [];

  // Sort strictly high-to-low by score (and descending timestamp on ties)
  const sorted = [...matches].sort((a, b) => {
    const sA = a._score ?? a.score ?? 0;
    const sB = b._score ?? b.score ?? 0;
    if (sB !== sA) return sB - sA;
    const tA = a.entry?.timestamp ?? a.timestamp ?? 0;
    const tB = b.entry?.timestamp ?? b.timestamp ?? 0;
    return tB - tA;
  });

  const topScore = sorted[0]._score ?? sorted[0].score ?? 0;
  if (topScore <= 0) return [];

  // Similar confidence threshold: matches within 20% of the top score (and above baseline of 25)
  const SIMILAR_CONFIDENCE_RATIO = 0.80;
  const MIN_SCORE = 25;
  const cutoff = Math.max(MIN_SCORE, topScore * SIMILAR_CONFIDENCE_RATIO);

  return sorted.filter((item) => (item._score ?? item.score ?? 0) >= cutoff);
}

export async function fastSearch(rawQuery, onProgressHit = null, options = {}) {
  // Support both (rawQuery, onProgressHit, options) and (rawQuery, options)
  let actualOptions = options;
  let progressCb = onProgressHit;
  if (onProgressHit && typeof onProgressHit === "object" && typeof onProgressHit !== "function") {
    actualOptions = onProgressHit;
    progressCb = null;
  }

  if (!cacheLoaded || cachedEntries.length === 0) {
    await refreshCache();
  }

  // Instant lexical pass (0ms latency for speech/text)
  const initialHits = lexicalSearch(rawQuery, actualOptions);
  if (initialHits.length > 0 && typeof progressCb === "function") {
    progressCb(initialHits);
  }

  // If model is downloading or not ready, return instant lexical hits immediately!
  if (!isVisionModelReady()) {
    return initialHits;
  }

  // Refined multimodal vector search (when CLIP model is ready)
  return await rankedSearch(rawQuery, actualOptions);
}
