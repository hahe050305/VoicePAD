// src/acousticBridges.js
// Acoustic confusion bridge for small on-device STT models (e.g. Moonshine Tiny).
// Translates common noisy, far-field, and monosyllabic speech-to-text confusions
// into intentional search concepts.

export const SINGLE_WORD_ACOUSTIC_BRIDGES = {
  // Numbers commonly confused with short nouns under background noise or distance
  "5": ["bike", "five", "drive"],
  "five": ["bike", "drive"],
  "4": ["car", "door", "card", "four"],
  "four": ["car", "door", "card"],
  "2": ["shoe", "two", "do", "tool"],
  "two": ["shoe", "two", "do"],
  "8": ["plate", "eight", "late", "gate"],
  "eight": ["plate", "late", "gate"],
  "1": ["van", "one", "phone"],
  "one": ["van", "phone"],
  "6": ["six", "pics", "fix"],
  "six": ["pics", "six", "fix"],

  // Vehicle & plate confusions
  "late": ["plate", "slate"],
  "blade": ["plate"],
  "place": ["plate"],
  "state": ["plate"],
  "rate": ["plate"],
  "pike": ["bike"],
  "bite": ["bike"],
  "mike": ["bike"],
  "like": ["bike"],
  "back": ["bike", "bag"],
  "pack": ["bag", "pack"],

  // Document & card confusions
  "cart": ["card", "car"],
  "cord": ["card", "cord"],
  "hard": ["card"],
  "guard": ["card"],

  // Everyday items
  "cheese": ["keys", "cheese"],
  "kiss": ["keys"],
  "case": ["keys", "case"],
  "peace": ["keys"],

  // Financial & records
  "reset": ["receipt"],
  "receive": ["receipt"],
  "reseat": ["receipt"],
  "seat": ["receipt"],

  // Legal & identity
  "listen": ["license"],
  "lessons": ["license"],

  // Medical
  "description": ["prescription", "description"],
  "subscription": ["prescription"],
  "table": ["tablet", "table"],
  "tab": ["tablet"],

  // Signatures
  "sine": ["sign"],
  "shine": ["sign"],
};

export const COMPOUND_ACOUSTIC_BRIDGES = [
  {
    pattern: /\b(5|five|find|fine)\s+(number\s+)?plate\b/i,
    replacement: "bike number plate",
    expand: ["bike", "motorcycle", "vehicle", "plate", "numberplate", "#vehicle", "#licenseplate"],
  },
  {
    pattern: /\b(4|four|for)\s+(number\s+)?plate\b/i,
    replacement: "car number plate",
    expand: ["car", "vehicle", "plate", "numberplate", "#vehicle", "#licenseplate"],
  },
  {
    pattern: /\b(8|eight|late|blade)\s+(number\s+)?plate\b/i,
    replacement: "number plate",
    expand: ["plate", "numberplate", "license", "vehicle", "#vehicle", "#licenseplate"],
  },
  {
    pattern: /\b(number\s+plate|plate\s+number|licen[sc]e\s+plate|vehicle\s+plate|registration\s+plate)\b/i,
    replacement: "vehicle plate",
    expand: ["bike", "car", "motorcycle", "vehicle", "plate", "numberplate", "#vehicle", "#licenseplate"],
  },
  {
    pattern: /\b(light\s+sense|like\s+sense)\b/i,
    replacement: "license",
    expand: ["license", "licence", "plate", "vehicle", "#vehicle"],
  },
  {
    pattern: /\b(credit|debit|id|identity|visiting|business|metro|pan|aadhaar|voter)\s+(cart|cord|card|car)\b/i,
    replacement: "id card",
    expand: ["card", "document", "#document"],
  },
  {
    pattern: /\b(electricity|electric|power|water|gas|wifi|internet)\s+(bill|receipt|reseat|reset)\b/i,
    replacement: "utility bill",
    expand: ["bill", "receipt", "#bill", "#finance"],
  },
  {
    pattern: /\b(hotel|flight|train|bus|movie|event|match|cricket)\s+(ticket|pass|badge)\b/i,
    replacement: "ticket pass",
    expand: ["ticket", "pass", "event", "#event", "#travel"],
  },
];

/**
 * Applies acoustic bridges to raw speech transcription text.
 * Returns expanded terms, interpreted human-friendly query, and triggered bridges.
 *
 * @param {string} rawQuery
 * @returns {{ expandedTerms: string[], interpretedQuery: string, appliedBridges: string[] }}
 */
export function applyAcousticBridges(rawQuery) {
  if (!rawQuery || typeof rawQuery !== "string") {
    return { expandedTerms: [], interpretedQuery: "", appliedBridges: [] };
  }

  let text = rawQuery.trim();
  let interpretedQuery = text;
  const expandedTerms = new Set();
  const appliedBridges = [];

  // 1. Compound bridges (apply most specific pattern first)
  for (const bridge of COMPOUND_ACOUSTIC_BRIDGES) {
    if (bridge.pattern.test(text)) {
      appliedBridges.push(bridge.replacement);
      bridge.expand.forEach((t) => expandedTerms.add(t));
      interpretedQuery = text.replace(bridge.pattern, bridge.replacement);
      text = interpretedQuery;
      break; // Only apply the most specific compound match
    }
  }

  // 2. Single word bridges
  const words = (text.toLowerCase().match(/[a-z0-9]+/g) || []);
  for (const w of words) {
    const targets = SINGLE_WORD_ACOUSTIC_BRIDGES[w];
    if (targets && targets.length > 0) {
      targets.forEach((target) => expandedTerms.add(target));
      appliedBridges.push(`${w} -> ${targets.join("/")}`);
    }
  }

  return {
    expandedTerms: Array.from(expandedTerms),
    interpretedQuery,
    appliedBridges,
  };
}
