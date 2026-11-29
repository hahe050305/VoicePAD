// src/phonetic.js
// Offline English Double-Metaphone phonetic encoder for fuzzy speech-to-text matching.
// Converts spoken and stored words into phonetic keys to bridge acoustic pronunciation similarities.

/**
 * Encodes a word into primary and secondary phonetic representations.
 * @param {string} rawWord
 * @returns {[string, string]} [primary, secondary]
 */
export function doubleMetaphone(rawWord) {
  if (!rawWord || typeof rawWord !== "string") return ["", ""];
  const word = rawWord.toUpperCase().trim();
  if (!word.length) return ["", ""];

  let primary = "";
  let secondary = "";

  const len = word.length;
  let current = 0;

  // Helper lookaheads
  const charAt = (pos) => (pos >= 0 && pos < len ? word[pos] : "");
  const substr = (start, length) => word.substring(start, start + length);
  const isVowel = (pos) => ["A", "E", "I", "O", "U", "Y"].includes(charAt(pos));

  // Skip silent initial combinations: GN, KN, PN, WR, PS
  if (
    substr(0, 2) === "GN" ||
    substr(0, 2) === "KN" ||
    substr(0, 2) === "PN" ||
    substr(0, 2) === "WR" ||
    substr(0, 2) === "PS"
  ) {
    current += 1;
  }

  // Initial X -> S
  if (charAt(0) === "X") {
    primary += "S";
    secondary += "S";
    current += 1;
  }

  while (current < len && primary.length < 8) {
    const ch = charAt(current);

    switch (ch) {
      case "A":
      case "E":
      case "I":
      case "O":
      case "U":
      case "Y": {
        // Initial vowel sound is kept as 'A'; internal vowels are largely silent phonetically
        if (current === 0) {
          primary += "A";
          secondary += "A";
        }
        current += 1;
        break;
      }

      case "B": {
        primary += "P";
        secondary += "P";
        // Skip double B or silent MB at end
        current += charAt(current + 1) === "B" ? 2 : 1;
        break;
      }

      case "C": {
        // Various C sounds: S, K, X (sh/ch)
        if (substr(current, 2) === "CH") {
          primary += "X";
          secondary += "K";
          current += 2;
        } else if (substr(current, 2) === "CZ") {
          primary += "S";
          secondary += "S";
          current += 2;
        } else if (substr(current, 3) === "CIA" || substr(current, 3) === "CIO") {
          primary += "X";
          secondary += "X";
          current += 3;
        } else if (["E", "I", "Y"].includes(charAt(current + 1))) {
          primary += "S";
          secondary += "S";
          current += 2;
        } else if (substr(current, 2) === "CK") {
          primary += "K";
          secondary += "K";
          current += 2;
        } else {
          primary += "K";
          secondary += "K";
          current += charAt(current + 1) === "C" ? 2 : 1;
        }
        break;
      }

      case "D": {
        if (substr(current, 2) === "DG") {
          if (["E", "I", "Y"].includes(charAt(current + 2))) {
            primary += "J";
            secondary += "J";
            current += 3;
          } else {
            primary += "TK";
            secondary += "TK";
            current += 2;
          }
        } else if (substr(current, 2) === "DT" || substr(current, 2) === "DD") {
          primary += "T";
          secondary += "T";
          current += 2;
        } else {
          primary += "T";
          secondary += "T";
          current += 1;
        }
        break;
      }

      case "F": {
        primary += "F";
        secondary += "F";
        current += charAt(current + 1) === "F" ? 2 : 1;
        break;
      }

      case "G": {
        if (charAt(current + 1) === "H") {
          if (current > 0 && !isVowel(current - 1)) {
            primary += "K";
            secondary += "K";
          } else if (current === 0) {
            primary += "K";
            secondary += "K";
          }
          current += 2;
        } else if (charAt(current + 1) === "N") {
          primary += "KN";
          secondary += "N";
          current += 2;
        } else if (["E", "I", "Y"].includes(charAt(current + 1))) {
          primary += "J";
          secondary += "K";
          current += 2;
        } else {
          primary += "K";
          secondary += "K";
          current += charAt(current + 1) === "G" ? 2 : 1;
        }
        break;
      }

      case "H": {
        // H is voiced if before a vowel and either at start or after another vowel
        if ((current === 0 || isVowel(current - 1)) && isVowel(current + 1)) {
          primary += "H";
          secondary += "H";
          current += 2;
        } else {
          current += 1;
        }
        break;
      }

      case "J": {
        primary += "J";
        secondary += "J";
        current += charAt(current + 1) === "J" ? 2 : 1;
        break;
      }

      case "K": {
        primary += "K";
        secondary += "K";
        current += charAt(current + 1) === "K" ? 2 : 1;
        break;
      }

      case "L": {
        primary += "L";
        secondary += "L";
        current += charAt(current + 1) === "L" ? 2 : 1;
        break;
      }

      case "M": {
        primary += "M";
        secondary += "M";
        current += charAt(current + 1) === "M" ? 2 : 1;
        break;
      }

      case "N": {
        primary += "N";
        secondary += "N";
        current += charAt(current + 1) === "N" ? 2 : 1;
        break;
      }

      case "P": {
        if (charAt(current + 1) === "H") {
          primary += "F";
          secondary += "F";
          current += 2;
        } else if (
          charAt(current + 1) === "T" &&
          (current === 0 || substr(Math.max(0, current - 2), 4) === "EIPT")
        ) {
          // Silent P in "receipt", "pneumonia", "pterodactyl"
          current += 1;
        } else {
          primary += "P";
          secondary += "P";
          current += ["P", "B"].includes(charAt(current + 1)) ? 2 : 1;
        }
        break;
      }

      case "Q": {
        primary += "K";
        secondary += "K";
        current += charAt(current + 1) === "Q" ? 2 : 1;
        break;
      }

      case "R": {
        primary += "R";
        secondary += "R";
        current += charAt(current + 1) === "R" ? 2 : 1;
        break;
      }

      case "S": {
        if (substr(current, 2) === "SH") {
          primary += "X";
          secondary += "X";
          current += 2;
        } else if (substr(current, 3) === "SIO" || substr(current, 3) === "SIA") {
          primary += "X";
          secondary += "S";
          current += 3;
        } else {
          primary += "S";
          secondary += "S";
          current += ["S", "Z"].includes(charAt(current + 1)) ? 2 : 1;
        }
        break;
      }

      case "T": {
        if (substr(current, 4) === "TION" || substr(current, 3) === "TIA") {
          primary += "X";
          secondary += "X";
          current += 3;
        } else if (substr(current, 2) === "TH") {
          primary += "0";
          secondary += "T";
          current += 2;
        } else if (substr(current, 3) === "TCH") {
          primary += "X";
          secondary += "X";
          current += 3;
        } else {
          primary += "T";
          secondary += "T";
          current += ["T", "D"].includes(charAt(current + 1)) ? 2 : 1;
        }
        break;
      }

      case "V": {
        primary += "F";
        secondary += "F";
        current += charAt(current + 1) === "V" ? 2 : 1;
        break;
      }

      case "W": {
        if (substr(current, 2) === "WH") {
          primary += "A";
          secondary += "F";
          current += 2;
        } else if (current === 0 && isVowel(1)) {
          primary += "A";
          secondary += "F";
          current += 1;
        } else {
          current += 1;
        }
        break;
      }

      case "X": {
        primary += "KS";
        secondary += "KS";
        current += charAt(current + 1) === "X" ? 2 : 1;
        break;
      }

      case "Z": {
        primary += "S";
        secondary += "S";
        current += charAt(current + 1) === "Z" ? 2 : 1;
        break;
      }

      default: {
        current += 1;
      }
    }
  }

  return [primary, secondary || primary];
}

/**
 * Returns primary phonetic code for a word.
 * @param {string} word
 * @returns {string}
 */
export function phoneticCode(word) {
  return doubleMetaphone(word)[0];
}

/**
 * Computes phonetic similarity between two words:
 * 1.0  -> Exact primary phonetic match (e.g. "pike" and "bike" -> "PK", "sign" and "sine" -> "SN")
 * 0.85 -> Primary matches secondary
 * 0.70 -> Substantial prefix / substring match between codes
 * 0.0  -> No phonetic match
 * @param {string} a
 * @param {string} b
 * @returns {number}
 */
export function phoneticSimilarity(a, b) {
  if (!a || !b) return 0;
  if (a.toLowerCase() === b.toLowerCase()) return 1.0;

  const [pA, sA] = doubleMetaphone(a);
  const [pB, sB] = doubleMetaphone(b);

  if (!pA || !pB) return 0;

  if (pA === pB) return 1.0;
  if (pA === sB || sA === pB) return 0.85;
  if (sA && sB && sA === sB) return 0.80;

  // Prefix match for longer phonetic codes (e.g. "motorcycle" MTRSKL vs "motor" MTR)
  const minLen = Math.min(pA.length, pB.length);
  if (minLen >= 3 && (pA.startsWith(pB.slice(0, minLen)) || pB.startsWith(pA.slice(0, minLen)))) {
    return 0.70;
  }

  return 0;
}
