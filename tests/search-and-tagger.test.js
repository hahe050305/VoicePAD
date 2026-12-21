// tests/search-and-tagger.test.js
import test from "node:test";
import assert from "node:assert/strict";

import { deriveTags } from "../src/tagger.js";
import { normalizeQuery, filterBestOrSimilarMatches, resolveVoiceIntent, scoreEntry } from "../src/search.js";
import { doubleMetaphone, phoneticSimilarity } from "../src/phonetic.js";
import { applyAcousticBridges } from "../src/acousticBridges.js";

test("deriveTags detects sports and temporal reminder tags for cricket match tmrw", () => {
  const tags = deriveTags("cricket match tmrw");
  assert.ok(tags.includes("#sports"), "Should detect #sports");
  assert.ok(tags.includes("#reminder"), "Should detect #reminder");
  assert.ok(tags.includes("#event"), "Should detect #event");
});


test("deriveTags detects signature tags for sign and signature", () => {
  const tags1 = deriveTags("sign");
  assert.ok(tags1.includes("#signature"), "Should detect #signature for sign");

  const tags2 = deriveTags("signature on paper");
  assert.ok(tags2.includes("#signature"), "Should detect #signature for signature on paper");
});


test("normalizeQuery includes synonyms and tag mappings for sign", () => {
  const queryTokens = normalizeQuery("sign");
  assert.ok(queryTokens.includes("sign"), "Should include sign token");
  assert.ok(queryTokens.includes("#signature"), "Should include #signature tag");
});


test("filterBestOrSimilarMatches returns ONLY the best match when score gap is large", () => {
  const candidates = [
    { id: "1", content: "Handwritten signature", _score: 120 },
    { id: "2", content: "Motorcycle license plate", _score: 40 },
    { id: "3", content: "cricket match tmrw", _score: 15 },
  ];

  const filtered = filterBestOrSimilarMatches(candidates);
  assert.equal(filtered.length, 1, "Only the single best match should be returned");
  assert.equal(filtered[0].id, "1");
  assert.equal(filtered[0]._score, 120);
});


test("filterBestOrSimilarMatches returns all similar confidence matches ordered high-to-low", () => {
  const candidates = [
    { id: "1", content: "Match A", _score: 95 },
    { id: "2", content: "Match B", _score: 85 },
    { id: "3", content: "Match C", _score: 82 },
    { id: "4", content: "Match D (low confidence)", _score: 30 },
  ];

  const filtered = filterBestOrSimilarMatches(candidates);
  assert.equal(filtered.length, 3, "All 3 similar confidence matches should be returned");
  assert.equal(filtered[0].id, "1");
  assert.equal(filtered[1].id, "2");
  assert.equal(filtered[2].id, "3");
  assert.ok(filtered[0]._score >= filtered[1]._score);
  assert.ok(filtered[1]._score >= filtered[2]._score);
});


test("deriveTags detects event badge and conference tags for participant passes", () => {
  const tags = deriveTags("HackerRank Orchestrate OCTOBER EDITION HARISH JHR I AM ATTENDING PARTICIPANT");
  assert.ok(tags.includes("#event"), "Should include #event");
  assert.ok(tags.includes("#ticket"), "Should include #ticket");
  assert.ok(tags.includes("#badge"), "Should include #badge");
  assert.equal(tags.includes("#vehicle"), false, "Should NOT detect #vehicle");
});


test("deriveTags detects tech company branding and does not hallucinate receipts", () => {
  const tags = deriveTags("dci Dot Com Infoway");
  assert.ok(tags.includes("#tech"), "Should include #tech");
  assert.ok(tags.includes("#company"), "Should include #company");
  assert.equal(tags.includes("#receipt"), false, "Should NOT detect #receipt");
  assert.equal(tags.includes("#bill"), false, "Should NOT detect #bill");
  assert.equal(tags.includes("#vehicle"), false, "Should NOT detect #vehicle");
});


test("deriveTags detects keys and bag tags for manual label and voice notes", () => {
  const tags = deriveTags("keys inside my travel bag zip");
  assert.ok(tags.includes("#keys"), "Should detect #keys");
  assert.ok(tags.includes("#bag"), "Should detect #bag");
});


test("doubleMetaphone encodes words to matching phonetic signatures", () => {
  const [bikePri] = doubleMetaphone("bike");
  const [pikePri] = doubleMetaphone("pike");
  assert.equal(bikePri, pikePri, "bike and pike should have matching primary phonetic key");

  const [phonePri] = doubleMetaphone("phone");
  const [fonePri] = doubleMetaphone("fone");
  assert.equal(phonePri, fonePri, "phone and fone should have matching phonetic key");

  const [receiptPri] = doubleMetaphone("receipt");
  const [reseatPri] = doubleMetaphone("reseat");
  assert.equal(receiptPri, reseatPri, "receipt and reseat should have matching phonetic key");
});


test("phoneticSimilarity matches acoustic near-neighbors with high confidence", () => {
  assert.equal(phoneticSimilarity("bike", "pike"), 1.0);
  assert.equal(phoneticSimilarity("phone", "fone"), 1.0);
  assert.equal(phoneticSimilarity("receipt", "reseat"), 1.0);
  assert.ok(phoneticSimilarity("sign", "sine") >= 0.85);
  assert.equal(phoneticSimilarity("cat", "helicopter"), 0);
});


test("applyAcousticBridges converts '5 number plate' to 'bike number plate' and expands vehicle tags", () => {
  const result = applyAcousticBridges("5 number plate");
  assert.equal(result.interpretedQuery, "bike number plate");
  assert.ok(result.expandedTerms.includes("bike"), "Should expand to bike");
  assert.ok(result.expandedTerms.includes("motorcycle"), "Should expand to motorcycle");
  assert.ok(result.expandedTerms.includes("plate"), "Should expand to plate");
  assert.ok(result.expandedTerms.includes("#vehicle"), "Should expand to #vehicle");
  assert.ok(result.expandedTerms.includes("#licenseplate"), "Should expand to #licenseplate");
});


test("applyAcousticBridges bridges everyday noise confusions", () => {
  const cheeseResult = applyAcousticBridges("cheese in bag");
  assert.ok(cheeseResult.expandedTerms.includes("keys"), "cheese should expand to keys");

  const reseatResult = applyAcousticBridges("reseat");
  assert.ok(reseatResult.expandedTerms.includes("receipt"), "reseat should expand to receipt");
});


test("resolveVoiceIntent interprets mangled speech into high-confidence intent against corpus", () => {
  const mockEntries = [
    {
      id: "img1",
      type: "image",
      label: "My bike",
      tags: ["#vehicle", "#photo"],
      detectedObjects: ["motorcycle"],
      ocr: "TN 59 AX 2332",
    },
  ];

  const intent = resolveVoiceIntent("5 number plate", { entries: mockEntries });

  assert.equal(intent.interpreted, "bike number plate");
  assert.ok(intent.tokens.includes("bike"));
  assert.ok(intent.tokens.includes("plate"));
  assert.ok(intent.tokens.includes("#vehicle"));
});


test("lexicalSearch respects allowAllOnEmpty option to prevent dumping db on voice search", async () => {
  const { lexicalSearch } = await import("../src/search.js");
  // Default behavior for manual search / general queries:
  const allHits = lexicalSearch("");
  assert.ok(Array.isArray(allHits));

  // Voice search explicit behavior:
  const voiceHits = lexicalSearch("", { allowAllOnEmpty: false });

  assert.deepEqual(voiceHits, [], "Should return empty array when allowAllOnEmpty is false");

  const whitespaceVoiceHits = lexicalSearch("   ", { allowAllOnEmpty: false });

  assert.deepEqual(whitespaceVoiceHits, [], "Should return empty array for whitespace when allowAllOnEmpty is false");
});


test("normalizeQuery recovers slight STT misspellings via soft corpus fuzzy fallback", () => {
  const mockEntries = [
    {
      id: "img-receipt",
      type: "image",
      label: "Pharmacy receipt",
      tags: ["#receipt"],
      detectedObjects: [],
      ocr: "Total 42.00",
    },
  ];
  const tokens = normalizeQuery("phrmacy", { entries: mockEntries });

  assert.ok(tokens.includes("pharmacy"), "Should recover 'pharmacy' from 'phrmacy' via corpus fuzzy fallback");
});

test("normalizeQuery preserves plural CLIP tag forms and maps selfie to person", () => {
  const selfieTokens = normalizeQuery("selfie");
  assert.ok(selfieTokens.includes("selfie"));
  assert.ok(selfieTokens.includes("#photo"));

  const glassesTokens = normalizeQuery("glasses");
  assert.ok(glassesTokens.includes("glasses"), `Expected 'glasses' preserved, got ${glassesTokens}`);

  const clothesTokens = normalizeQuery("clothes");
  assert.ok(clothesTokens.includes("clothes"), `Expected 'clothes' preserved, got ${clothesTokens}`);

  const plantTokens = normalizeQuery("plant");
  assert.ok(plantTokens.includes("plant"));
});

test("scoreEntry does not match 'car' to a motorcycle or ID card", () => {
  const motorcycleEntry = {
    id: "moto-1",
    type: "image",
    label: "",
    ocr: "TN 59 AX 2332",
    tags: ["#motorcycle", "#vehicle", "#licenseplate", "#photo"],
  };
  const carEntry = {
    id: "car-1",
    type: "image",
    label: "",
    ocr: "KA 01 AB 1234",
    tags: ["#car", "#vehicle", "#licenseplate", "#photo"],
  };
  const idCardEntry = {
    id: "id-1",
    type: "image",
    label: "PAN card",
    ocr: "Permanent Account Number card",
    tags: ["#idcard", "#document", "#photo"],
  };

  const carTokens = normalizeQuery("car");
  assert.equal(scoreEntry(motorcycleEntry, carTokens), 0, "Searching 'car' must NOT match a #motorcycle image");
  assert.equal(scoreEntry(idCardEntry, carTokens), 0, "Searching 'car' must NOT match 'card' via substring");
  assert.ok(scoreEntry(carEntry, carTokens) > 0, "Searching 'car' MUST match a #car image");

  const bikeTokens = normalizeQuery("bike");
  assert.ok(scoreEntry(motorcycleEntry, bikeTokens) > 0, "Searching 'bike' MUST match a #motorcycle image");
  assert.equal(scoreEntry(carEntry, bikeTokens), 0, "Searching 'bike' must NOT match a #car image");

  const vehicleTokens = normalizeQuery("vehicle");
  assert.ok(scoreEntry(motorcycleEntry, vehicleTokens) > 0, "Searching 'vehicle' MUST match a #motorcycle image");
  assert.ok(scoreEntry(carEntry, vehicleTokens) > 0, "Searching 'vehicle' MUST match a #car image");
});

test("scoreEntry matches spaced phrases accurately across text, OCR, and compound words", () => {
  const powerbankNote = {
    id: "note-pb",
    type: "text",
    content: "Anker Powerbank 10000mAh in bag",
    tags: ["#electronics", "#tech"],
  };
  const billNote = {
    id: "note-bill",
    type: "text",
    content: "Electricity bill ₹1200 due Friday",
    tags: ["#bill"],
  };
  const logoImg = {
    id: "img-dci",
    type: "image",
    label: "",
    ocr: "dci Dot Com Infoway",
    tags: ["#tech", "#company", "#brand", "#logo", "#photo"],
  };
  const plateCompactImg = {
    id: "img-plate-compact",
    type: "image",
    label: "",
    ocr: "TN59 AX2332",
    tags: ["#motorcycle", "#vehicle", "#licenseplate", "#photo"],
  };

  assert.ok(
    scoreEntry(powerbankNote, normalizeQuery("power bank"), "power bank") > 0,
    "Spaced 'power bank' should match 'Powerbank'"
  );
  assert.ok(
    scoreEntry(billNote, normalizeQuery("electricity bill"), "electricity bill") > 0,
    "Spaced 'electricity bill' should match despite acoustic bridge expansion"
  );
  assert.ok(
    scoreEntry(logoImg, normalizeQuery("dot com infoway"), "dot com infoway") > 0,
    "Spaced 'dot com infoway' should match OCR"
  );
  assert.ok(
    scoreEntry(plateCompactImg, normalizeQuery("tn 59"), "tn 59") > 0,
    "Spaced 'tn 59' should match compact 'TN59'"
  );
});


