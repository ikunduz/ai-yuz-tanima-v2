import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { REGISTRY, categoryFor, pickGame, smilersNeeded } from "../js/director.js";
import { statueFrameScore } from "../js/games/statue.js";
import { fill, pct, starsFor } from "../js/util.js";

const config = JSON.parse(readFileSync(new URL("../../config/varsayilan.json", import.meta.url), "utf8"));
const flow = config.flow;
const face = (age = 30, ageState = "locked") => ({ age, ageState });

test("category follows the head count and the age", () => {
  assert.equal(categoryFor([], flow), null);
  assert.equal(categoryFor([face()], flow), "solo");
  assert.equal(categoryFor([face(8)], flow), "kids");
  assert.equal(categoryFor([face(8, "none")], flow), "solo");
  assert.equal(categoryFor([face(null, "none")], flow), "solo");
  assert.equal(categoryFor([face(), face(8)], flow), "duo");
  assert.equal(categoryFor([face(), face(), face()], flow), "group");
  assert.equal(categoryFor([face(), face(), face()], { ...flow, groupMinPeople: 4 }), "duo");
});

test("games rotate inside each category", () => {
  const rotation = { solo: 0 };
  const seen = [];
  for (let i = 0; i < 4; i++) {
    seen.push(pickGame("solo", flow, rotation));
    rotation.solo++;
  }
  assert.deepEqual(seen, [...flow.solo, flow.solo[0]]);
});

test("unknown or removed games are skipped; empty kids list falls back to solo", () => {
  assert.equal(pickGame("solo", { solo: ["nope", "statue"] }, {}), "statue");
  assert.equal(pickGame("kids", { kids: [], solo: ["dance"] }, {}), "dance");
  assert.equal(pickGame("group", { group: [] }, {}), null);
});

test("every game named in the default flow exists", () => {
  for (const cat of ["solo", "kids", "duo", "group"]) {
    for (const id of flow[cat]) assert.ok(REGISTRY[id], `${cat}: ${id}`);
  }
});

test("a big group starts without the one person looking away", () => {
  assert.equal(smilersNeeded("solo", 1, flow), 1);
  assert.equal(smilersNeeded("duo", 2, flow), 2);
  assert.equal(smilersNeeded("group", 3, flow), 3);
  assert.equal(smilersNeeded("group", 4, flow), 3);
  assert.equal(smilersNeeded("group", 6, flow), 5);
  assert.equal(smilersNeeded("group", 6, { ...flow, groupStartShare: 1 }), 6);
});

test("statue score: still and calm is high, moving is cut", () => {
  const still = { motion: 0, emo: { neutral: 1 }, mouth: 0, track: 1 };
  assert.ok(statueFrameScore(still) > 0.99);
  assert.ok(statueFrameScore({ ...still, motion: 0.025 }) <= 0.55 * 0.4 + 1e-9);
  assert.ok(statueFrameScore({ ...still, motion: 0.05 }) <= 0.35 * 0.3 + 1e-9);
  assert.ok(statueFrameScore({}) < 0.05); // no motion data counts as moving
});

test("text helpers", () => {
  assert.equal(fill("Karşımda {n} kişi var", { n: 3 }), "Karşımda 3 kişi var");
  assert.equal(fill("{a} {b}", { a: 1 }), "1 {b}");
  assert.equal(pct(0.555), 56);
  assert.equal(pct(2), 100);
  assert.deepEqual([0.8, 0.6, 0.3, 0.1].map(starsFor), [3, 2, 1, 0]);
});

test("every text key used by the games exists in the defaults", () => {
  const texts = config.texts;
  for (const id of Object.keys(REGISTRY)) {
    assert.ok(texts[`${id}.name`], `${id}.name`);
    assert.ok(texts[`${id}.desc`], `${id}.desc`);
  }
  for (const pose of config.games.dance.poses) assert.ok(texts[`pose.${pose.id}`], `pose.${pose.id}`);
});
