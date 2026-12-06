// node --test web/tests
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { armAngles, blendArms, figureJoints, judge, poseSimilarity, wrapDeg } from "../js/pose.js";

const config = JSON.parse(readFileSync(new URL("../../config/varsayilan.json", import.meta.url), "utf8"));
const POSES = config.games.dance.poses;

/** 33 MediaPipe-like points for a body holding the given arm angles. */
function bodyFor(arms, { swapSides = false, visibility = 1 } = {}) {
  const j = figureJoints(arms, 640, 300, 100);
  const pts = Array.from({ length: 33 }, () => [0, 0, visibility]);
  const left = [j.ls, j.le, j.lw];
  const right = [j.rs, j.re, j.rw];
  const [a, b] = swapSides ? [right, left] : [left, right];
  [pts[11], pts[13], pts[15]] = a.map(([x, y]) => [x, y, visibility]);
  [pts[12], pts[14], pts[16]] = b.map(([x, y]) => [x, y, visibility]);
  return pts;
}

test("wrapDeg keeps angles in (-180, 180]", () => {
  assert.equal(wrapDeg(190), -170);
  assert.equal(wrapDeg(-180), 180);
  assert.equal(wrapDeg(540), 180);
  assert.equal(wrapDeg(-30), -30);
});

test("every configured pose is recognised from its own stick figure", () => {
  for (const pose of POSES) {
    const features = armAngles(bodyFor(pose.arms));
    assert.ok(features, pose.id);
    features.arms.forEach((angle, i) => assert.ok(Math.abs(wrapDeg(angle - pose.arms[i])) < 0.01, `${pose.id} arm ${i}`));
    assert.ok(poseSimilarity(features, pose.arms) > 0.99, pose.id);
    assert.equal(judge(poseSimilarity(features, pose.arms)).key, "perfect", pose.id);
  }
});

test("sides follow the screen, not the landmark names", () => {
  const pose = POSES.find((p) => p.id === "disco");
  const normal = armAngles(bodyFor(pose.arms));
  const swapped = armAngles(bodyFor(pose.arms, { swapSides: true }));
  assert.deepEqual(swapped.arms.map((a) => Math.round(a)), normal.arms.map((a) => Math.round(a)));
});

test("no two configured poses are mistaken for each other as perfect", () => {
  for (const a of POSES) {
    const features = armAngles(bodyFor(a.arms));
    for (const b of POSES) {
      if (a.id === b.id || a.arms.join() === b.arms.join()) continue;
      assert.ok(poseSimilarity(features, b.arms) < 0.85, `${a.id} vs ${b.id}`);
    }
  }
});

test("similarity: full credit within tolerance, linear falloff after", () => {
  const target = [0, 0, 0, 0];
  const at = (deg) => poseSimilarity({ arms: [deg, deg, deg, deg], vis: [1, 1, 1, 1] }, target);
  assert.equal(at(15), 1);
  assert.ok(Math.abs(at(30) - (1 - 10 / 55)) < 1e-9);
  assert.equal(at(90), 0);
});

test("hidden forearms only give upper-arm credit", () => {
  const score = poseSimilarity({ arms: [0, 0, 0, 0], vis: [1, 0.1, 1, 0.1] }, [0, 0, 0, 0]);
  assert.ok(Math.abs(score - 0.6) < 1e-9);
});

test("no shoulders, no features", () => {
  assert.equal(armAngles(bodyFor([0, 0, 0, 0], { visibility: 0.1 })), null);
  assert.equal(armAngles(null), null);
  assert.equal(poseSimilarity(null, [0, 0, 0, 0]), 0);
});

test("judge thresholds", () => {
  assert.equal(judge(0.9).key, "perfect");
  assert.equal(judge(0.75).key, "great");
  assert.equal(judge(0.55).key, "good");
  assert.equal(judge(0.2).key, "miss");
  assert.equal(judge(0.2).points, 0);
});

test("blendArms turns the short way round", () => {
  assert.equal(blendArms([170], [-170], 0.5)[0], 180);
  assert.deepEqual(blendArms([0, 90], [90, 0], 1), [90, 0]);
});
