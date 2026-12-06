// Arm-angle features from MediaPipe pose points and a similarity score against a target.
// Pure functions (no DOM), tested with `node --test web/tests`.
//
// Convention, in mirrored screen space (what the visitor sees):
//   arms[0..1] = upper arm, forearm of the arm on the LEFT of the screen
//   arms[2..3] = upper arm, forearm of the arm on the RIGHT of the screen
//   0° = pointing straight out to the side, 90° = up, -90° = down, 180° = across the body.

export const L_SHOULDER = 11, R_SHOULDER = 12, L_ELBOW = 13, R_ELBOW = 14, L_WRIST = 15, R_WRIST = 16, NOSE = 0;

export function wrapDeg(d) {
  let v = ((d + 180) % 360 + 360) % 360 - 180;
  return v === -180 ? 180 : v;
}

function segmentAngle(a, b, outward) {
  const dx = (b[0] - a[0]) * outward;
  const dy = -(b[1] - a[1]);
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

/**
 * pts: 33 points [x, y, visibility] already in screen space (mirrored).
 * Returns { arms: [4 angles], vis: [4 visibilities] } or null if shoulders are not visible.
 */
export function armAngles(pts) {
  if (!pts || pts.length < 17) return null;
  const s1 = pts[L_SHOULDER], s2 = pts[R_SHOULDER];
  if (Math.min(s1[2], s2[2]) < 0.3) return null;
  // Decide sides by screen position, not by landmark name, so it works mirrored or not.
  const firstIsLeft = s1[0] <= s2[0];
  const left = firstIsLeft ? [L_SHOULDER, L_ELBOW, L_WRIST] : [R_SHOULDER, R_ELBOW, R_WRIST];
  const right = firstIsLeft ? [R_SHOULDER, R_ELBOW, R_WRIST] : [L_SHOULDER, L_ELBOW, L_WRIST];
  const arm = (ids, outward) => {
    const [s, e, w] = ids.map((i) => pts[i]);
    return {
      upper: segmentAngle(s, e, outward),
      fore: segmentAngle(e, w, outward),
      vu: Math.min(s[2], e[2]),
      vf: Math.min(e[2], w[2]),
    };
  };
  const l = arm(left, -1);
  const r = arm(right, +1);
  return { arms: [l.upper, l.fore, r.upper, r.fore], vis: [l.vu, l.vf, r.vu, r.vf] };
}

const WEIGHTS = [0.3, 0.2, 0.3, 0.2];

/** 0..1: full credit within `tolerance` degrees, nothing beyond tolerance + falloff. */
export function poseSimilarity(features, target, { tolerance = 20, falloff = 55, minVisibility = 0.35 } = {}) {
  if (!features) return 0;
  let score = 0;
  for (let i = 0; i < 4; i++) {
    if (features.vis[i] < minVisibility) continue;
    const d = Math.abs(wrapDeg(features.arms[i] - target[i]));
    const s = Math.max(0, Math.min(1, 1 - (d - tolerance) / falloff));
    score += WEIGHTS[i] * s;
  }
  return score;
}

export function judge(score) {
  if (score >= 0.85) return { key: "perfect", points: 100 };
  if (score >= 0.7) return { key: "great", points: 70 };
  if (score >= 0.5) return { key: "good", points: 40 };
  return { key: "miss", points: 0 };
}

/** Screen-space joint positions of a stick figure for target arm angles. */
export function figureJoints(arms, cx, shoulderY, unit) {
  const half = unit * 0.9, upper = unit * 1.05, fore = unit * 0.95;
  const toXY = (sx, sy, angle, len, outward) => {
    const a = (angle * Math.PI) / 180;
    return [sx + outward * Math.cos(a) * len, sy - Math.sin(a) * len];
  };
  const ls = [cx - half, shoulderY], rs = [cx + half, shoulderY];
  const le = toXY(ls[0], ls[1], arms[0], upper, -1);
  const lw = toXY(le[0], le[1], arms[1], fore, -1);
  const re = toXY(rs[0], rs[1], arms[2], upper, +1);
  const rw = toXY(re[0], re[1], arms[3], fore, +1);
  return { ls, rs, le, lw, re, rw, head: [cx, shoulderY - unit * 1.15], hipY: shoulderY + unit * 2.3 };
}

/** Blends two arm-angle sets along the shortest way round. */
export function blendArms(a, b, t) {
  return a.map((v, i) => v + wrapDeg(b[i] - v) * t);
}
