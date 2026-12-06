// Small shared helpers. No DOM access here, so tests can import it in Node.

export const EMOTIONS = ["happy", "surprised", "angry", "sad"];

export const EMOTION_COLORS = {
  happy: "#7DDC46",
  surprised: "#FFC84B",
  angry: "#FF5F46",
  sad: "#5096F5",
  neutral: "#B9B4D9",
};

export const LABEL_TO_KEY = {
  Mutlu: "happy",
  "Şaşkın": "surprised",
  "Kızgın": "angry",
  "Üzgün": "sad",
  Sakin: "neutral",
};

export const ACCENT = "#F25CB4";
export const PLAYER_COLORS = ["#3CB9FF", "#FFA037"];

export const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const easeOutCubic = (t) => 1 - Math.pow(1 - clamp(t), 3);
export const easeInOutCubic = (t) => {
  t = clamp(t);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
};
export const easeOutBack = (t) => {
  const c1 = 1.70158, c3 = c1 + 1;
  t = clamp(t);
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
};

export function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function rgba(hex, alpha) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${alpha})`;
}

export function mixHex(a, b, t) {
  const ca = hexToRgb(a), cb = hexToRgb(b);
  const c = ca.map((v, i) => Math.round(lerp(v, cb[i], clamp(t))));
  return "#" + c.map((v) => v.toString(16).padStart(2, "0")).join("");
}

/** Text template: "Karşımda {n} kişi var" with {n: 3}. */
export function fill(template, vars = {}) {
  return String(template).replace(/\{(\w+)\}/g, (_, key) => (key in vars ? vars[key] : `{${key}}`));
}

/** Turkish-aware upper case (i → İ). */
export function upperTr(text) {
  return String(text).toLocaleUpperCase("tr-TR");
}

export function pct(v) {
  return Math.round(clamp(v) * 100);
}

export function shuffle(list, rand = Math.random) {
  const a = list.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export function starsFor(score) {
  return score >= 0.75 ? 3 : score >= 0.5 ? 2 : score >= 0.25 ? 1 : 0;
}

/** Strongest of the four game emotions for a face (ignores neutral). */
export function topEmotion(emo) {
  let best = "neutral", value = 0;
  for (const key of EMOTIONS) {
    if ((emo[key] || 0) > value) { value = emo[key]; best = key; }
  }
  return { key: value >= 0.3 ? best : "neutral", value };
}
