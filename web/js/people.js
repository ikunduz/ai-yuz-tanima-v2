// Smoothed per-face display state, so bubbles glide and fade instead of jumping.

import { EMOTIONS, clamp, lerp, topEmotion } from "./util.js";

export class People {
  constructor() {
    this.map = new Map(); // id -> person
  }

  /** frame faces are in stream pixels; view converts to screen space. */
  update(faces, view, dt) {
    const seen = new Set();
    const k = 1 - Math.pow(0.0008, dt); // ~ exponential smoothing, frame-rate independent
    const ke = 1 - Math.pow(0.02, dt);
    for (const face of faces) {
      seen.add(face.id);
      const b = view.box(face.box);
      let p = this.map.get(face.id);
      if (!p) {
        p = {
          id: face.id,
          x: b.cx, y: b.cy, w: b.w, h: b.h,
          emo: { ...face.emo },
          alpha: 0,
          born: performance.now(),
          gone: false,
          age: null,
          ageState: "none",
          ageShown: null,
        };
        this.map.set(face.id, p);
      }
      p.gone = false;
      p.face = face;
      p.x = lerp(p.x, b.cx, k);
      p.y = lerp(p.y, b.cy, k);
      p.w = lerp(p.w, b.w, k);
      p.h = lerp(p.h, b.h, k);
      for (const key of [...EMOTIONS, "neutral"]) {
        p.emo[key] = lerp(p.emo[key] || 0, face.emo[key] || 0, ke);
      }
      p.top = topEmotion(p.emo);
      p.age = face.age;
      if (face.ageState !== p.ageState) {
        p.ageChangedAt = performance.now();
        p.ageState = face.ageState;
      }
      if (face.age != null) {
        p.ageShown = p.ageShown == null ? face.age : lerp(p.ageShown, face.age, 1 - Math.pow(0.001, dt));
      }
      p.alpha = clamp(p.alpha + dt * 3.5);
    }
    for (const [id, p] of this.map) {
      if (!seen.has(id)) {
        p.gone = true;
        p.alpha -= dt * 3;
        if (p.alpha <= 0) this.map.delete(id);
      }
    }
  }

  get list() {
    return [...this.map.values()];
  }

  get(id) {
    return this.map.get(id);
  }
}
