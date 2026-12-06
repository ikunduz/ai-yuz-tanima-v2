// Face overlays used by the mirror and the games: mesh, label bubble, progress ring.

import { drawFaceMesh } from "./mesh.js";
import { EMOTION_COLORS, clamp, easeOutBack, rgba } from "../util.js";

export function emotionColor(person) {
  return EMOTION_COLORS[person?.top?.key || "neutral"];
}

export function drawPersonMesh(ctx, app, person, color, strength = 0.6) {
  if (!person?.face?.points) return;
  drawFaceMesh(ctx, app.view, person.face.points, color, { alpha: person.alpha, strength, U: app.view.U });
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Emotion pill + age line floating above the head. */
export function drawBubble(ctx, app, person, now) {
  const U = app.view.U;
  const t = app.t;
  const s = clamp(person.w / (230 * U), 0.75, 1.35) * U;
  const color = emotionColor(person);
  const label = t(`emo.${person.top.key}`);
  const x = person.x;
  let y = person.y - person.h * 0.62 - 26 * s;
  ctx.save();
  ctx.globalAlpha = person.alpha;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  // emotion pill
  ctx.font = `700 ${30 * s}px Montserrat`;
  const tw = ctx.measureText(label).width;
  const pw = tw + 40 * s, ph = 50 * s;
  roundRect(ctx, x - pw / 2, y - ph / 2, pw, ph, ph / 2);
  ctx.fillStyle = rgba(color, 0.95);
  ctx.shadowColor = rgba(color, 0.6);
  ctx.shadowBlur = 24 * s;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.fillStyle = "#140C33";
  ctx.fillText(label, x, y + 1 * s);

  // age line
  if (app.cfg.display.showAge) {
    y -= ph / 2 + 30 * s;
    if (person.age == null || person.ageState === "none") {
      const dots = ".".repeat(1 + (Math.floor(now * 3) % 3));
      ctx.font = `600 ${22 * s}px Montserrat`;
      ctx.fillStyle = "rgba(255,255,255,.85)";
      ctx.fillText(`${t("mirror.agePending")}${dots}`, x, y);
    } else {
      const since = (performance.now() - (person.ageChangedAt || 0)) / 1000;
      const pop = person.ageState === "locked" && since < 0.6 ? 1 + 0.25 * (1 - easeOutBack(since / 0.6)) : 1;
      const value = Math.round(person.ageShown ?? person.age);
      ctx.font = `700 ${44 * s * pop}px Montserrat`;
      ctx.fillStyle = person.ageState === "locked" ? "#FFFFFF" : "rgba(255,255,255,.82)";
      ctx.shadowColor = "rgba(0,0,0,.55)";
      ctx.shadowBlur = 12 * s;
      const text = `~${value}`;
      const vw = ctx.measureText(text).width;
      ctx.fillText(text, x - 22 * s, y);
      ctx.font = `600 ${22 * s}px Montserrat`;
      ctx.textAlign = "left";
      ctx.fillText(t("mirror.ageUnit"), x - 22 * s + vw / 2 + 8 * s, y + 6 * s);
    }
  }
  ctx.restore();
}

/** Progress ring around a face (smile-to-start, group smile). */
export function drawFaceRing(ctx, app, person, progress, color, { width = 8, glow = true } = {}) {
  const U = app.view.U;
  const r = Math.max(person.w, person.h) * 0.62;
  ctx.save();
  ctx.globalAlpha = person.alpha;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.arc(person.x, person.y, r, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255,255,255,.18)";
  ctx.lineWidth = width * U;
  ctx.stroke();
  if (progress > 0) {
    ctx.beginPath();
    ctx.arc(person.x, person.y, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * clamp(progress));
    ctx.strokeStyle = color;
    if (glow) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 20 * U;
    }
    ctx.lineWidth = width * U;
    ctx.stroke();
  }
  ctx.restore();
}

/** Small tag under a face (player number in duels). */
export function drawTag(ctx, app, person, text, color) {
  const U = app.view.U;
  const s = clamp(person.w / (230 * U), 0.75, 1.3) * U;
  const y = person.y + person.h * 0.62 + 34 * s;
  ctx.save();
  ctx.globalAlpha = person.alpha;
  ctx.font = `700 ${24 * s}px Montserrat`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const w = ctx.measureText(text).width + 34 * s, hgt = 42 * s;
  roundRect(ctx, person.x - w / 2, y - hgt / 2, w, hgt, hgt / 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.fillStyle = "#140C33";
  ctx.fillText(text, person.x, y + 1 * s);
  ctx.restore();
}
