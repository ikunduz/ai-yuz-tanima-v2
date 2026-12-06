// Heykel: stand perfectly still. Frame score formula kept from the OpenCV version
// (_statue_frame_score in src/main.py): mostly stillness, plus calm face and closed mouth.

import { Game } from "./base.js";
import { esc } from "../ui.js";
import { clamp, mixHex, pct, starsFor } from "../util.js";
import { drawPersonMesh } from "../render/overlays.js";

export function statueFrameScore(face) {
  const motion = face.motion ?? 1;
  const motionScore = clamp(1 - motion / 0.02);
  const calm = clamp(face.emo?.neutral ?? 0);
  const mouth = clamp(1 - (face.mouth ?? 0) / 0.22);
  const tracking = clamp(face.track ?? 0);
  let score = motionScore * 0.7 + calm * 0.16 + mouth * 0.07 + tracking * 0.07;
  if (motion >= 0.03) score *= 0.35;
  else if (motion >= 0.02) score *= 0.55;
  return clamp(score);
}

export class Statue extends Game {
  static id = "statue";
  static category = "solo";

  constructor(app, players) {
    super(app, players);
    this.total = 0;
    this.samples = 0;
    this.live = 0;
    this.shake = 0;
  }

  get seconds() { return this.cfg.seconds ?? 8; }

  enter_active() {
    this.card = this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div><div class="title">${esc(this.t("statue.active"))}</div>
       <div class="bar"><i></i></div><div class="bar thin"><i></i></div>`
    );
    this.elBar = this.card.querySelector(".bar");
    this.elTime = this.card.querySelectorAll(".bar")[1];
    this.elTime.style.setProperty("--c", "rgba(255,255,255,.55)");
    this._lastFaceT = null;
  }

  onActive(frame, now) {
    const face = this.face(0);
    // Score each new camera frame once (render runs faster than the camera).
    if (face && frame.header.t !== this._lastFaceT) {
      this._lastFaceT = frame.header.t;
      const s = statueFrameScore(face);
      this.live = this.live * 0.6 + s * 0.4;
      this.total += s;
      this.samples += 1;
      this.shake = clamp((face.motion ?? 0) / 0.03);
    }
    this.elBar.style.setProperty("--v", this.live.toFixed(3));
    this.elBar.style.setProperty("--c", mixHex("#FF5F46", "#7DDC46", this.live));
    const e = this.elapsed(now);
    this.elTime.style.setProperty("--v", (1 - e / this.seconds).toFixed(3));
    if (Math.floor(e) !== this._sec) {
      this._sec = Math.floor(e);
      this.app.audio.play("tick");
    }
    if (e >= this.seconds) {
      this.app.ui.remove(this.card);
      this.setPhase("result", now);
    }
  }

  enter_result() {
    const score = this.samples ? this.total / this.samples : 0;
    const stars = starsFor(score);
    const message = score >= 0.75 ? "statue.great" : score >= 0.5 ? "statue.ok" : "statue.low";
    this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div>
       <div class="sub">${esc(this.t("statue.result"))}</div>
       <div class="score">%${pct(score)}</div>
       <div class="stars">${[0, 1, 2].map((i) => `<i class="${i < stars ? "on" : ""}">★</i>`).join("")}</div>
       <div class="title">${esc(this.t(message))}</div>`,
      "center result"
    );
    if (score >= 0.6) {
      this.app.fx.confetti(this.app.view.W, this.app.view.H, this.app.view.U);
      this.app.audio.play("fanfare");
    } else {
      this.app.audio.play("success");
    }
  }

  render(ctx) {
    const person = this.person(0);
    if (!person) return;
    if (this.phase === "active") {
      // Calm = stone grey; moving = red tremble.
      const color = mixHex("#FF5F46", "#D9D6E8", this.live);
      ctx.save();
      if (this.shake > 0.2) ctx.translate((Math.random() - 0.5) * 8 * this.shake, 0);
      drawPersonMesh(ctx, this.app, person, color, 0.4 + this.live * 0.6);
      ctx.restore();
    } else {
      drawPersonMesh(ctx, this.app, person, "#D9D6E8", 0.5);
    }
  }
}
