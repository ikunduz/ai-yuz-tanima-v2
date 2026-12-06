// Herkes Gülümsesin: everyone in front of the screen smiles together to fill the energy bar.
// Players are whoever is in view right now; people may join during the game.

import { Game } from "./base.js";
import { esc } from "../ui.js";
import { EMOTION_COLORS, clamp, pct } from "../util.js";
import { drawFaceRing, drawPersonMesh } from "../render/overlays.js";

export class GroupSmile extends Game {
  static id = "groupSmile";
  static category = "group";

  constructor(app, players) {
    super(app, players);
    this.energy = 0;
    this.smiling = 0;
    this.present = 0;
    this.peak = 0;
    this.best = 0;
    this.success = false;
    this.record = false;
    this.smileState = new Map();
  }

  get seconds() { return this.cfg.seconds ?? 20; }
  get threshold() { return this.cfg.smileThreshold ?? 0.5; }

  // Players are dynamic: everyone currently visible.
  resolvePlayers() {}
  allLost(now) {
    const count = this.app.frame?.faces?.length || 0;
    if (count > 0) this._emptySince = null;
    else if (this._emptySince == null) this._emptySince = now;
    return this.phase !== "result" && this._emptySince != null && now - this._emptySince > (this.app.cfg.flow.playerLostSeconds ?? 4);
  }

  enter_active() {
    // One panel at the bottom: title, the big energy bar, how many smile, and a thin time bar.
    this.card = this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div><div class="title">${esc(this.t("groupSmile.active"))}</div>
       <div class="energy"><i></i><b></b></div>
       <div class="bar thin" style="--c:rgba(255,255,255,.55)"><i></i></div>`,
      "wide"
    );
    this.energyEl = this.card.querySelector(".energy");
    this.elTime = this.card.querySelector(".bar");
  }

  onActive(frame, now, dt) {
    const faces = frame?.faces || [];
    this.present = faces.length;
    this.smiling = faces.filter((f) => (f.emo.happy || 0) >= this.threshold).length;
    this.peak = Math.max(this.peak, this.smiling);
    const ratio = this.present ? this.smiling / this.present : 0;
    const fill = this.cfg.fillSeconds ?? 4;
    // All smiling: full speed. Most smiling: slower. Few: the energy slowly leaks away.
    if (ratio >= 0.999) this.energy += dt / fill;
    else if (ratio >= 0.5) this.energy += (dt / fill) * ratio * ratio * 0.7;
    else this.energy -= dt * 0.06;
    this.energy = clamp(this.energy);
    this.best = Math.max(this.best, this.energy);

    for (const f of faces) {
      const was = this.smileState.get(f.id) || false;
      const is = (f.emo.happy || 0) >= this.threshold;
      if (is && !was) {
        const p = this.app.people.get(f.id);
        if (p) this.app.fx.ring(p.x, p.y, EMOTION_COLORS.happy, this.app.view.U, Math.max(p.w, p.h) * 0.9 / this.app.view.U);
        this.app.audio.play("pop");
      }
      this.smileState.set(f.id, is);
    }

    this.energyEl.style.setProperty("--v", this.energy.toFixed(3));
    this.energyEl.querySelector("b").textContent = this.t("groupSmile.progress", { k: this.smiling, n: this.present });
    const e = this.elapsed(now);
    this.elTime.style.setProperty("--v", (1 - e / this.seconds).toFixed(3));
    if (this.energy >= 1 || e >= this.seconds) {
      this.success = this.energy >= 1;
      this.app.ui.remove(this.card);
      this.setPhase("result", now);
    }
  }

  enter_result() {
    const people = Math.max(this.peak, this.smiling);
    if (this.success) {
      this.app.link.send({ cmd: "group", people });
      this.app.onceMessage("group", (msg) => {
        if (msg.record && this.resultCard?.isConnected) {
          const tag = document.createElement("div");
          tag.className = "eyebrow";
          tag.style.marginTop = "1rem";
          tag.textContent = this.t("groupSmile.record");
          this.resultCard.appendChild(tag);
          this.app.audio.play("perfect");
        }
      });
    }
    this.resultCard = this.app.ui.card(
      this.success
        ? `<div class="eyebrow">${esc(this.name())}</div><div class="title huge" style="color:${EMOTION_COLORS.happy}">${esc(this.t("groupSmile.success"))}</div>
           <div class="sub">${esc(this.t("groupSmile.successSub", { n: people }))}</div>`
        : `<div class="eyebrow">${esc(this.name())}</div><div class="title huge">${esc(this.t("groupSmile.fail"))}</div>
           <div class="score">%${pct(this.best)}</div><div class="sub">${esc(this.t("groupSmile.failSub"))}</div>`,
      "center result"
    );
    if (this.success) {
      this.app.fx.confetti(this.app.view.W, this.app.view.H, this.app.view.U, 320);
      this.app.audio.play("fanfare");
    } else {
      this.app.audio.play("fail");
    }
  }

  render(ctx) {
    for (const person of this.app.people.list) {
      if (person.gone) continue;
      // Same raw value as the "k / n" counter, so the rings and the text always agree.
      const happy = person.face?.emo?.happy ?? person.emo.happy ?? 0;
      const smiling = happy >= this.threshold;
      const color = smiling ? EMOTION_COLORS.happy : "#B9B4D9";
      drawPersonMesh(ctx, this.app, person, color, smiling ? 0.9 : 0.35);
      if (this.phase === "active") drawFaceRing(ctx, this.app, person, smiling ? 1 : happy / this.threshold, color);
    }
  }
}
