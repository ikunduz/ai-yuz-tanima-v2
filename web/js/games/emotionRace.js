// Duygu Yarışı (solo) and Sevimli Hayvanlar (kids): show four emotions in turn.
// Rules kept from the OpenCV version: each task lasts taskSeconds, the best value
// reached for the target emotion is the task score, the result is the average.

import { Game } from "./base.js";
import { esc } from "../ui.js";
import { EMOTION_COLORS, pct, starsFor } from "../util.js";
import { drawPersonMesh } from "../render/overlays.js";

export class EmotionRace extends Game {
  static id = "emotionRace";
  static category = "solo";

  constructor(app, players) {
    super(app, players);
    this.tasks = (this.cfg.tasks || ["happy", "surprised", "angry", "sad"]).map((t) =>
      typeof t === "string" ? { emotion: t } : t
    );
    this.scores = this.tasks.map(() => 0);
    this.taskIndex = -1;
    this.live = 0;
    this.sparkled = false;
  }

  get taskSeconds() { return this.cfg.taskSeconds ?? 5; }

  taskLabel(task) {
    return this.t(`emotionRace.task.${task.emotion}`);
  }

  taskVisual() {
    return "";
  }

  enter_active(now) {
    this.card = this.app.ui.card(
      `<div class="eyebrow"></div>${this.taskVisual()}<div class="title"></div>
       <div class="bar"><i></i><em></em></div><div class="bar thin"><i></i></div>`
    );
    this.elEyebrow = this.card.querySelector(".eyebrow");
    this.elTitle = this.card.querySelector(".title");
    this.elBar = this.card.querySelector(".bar");
    this.elTime = this.card.querySelectorAll(".bar")[1];
    this.elImg = this.card.querySelector("img");
  }

  showTask(index) {
    const task = this.tasks[index];
    const color = EMOTION_COLORS[task.emotion];
    this.elEyebrow.textContent = `${this.name()} · ${index + 1}/${this.tasks.length}`;
    this.elTitle.textContent = this.taskLabel(task);
    this.elTitle.style.color = color;
    this.elBar.style.setProperty("--c", color);
    this.elTime.style.setProperty("--c", "rgba(255,255,255,.55)");
    if (this.elImg && task.image) this.elImg.src = task.image;
    this.card.animate([{ transform: "translateX(-50%) scale(.94)" }, { transform: "translateX(-50%) scale(1)" }], {
      duration: 380, easing: "cubic-bezier(.2,1.4,.4,1)",
    });
    this.sparkled = false;
    this.app.audio.play("whoosh");
  }

  endTask(index) {
    const person = this.person(0);
    const score = this.scores[index];
    if (person) {
      this.app.ui.pop(`%${pct(score)}`, person.x, person.y - person.h * 0.8, {
        color: EMOTION_COLORS[this.tasks[index].emotion],
      });
    }
    this.app.audio.play(score >= 0.5 ? "pop" : "tick");
  }

  onActive(frame, now) {
    const e = this.elapsed(now);
    const index = Math.min(Math.floor(e / this.taskSeconds), this.tasks.length - 1);
    if (index !== this.taskIndex) {
      if (this.taskIndex >= 0) this.endTask(this.taskIndex);
      this.taskIndex = index;
      this.showTask(index);
    }
    const task = this.tasks[index];
    const face = this.face(0);
    this.live = face ? face.emo[task.emotion] || 0 : 0;
    this.scores[index] = Math.max(this.scores[index], this.live);
    this.elBar.style.setProperty("--v", this.live.toFixed(3));
    this.elBar.style.setProperty("--best", this.scores[index].toFixed(3));
    const taskElapsed = e - index * this.taskSeconds;
    this.elTime.style.setProperty("--v", (1 - taskElapsed / this.taskSeconds).toFixed(3));

    const person = this.person(0);
    if (person && this.live > 0.7 && !this.sparkled) {
      this.sparkled = true;
      this.app.fx.burst(person.x, person.y, EMOTION_COLORS[task.emotion], 30, this.app.view.U);
      this.app.audio.play("sparkle");
    }
    if (e >= this.tasks.length * this.taskSeconds) {
      this.endTask(index);
      this.app.ui.remove(this.card);
      this.setPhase("result", now);
    }
  }

  enter_result() {
    const best = this.scores.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
    const average = this.scores.reduce((a, b) => a + b, 0) / this.scores.length;
    const bestTask = this.tasks[best];
    const stars = starsFor(average);
    const bars = this.tasks
      .map((task, i) => {
        const color = EMOTION_COLORS[task.emotion];
        return `<div>${esc(this.t(`emo.${task.emotion}`))} %${pct(this.scores[i])}
          <div class="bar thin" style="--c:${color};--v:${this.scores[i].toFixed(3)}"><i></i></div></div>`;
      })
      .join("");
    this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div>
       <div class="sub">${esc(this.t(this.bestKey()))}</div>
       ${this.resultVisual(bestTask)}
       <div class="${this.resultTitleClass()}" style="color:${EMOTION_COLORS[bestTask.emotion]}">${esc(this.resultLabel(bestTask))}</div>
       <div class="score">%${pct(this.scores[best])}</div>
       <div class="stars">${[0, 1, 2].map((i) => `<i class="${i < stars ? "on" : ""}">★</i>`).join("")}</div>
       <div class="mini-bars">${bars}</div>
       <div class="sub">${esc(this.t("emotionRace.average"))}: <b>%${pct(average)}</b></div>`,
      "center result"
    );
    if (average >= 0.45) {
      this.app.fx.confetti(this.app.view.W, this.app.view.H, this.app.view.U);
      this.app.audio.play("fanfare");
    } else {
      this.app.audio.play("success");
    }
  }

  bestKey() { return "emotionRace.best"; }
  resultLabel(task) { return this.t(`emo.${task.emotion}`); }
  resultVisual() { return ""; }
  resultTitleClass() { return "title huge"; }

  render(ctx) {
    const person = this.person(0);
    if (!person) return;
    if (this.phase === "active") {
      const task = this.tasks[Math.max(this.taskIndex, 0)];
      drawPersonMesh(ctx, this.app, person, EMOTION_COLORS[task.emotion], 0.3 + this.live * 0.7);
    } else {
      drawPersonMesh(ctx, this.app, person, "#FFFFFF", 0.4);
    }
  }
}

export class Animals extends EmotionRace {
  static id = "animals";
  static category = "kids";

  taskLabel(task) {
    return this.t(`animals.task.${task.emotion}`);
  }

  taskVisual() {
    return `<div class="row"><img class="animal bounce" alt=""></div>`;
  }

  bestKey() { return "animals.best"; }
  resultLabel(task) { return this.t(`animals.task.${task.emotion}`); }
  // Animal names are two words and sit under a picture: smaller, on one line, so the card fits.
  resultTitleClass() { return "title big"; }
  resultVisual(task) {
    return task.image ? `<div class="row"><img class="animal bounce" src="${esc(task.image)}" alt=""></div>` : "";
  }
}
