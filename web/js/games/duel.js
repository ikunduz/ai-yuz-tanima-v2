// Duygu Düellosu: two players, four emotions, the better one wins each round.
// Rules kept from src/duo_challenge.py (per-task max, winner by rounds won).

import { Game } from "./base.js";
import { esc } from "../ui.js";
import { EMOTION_COLORS, PLAYER_COLORS, pct } from "../util.js";
import { drawPersonMesh, drawTag } from "../render/overlays.js";

export class Duel extends Game {
  static id = "duel";
  static category = "duo";

  constructor(app, players) {
    super(app, players);
    this.tasks = this.cfg.tasks || ["happy", "surprised", "angry", "sad"];
    this.s = [this.tasks.map(() => 0), this.tasks.map(() => 0)];
    this.live = [0, 0];
    this.taskIndex = -1;
  }

  get introSeconds() { return this.cfg.introSeconds ?? 5; }
  get taskSeconds() { return this.cfg.taskSeconds ?? 5; }

  playerName(i) {
    return this.t("common.player", { n: i + 1 });
  }

  enter_intro() {
    const panel = (i) => {
      const person = this.person(i);
      const age = person?.age != null ? `~${Math.round(person.age)} ${esc(this.t("mirror.ageUnit"))}` : "";
      return `<div class="player p${i + 1}"><div class="name">${esc(this.playerName(i))}</div><div class="big">${age}</div></div>`;
    };
    this.app.ui.remove(this.headerCard);
    this.introCard = this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div><div class="title">${esc(this.t("common.readyMany"))}</div>
       <div class="players">${panel(0)}<div class="sub" style="align-self:center">${esc(this.t("duel.vs"))}</div>${panel(1)}</div>
       <div class="sub">${esc(this.t("duel.desc"))}</div>`,
      "center"
    );
    this.app.audio.play("invite");
  }

  enter_countdown() {
    if (this.introCard) this.app.ui.remove(this.introCard);
  }

  enter_active() {
    this.card = this.app.ui.card(
      `<div class="eyebrow"></div><div class="title"></div>
       <div class="players">
         <div class="player p1"><div class="name">${esc(this.playerName(0))}</div><div class="bar" style="--c:${PLAYER_COLORS[0]}"><i></i></div></div>
         <div class="player p2"><div class="name">${esc(this.playerName(1))}</div><div class="bar" style="--c:${PLAYER_COLORS[1]}"><i></i></div></div>
       </div><div class="bar thin" style="--c:rgba(255,255,255,.55)"><i></i></div>`
    );
    this.elEyebrow = this.card.querySelector(".eyebrow");
    this.elTitle = this.card.querySelector(".title");
    this.elBars = this.card.querySelectorAll(".player .bar");
    this.elTime = this.card.querySelector(".bar.thin");
  }

  endTask(index) {
    const a = this.s[0][index], b = this.s[1][index];
    if (Math.abs(a - b) < 1e-6) return;
    const winner = a > b ? 0 : 1;
    const person = this.person(winner);
    if (person) {
      this.app.ui.pop(this.t("duel.roundWin", { p: this.playerName(winner) }), person.x, person.y - person.h * 0.85, {
        color: PLAYER_COLORS[winner], cls: "small",
      });
      this.app.fx.burst(person.x, person.y, PLAYER_COLORS[winner], 26, this.app.view.U);
    }
    this.app.audio.play("pop");
  }

  onActive(frame, now) {
    const e = this.elapsed(now);
    const index = Math.min(Math.floor(e / this.taskSeconds), this.tasks.length - 1);
    if (index !== this.taskIndex) {
      if (this.taskIndex >= 0) this.endTask(this.taskIndex);
      this.taskIndex = index;
      const key = this.tasks[index];
      this.elEyebrow.textContent = `${this.name()} · ${index + 1}/${this.tasks.length}`;
      this.elTitle.textContent = this.t(`emotionRace.task.${key}`);
      this.elTitle.style.color = EMOTION_COLORS[key];
      this.app.audio.play("whoosh");
    }
    const key = this.tasks[index];
    for (let i = 0; i < 2; i++) {
      const face = this.face(i);
      this.live[i] = face ? face.emo[key] || 0 : 0;
      this.s[i][index] = Math.max(this.s[i][index], this.live[i]);
      this.elBars[i].style.setProperty("--v", this.live[i].toFixed(3));
    }
    this.elTime.style.setProperty("--v", (1 - (e - index * this.taskSeconds) / this.taskSeconds).toFixed(3));
    if (e >= this.tasks.length * this.taskSeconds) {
      this.endTask(index);
      this.app.ui.remove(this.card);
      this.setPhase("result", now);
    }
  }

  winner() {
    let w1 = 0, w2 = 0;
    this.tasks.forEach((_, i) => {
      if (this.s[0][i] > this.s[1][i]) w1++;
      else if (this.s[1][i] > this.s[0][i]) w2++;
    });
    return { w1, w2, winner: w1 > w2 ? 0 : w2 > w1 ? 1 : -1 };
  }

  enter_result() {
    const { w1, w2, winner } = this.winner();
    const avg = (i) => this.s[i].reduce((a, b) => a + b, 0) / this.tasks.length;
    const panel = (i, wins) =>
      `<div class="player p${i + 1} ${winner === i ? "win" : ""}"><div class="name">${esc(this.playerName(i))}</div>
       <div class="big">${wins}</div><div class="sub">%${pct(avg(i))}</div></div>`;
    const title = winner === -1 ? this.t("duel.draw") : `${this.t("duel.winner")}: ${this.playerName(winner)}`;
    this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div>
       <div class="title" style="color:${winner === -1 ? "#fff" : PLAYER_COLORS[winner]}">${esc(title)}</div>
       <div class="players">${panel(0, w1)}${panel(1, w2)}</div>`,
      "center result"
    );
    this.app.fx.confetti(this.app.view.W, this.app.view.H, this.app.view.U);
    this.app.audio.play("fanfare");
  }

  render(ctx) {
    for (let i = 0; i < 2; i++) {
      const person = this.person(i);
      if (!person) continue;
      const strength = this.phase === "active" ? 0.3 + this.live[i] * 0.7 : 0.5;
      drawPersonMesh(ctx, this.app, person, PLAYER_COLORS[i], strength);
      drawTag(ctx, this.app, person, this.playerName(i), PLAYER_COLORS[i]);
    }
  }
}
