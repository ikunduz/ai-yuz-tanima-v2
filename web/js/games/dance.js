// Dans Taklidi / Dans Düellosu: copy the dancer's arm poses on the beat.
// Body pose comes from the server only while this game runs (it asks every 1.5 s).

import { Game } from "./base.js";
import { esc } from "../ui.js";
import { ACCENT, EMOTION_COLORS, PLAYER_COLORS, clamp, easeInOutCubic, pct, rgba, shuffle, starsFor } from "../util.js";
import { armAngles, blendArms, figureJoints, judge, poseSimilarity, NOSE, wrapDeg } from "../pose.js";
import { drawPersonMesh } from "../render/overlays.js";

const JUDGE_COLORS = { perfect: EMOTION_COLORS.happy, great: EMOTION_COLORS.surprised, good: "#FFFFFF", miss: "#B9B4D9" };
const REST = [-80, -80, -80, -80];

export class Dance extends Game {
  static id = "dance";
  static category = "solo";

  constructor(app, players) {
    super(app, players);
    this.cfg = { ...(app.cfg.games.dance || {}), ...(app.cfg.games[this.constructor.id] || {}) };
    const poses = this.cfg.poses || [];
    const count = this.cfg.poseCount ?? 10;
    this.sequence = [];
    while (this.sequence.length < count && poses.length) {
      for (const p of shuffle(poses)) {
        if (this.sequence.length >= count) break;
        if (this.sequence.length && this.sequence[this.sequence.length - 1].id === p.id) continue;
        this.sequence.push(p);
      }
    }
    this.stats = this.players.map(() => ({ points: 0, combo: 0, maxCombo: 0, sum: 0, best: 0, live: 0, segs: [0, 0, 0, 0] }));
    this.poseIndex = -1;
    this.beatIndex = -1;
    this.bodies = [];
    this.noBodySince = null;
    this._lastPoseRequest = 0;
  }

  get beatsPerPose() { return this.cfg.beatsPerPose ?? 4; }

  update(frame, now, dt) {
    if (now - this._lastPoseRequest > 1.5 && this.phase !== "result") {
      this._lastPoseRequest = now;
      this.app.link.send({ cmd: "pose", seconds: 4 });
    }
    super.update(frame, now, dt);
  }

  enter_active() {
    this.music = this.app.audio.startMusic(this.cfg.bpm ?? 112);
    this.huds = this.players.map((_, i) => {
      const el = document.createElement("div");
      el.className = "dance-hud";
      const solo = this.players.length === 1;
      el.style.left = solo ? "auto" : i === 0 ? "3rem" : "auto";
      el.style.right = solo || i === 1 ? "3rem" : "auto";
      el.innerHTML = `${solo ? "" : `<div class="who" style="color:${PLAYER_COLORS[i]}">${esc(this.t("common.player", { n: i + 1 }))}</div>`}
        <div class="pts">0</div><div class="combo"></div>`;
      this.layer.appendChild(el);
      return el;
    });
    this.nameEl = document.createElement("div");
    this.nameEl.className = "dance-name";
    this.layer.appendChild(this.nameEl);
  }

  figureAnchor() {
    const { W, H, U } = this.app.view;
    const solo = this.players.length === 1;
    const x = solo ? W * 0.83 : W * 0.5;
    return { x, shoulderY: H * 0.34, unit: (solo ? 95 : 85) * U };
  }

  /** Body poses in screen space, matched to player slots by nearest face. */
  matchBodies(frame) {
    const raw = frame?.header?.pose;
    if (!raw) return this.players.map(() => null);
    const view = this.app.view;
    const bodies = raw.map((pts) => pts.map(([x, y, v]) => [view.sx(x), view.sy(y), v]));
    const used = new Set();
    return this.players.map((p, slot) => {
      const person = this.person(slot);
      const px = person ? person.x : slot === 0 ? view.W * 0.33 : view.W * 0.66;
      let best = -1, bestD = Infinity;
      bodies.forEach((b, i) => {
        if (used.has(i)) return;
        const d = Math.abs(b[NOSE][0] - px);
        if (d < bestD) { bestD = d; best = i; }
      });
      if (best < 0) return null;
      used.add(best);
      return bodies[best];
    });
  }

  judgeWindow() {
    const verdicts = this.stats.map((st, slot) => {
      const verdict = judge(st.best);
      st.sum += st.best;
      if (verdict.key === "miss") st.combo = 0;
      else {
        st.combo += 1;
        st.maxCombo = Math.max(st.maxCombo, st.combo);
      }
      st.points += Math.round(verdict.points * (1 + Math.min(st.combo, 10) * 0.1));
      const hud = this.huds[slot];
      hud.querySelector(".pts").textContent = String(st.points);
      hud.querySelector(".combo").textContent = st.combo >= 2 ? this.t("dance.combo", { n: st.combo }) : "";
      const person = this.person(slot);
      const x = person ? person.x : this.app.view.W * (slot === 0 ? 0.3 : 0.7);
      const y = person ? person.y - person.h * 0.9 : this.app.view.H * 0.3;
      this.app.ui.pop(this.t(`dance.${verdict.key}`), x, y, { color: JUDGE_COLORS[verdict.key] });
      if (verdict.key === "perfect" && person) this.app.fx.burst(person.x, person.y + person.h, JUDGE_COLORS.perfect, 34, this.app.view.U);
      st.best = 0;
      return verdict.key;
    });
    const sound = verdicts.includes("perfect") ? "perfect" : verdicts.some((v) => v !== "miss") ? "good" : "miss";
    this.app.audio.play(sound);
  }

  onActive(frame, now) {
    const clock = this.music.clock() - this.music.start;
    const beatF = Math.max(0, clock / this.music.beat);
    const poseIndex = Math.floor(beatF / this.beatsPerPose);
    if (poseIndex !== this.poseIndex) {
      if (this.poseIndex >= 0) this.judgeWindow();
      this.poseIndex = poseIndex;
      if (poseIndex >= this.sequence.length) {
        this.setPhase("result", now);
        return;
      }
      const pose = this.sequence[poseIndex];
      this.nameEl.textContent = this.t(`pose.${pose.id}`);
      this.app.link.send({ cmd: "simPose", arms: pose.arms });
    }
    this.beatF = beatF;
    const target = this.sequence[poseIndex].arms;
    const inWindow = beatF - poseIndex * this.beatsPerPose;
    this.bodies = this.matchBodies(frame);
    this.bodies.forEach((body, slot) => {
      const st = this.stats[slot];
      const features = body ? armAngles(body) : null;
      st.features = features;
      st.live = poseSimilarity(features, target);
      st.segs = features
        ? features.arms.map((a, i) => (features.vis[i] < 0.35 ? 0 : clamp(1 - (Math.abs(wrapDeg(a - target[i])) - 20) / 55)))
        : [0, 0, 0, 0];
      // Only the second half of each window counts, after the dancer has reached the pose.
      if (inWindow >= this.beatsPerPose / 2) st.best = Math.max(st.best, st.live);
    });
    const anyBody = this.bodies.some(Boolean);
    if (!anyBody) {
      if (this.noBodySince == null) this.noBodySince = now;
      if (now - this.noBodySince > 2 && !this.hintEl) {
        this.hintEl = document.createElement("div");
        this.hintEl.className = "hint";
        this.hintEl.textContent = this.t("dance.noBody");
        this.layer.appendChild(this.hintEl);
      }
    } else {
      this.noBodySince = null;
      if (this.hintEl) { this.hintEl.remove(); this.hintEl = null; }
    }
    const a = this.figureAnchor();
    this.nameEl.style.left = `${a.x}px`;
    this.nameEl.style.top = `${a.shoulderY + a.unit * 4.05}px`;
  }

  enter_result() {
    this.app.audio.stopMusic();
    this.huds?.forEach((el) => el.remove());
    this.nameEl?.remove();
    this.hintEl?.remove();
    const n = Math.max(this.sequence.length, 1);
    const pctOf = (st) => st.sum / n;
    if (this.players.length === 1) {
      const st = this.stats[0];
      const stars = starsFor(pctOf(st));
      this.app.ui.card(
        `<div class="eyebrow">${esc(this.name())}</div><div class="sub">${esc(this.t("dance.result"))}</div>
         <div class="score">${st.points}</div>
         <div class="stars">${[0, 1, 2].map((i) => `<i class="${i < stars ? "on" : ""}">★</i>`).join("")}</div>
         <div class="sub">%${pct(pctOf(st))} · ${esc(this.t("dance.combo", { n: st.maxCombo }))}</div>`,
        "center result"
      );
    } else {
      const [a, b] = this.stats;
      const winner = a.points > b.points ? 0 : b.points > a.points ? 1 : -1;
      const panel = (i) => `<div class="player p${i + 1} ${winner === i ? "win" : ""}"><div class="name">${esc(this.t("common.player", { n: i + 1 }))}</div>
        <div class="big">${this.stats[i].points}</div><div class="sub">%${pct(pctOf(this.stats[i]))}</div></div>`;
      const title = winner === -1 ? this.t("duel.draw") : `${this.t("duel.winner")}: ${this.t("common.player", { n: winner + 1 })}`;
      this.app.ui.card(
        `<div class="eyebrow">${esc(this.name())}</div>
         <div class="title" style="color:${winner === -1 ? "#fff" : PLAYER_COLORS[winner]}">${esc(title)}</div>
         <div class="players">${panel(0)}${panel(1)}</div>`,
        "center result"
      );
    }
    this.app.fx.confetti(this.app.view.W, this.app.view.H, this.app.view.U);
    this.app.audio.play("fanfare");
  }

  // ── drawing ─────────────────────────────────────────
  drawBody(ctx, body, segs, color) {
    const U = this.app.view.U;
    const pairs = [[11, 13, 0], [13, 15, 1], [12, 14, 2], [14, 16, 3]];
    // Segment index depends on which shoulder is on the screen's left.
    const leftFirst = body[11][0] <= body[12][0];
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = rgba("#FFFFFF", 0.35);
    ctx.lineWidth = 6 * U;
    ctx.beginPath();
    ctx.moveTo(body[11][0], body[11][1]);
    ctx.lineTo(body[12][0], body[12][1]);
    ctx.stroke();
    for (const [a, b, i] of pairs) {
      if (Math.min(body[a][2], body[b][2]) < 0.35) continue;
      const segIndex = leftFirst ? i : (i + 2) % 4;
      const match = segs[segIndex] || 0;
      const c = match > 0.75 ? EMOTION_COLORS.happy : match > 0.4 ? EMOTION_COLORS.surprised : color;
      ctx.strokeStyle = rgba(c, 0.25);
      ctx.lineWidth = 22 * U;
      ctx.beginPath(); ctx.moveTo(body[a][0], body[a][1]); ctx.lineTo(body[b][0], body[b][1]); ctx.stroke();
      ctx.strokeStyle = c;
      ctx.lineWidth = 8 * U;
      ctx.stroke();
    }
    for (const i of [11, 12, 13, 14, 15, 16]) {
      if (body[i][2] < 0.35) continue;
      ctx.fillStyle = "#FFFFFF";
      ctx.beginPath(); ctx.arc(body[i][0], body[i][1], 6 * U, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  drawFigure(ctx, arms, anchor, color, alpha, pulse = 0) {
    const U = this.app.view.U;
    const j = figureJoints(arms, anchor.x, anchor.shoulderY, anchor.unit);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const stroke = (width, style) => {
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(j.lw[0], j.lw[1]); ctx.lineTo(j.le[0], j.le[1]); ctx.lineTo(j.ls[0], j.ls[1]);
      ctx.lineTo(j.rs[0], j.rs[1]); ctx.lineTo(j.re[0], j.re[1]); ctx.lineTo(j.rw[0], j.rw[1]);
      ctx.moveTo(anchor.x, anchor.shoulderY); ctx.lineTo(anchor.x, j.hipY);
      ctx.moveTo(anchor.x, j.hipY); ctx.lineTo(anchor.x - anchor.unit * 0.5, j.hipY + anchor.unit * 1.6);
      ctx.moveTo(anchor.x, j.hipY); ctx.lineTo(anchor.x + anchor.unit * 0.5, j.hipY + anchor.unit * 1.6);
      ctx.stroke();
    };
    stroke(anchor.unit * 0.42, rgba(color, 0.18));
    stroke(anchor.unit * 0.16, color);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(j.head[0], j.head[1], anchor.unit * (0.42 + 0.05 * pulse), 0, Math.PI * 2);
    ctx.fill();
    if (pulse > 0) {
      ctx.strokeStyle = rgba(color, 0.5 * pulse);
      ctx.lineWidth = 4 * U;
      ctx.beginPath();
      ctx.arc(j.head[0], j.head[1], anchor.unit * (0.6 + 0.5 * (1 - pulse)), 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  render(ctx) {
    const anchor = this.figureAnchor();
    this.players.forEach((_, slot) => {
      const person = this.person(slot);
      if (person) drawPersonMesh(ctx, this.app, person, this.players.length === 1 ? "#FFFFFF" : PLAYER_COLORS[slot], 0.3);
    });
    if (this.phase !== "active") {
      this.drawFigure(ctx, this.sequence[0]?.arms || REST, anchor, ACCENT, this.phase === "result" ? 0.25 : 0.7);
      return;
    }
    // player skeletons
    this.bodies.forEach((body, slot) => {
      if (body) this.drawBody(ctx, body, this.stats[slot].segs, this.players.length === 1 ? "#FFFFFF" : PLAYER_COLORS[slot]);
    });
    // dancer
    // poseIndex is -1 on the very first frame after the countdown.
    const index = Math.max(0, Math.min(this.poseIndex, this.sequence.length - 1));
    if (this.beatF == null) this.beatF = 0;
    const inWindow = this.beatF - index * this.beatsPerPose;
    const prev = index > 0 ? this.sequence[index - 1].arms : REST;
    const target = this.sequence[index].arms;
    const arms = blendArms(prev, target, easeInOutCubic(inWindow / 0.75));
    const pulse = 1 - (this.beatF % 1);
    this.drawFigure(ctx, arms, anchor, ACCENT, 1, pulse * pulse);
    // next pose preview
    const next = this.sequence[index + 1];
    if (next) {
      const small = { x: anchor.x, shoulderY: anchor.shoulderY + anchor.unit * 5.6, unit: anchor.unit * 0.32 };
      this.drawFigure(ctx, next.arms, small, "#FFFFFF", 0.45);
    }
    // progress dots
    const { W, H, U } = this.app.view;
    const n = this.sequence.length;
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = i < index ? ACCENT : i === index ? "#FFFFFF" : "rgba(255,255,255,.25)";
      ctx.beginPath();
      ctx.arc(W / 2 + (i - (n - 1) / 2) * 26 * U, H - 34 * U, (i === index ? 7 : 5) * U, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

export class DanceDuel extends Dance {
  static id = "danceDuel";
  static category = "duo";
}
