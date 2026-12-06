// Shared game lifecycle: (intro) -> countdown -> active -> result -> done.
// Games only implement what is special about them.

import { esc } from "../ui.js";

export class Game {
  static id = "base";
  static category = "solo";

  constructor(app, playerIds) {
    this.app = app;
    this.cfg = app.cfg.games[this.constructor.id] || {};
    this.players = playerIds.map((id, slot) => ({ id, slot, x: null, y: null, lostAt: null }));
    this.phase = "init";
    this.phaseAt = 0;
    this.done = false;
    this.layer = app.ui.layer();
    this._lastCount = null;
  }

  t(key, vars) {
    return this.app.t(key, vars);
  }

  name() {
    return this.t(`${this.constructor.id}.name`);
  }

  get introSeconds() { return 0; }
  get countdownSeconds() { return this.cfg.countdownSeconds ?? 3; }
  get resultSeconds() { return this.cfg.resultSeconds ?? 8; }

  start(now) {
    this.headerCard = this.app.ui.card(
      `<div class="eyebrow">${esc(this.name())}</div><div class="sub">${esc(this.t(`${this.constructor.id}.desc`))}</div>`
    );
    this.setPhase(this.introSeconds > 0 ? "intro" : "countdown", now);
  }

  setPhase(name, now) {
    this.phase = name;
    this.phaseAt = now;
    const hook = this[`enter_${name}`];
    if (hook) hook.call(this, now);
  }

  elapsed(now) {
    return now - this.phaseAt;
  }

  /** Called every animation frame with the latest camera frame. */
  update(frame, now, dt) {
    this.resolvePlayers(frame, now);
    const e = this.elapsed(now);
    if (this.phase === "intro") {
      this.onIntro?.(frame, now, dt);
      if (e >= this.introSeconds) this.setPhase("countdown", now);
    } else if (this.phase === "countdown") {
      const total = this.countdownSeconds;
      const remaining = Math.ceil(total - e);
      if (remaining !== this._lastCount && remaining > 0) {
        this._lastCount = remaining;
        this.app.ui.countdown(String(remaining));
        this.app.audio.play("count");
      }
      if (e >= total) {
        this.app.ui.countdown(this.t("common.go"), true);
        this.app.audio.play("go");
        this.app.ui.remove(this.headerCard);
        this.setPhase("active", now);
      }
    } else if (this.phase === "active") {
      this.onActive(frame, now, dt);
    } else if (this.phase === "result") {
      this.onResult?.(frame, now, dt);
      if (e >= this.resultSeconds) this.finish();
    }
  }

  finish() {
    this.done = true;
  }

  onActive() {}

  render() {}

  destroy() {
    this.app.audio.stopMusic();
    this.app.ui.clear();
    this.layer.remove();
  }

  // ── players ──────────────────────────────────────────
  /** Keeps each player slot attached to a face, even if the tracker gives it a new id. */
  resolvePlayers(frame, now) {
    const faces = frame?.faces || [];
    const byId = new Map(faces.map((f) => [f.id, f]));
    const taken = new Set();
    for (const p of this.players) {
      if (byId.has(p.id)) taken.add(p.id);
    }
    const view = this.app.view;
    for (const p of this.players) {
      let face = byId.get(p.id);
      if (!face && p.x != null) {
        let best = null, bestD = view.W * 0.22;
        for (const f of faces) {
          if (taken.has(f.id)) continue;
          const b = view.box(f.box);
          const d = Math.hypot(b.cx - p.x, b.cy - p.y);
          if (d < bestD) { bestD = d; best = f; }
        }
        if (best) {
          p.id = best.id;
          taken.add(best.id);
          face = best;
        }
      }
      if (face) {
        const b = view.box(face.box);
        p.x = b.cx; p.y = b.cy;
        p.lostAt = null;
      } else if (p.lostAt == null) {
        p.lostAt = now;
      }
    }
  }

  face(slot) {
    const p = this.players[slot];
    return p ? this.app.frame?.faces?.find((f) => f.id === p.id) || null : null;
  }

  person(slot) {
    const p = this.players[slot];
    return p ? this.app.people.get(p.id) : null;
  }

  /** True when every player has been out of view for longer than the limit. */
  allLost(now) {
    if (this.phase === "result" || this.players.length === 0) return false;
    const limit = this.app.cfg.flow.playerLostSeconds ?? 4;
    return this.players.every((p) => p.lostAt != null && now - p.lostAt > limit);
  }
}
