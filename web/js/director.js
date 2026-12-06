// The exhibit flow: attract -> mirror -> invite -> game -> mirror (cooldown) ...
// The game offered depends on how many people stand in front of the screen.

import { EmotionRace, Animals } from "./games/emotionRace.js";
import { Statue } from "./games/statue.js";
import { Duel } from "./games/duel.js";
import { GroupSmile } from "./games/groupSmile.js";
import { Dance, DanceDuel } from "./games/dance.js";
import { esc } from "./ui.js";
import { EMOTION_COLORS, clamp } from "./util.js";
import { drawBubble, drawFaceRing, drawPersonMesh, emotionColor } from "./render/overlays.js";

export const REGISTRY = {
  emotionRace: EmotionRace,
  animals: Animals,
  statue: Statue,
  duel: Duel,
  groupSmile: GroupSmile,
  dance: Dance,
  danceDuel: DanceDuel,
};

const PRESENT_MS = 600;

/** Pure helper (tested): which kind of game fits this group? */
export function categoryFor(faces, flow) {
  const n = faces.length;
  if (n === 0) return null;
  if (n >= (flow.groupMinPeople ?? 3)) return "group";
  if (n >= 2) return "duo";
  const primary = faces[0];
  const kidsMax = flow.kidsMaxAge ?? 12;
  if (primary.age != null && primary.ageState !== "none" && primary.age <= kidsMax) return "kids";
  return "solo";
}

/** Pure helper (tested): how many full smile rings start the game. In a big group one person
 *  looking away should not block everyone else. */
export function smilersNeeded(category, count, flow) {
  if (category !== "group") return count;
  const minimum = Math.min(count, flow.groupMinPeople ?? 3);
  return Math.max(minimum, Math.ceil(count * (flow.groupStartShare ?? 0.75)));
}

/** Pure helper (tested): next game id for a category, honouring the rotation lists. */
export function pickGame(category, flow, rotation, registry = REGISTRY) {
  const listFor = (cat) => (flow[cat] || []).filter((id) => registry[id]);
  let list = listFor(category);
  if (!list.length && category === "kids") list = listFor("solo");
  if (!list.length) return null;
  return list[(rotation[category] || 0) % list.length];
}

export class Director {
  constructor(app) {
    this.app = app;
    this.state = "boot";
    this.rotation = { solo: 0, kids: 0, duo: 0, group: 0 };
    this.cooldownUntil = 0;
    this.catKey = null;
    this.catSince = 0;
    this.emptySince = null;
    this.invite = null;
    this.game = null;
    this.attractEl = null;
    this.lastCount = 0;
    this.attractSince = 0;
    this.subIndex = 0;
    this.subAt = 0;
    this.statusText = "";
  }

  get flow() { return this.app.cfg.flow; }

  linkStatus(frame) {
    const link = this.app.link;
    if (!link.connected || !frame || performance.now() - link.lastPacketAt > 3000) return "offline";
    const cam = frame.header.stats?.camera;
    if (cam === "ok" || cam === "sim") return frame.bitmap ? "ok" : "loading";
    if (cam === "loading" || cam === "starting") return "loading";
    return "camera";
  }

  presentFaces(frame) {
    const faces = (frame?.faces || []).filter((f) => f.dwell >= PRESENT_MS);
    // Biggest (closest) first; that is who the solo games follow.
    return faces.sort((a, b) => (b.box[2] - b.box[0]) - (a.box[2] - a.box[0]));
  }

  /** How much the video is darkened behind overlays. */
  get tint() {
    if (this.state === "game") return this.game?.phase === "result" ? 0.55 : 0.35;
    if (this.state === "invite") return 0.25;
    return 0.12;
  }

  get wantsVideo() {
    return this.state !== "attract" && this.state !== "boot";
  }

  update(frame, now, dt) {
    const status = this.linkStatus(frame);
    if (status !== "ok") {
      if (this.game) this.endGame(now, 2, `baglanti: ${status}`);
      this.toAttract(now, status);
      return;
    }
    const faces = this.presentFaces(frame);
    const n = frame.header.people ?? faces.length;
    this.updateHud(frame, n, now);

    if (n > this.lastCount && this.state !== "game" && this.state !== "attract") this.app.audio.play("join");
    this.lastCount = n;

    switch (this.state) {
      case "boot":
      case "attract":
        if (n > 0 || faces.length > 0) this.toMirror(now);
        else this.updateAttract(now);
        break;
      case "mirror":
        this.tickMirror(faces, n, now);
        break;
      case "invite":
        this.tickInvite(faces, n, now, dt);
        break;
      case "game":
        this.game.update(frame, now, dt);
        if (this.game.allLost(now)) {
          this.app.ui.pop(this.app.t("common.lost"), this.app.view.W / 2, this.app.view.H / 2, { cls: "small" });
          this.endGame(now, 3, "oyuncular ayrildi");
        } else if (this.game.done) {
          this.endGame(now, this.flow.cooldownSeconds ?? 12, "tamamlandi");
        }
        break;
      default:
        break;
    }
  }

  // ── attract ─────────────────────────────────────────
  toAttract(now, status = "ok") {
    const texts = {
      ok: "",
      offline: this.app.t("attract.offline"),
      camera: this.app.t("attract.camera"),
      loading: this.app.t("attract.loading"),
    };
    if (this.state !== "attract") {
      this.state = "attract";
      this.attractSince = now;
      this.closeInvite();
      this.app.ui.clear();
      this.app.hud.show(false);
      const lines = this.app.t("attract.lines");
      this.lines = Array.isArray(lines) ? lines : [String(lines)];
      this.lineIndex = 0;
      this.lineAt = now;
      this.attractEl = this.app.ui.layer("attract");
      this.attractEl.style.inset = "auto 0 9% 0";
      this.attractEl.innerHTML = `<div class="t1">${esc(this.app.t("attract.title"))}</div><div class="t2">${esc(this.lines[0])}</div><div class="status"></div>`;
    }
    const statusEl = this.attractEl?.querySelector(".status");
    if (statusEl && this.statusText !== texts[status]) {
      this.statusText = texts[status];
      statusEl.textContent = this.statusText;
    }
    this.updateAttract(now);
  }

  updateAttract(now) {
    if (!this.attractEl) {
      this.toAttract(now);
      return;
    }
    if (now - this.lineAt > 5.5 && this.lines.length > 1) {
      this.lineAt = now;
      this.lineIndex = (this.lineIndex + 1) % this.lines.length;
      const el = this.attractEl.querySelector(".t2");
      el.classList.add("fade");
      setTimeout(() => {
        el.textContent = this.lines[this.lineIndex];
        el.classList.remove("fade");
      }, 800);
    }
    const dimAfter = (this.app.cfg.display.idleDimMinutes ?? 10) * 60;
    this.app.setDim(dimAfter > 0 && now - this.attractSince > dimAfter);
  }

  // ── mirror ──────────────────────────────────────────
  toMirror(now) {
    if (this.attractEl) {
      this.attractEl.remove();
      this.attractEl = null;
    }
    this.app.setDim(false);
    this.state = "mirror";
    this.emptySince = null;
    this.catSince = now;
    this.app.hud.show(true);
  }

  tickMirror(faces, n, now) {
    if (n === 0 && faces.length === 0) {
      if (this.emptySince == null) this.emptySince = now;
      if (now - this.emptySince > (this.app.cfg.display.attractAfterSeconds ?? 2.5)) this.toAttract(now);
      return;
    }
    this.emptySince = null;
    const key = categoryFor(faces, this.flow);
    if (key !== this.catKey) {
      this.catKey = key;
      this.catSince = now;
    }
    if (key && now >= this.cooldownUntil && now - this.catSince >= (this.flow.inviteDelaySeconds ?? 6)) {
      this.openInvite(key, faces, now);
    }
  }

  // ── invite ──────────────────────────────────────────
  requiredPlayers(category, faces) {
    if (category === "group") return faces.slice();
    if (category === "duo") return faces.slice(0, 2);
    return faces.slice(0, 1);
  }

  openInvite(category, faces, now) {
    const gameId = pickGame(category, this.flow, this.rotation);
    if (!gameId) {
      this.cooldownUntil = now + 30;
      return;
    }
    const smileKey = category === "group" ? "invite.smileGroup" : category === "duo" ? "invite.smileDuo" : "invite.smileSolo";
    const t = this.app.t;
    const card = this.app.ui.card(
      `<div class="eyebrow">${esc(t("invite.eyebrow"))}</div>
       <div class="title">${esc(t(`${gameId}.name`))}</div>
       <div class="sub">${esc(t(`${gameId}.desc`))}</div>
       <div class="row"><div class="title" style="font-size:2.2rem;color:${EMOTION_COLORS.happy}">${esc(t(smileKey))}</div></div>`
    );
    this.invite = { category, gameId, card, progress: new Map(), since: now, changedAt: null };
    this.state = "invite";
    this.app.audio.play("invite");
  }

  closeInvite() {
    if (this.invite) {
      this.app.ui.remove(this.invite.card);
      this.invite = null;
    }
  }

  tickInvite(faces, n, now, dt) {
    const inv = this.invite;
    if (faces.length === 0) {
      this.closeInvite();
      this.state = "mirror";
      this.emptySince = now;
      return;
    }
    const key = categoryFor(faces, this.flow);
    if (key !== inv.category) {
      if (inv.changedAt == null) inv.changedAt = now;
      if (now - inv.changedAt > 1.2) {
        // The group changed: offer the right game for the new head count soon.
        this.closeInvite();
        this.state = "mirror";
        this.catKey = key;
        this.catSince = now - (this.flow.inviteDelaySeconds ?? 6) + 1.0;
        return;
      }
    } else {
      inv.changedAt = null;
    }
    const hold = this.flow.smileHoldSeconds ?? 2;
    const threshold = this.flow.smileThreshold ?? 0.55;
    const required = this.requiredPlayers(inv.category, faces);
    let full = 0;
    inv.fullUntil = inv.fullUntil || new Map();
    for (const face of required) {
      const before = inv.progress.get(face.id) || 0;
      const smiling = (face.emo.happy || 0) >= threshold;
      let p = clamp(before + (smiling ? dt / hold : -dt / hold * 0.6));
      // A full ring stays full for a few seconds, so friends do not need to smile at the exact same instant.
      if ((inv.fullUntil.get(face.id) || 0) > now) p = 1;
      if (p >= 1 && before < 1) {
        inv.fullUntil.set(face.id, now + (this.flow.smileKeepSeconds ?? 4));
        this.app.audio.play("pop");
      }
      inv.progress.set(face.id, p);
      if (p >= 1) full++;
    }
    if (required.length > 0 && full >= smilersNeeded(inv.category, required.length, this.flow)) {
      this.startGame(inv, required, now);
    }
  }

  // ── game ────────────────────────────────────────────
  startGame(inv, required, now) {
    const Klass = REGISTRY[inv.gameId];
    const view = this.app.view;
    // Player slots go left to right as the visitors see themselves.
    const ordered = required.slice().sort((a, b) => view.box(a.box).cx - view.box(b.box).cx);
    this.closeInvite();
    this.rotation[inv.category] = (this.rotation[inv.category] || 0) + 1;
    this.app.hud.show(false);
    this.game = new Klass(this.app, ordered.map((f) => f.id));
    this.state = "game";
    this.app.log(`oyun basladi: ${inv.gameId} (${ordered.length} oyuncu)`);
    this.game.start(now);
  }

  endGame(now, cooldown, reason = "") {
    if (this.game) {
      this.app.log(`oyun bitti: ${this.game.constructor.id} (${reason})`);
      this.game.destroy();
      this.game = null;
    }
    this.app.fx.clear();
    this.state = "mirror";
    this.cooldownUntil = now + cooldown;
    this.catSince = now;
    this.app.hud.show(true);
  }

  // ── HUD ─────────────────────────────────────────────
  updateHud(frame, n, now) {
    const hud = this.app.hud;
    hud.setCount(n);
    const c = frame.header.counters || {};
    const t = this.app.t;
    const options = [];
    if (this.app.cfg.display.showDailyCounter && c.today > 0) options.push(t("mirror.today", { n: `<b>${c.today}</b>` }));
    if (this.app.cfg.display.showGroupRecord && c.groupRecord > 0) options.push(t("mirror.record", { n: `<b>${c.groupRecord}</b>` }));
    if (n === 1) options.push(t("mirror.hint"));
    if (!options.length) {
      hud.setSub("");
      return;
    }
    if (now - this.subAt > 7) {
      this.subAt = now;
      this.subIndex++;
    }
    hud.setSub(options[this.subIndex % options.length]);
  }

  /** True when a face or its bubble sits under the people counter, which then fades out of the way. */
  hudCovered(people) {
    const r = this.app.hud.rect();
    if (!r || !r.width) return false;
    const U = this.app.view.U;
    return people.some((p) => {
      if (p.gone) return false;
      const s = clamp(p.w / (230 * U), 0.75, 1.35) * U;
      const half = Math.max(p.w / 2, 110 * s);
      const top = p.y - p.h * 0.62 - 140 * s;
      const bottom = p.y + p.h * 0.5;
      return p.x + half > r.left && p.x - half < r.right && bottom > r.top && top < r.bottom;
    });
  }

  // ── drawing ─────────────────────────────────────────
  render(ctx, now) {
    const people = this.app.people.list;
    if (this.state === "game" && this.game) {
      const playerIds = new Set(this.game.players.map((p) => p.id));
      for (const person of people) {
        if (!playerIds.has(person.id) && this.game.constructor.category !== "group") {
          drawPersonMesh(ctx, this.app, person, "#B9B4D9", 0.15);
        }
      }
      this.game.render(ctx, now);
      return;
    }
    if (this.state !== "mirror" && this.state !== "invite") return;
    this.app.hud.setCovered(this.hudCovered(people));
    for (const person of people) {
      drawPersonMesh(ctx, this.app, person, emotionColor(person), 0.55);
    }
    for (const person of people) {
      if (this.state === "invite") {
        const progress = this.invite?.progress.get(person.id);
        if (progress != null) drawFaceRing(ctx, this.app, person, progress, EMOTION_COLORS.happy);
      }
      drawBubble(ctx, this.app, person, now);
    }
  }
}
