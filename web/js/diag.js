// Hidden diagnostics panel for staff and maintenance.
//   Ctrl+Shift+D  show / hide
//   Ctrl+Shift+Q  twice within 3 s: maintenance exit (the watchdog stops restarting the app)
//   Ctrl+Shift+R  reload the page
// In simulation mode, with the panel open: 0-6 forces the number of fake visitors, K = one child, A = automatic.

import { esc } from "./ui.js";

export class Diag {
  constructor(app, director) {
    this.app = app;
    this.director = director;
    this.el = document.getElementById("diag");
    this.visible = false;
    this.renderFps = 0;
    this._frames = 0;
    this._fpsAt = performance.now();
    this._quitArmedAt = 0;
    this._packets = 0;
    this._packetRate = 0;
    window.addEventListener("keydown", (e) => this.onKey(e));
  }

  onKey(e) {
    this.app.audio.unlock();
    const combo = e.ctrlKey && e.shiftKey;
    const key = e.key.toLowerCase();
    if (combo && key === "d") {
      this.visible = !this.visible;
      this.el.hidden = !this.visible;
      e.preventDefault();
    } else if (combo && key === "r") {
      location.reload();
    } else if (combo && key === "q") {
      const now = performance.now();
      if (now - this._quitArmedAt < 3000) {
        this.app.link.send({ cmd: "maintenance" });
        this.app.ui.card(`<div class="title">${esc(this.app.t("maintenance"))}</div>`, "center");
      } else {
        this._quitArmedAt = now;
      }
      e.preventDefault();
    } else if (this.visible && this.app.cfg._simulate) {
      if (/^[0-6]$/.test(e.key)) this.app.link.send({ cmd: "sim", people: Number(e.key) });
      if (key === "a") this.app.link.send({ cmd: "sim", people: null });
      if (key === "k") this.app.link.send({ cmd: "sim", people: 1, kid: true });
    }
  }

  tick() {
    this._frames++;
    const now = performance.now();
    if (now - this._fpsAt >= 1000) {
      this.renderFps = (this._frames * 1000) / (now - this._fpsAt);
      this._packetRate = ((this.app.link.packets - this._packets) * 1000) / (now - this._fpsAt);
      this._packets = this.app.link.packets;
      this._frames = 0;
      this._fpsAt = now;
      if (this.visible) this.draw();
    }
  }

  draw() {
    const app = this.app;
    const h = app.frame?.header || {};
    const s = h.stats || {};
    const age = s.age || {};
    const c = h.counters || {};
    const game = this.director.game;
    const mem = performance.memory ? `${Math.round(performance.memory.usedJSHeapSize / 1048576)} MB` : "-";
    const cls = (ok) => (ok ? "ok" : "warn");
    const warnings = [...(app.cfg._warnings || []), ...(s.warnings || [])];
    const ageWarn = age.device === "cpu" ? ' <span class="warn">(GPU yok: CUDA torch kurulu mu?)</span>' : "";
    this.el.innerHTML = `
      <h3>${esc(app.t("diag.title"))}</h3>
      <div>Bağlantı: <span class="${cls(app.link.connected)}">${app.link.connected ? "açık" : "kapalı"}</span> · ${this._packetRate.toFixed(0)} paket/sn</div>
      <div>Kamera: <span class="${cls(s.camera === "ok" || s.camera === "sim")}">${esc(s.camera || "-")}</span> · ${s.fps ?? "-"} fps · analiz ${s.analysisMs ?? "-"} ms</div>
      <div>Yaş modeli: ${esc(age.device || "-")} · ${age.ms ?? "-"} ms / ${age.batch ?? 0} yüz · hata ${age.errors ?? 0}${ageWarn}</div>
      <div>Yüz: ${h.faces?.length ?? 0} · kişi (kararlı): ${h.people ?? 0}</div>
      <div>Ekran: ${this.renderFps.toFixed(0)} fps · ${app.view.W}×${app.view.H} @${app.view.dpr} · bellek ${mem}</div>
      <div>Akış: ${esc(this.director.state)}${game ? ` · ${esc(game.constructor.id)} / ${esc(game.phase)}` : ""}</div>
      <div>Sayaç: bugün ${c.today ?? 0} · rekor ${c.groupRecord ?? 0} · toplam ${c.total ?? 0}</div>
      <div>Sunucu hataları: ${s.errors ?? 0}</div>
      ${warnings.map((w) => `<div class="warn">⚠ ${esc(w)}</div>`).join("")}
      ${app.cfg._simulate ? "<div>Simülasyon: <kbd>0</kbd>–<kbd>6</kbd> kişi sayısı, <kbd>K</kbd> tek çocuk, <kbd>A</kbd> otomatik</div>" : ""}
      <div style="margin-top:.6rem;opacity:.7"><kbd>Ctrl+Shift+D</kbd> panel · <kbd>Ctrl+Shift+Q</kbd> ×2 bakım çıkışı · <kbd>Ctrl+Shift+R</kbd> yenile</div>`;
  }
}
