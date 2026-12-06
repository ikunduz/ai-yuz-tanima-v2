// Entry point: loads settings, connects to the local server and runs the render loop.

import { Link } from "./net.js";
import { View } from "./view.js";
import { People } from "./people.js";
import { UI, Hud } from "./ui.js";
import { AudioEngine } from "./audio.js";
import { Fx } from "./render/fx.js";
import { Attract } from "./render/attract.js";
import { loadTopology } from "./render/mesh.js";
import { Director } from "./director.js";
import { Diag } from "./diag.js";
import { clamp, fill } from "./util.js";

const STALE_FRAME_MS = 1500;
// "?adim" in the address advances the screen on every camera frame as well. Only for tests in a
// hidden browser, where animation frames are paused.
const STEP_ON_FRAME = new URLSearchParams(location.search).has("adim");

async function loadConfig() {
  for (let attempt = 0; ; attempt++) {
    try {
      const res = await fetch("config.json", { cache: "no-store" });
      if (res.ok) return await res.json();
    } catch (_) { /* server not up yet */ }
    await new Promise((r) => setTimeout(r, Math.min(1000 * (attempt + 1), 5000)));
  }
}

function makeT(texts) {
  return (key, vars) => {
    const value = texts[key];
    if (value === undefined) return key;
    if (Array.isArray(value)) return value;
    return fill(value, vars);
  };
}

async function boot() {
  const cfg = await loadConfig();
  const t = makeT(cfg.texts || {});
  await Promise.all([
    document.fonts.load("700 20px Montserrat"),
    document.fonts.load("600 20px Montserrat"),
    document.fonts.load("500 20px Montserrat"),
  ]).catch(() => {});
  await loadTopology();

  const view = new View(document.getElementById("stage"), {
    mirror: cfg.display?.mirror !== false,
    maxPixelRatio: cfg.display?.maxPixelRatio ?? 1.5,
  });
  const dimEl = document.getElementById("dim");
  const messageWaiters = [];

  const app = {
    cfg,
    t,
    view,
    ui: new UI(),
    hud: new Hud(t),
    audio: new AudioEngine(cfg.audio || {}),
    fx: new Fx(),
    people: new People(),
    frame: null,
    link: null,
    setDim(on) { dimEl.classList.toggle("on", !!on); },
    onceMessage(type, cb) { messageWaiters.push({ type, cb, until: performance.now() + 5000 }); },
    log(msg, level = "info") { this.link?.send({ cmd: "log", level, msg }); },
  };

  app.link = new Link(`ws://${location.host}/ws`, {
    onFrame(frame) {
      app.frame = frame;
      const f = frame.header.frame;
      if (f && f.w) view.setSource(f.w, f.h);
      if (STEP_ON_FRAME && window.__step) window.__step(performance.now());
    },
    onMessage(msg) {
      const now = performance.now();
      for (let i = messageWaiters.length - 1; i >= 0; i--) {
        const w = messageWaiters[i];
        if (w.until < now) messageWaiters.splice(i, 1);
        else if (w.type === msg.type) {
          messageWaiters.splice(i, 1);
          w.cb(msg);
        }
      }
    },
  });

  installErrorReporting(app);
  window.addEventListener("pointerdown", () => app.audio.unlock());

  const director = new Director(app);
  const diag = new Diag(app, director);
  const attract = new Attract();
  const uiEl = document.getElementById("ui");
  let last = performance.now() / 1000;
  let videoAlpha = 0;
  window.__app = app; // for debugging from the console
  window.__director = director;

  const drift = cfg.display?.burnInDriftPx ?? 10;

  function step(ts) {
    const now = ts / 1000;
    const dt = clamp(now - last, 0, 0.1);
    last = now;
    try {
      const frame = app.frame;
      const fresh = frame && performance.now() - frame.receivedAt < STALE_FRAME_MS;
      app.people.update(fresh ? frame.faces : [], view, dt);
      director.update(fresh ? frame : null, now, dt);

      // Slow orbit of the whole text layer so no pixel of the OLED stays lit the same way.
      uiEl.style.setProperty("--drift-x", `${(Math.sin(now / 97) * drift).toFixed(1)}px`);
      uiEl.style.setProperty("--drift-y", `${(Math.sin(now / 131 + 1) * drift * 0.6).toFixed(1)}px`);

      view.begin();
      const ctx = view.ctx;
      const bitmap = fresh ? frame.bitmap : null;
      const target = director.wantsVideo && bitmap ? 1 : 0;
      videoAlpha = clamp(videoAlpha + (target ? dt * 2.2 : -dt * 1.6));
      if (videoAlpha < 1) attract.draw(ctx, view.W, view.H, view.U, now, { dimmed: dimEl.classList.contains("on") });
      if (videoAlpha > 0 && bitmap) {
        ctx.globalAlpha = videoAlpha;
        view.drawVideo(bitmap);
        const g = ctx.createRadialGradient(view.W / 2, view.H / 2, view.H * 0.35, view.W / 2, view.H / 2, view.W * 0.75);
        g.addColorStop(0, `rgba(21,15,58,${director.tint})`);
        g.addColorStop(1, `rgba(12,8,36,${Math.min(0.85, director.tint + 0.35)})`);
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, view.W, view.H);
        ctx.globalAlpha = 1;
      }
      if (videoAlpha > 0.3) director.render(ctx, now);
      app.fx.update(dt, view.U);
      app.fx.draw(ctx);
      diag.tick();
    } catch (err) {
      reportError(app, err);
    }
  }
  function loop(ts) {
    step(ts);
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
  window.__step = step; // lets tests drive frames while the page is hidden
}

let errorTimes = [];
function reportError(app, err) {
  console.error(err);
  app.link?.send({ cmd: "log", level: "error", msg: String(err && err.stack ? err.stack : err) });
  const now = Date.now();
  errorTimes = errorTimes.filter((t) => now - t < 60000);
  errorTimes.push(now);
  // Something keeps failing: a clean reload is the most reliable fix on an unattended kiosk.
  if (errorTimes.length > 30) location.reload();
}

function installErrorReporting(app) {
  window.addEventListener("error", (e) => reportError(app, e.error || e.message));
  window.addEventListener("unhandledrejection", (e) => reportError(app, e.reason));
}

boot().catch((err) => {
  console.error(err);
  setTimeout(() => location.reload(), 5000);
});
