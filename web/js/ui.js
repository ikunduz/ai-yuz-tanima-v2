// DOM layer helpers: cards, floating pops, countdown numbers and the people counter.

export function h(tag, cls = "", html = "") {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (html) el.innerHTML = html;
  return el;
}

export function esc(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

export class UI {
  constructor() {
    this.cardsRoot = document.getElementById("cards");
    this.popsRoot = document.getElementById("pops");
  }

  card(html, cls = "") {
    const el = h("div", `card ${cls}`.trim(), html);
    // Wait for a card that is just leaving, so the two never overlap.
    if ([...this.cardsRoot.children].some((c) => c.classList.contains("card") && c.dataset.leaving)) el.style.animationDelay = ".3s";
    this.cardsRoot.appendChild(el);
    return el;
  }

  layer(cls = "") {
    const el = h("div", cls);
    el.style.position = "absolute";
    el.style.inset = "0";
    this.cardsRoot.appendChild(el);
    return el;
  }

  remove(el, delay = 0) {
    if (!el || !el.isConnected) return;
    if (delay === 0) el.dataset.leaving = "1";
    setTimeout(() => {
      el.dataset.leaving = "1";
      if (el.classList.contains("card")) {
        el.classList.add("out");
        setTimeout(() => el.remove(), 380);
      } else {
        el.remove();
      }
    }, delay);
  }

  clear() {
    for (const el of [...this.cardsRoot.children]) this.remove(el);
  }

  pop(text, x, y, { color = "#fff", cls = "", life = 1300 } = {}) {
    const el = h("div", `pop ${cls}`.trim());
    el.textContent = text;
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    el.style.color = color;
    this.popsRoot.appendChild(el);
    setTimeout(() => el.remove(), life);
    return el;
  }

  countdown(text, go = false) {
    const el = h("div", go ? "count go" : "count");
    el.textContent = text;
    this.popsRoot.appendChild(el);
    setTimeout(() => el.remove(), 950);
  }
}

export class Hud {
  constructor(t) {
    this.t = t;
    this.root = document.getElementById("hud");
    this.num = this.root.querySelector(".hud-num");
    this.label = this.root.querySelector(".hud-label");
    this.after = this.root.querySelector(".hud-after");
    this.sub = this.root.querySelector(".hud-sub");
    this.count = -1;
    this.subHtml = "";
  }

  setCount(n) {
    if (n === this.count) return;
    const grew = n > this.count;
    this.count = n;
    this.num.textContent = String(n);
    // "Karşımda {n} kişi var": the number is shown big inside the sentence.
    const template = this.t("mirror.countMany", { n: "\u0000" });
    const [before, after = ""] = template.split("\u0000");
    this.label.textContent = before.trim();
    this.after.textContent = after.trim();
    if (grew || n === 0) {
      this.num.classList.remove("bump");
      void this.num.offsetWidth;
      this.num.classList.add("bump");
    }
  }

  setSub(html) {
    if (html === this.subHtml) return;
    this.subHtml = html;
    this.sub.innerHTML = html;
  }

  show(visible) {
    this.root.classList.toggle("hidden", !visible);
  }

  /** Screen rectangle of the counter, re-measured at most once a second. */
  rect() {
    const now = performance.now();
    if (!this._rect || now - this._rectAt > 1000) {
      this._rect = this.root.getBoundingClientRect();
      this._rectAt = now;
    }
    return this._rect;
  }

  setCovered(on) {
    if (on === this.covered) return;
    this.covered = on;
    this.root.classList.toggle("covered", on);
  }
}
