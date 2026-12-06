// Canvas sizing and the mapping from camera-stream pixels to mirrored screen pixels.

export class View {
  constructor(canvas, { mirror = true, maxPixelRatio = 1.5 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: false });
    this.mirror = mirror;
    // Canvas pixels per CSS pixel, capped: a 4K TV does not need a 4K canvas, and glow effects
    // cost a lot of fill rate. Below 1 renders smaller and lets the browser scale it up.
    this.maxPixelRatio = maxPixelRatio;
    this.W = 1;
    this.H = 1;
    this.U = 1; // 1 unit = 1 px at 1080p
    this.dpr = 1;
    this.srcW = 1280;
    this.srcH = 720;
    this.scale = 1;
    this.offX = 0;
    this.offY = 0;
    this.resize();
    window.addEventListener("resize", () => this.resize());
  }

  resize() {
    this.dpr = Math.max(0.25, Math.min(window.devicePixelRatio || 1, this.maxPixelRatio));
    this.W = window.innerWidth;
    this.H = window.innerHeight;
    this.U = this.H / 1080;
    this.canvas.width = Math.round(this.W * this.dpr);
    this.canvas.height = Math.round(this.H * this.dpr);
    this._fit();
  }

  setSource(w, h) {
    if (!w || !h || (w === this.srcW && h === this.srcH)) return;
    this.srcW = w;
    this.srcH = h;
    this._fit();
  }

  _fit() {
    // "cover": fill the screen, crop the overflow evenly.
    this.scale = Math.max(this.W / this.srcW, this.H / this.srcH);
    this.offX = (this.W - this.srcW * this.scale) / 2;
    this.offY = (this.H - this.srcH * this.scale) / 2;
  }

  begin() {
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  /** Stream pixel -> screen CSS pixel (mirrored like a real mirror). */
  sx(x) {
    const v = this.offX + x * this.scale;
    return this.mirror ? this.W - v : v;
  }
  sy(y) {
    return this.offY + y * this.scale;
  }

  /** Face box in screen space: {x, y, w, h, cx, cy}. */
  box(b) {
    const x0 = this.sx(b[0]), x1 = this.sx(b[2]);
    const y0 = this.sy(b[1]), y1 = this.sy(b[3]);
    const left = Math.min(x0, x1), right = Math.max(x0, x1);
    return { x: left, y: y0, w: right - left, h: y1 - y0, cx: (left + right) / 2, cy: (y0 + y1) / 2 };
  }

  drawVideo(bitmap) {
    const ctx = this.ctx;
    const w = this.srcW * this.scale, h = this.srcH * this.scale;
    ctx.save();
    if (this.mirror) {
      ctx.translate(this.W, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(bitmap, this.offX, this.offY, w, h);
    ctx.restore();
  }
}
