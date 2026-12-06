// Attract screen: a slowly turning face mesh over a drifting dot-and-line network
// (the same plexus motif as the exhibit hall walls and the case wrap).
// Everything moves, so nothing burns into the OLED panel.

import { getTopology } from "./mesh.js";
import { EMOTION_COLORS, ACCENT, mixHex, rgba } from "../util.js";

const CYCLE = [EMOTION_COLORS.happy, EMOTION_COLORS.surprised, ACCENT, EMOTION_COLORS.sad, EMOTION_COLORS.angry];

export class Attract {
  constructor() {
    this.nodes = [];
    this.meshPts = null;
  }

  _ensure(W, H, U) {
    if (this.nodes.length === 0 || this._W !== W || this._H !== H) {
      this._W = W; this._H = H;
      this.nodes = [];
      const count = 80;
      for (let i = 0; i < count; i++) {
        this.nodes.push({
          x: Math.random() * W, y: Math.random() * H,
          vx: (Math.random() - 0.5) * 14 * U, vy: (Math.random() - 0.5) * 14 * U,
          r: (1.4 + Math.random() * 2.2) * U,
        });
      }
    }
    if (!this.meshPts) {
      const topo = getTopology();
      if (topo) {
        const pts = topo.points;
        let cx = 0, cy = 0, cz = 0;
        for (const p of pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
        cx /= pts.length; cy /= pts.length; cz /= pts.length;
        let minY = Infinity, maxY = -Infinity;
        this.meshPts = pts.map((p) => {
          minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
          return [p[0] - cx, p[1] - cy, p[2] - cz];
        });
        this.meshHeight = maxY - minY;
      }
    }
  }

  draw(ctx, W, H, U, t, { dimmed = false } = {}) {
    this._ensure(W, H, U);
    const g = ctx.createRadialGradient(W * 0.5, H * 0.45, 0, W * 0.5, H * 0.5, Math.max(W, H) * 0.75);
    g.addColorStop(0, "#241857");
    g.addColorStop(0.55, "#150F3A");
    g.addColorStop(1, "#0C0824");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);

    // plexus
    const dt = 1 / 60;
    for (const n of this.nodes) {
      n.x += n.vx * dt; n.y += n.vy * dt;
      if (n.x < -20) n.x = W + 20; if (n.x > W + 20) n.x = -20;
      if (n.y < -20) n.y = H + 20; if (n.y > H + 20) n.y = -20;
    }
    const maxD = 210 * U;
    ctx.lineWidth = 1 * U;
    for (let i = 0; i < this.nodes.length; i++) {
      const a = this.nodes[i];
      for (let j = i + 1; j < this.nodes.length; j++) {
        const b = this.nodes[j];
        const dx = a.x - b.x, dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < maxD * maxD) {
          const alpha = (1 - Math.sqrt(d2) / maxD) * 0.13;
          ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
    }
    ctx.fillStyle = "rgba(255,255,255,.22)";
    for (const n of this.nodes) { ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2); ctx.fill(); }

    if (dimmed || !this.meshPts) return;

    // turning face mesh
    const phase = (t / 4) % CYCLE.length;
    const i0 = Math.floor(phase), f = phase - i0;
    const color = mixHex(CYCLE[i0], CYCLE[(i0 + 1) % CYCLE.length], f * f * (3 - 2 * f));
    const yaw = Math.sin(t * 0.23) * 0.75;
    const pitch = Math.sin(t * 0.17) * 0.12 - 0.05;
    const scale = (H * 0.5) / this.meshHeight;
    const cx = W * 0.5 + Math.sin(t * 0.05) * 40 * U;
    const cy = H * 0.4 + Math.cos(t * 0.07) * 18 * U;
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const n = this.meshPts.length;
    const xs = new Float32Array(n), ys = new Float32Array(n), zs = new Float32Array(n);
    let zMin = Infinity, zMax = -Infinity;
    for (let i = 0; i < n; i++) {
      const [x, y, z] = this.meshPts[i];
      const x1 = x * cyaw + z * syaw;
      const z1 = -x * syaw + z * cyaw;
      const y2 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      xs[i] = cx + x1 * scale;
      ys[i] = cy - y2 * scale;
      zs[i] = z2;
      if (z2 < zMin) zMin = z2;
      if (z2 > zMax) zMax = z2;
    }
    const topo = getTopology();
    const scanY = cy + Math.sin(t * 0.9) * H * 0.26;
    // Depth buckets: far edges faint, near edges bright.
    const buckets = 4;
    for (let bIdx = 0; bIdx < buckets; bIdx++) {
      ctx.beginPath();
      for (const [a, b] of topo.edges) {
        const depth = ((zs[a] + zs[b]) / 2 - zMin) / (zMax - zMin + 1e-6);
        if (Math.min(buckets - 1, Math.floor(depth * buckets)) !== bIdx) continue;
        ctx.moveTo(xs[a], ys[a]);
        ctx.lineTo(xs[b], ys[b]);
      }
      ctx.strokeStyle = rgba(color, 0.08 + 0.2 * (bIdx / (buckets - 1)));
      ctx.lineWidth = 1.1 * U;
      ctx.stroke();
    }
    ctx.beginPath();
    for (const [a, b] of topo.featureEdges) {
      ctx.moveTo(xs[a], ys[a]);
      ctx.lineTo(xs[b], ys[b]);
    }
    ctx.strokeStyle = rgba(color, 0.75);
    ctx.lineWidth = 2.4 * U;
    ctx.stroke();
    // scanning band of bright points
    for (let i = 0; i < 468; i++) {
      const d = Math.abs(ys[i] - scanY);
      if (d > 40 * U) continue;
      const depth = (zs[i] - zMin) / (zMax - zMin + 1e-6);
      if (depth < 0.35) continue;
      ctx.fillStyle = rgba("#FFFFFF", (1 - d / (40 * U)) * 0.9 * depth);
      ctx.beginPath();
      ctx.arc(xs[i], ys[i], 2.2 * U, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
