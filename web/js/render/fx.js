// Particles: confetti, sparkle bursts and expanding rings. Pooled, capped, cheap.

import { EMOTION_COLORS, ACCENT } from "../util.js";

const CONFETTI_COLORS = [EMOTION_COLORS.happy, EMOTION_COLORS.surprised, EMOTION_COLORS.angry, EMOTION_COLORS.sad, ACCENT, "#FFFFFF"];
const MAX_PARTICLES = 900;

export class Fx {
  constructor() {
    this.particles = [];
    this.rings = [];
  }

  burst(x, y, color, count = 24, U = 1, speed = 1) {
    for (let i = 0; i < count && this.particles.length < MAX_PARTICLES; i++) {
      const a = Math.random() * Math.PI * 2;
      const v = (180 + Math.random() * 420) * U * speed;
      this.particles.push({
        kind: "spark", x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 120 * U,
        life: 0, max: 0.6 + Math.random() * 0.6, size: (3 + Math.random() * 4) * U, color,
      });
    }
  }

  confetti(W, H, U = 1, count = 220) {
    for (let i = 0; i < count && this.particles.length < MAX_PARTICLES; i++) {
      const fromLeft = i % 2 === 0;
      const x = fromLeft ? -20 * U : W + 20 * U;
      const y = H * (0.55 + Math.random() * 0.35);
      const a = fromLeft ? -Math.PI / 2 + 0.25 + Math.random() * 0.55 : -Math.PI / 2 - 0.25 - Math.random() * 0.55;
      const v = (900 + Math.random() * 700) * U;
      this.particles.push({
        kind: "confetti", x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v,
        life: 0, max: 3 + Math.random() * 1.5, size: (8 + Math.random() * 8) * U,
        color: CONFETTI_COLORS[i % CONFETTI_COLORS.length], rot: Math.random() * 6, vr: (Math.random() - 0.5) * 14,
      });
    }
  }

  ring(x, y, color, U = 1, maxR = 160) {
    this.rings.push({ x, y, color, life: 0, max: 0.9, maxR: maxR * U, U });
  }

  update(dt, U = 1) {
    const g = 1400 * U;
    for (const p of this.particles) {
      p.life += dt;
      if (p.kind === "confetti") {
        p.vx *= Math.pow(0.35, dt);
        p.vy = p.vy * Math.pow(0.35, dt) + g * 0.45 * dt;
        p.rot += p.vr * dt;
      } else {
        p.vx *= Math.pow(0.05, dt);
        p.vy = p.vy * Math.pow(0.05, dt) + g * 0.25 * dt;
      }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
    }
    this.particles = this.particles.filter((p) => p.life < p.max);
    for (const r of this.rings) r.life += dt;
    this.rings = this.rings.filter((r) => r.life < r.max);
  }

  draw(ctx) {
    for (const r of this.rings) {
      const t = r.life / r.max;
      ctx.beginPath();
      ctx.arc(r.x, r.y, r.maxR * (0.25 + 0.75 * t), 0, Math.PI * 2);
      ctx.strokeStyle = r.color;
      ctx.globalAlpha = (1 - t) * 0.8;
      ctx.lineWidth = 4 * r.U * (1 - t) + 1;
      ctx.stroke();
    }
    for (const p of this.particles) {
      const fade = 1 - Math.max(0, (p.life - p.max * 0.7) / (p.max * 0.3));
      ctx.globalAlpha = fade;
      ctx.fillStyle = p.color;
      if (p.kind === "confetti") {
        ctx.save();
        ctx.translate(p.x, p.y);
        ctx.rotate(p.rot);
        ctx.fillRect(-p.size / 2, -p.size / 4, p.size, p.size / 2);
        ctx.restore();
      } else {
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * (1 - p.life / p.max * 0.5), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  clear() {
    this.particles = [];
    this.rings = [];
  }
}
