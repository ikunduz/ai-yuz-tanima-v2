// Draws the 478-point face mesh over a face, the live version of the drawing on the case.

import { rgba } from "../util.js";

let topology = null;

export async function loadTopology() {
  const res = await fetch("assets/face_mesh.json");
  topology = await res.json();
  const featureEdges = [];
  for (const list of Object.values(topology.features)) featureEdges.push(...list);
  topology.featureEdges = featureEdges;
  return topology;
}

export function getTopology() {
  return topology;
}

/**
 * pts: Float32Array of stream pixels (x, y, x, y ...); view maps them to the screen.
 * strength 0..1 controls glow and line opacity.
 */
export function drawFaceMesh(ctx, view, pts, color, { alpha = 1, strength = 0.6, U = 1 } = {}) {
  if (!topology || !pts || pts.length < 936) return;
  const n = pts.length / 2;
  const xs = new Float32Array(n);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    xs[i] = view.sx(pts[i * 2]);
    ys[i] = view.sy(pts[i * 2 + 1]);
  }
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Mesh: one path, thin.
  ctx.beginPath();
  for (const [a, b] of topology.edges) {
    ctx.moveTo(xs[a], ys[a]);
    ctx.lineTo(xs[b], ys[b]);
  }
  ctx.strokeStyle = rgba(color, (0.14 + 0.26 * strength) * alpha);
  ctx.lineWidth = Math.max(0.6, 0.9 * U);
  ctx.stroke();

  // Features: eyes, brows, lips, oval — wide soft glow, then a crisp line.
  ctx.beginPath();
  for (const [a, b] of topology.featureEdges) {
    ctx.moveTo(xs[a], ys[a]);
    ctx.lineTo(xs[b], ys[b]);
  }
  ctx.strokeStyle = rgba(color, 0.22 * strength * alpha);
  ctx.lineWidth = 7 * U;
  ctx.stroke();
  ctx.strokeStyle = rgba(color, (0.65 + 0.35 * strength) * alpha);
  ctx.lineWidth = 2.2 * U;
  ctx.stroke();

  // Dots on a subset of points.
  ctx.fillStyle = rgba("#FFFFFF", 0.55 * alpha);
  const r = 1.3 * U;
  ctx.beginPath();
  for (let i = 0; i < 468; i += 3) {
    ctx.moveTo(xs[i] + r, ys[i]);
    ctx.arc(xs[i], ys[i], r, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.restore();
}
