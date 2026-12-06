"""Draws the MediaPipe canonical face mesh (468 points, 898 triangles) as an SVG.

The geometry comes from the face_landmarker.task model that the exhibit software
itself uses, so the drawing on the case is the same mesh the software computes.

Output units are millimetres, so stroke widths print at their real size.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

FACE_HEIGHT_MM = float(sys.argv[1]) if len(sys.argv) > 1 else 640.0
YAW_DEG = float(sys.argv[2]) if len(sys.argv) > 2 else -24.0
PITCH_DEG = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else ASSETS / "face_mesh.svg"

mesh = json.loads((ASSETS / "canonical_mesh.json").read_text())
conn = json.loads((ASSETS / "connections.json").read_text())
points = mesh["points"]
triangles = mesh["triangles"]

yaw = math.radians(YAW_DEG)
pitch = math.radians(PITCH_DEG)


def project(p):
    x, y, z = p
    x1 = x * math.cos(yaw) + z * math.sin(yaw)
    z1 = -x * math.sin(yaw) + z * math.cos(yaw)
    y2 = y * math.cos(pitch) - z1 * math.sin(pitch)
    z2 = y * math.sin(pitch) + z1 * math.cos(pitch)
    return x1, y2, z2


proj = [project(p) for p in points]
xs = [p[0] for p in proj]
ys = [p[1] for p in proj]
zs = [p[2] for p in proj]
scale = FACE_HEIGHT_MM / (max(ys) - min(ys))
pad = 12.0
min_x, max_y = min(xs), max(ys)
z_min, z_max = min(zs), max(zs)


def to_svg(i):
    x, y, _ = proj[i]
    return (x - min_x) * scale + pad, (max_y - y) * scale + pad


def depth(i):
    return (proj[i][2] - z_min) / (z_max - z_min)


def signed_area(t):
    (ax, ay, _), (bx, by, _), (cx, cy, _) = (proj[k] for k in t)
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


# Pick the winding that faces the viewer: in a frontal view most triangles are visible.
front_sign = 1 if sum(1 for t in triangles if signed_area(t) > 0) > len(triangles) / 2 else -1
visible_tris = [t for t in triangles if signed_area(t) * front_sign > 0]
visible_pts = sorted({k for t in visible_tris for k in t})

edges = set()
for a, b, c in visible_tris:
    for u, v in ((a, b), (b, c), (c, a)):
        edges.add((min(u, v), max(u, v)))

feature_keys = [
    "FACE_LANDMARKS_LEFT_EYE",
    "FACE_LANDMARKS_RIGHT_EYE",
    "FACE_LANDMARKS_LEFT_EYEBROW",
    "FACE_LANDMARKS_RIGHT_EYEBROW",
    "FACE_LANDMARKS_LIPS",
    "FACE_LANDMARKS_FACE_OVAL",
]
visible_set = set(visible_pts)
feature_edges = {
    (min(a, b), max(a, b))
    for key in feature_keys
    for a, b in conn[key]
    if a in visible_set and b in visible_set
}

width = (max(xs) - min_x) * scale + pad * 2
height = FACE_HEIGHT_MM + pad * 2

# Landmarks used by the emotion rules in src/analyzer.py.
ACCENTS = {
    "mouth": [61, 291],      # mouth corners: smile / frown
    "brow": [55, 285],       # inner brows: anger
    "eye": [159, 386],       # upper eyelids: surprise
    "lip": [17],             # lower lip: sadness
}

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.1f} {height:.1f}" '
    f'width="{width:.1f}mm" height="{height:.1f}mm">'
]
out.append('<g class="mesh-edges" stroke-linecap="round">')
for a, b in sorted(edges):
    if (a, b) in feature_edges:
        continue
    (x1, y1), (x2, y2) = to_svg(a), to_svg(b)
    d = (depth(a) + depth(b)) / 2
    out.append(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke-opacity="{0.16 + 0.5 * d:.2f}"/>'
    )
out.append("</g>")
out.append('<g class="mesh-features" stroke-linecap="round">')
for a, b in sorted(feature_edges):
    (x1, y1), (x2, y2) = to_svg(a), to_svg(b)
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
out.append("</g>")
out.append('<g class="mesh-dots">')
for i in visible_pts:
    x, y = to_svg(i)
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1" fill-opacity="{0.35 + 0.6 * depth(i):.2f}"/>')
out.append("</g>")
accent_positions = {}
for name, ids in ACCENTS.items():
    accent_positions[name] = []
    for i in ids:
        if i in visible_set:
            x, y = to_svg(i)
            accent_positions[name].append([round(x, 1), round(y, 1)])
out.append("</svg>")

OUT.write_text("\n".join(out))
(OUT.with_suffix(".json")).write_text(
    json.dumps({"width_mm": round(width, 1), "height_mm": round(height, 1), "accents": accent_positions}, indent=1)
)
print(f"{OUT.name}: {width:.0f}x{height:.0f} mm, {len(visible_tris)} triangles, {len(edges)} edges, {len(visible_pts)} points")
print(json.dumps(accent_positions))
