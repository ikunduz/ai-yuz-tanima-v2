"""Builds the vector artwork used by the wrap:

- assets/hero.svg: the face mesh with the four emotion callouts
- assets/bg_network.svg: a faint dot-and-line network for the background,
  echoing the plexus drawings on the exhibit hall walls

Units are millimetres at 1:1 print scale.
"""

import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# Emotion colours copied from the software (src/main.py uses BGR, these are RGB).
EMOTIONS = {
    "Mutlu": "#7DDC46",
    "Şaşkın": "#FFC84B",
    "Kızgın": "#FF5F46",
    "Üzgün": "#5096F5",
}


def build_hero() -> None:
    mesh_svg = (ASSETS / "face_mesh.svg").read_text()
    meta = json.loads((ASSETS / "face_mesh.json").read_text())
    w, h = meta["width_mm"], meta["height_mm"]
    acc = meta["accents"]
    inner = re.sub(r"^<svg[^>]*>|</svg>\s*$", "", mesh_svg.strip())

    label_x = w + 46
    total_w = label_x + 190
    # (emotion, anchor point, label y, short explanation)
    callouts = [
        ("Kızgın", acc["brow"][-1], 96, "kaşlar çatılır"),
        ("Şaşkın", acc["eye"][-1], 236, "gözler açılır"),
        ("Mutlu", acc["mouth"][-1], 420, "ağız köşeleri kalkar"),
        ("Üzgün", acc["lip"][-1], 566, "ağız köşeleri düşer"),
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w:.1f} {h:.1f}" '
        f'width="{total_w:.1f}mm" height="{h:.1f}mm">',
        inner,
        '<g class="callouts" fill="none" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for name, (px, py), ly, _ in callouts:
        color = EMOTIONS[name]
        elbow_x = label_x - 22
        parts.append(
            f'<polyline points="{px:.1f},{py:.1f} {elbow_x - abs(ly - py) * 0.35:.1f},{py:.1f} '
            f'{elbow_x:.1f},{ly:.1f} {label_x - 8:.1f},{ly:.1f}" stroke="{color}" stroke-width="2.2"/>'
        )
    parts.append("</g>")
    parts.append('<g class="markers">')
    for name, (px, py), _, _ in callouts:
        color = EMOTIONS[name]
        for r, op in ((15, 0.14), (10, 0.28), (5.5, 1.0)):
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" fill-opacity="{op}"/>')
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="#ffffff"/>')
    parts.append("</g>")
    parts.append('<g class="labels">')
    for name, _, ly, note in callouts:
        color = EMOTIONS[name]
        parts.append(
            f'<text x="{label_x:.1f}" y="{ly + 11:.1f}" class="lbl" fill="{color}">{name.upper()}</text>'
        )
        parts.append(f'<text x="{label_x:.1f}" y="{ly + 36:.1f}" class="note">{note}</text>')
    parts.append("</g></svg>")
    (ASSETS / "hero.svg").write_text("\n".join(parts))
    print(f"hero.svg {total_w:.0f}x{h:.0f} mm")


def build_network(width=1240.0, height=1640.0, seed=7) -> None:
    rnd = random.Random(seed)
    pts = []
    # Denser toward the upper-left and lower-right corners, sparse in the middle.
    while len(pts) < 230:
        x, y = rnd.uniform(0, width), rnd.uniform(0, height)
        d1 = math.hypot(x / width, y / height)
        d2 = math.hypot(1 - x / width, 1 - y / height)
        keep = max(1 - d1 * 1.6, 1 - d2 * 1.5, 0.08)
        if rnd.random() < keep:
            pts.append((x, y))
    lines = set()
    for i, (x, y) in enumerate(pts):
        near = sorted(
            ((math.hypot(x - a, y - b), j) for j, (a, b) in enumerate(pts) if j != i),
        )[:3]
        for dist, j in near:
            if dist < 210:
                lines.add((min(i, j), max(i, j)))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}mm" height="{height}mm">']
    out.append('<g class="net-lines">')
    for i, j in sorted(lines):
        (x1, y1), (x2, y2) = pts[i], pts[j]
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
    out.append('</g><g class="net-dots">')
    for x, y in pts:
        r = rnd.choice((1.6, 2.2, 2.2, 3.4))
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>')
    out.append("</g></svg>")
    (ASSETS / "bg_network.svg").write_text("\n".join(out))
    print(f"bg_network.svg {len(pts)} points, {len(lines)} lines")


if __name__ == "__main__":
    build_hero()
    build_network()
