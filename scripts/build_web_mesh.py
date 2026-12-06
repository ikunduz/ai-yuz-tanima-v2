"""Writes web/assets/face_mesh.json: the MediaPipe canonical face mesh for the browser.

Source data (468 points, 898 triangles, feature connections) was extracted from
models/face_landmarker.task into giydirme/assets/ for the case wrap artwork.
The browser uses it to draw the attract-screen face and the live mesh overlay;
the simulator uses the same points to fake faces without a camera.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "giydirme" / "assets"
OUT = ROOT / "web" / "assets" / "face_mesh.json"

mesh = json.loads((SRC / "canonical_mesh.json").read_text())
conn = json.loads((SRC / "connections.json").read_text())


def unique(pairs):
    return sorted({(min(a, b), max(a, b)) for a, b in pairs})


edges = set()
for a, b, c in mesh["triangles"]:
    edges.update({(min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(a, c), max(a, c))})

features = {
    "lips": unique(conn["FACE_LANDMARKS_LIPS"]),
    "leftEye": unique(conn["FACE_LANDMARKS_LEFT_EYE"]),
    "rightEye": unique(conn["FACE_LANDMARKS_RIGHT_EYE"]),
    "leftBrow": unique(conn["FACE_LANDMARKS_LEFT_EYEBROW"]),
    "rightBrow": unique(conn["FACE_LANDMARKS_RIGHT_EYEBROW"]),
    "oval": unique(conn["FACE_LANDMARKS_FACE_OVAL"]),
}
data = {
    "points": [[round(v, 3) for v in p] for p in mesh["points"]],
    "triangles": mesh["triangles"],
    "edges": sorted(edges),
    "features": features,
}
OUT.write_text(json.dumps(data, separators=(",", ":")))
print(OUT, len(data["points"]), "points", len(data["edges"]), "edges")
