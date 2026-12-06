"""Fake visitors for testing the whole exhibit without a camera (python -m src.server --sim).

People come and go on a fixed schedule (0, 1, 2, then 4 people), smile now and
then so the games start, get an age after a short delay, and move their arms
for the dance game. The count can be forced from the browser diagnostics panel.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from .config import PROJECT_ROOT
except ImportError:
    from config import PROJECT_ROOT

FRAME_W, FRAME_H = 1280, 720
SCHEDULE: List[Tuple[int, float]] = [(0, 10.0), (1, 70.0), (2, 60.0), (4, 45.0)]
AGES = [34.0, 9.0, 27.0, 61.0, 15.0, 45.0]
EMOTIONS = ("happy", "surprised", "angry", "sad")

# Dance targets in degrees (0 = arm straight out to the side, 90 = up, -90 = down)
# for the person's left upper arm, left forearm, right upper arm, right forearm.
SIM_ARM_POSES = [
    (-80, -80, -80, -80),
    (45, 45, 45, 45),
    (0, 0, 0, 0),
    (0, 90, 0, 90),
    (90, 90, 90, 90),
    (45, 45, -45, -45),
]


def _load_mesh() -> np.ndarray:
    data = json.loads((PROJECT_ROOT / "web" / "assets" / "face_mesh.json").read_text())
    points = np.asarray(data["points"], dtype=np.float32)
    points -= points.mean(axis=0)
    return points


@dataclass
class SimPerson:
    track_id: int
    slot: float  # 0..1 across the frame
    age: float
    phase: float
    joined_s: float


class SimulatedWorld:
    def __init__(self, seed: int = 3) -> None:
        self._rng = random.Random(seed)
        self._mesh = _load_mesh()
        mesh_height = float(self._mesh[:, 1].max() - self._mesh[:, 1].min())
        self._mesh_unit = 1.0 / max(mesh_height, 1e-6)
        self._people: List[SimPerson] = []
        self._next_id = 1
        self._forced: Optional[int] = None
        self._kid_next = False
        self._target_arms: Optional[Tuple[float, float, float, float]] = None
        self._target_at = 0.0
        self._schedule_start = 0.0
        self._background = self._make_background()

    def force_people(self, count: Optional[int], kid: bool = False) -> None:
        self._forced = None if count is None or count < 0 else min(int(count), 6)
        if kid:
            # Start over with a child in front, to try the kids' games.
            self._people.clear()
            self._kid_next = True

    def set_target_arms(self, arms, t: float) -> None:
        """The dance game tells the simulator its target pose, so the fake dancers can copy it."""
        self._target_arms = tuple(float(a) for a in arms[:4])
        self._target_at = t

    def _wanted_count(self, t: float) -> int:
        if self._forced is not None:
            return self._forced
        total = sum(duration for _, duration in SCHEDULE)
        local = (t - self._schedule_start) % total
        for count, duration in SCHEDULE:
            if local < duration:
                return count
            local -= duration
        return 0

    def _sync_people(self, t: float) -> None:
        wanted = self._wanted_count(t)
        while len(self._people) > wanted:
            self._people.pop()
        while len(self._people) < wanted:
            index = len(self._people)
            self._people.append(
                SimPerson(
                    track_id=self._next_id,
                    slot=0.0,
                    age=8.0 if self._kid_next else AGES[(self._next_id - 1) % len(AGES)],
                    phase=self._rng.uniform(0, math.tau),
                    joined_s=t,
                )
            )
            self._next_id += 1
            self._kid_next = False
        count = len(self._people)
        for index, person in enumerate(self._people):
            person.slot = (index + 1) / (count + 1)

    @staticmethod
    def _make_background() -> np.ndarray:
        y = np.linspace(0, 1, FRAME_H, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, FRAME_W, dtype=np.float32)[None, :]
        base = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.float32)
        base[..., 0] = 48 + 30 * y + 10 * x  # B
        base[..., 1] = 30 + 12 * y
        base[..., 2] = 40 + 20 * (1 - y)
        img = base.astype(np.uint8)
        for gx in range(0, FRAME_W, 80):
            cv2.line(img, (gx, 0), (gx, FRAME_H), (70, 50, 60), 1)
        for gy in range(0, FRAME_H, 80):
            cv2.line(img, (0, gy), (FRAME_W, gy), (70, 50, 60), 1)
        cv2.putText(img, "SIMULASYON", (40, FRAME_H - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (120, 90, 110), 3)
        # The browser mirrors the picture; flip the text now so it reads correctly there.
        return cv2.flip(img, 1)

    def _emotions(self, person: SimPerson, t: float) -> Dict[str, float]:
        # Like a real group: everyone smiles at roughly the same time, give or take two seconds.
        local = t - person.joined_s + person.phase / math.tau * 2.0
        cycle = local % 12.0
        scores = {key: 0.04 for key in EMOTIONS}
        if cycle < 5.0:
            scores["happy"] = 0.85 * min(1.0, cycle / 0.6, (5.0 - cycle) / 0.6)
        else:
            other = EMOTIONS[1 + int(local // 12.0) % 3]
            scores[other] = 0.75 * math.sin(min(1.0, (cycle - 5.0) / 7.0) * math.pi)
        scores["neutral"] = max(0.0, 1.0 - max(scores.values()))
        return scores

    def step(self, t: float) -> Tuple[np.ndarray, List[dict], List[np.ndarray]]:
        """Returns (BGR frame, face dicts in frame pixels, pose arrays)."""
        if self._schedule_start == 0.0:
            self._schedule_start = t
        self._sync_people(t)
        frame = self._background.copy()
        faces: List[dict] = []
        poses: List[np.ndarray] = []
        count = len(self._people)
        for person in self._people:
            sway = math.sin(t * 0.7 + person.phase)
            cx = person.slot * FRAME_W + 18 * sway
            depth = 1.0 if count <= 2 else 0.78
            face_h = 210 * depth
            cy = 270 + 8 * math.sin(t * 1.1 + person.phase)
            yaw = math.radians(14 * math.sin(t * 0.5 + person.phase))
            pitch = math.radians(5 * math.sin(t * 0.37 + person.phase))
            roll = math.radians(4 * math.sin(t * 0.61 + person.phase))
            points = self._project(cx, cy, face_h, yaw, pitch, roll)
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)

            body = self._pose(person, cx, cy, face_h, t)
            self._draw_person(frame, body, cx, cy, face_h)

            emo = self._emotions(person, t)
            top = max(EMOTIONS, key=lambda key: emo[key])
            label = {"happy": "Mutlu", "surprised": "Şaşkın", "angry": "Kızgın", "sad": "Üzgün"}[top]
            if emo[top] < 0.3:
                label = "Sakin"
            age_elapsed = t - person.joined_s
            if age_elapsed < 0.5:
                age, state = None, "none"
            elif age_elapsed < 2.2:
                age, state = person.age + 3.0 * math.sin(t * 3.0), "first"
            else:
                age, state = person.age, "locked"
            faces.append(
                {
                    "id": person.track_id,
                    "box": (float(x0), float(y0), float(x1), float(y1)),
                    "points": points,
                    "emo": emo,
                    "label": label,
                    "age": age,
                    "ageState": state,
                    "dwell": int(age_elapsed * 1000),
                    "roll": math.degrees(roll),
                    "mouth": 0.1,
                    "track": 0.95,
                }
            )
            if len(poses) < 2:
                poses.append(body)
        return frame, faces, poses

    def _project(self, cx: float, cy: float, face_h: float, yaw: float, pitch: float, roll: float) -> np.ndarray:
        p = self._mesh * (face_h * self._mesh_unit)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        x1 = x * math.cos(yaw) + z * math.sin(yaw)
        z1 = -x * math.sin(yaw) + z * math.cos(yaw)
        y2 = y * math.cos(pitch) - z1 * math.sin(pitch)
        xr = x1 * math.cos(roll) - y2 * math.sin(roll)
        yr = x1 * math.sin(roll) + y2 * math.cos(roll)
        pts = np.stack([cx + xr, cy - yr], axis=1)
        left_eye = pts[[33, 133]].mean(axis=0)
        right_eye = pts[[362, 263]].mean(axis=0)
        iris = np.vstack([np.repeat(left_eye[None], 5, axis=0), np.repeat(right_eye[None], 5, axis=0)])
        return np.vstack([pts, iris]).astype(np.float32)

    def _pose(self, person: SimPerson, cx: float, cy: float, face_h: float, t: float) -> np.ndarray:
        """33 MediaPipe pose points (x, y, visibility) for a person facing the camera."""
        pts = np.zeros((33, 3), dtype=np.float32)
        pts[:, 2] = 0.9
        shoulder_y = cy + face_h * 0.95
        half = face_h * 0.85
        upper = face_h * 0.95
        fore = face_h * 0.85
        beat = (t - person.joined_s) * 112 / 60.0
        index = int(beat // 4 + person.track_id) % len(SIM_ARM_POSES)
        target = SIM_ARM_POSES[index]
        if self._target_arms is not None and t - self._target_at < 6.0 and t - self._target_at > 0.35:
            # First fake visitor dances well, the second one only roughly.
            skill = 0.95 if person is self._people[0] else 0.55
            target = tuple(o + (g - o) * skill for o, g in zip(target, self._target_arms))
        jitter = 12 * math.sin(t * 2.3 + person.phase)
        # In the camera image the person's left side is on the image's right.
        left_shoulder = (cx + half, shoulder_y)
        right_shoulder = (cx - half, shoulder_y)

        def arm(shoulder, angle_upper, angle_fore, outward):
            a1 = math.radians(angle_upper + jitter * 0.3)
            elbow = (shoulder[0] + outward * upper * math.cos(a1), shoulder[1] - upper * math.sin(a1))
            a2 = math.radians(angle_fore + jitter * 0.3)
            wrist = (elbow[0] + outward * fore * math.cos(a2), elbow[1] - fore * math.sin(a2))
            return elbow, wrist

        le, lw = arm(left_shoulder, target[0], target[1], +1)
        re, rw = arm(right_shoulder, target[2], target[3], -1)
        pts[0, :2] = (cx, cy)
        pts[11, :2], pts[12, :2] = left_shoulder, right_shoulder
        pts[13, :2], pts[14, :2] = le, re
        pts[15, :2], pts[16, :2] = lw, rw
        pts[23, :2] = (cx + half * 0.7, shoulder_y + face_h * 2.4)
        pts[24, :2] = (cx - half * 0.7, shoulder_y + face_h * 2.4)
        for i in range(25, 33):
            pts[i, :2] = (cx, FRAME_H + 100)
            pts[i, 2] = 0.1
        for i in range(1, 11):
            pts[i, :2] = (cx, cy)
        return pts

    @staticmethod
    def _draw_person(frame: np.ndarray, body: np.ndarray, cx: float, cy: float, face_h: float) -> None:
        color = (95, 80, 92)
        cv2.ellipse(
            frame, (int(cx), int(cy)), (int(face_h * 0.36), int(face_h * 0.5)), 0, 0, 360, (120, 105, 118), -1, cv2.LINE_AA
        )
        torso = np.array([body[12, :2], body[11, :2], body[23, :2], body[24, :2]], dtype=np.int32)
        cv2.fillConvexPoly(frame, torso, color, cv2.LINE_AA)
        for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
            pa = tuple(int(v) for v in body[a, :2])
            pb = tuple(int(v) for v in body[b, :2])
            cv2.line(frame, pa, pb, color, int(face_h * 0.16), cv2.LINE_AA)
