"""Body pose (33 points per person) for the dance game, using MediaPipe Pose Landmarker.

It is created lazily and only runs while the browser asks for it, so the rest
of the time the CPU is left to face analysis.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

log = logging.getLogger(__name__)


class PoseTracker:
    def __init__(self, model_path: str, max_people: int = 2) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Poz modeli bulunamadi: {model_path}")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_poses=max_people,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = 0

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int) -> List[np.ndarray]:
        """Returns one (33, 3) array per person: x, y in frame pixels, visibility 0..1."""
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)
        self._last_ts = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        height, width = frame_rgb.shape[:2]
        people: List[np.ndarray] = []
        for landmarks in result.pose_landmarks or []:
            people.append(
                np.array(
                    [
                        (lm.x * width, lm.y * height, float(lm.visibility or 0.0))
                        for lm in landmarks
                    ],
                    dtype=np.float32,
                )
            )
        return people

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            log.debug("Pose landmarker close failed", exc_info=True)


def create_pose_tracker(model_path: str, max_people: int = 2) -> Optional[PoseTracker]:
    try:
        return PoseTracker(model_path, max_people=max_people)
    except Exception:
        log.exception("Poz izleyici baslatilamadi; dans oyunu kapali kalacak")
        return None
