"""Turns a stream of noisy per-frame age predictions into one calm number.

The old pipeline only accepted frames where the visitor was perfectly still,
neutral and frontal, so smiling or talking visitors often never got an age.
Here every usable frame counts, but with a quality weight: neutral, frontal,
large and still faces weigh more. The displayed value appears after the first
usable frame, only moves when the estimate changes by a clear margin, and
locks once enough good evidence has been collected.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Optional, Tuple


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def age_sample_weight(
    face_width: float,
    yaw_ratio: float,
    roll_degrees: float,
    expression: float,
    mouth_open: float,
    motion: float,
    min_face_width: float = 64.0,
    good_face_width: float = 150.0,
    max_yaw_ratio: float = 0.35,
) -> float:
    """Quality weight in [0.05, 1] for one age prediction."""
    span = max(good_face_width - min_face_width, 1.0)
    size = 0.35 + 0.65 * _clamp((face_width - min_face_width) / span)
    yaw = 1.0 - 0.8 * _clamp(yaw_ratio / max(max_yaw_ratio, 1e-6))
    roll = 1.0 - 0.5 * _clamp(roll_degrees / 30.0)
    expr = 1.0 - 0.55 * _clamp(expression / 0.8)
    mouth = 1.0 - 0.4 * _clamp(mouth_open / 0.5)
    still = 1.0 - 0.6 * _clamp(motion / 0.12)
    return _clamp(size * yaw * roll * expr * mouth * still, 0.05, 1.0)


def weighted_median(samples: Iterable[Tuple[float, float]]) -> Optional[float]:
    ordered = sorted((value, weight) for value, weight in samples if weight > 0.0)
    if not ordered:
        return None
    total = sum(weight for _, weight in ordered)
    half = total / 2.0
    running = 0.0
    for index, (value, weight) in enumerate(ordered):
        running += weight
        if running > half:
            return value
        if running == half and index + 1 < len(ordered):
            # Exactly on the boundary: average the two middle values.
            return (value + ordered[index + 1][0]) / 2.0
    return ordered[-1][0]


@dataclass
class AgeAggregatorSettings:
    window: int = 12
    change_years: float = 2.0
    lock_samples: int = 6
    lock_weight: float = 3.0
    lock_ms: int = 1500
    reset_years: float = 12.0
    reset_samples: int = 6


class AgeAggregator:
    """Per-face age state: none -> first -> locked."""

    def __init__(self, settings: Optional[AgeAggregatorSettings] = None) -> None:
        self.settings = settings or AgeAggregatorSettings()
        self.samples: Deque[Tuple[float, float]] = deque(maxlen=max(self.settings.window, 1))
        self.display: Optional[float] = None
        self.locked = False
        self.first_ms: Optional[int] = None
        self._disagree = 0

    @property
    def state(self) -> str:
        if self.display is None:
            return "none"
        return "locked" if self.locked else "first"

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def estimate(self) -> Optional[float]:
        return weighted_median(self.samples)

    def reset(self) -> None:
        self.samples.clear()
        self.display = None
        self.locked = False
        self.first_ms = None
        self._disagree = 0

    def add(self, age_years: float, weight: float, t_ms: int) -> None:
        if weight <= 0.0:
            return
        s = self.settings

        if self.locked and self.display is not None:
            # A locked value only changes if a clearly different person has
            # taken over this track (many samples far away from it).
            if abs(age_years - self.display) >= s.reset_years:
                self._disagree += 1
            else:
                self._disagree = 0
            if self._disagree >= s.reset_samples:
                self.reset()
            else:
                return

        if self.first_ms is None:
            self.first_ms = t_ms
        self.samples.append((float(age_years), float(weight)))
        estimate = self.estimate()
        if estimate is None:
            return

        if self.display is None or abs(estimate - self.display) >= s.change_years:
            self.display = estimate

        total_weight = sum(w for _, w in self.samples)
        if (
            len(self.samples) >= s.lock_samples
            and total_weight >= s.lock_weight
            and t_ms - self.first_ms >= s.lock_ms
        ):
            self.display = estimate
            self.locked = True
            self._disagree = 0
