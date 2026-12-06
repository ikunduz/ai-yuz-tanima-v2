"""People in front of the screen right now, visitors today and the group record.

Only numbers are stored (data/sayac.json); no picture or face data is kept.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

log = logging.getLogger(__name__)


@dataclass
class _Seen:
    first_ms: int
    last_ms: int
    center: Tuple[float, float]
    width: float
    counted: bool = False


@dataclass
class _Gone:
    t_ms: int
    center: Tuple[float, float]
    width: float


class PeopleCounter:
    """Stable head count with hysteresis, and an approximate unique-visitor count.

    A face counts as "present" after it has been tracked for present_ms. The
    reported number only changes after the raw number has stayed the same for
    settle_ms, so it does not flicker when one detection drops for a frame.
    A visitor is counted once after visitor_ms. When a track breaks and a new
    one appears at the same spot shortly after, it is treated as the same person.
    """

    def __init__(
        self,
        present_ms: int = 600,
        settle_ms: int = 500,
        visitor_ms: int = 1500,
        rejoin_ms: int = 3000,
    ) -> None:
        self.present_ms = present_ms
        self.settle_ms = settle_ms
        self.visitor_ms = visitor_ms
        self.rejoin_ms = rejoin_ms
        self._seen: Dict[int, _Seen] = {}
        self._gone: List[_Gone] = []
        self.count = 0
        self._candidate = 0
        self._candidate_since = 0

    def update(
        self,
        faces: Iterable[Tuple[int, Tuple[float, float, float, float]]],
        now_ms: int,
    ) -> int:
        """faces: (track id, box x0, y0, x1, y1). Returns number of new visitors."""
        new_visitors = 0
        current_ids = set()
        for track_id, (x0, y0, x1, y1) in faces:
            current_ids.add(track_id)
            center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            width = max(x1 - x0, 1.0)
            seen = self._seen.get(track_id)
            if seen is None:
                seen = _Seen(first_ms=now_ms, last_ms=now_ms, center=center, width=width)
                if self._is_rejoin(center, width, now_ms):
                    seen.counted = True
                self._seen[track_id] = seen
            seen.last_ms = now_ms
            seen.center = center
            seen.width = width
            if not seen.counted and now_ms - seen.first_ms >= self.visitor_ms:
                seen.counted = True
                new_visitors += 1

        for track_id in list(self._seen):
            if track_id not in current_ids:
                seen = self._seen.pop(track_id)
                if seen.counted:
                    self._gone.append(_Gone(now_ms, seen.center, seen.width))
        self._gone = [g for g in self._gone if now_ms - g.t_ms <= self.rejoin_ms]

        raw = sum(1 for s in self._seen.values() if now_ms - s.first_ms >= self.present_ms)
        if raw != self._candidate:
            self._candidate = raw
            self._candidate_since = now_ms
        if raw != self.count and now_ms - self._candidate_since >= self.settle_ms:
            self.count = raw
        return new_visitors

    def _is_rejoin(self, center: Tuple[float, float], width: float, now_ms: int) -> bool:
        for index, gone in enumerate(self._gone):
            limit = 1.5 * max(width, gone.width)
            if math.hypot(center[0] - gone.center[0], center[1] - gone.center[1]) <= limit:
                self._gone.pop(index)
                return True
        return False


@dataclass
class CounterState:
    date: str = ""
    visitors_today: int = 0
    group_record_today: int = 0
    visitors_total: int = 0
    group_record_ever: int = 0


class CounterStore:
    """Persists the counters as a small JSON file, at most every save_every_s seconds."""

    def __init__(
        self,
        path: Path,
        today: Callable[[], str] = lambda: _dt.date.today().isoformat(),
        save_every_s: float = 10.0,
    ) -> None:
        self.path = path
        self._today = today
        self._save_every_s = save_every_s
        self._lock = threading.Lock()
        self._dirty = False
        self._last_save = 0.0
        self.state = self._load()
        self._roll_day()

    def _load(self) -> CounterState:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return CounterState(
                date=str(data.get("date", "")),
                visitors_today=int(data.get("visitors_today", 0)),
                group_record_today=int(data.get("group_record_today", 0)),
                visitors_total=int(data.get("visitors_total", 0)),
                group_record_ever=int(data.get("group_record_ever", 0)),
            )
        except FileNotFoundError:
            return CounterState()
        except Exception:
            log.exception("Sayac dosyasi okunamadi, sifirdan baslaniyor")
            return CounterState()

    def _roll_day(self) -> None:
        today = self._today()
        if self.state.date != today:
            self.state.date = today
            self.state.visitors_today = 0
            self.state.group_record_today = 0
            self._dirty = True

    def add_visitors(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            self._roll_day()
            self.state.visitors_today += count
            self.state.visitors_total += count
            self._dirty = True

    def report_group(self, people: int) -> bool:
        """Returns True when this is a new record for today."""
        with self._lock:
            self._roll_day()
            is_record = people > self.state.group_record_today
            if is_record:
                self.state.group_record_today = people
                self.state.group_record_ever = max(self.state.group_record_ever, people)
                self._dirty = True
            return is_record

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            self._roll_day()
            return {
                "date": self.state.date,
                "today": self.state.visitors_today,
                "groupRecord": self.state.group_record_today,
                "total": self.state.visitors_total,
            }

    def maybe_save(self, now_s: float, force: bool = False) -> None:
        with self._lock:
            if not self._dirty:
                return
            if not force and now_s - self._last_save < self._save_every_s:
                return
            payload = json.dumps(self.state.__dict__, ensure_ascii=False, indent=1)
            self._dirty = False
            self._last_save = now_s
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            log.exception("Sayac dosyasi yazilamadi")
