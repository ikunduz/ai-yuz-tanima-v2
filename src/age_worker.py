"""Runs the age model on its own thread so the camera loop never waits for it.

The analyzer hands over one batch at a time (all faces that are due, in a
single forward pass). If a new batch arrives while the model is busy, the
waiting batch is replaced: only the freshest frame is worth computing.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class AgeJob:
    track_id: int
    face_rgb: Optional[np.ndarray]
    body_rgb: Optional[np.ndarray]
    weight: float
    t_ms: int


@dataclass
class AgeResult:
    track_id: int
    age_years: float
    weight: float
    t_ms: int


class AgeWorker:
    def __init__(self, estimator, flip_tta: bool = True) -> None:
        self._estimator = estimator
        self._flip_tta = flip_tta
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pending: Optional[List[AgeJob]] = None
        self._results: List[AgeResult] = []
        self._busy = False
        self.last_batch_ms = 0.0
        self.last_batch_size = 0
        self.batches = 0
        self.errors = 0
        self._thread = threading.Thread(target=self._run, name="age-worker", daemon=True)
        self._thread.start()

    @property
    def device_name(self) -> str:
        return str(getattr(self._estimator, "device_name", "cpu"))

    def is_ready(self) -> bool:
        with self._lock:
            return not self._busy and self._pending is None

    def submit(self, jobs: List[AgeJob]) -> None:
        if not jobs or self._stop.is_set():
            return
        with self._lock:
            self._pending = jobs
        self._wake.set()

    def drain(self) -> List[AgeResult]:
        with self._lock:
            results, self._results = self._results, []
        return results

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _warm_up(self) -> None:
        # The first forward pass compiles kernels (seconds on GPU); do it before visitors arrive.
        started = time.perf_counter()
        try:
            dummy_face = np.zeros((128, 128, 3), dtype=np.uint8)
            dummy_body = np.zeros((256, 192, 3), dtype=np.uint8)
            self._estimator.predict_batch([(dummy_face, dummy_body)] * 2, flip_tta=self._flip_tta)
            log.info(
                "Age model ready on %s (warm-up %.0f ms)",
                self.device_name,
                (time.perf_counter() - started) * 1000.0,
            )
        except Exception:
            self.errors += 1
            log.exception("Age model warm-up failed")

    def _run(self) -> None:
        self._warm_up()
        while not self._stop.is_set():
            self._wake.wait(timeout=0.2)
            with self._lock:
                jobs = self._pending
                self._pending = None
                self._busy = jobs is not None
                self._wake.clear()
            if not jobs:
                continue
            started = time.perf_counter()
            try:
                ages = self._estimator.predict_batch(
                    [(job.face_rgb, job.body_rgb) for job in jobs],
                    flip_tta=self._flip_tta,
                )
            except Exception:  # keep the exhibit alive, log and carry on
                self.errors += 1
                log.exception("Age batch failed (%d jobs)", len(jobs))
                ages = [None] * len(jobs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            results = [
                AgeResult(job.track_id, float(age), job.weight, job.t_ms)
                for job, age in zip(jobs, ages)
                if age is not None
            ]
            with self._lock:
                self._results.extend(results)
                self._busy = False
                self.last_batch_ms = elapsed_ms
                self.last_batch_size = len(jobs)
                self.batches += 1
