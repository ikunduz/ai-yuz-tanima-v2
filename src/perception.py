"""The camera loop: camera -> face analysis (+ pose when asked) -> one packet per frame.

Runs on its own thread. Nothing here may stop the exhibit: camera loss, model
errors and bad frames are logged and recovered from, and a status packet keeps
flowing so the browser always knows what is going on.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from .config import PROJECT_ROOT, AppConfig
    from .protocol import PROTOCOL_VERSION, encode_landmarks, encode_packet
    from .visitor_counter import CounterStore, PeopleCounter
except ImportError:
    from config import PROJECT_ROOT, AppConfig
    from protocol import PROTOCOL_VERSION, encode_landmarks, encode_packet
    from visitor_counter import CounterStore, PeopleCounter

log = logging.getLogger(__name__)

# Loading the models (CUDA start-up on the first run) may take a while; after this it counts as stuck.
LOADING_GRACE_S = 180.0

EMOTION_KEYS = ("happy", "surprised", "angry", "sad", "neutral")


class PerceptionEngine:
    def __init__(
        self,
        app_config: AppConfig,
        settings: Dict[str, Any],
        counters: CounterStore,
        simulate: bool = False,
        on_packet: Optional[Callable[[], None]] = None,
    ) -> None:
        self.app_config = app_config
        self.settings = settings
        self.counters = counters
        self.simulate = simulate
        self.on_packet = on_packet
        stream = settings.get("stream", {})
        self.stream_width = int(stream.get("width", 1280))
        self.jpeg_quality = int(stream.get("jpeg_quality", 80))
        pose = settings.get("pose", {})
        self.pose_model = str(PROJECT_ROOT / pose.get("model", "models/pose_landmarker_full.task"))
        self.pose_max_people = int(pose.get("max_people", 2))
        self.people = PeopleCounter()

        self._lock = threading.Lock()
        self._packet: Optional[bytes] = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pose_until = 0.0
        self._pose_tracker = None
        self._pose_failed = False
        self._prev_faces: Dict[int, Tuple[float, float, float]] = {}
        self._sim_world = None

        self.started_at = time.monotonic()
        self.last_packet_at = 0.0
        # Set while the models load (no packets then); the watchdogs wait instead of restarting.
        self.loading_since: Optional[float] = None
        self.last_frame_at = 0.0
        self.camera_status = "starting"
        self.fps = 0.0
        self.analysis_ms = 0.0
        self.errors = 0
        self.analyzer_restarts = 0
        self.warnings: List[str] = []
        self._age_stats: Dict[str, Any] = {"device": "-", "ms": 0.0, "batch": 0, "errors": 0}

    # ── public API (thread safe) ───────────────────────────
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def latest(self) -> Tuple[int, Optional[bytes]]:
        with self._lock:
            return self._seq, self._packet

    def request_pose(self, seconds: float = 4.0) -> None:
        """The browser repeats this while the dance game runs; pose stops by itself afterwards."""
        self._pose_until = max(self._pose_until, time.monotonic() + max(0.5, min(seconds, 10.0)))

    def set_sim_target_arms(self, arms) -> None:
        if self._sim_world is not None and arms:
            self._sim_world.set_target_arms(arms, time.monotonic())

    def force_sim_people(self, count: Optional[int], kid: bool = False) -> None:
        if self._sim_world is not None:
            self._sim_world.force_people(count, kid=kid)

    def health(self) -> Dict[str, Any]:
        now = time.monotonic()
        packet_age = now - self.last_packet_at if self.last_packet_at else None
        loading_s = None if self.loading_since is None else now - self.loading_since
        loading_ok = loading_s is not None and loading_s < LOADING_GRACE_S
        return {
            "ok": loading_ok or (packet_age is not None and packet_age < 5.0),
            "loadingS": None if loading_s is None else round(loading_s, 1),
            "packetAgeS": None if packet_age is None else round(packet_age, 2),
            "camera": self.camera_status,
            "fps": round(self.fps, 1),
            "uptimeS": int(now - self.started_at),
            "errors": self.errors,
            "analyzerRestarts": self.analyzer_restarts,
            "age": self._age_stats,
            "simulate": self.simulate,
        }

    # ── loop ──────────────────────────────────────────────
    def _run(self) -> None:
        try:
            if self.simulate:
                self._run_simulation()
            else:
                self._run_camera()
        except Exception:
            # Should never happen; the server's health check will restart us.
            log.exception("Algi dongusu beklenmedik sekilde durdu")
            self.camera_status = "error"

    def _run_simulation(self) -> None:
        try:
            from .simulation import SimulatedWorld
        except ImportError:
            from simulation import SimulatedWorld
        self._sim_world = SimulatedWorld()
        self.camera_status = "sim"
        self._age_stats = {"device": "sim", "ms": 0.0, "batch": 0, "errors": 0}
        period = 1.0 / 30.0
        next_at = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            frame, faces, poses = self._sim_world.step(now)
            pose_on = now < self._pose_until
            self._tick_fps(now)
            self.last_frame_at = now
            self._publish(frame, faces, poses if pose_on else None, now)
            next_at += period
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_at = time.monotonic()

    def _run_camera(self) -> None:
        try:
            from .camera import CameraSupervisor
        except ImportError:
            from camera import CameraSupervisor
        camera = CameraSupervisor(self.app_config)
        analyzer = None
        next_analyzer_attempt = 0.0
        consecutive_errors = 0
        last_status_packet = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if analyzer is None and now >= next_analyzer_attempt:
                    analyzer = self._create_analyzer()
                    if analyzer is None:
                        next_analyzer_attempt = now + 10.0

                frame_bgr = camera.read()
                self.camera_status = camera.status if analyzer is not None else "loading"
                now = time.monotonic()
                if frame_bgr is None or analyzer is None:
                    if now - last_status_packet >= 0.5:
                        self._publish(None, [], None, now)
                        last_status_packet = now
                    continue

                self.last_frame_at = now
                self._tick_fps(now)
                started = time.perf_counter()
                faces: List[dict] = []
                poses: Optional[List[np.ndarray]] = None
                try:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    timestamp_ms = int(now * 1000)
                    analyses = analyzer.analyze(rgb)
                    faces = [self._face_from_analysis(a, index == 0) for index, a in enumerate(analyses)]
                    if now < self._pose_until:
                        poses = self._detect_pose(rgb, timestamp_ms)
                    consecutive_errors = 0
                except Exception:
                    self.errors += 1
                    consecutive_errors += 1
                    log.exception("Kare analiz edilemedi (%d. ardisik hata)", consecutive_errors)
                    if consecutive_errors >= 5:
                        log.error("Analizci yeniden kuruluyor")
                        self._close_quietly(analyzer)
                        analyzer = None
                        self.analyzer_restarts += 1
                        consecutive_errors = 0
                self.analysis_ms = (time.perf_counter() - started) * 1000.0
                if analyzer is not None:
                    self._age_stats = analyzer.age_stats()
                self._publish(frame_bgr, faces, poses, now)
        finally:
            self._close_quietly(analyzer)
            if self._pose_tracker is not None:
                self._pose_tracker.close()
            camera.release()
            self.counters.maybe_save(time.monotonic(), force=True)

    def _create_analyzer(self):
        try:
            from .analyzer import FaceAnalyzer
        except ImportError:
            from analyzer import FaceAnalyzer
        self.camera_status = "loading"
        started = time.perf_counter()
        self.loading_since = time.monotonic()
        try:
            analyzer = FaceAnalyzer(self.app_config)
        except Exception:
            self.errors += 1
            log.exception("Yuz analizcisi baslatilamadi; 10 sn sonra tekrar denenecek")
            return None
        finally:
            self.loading_since = None
            self.last_packet_at = time.monotonic()  # loading is not a hang
        log.info("Yuz analizcisi hazir (%.1f sn)", time.perf_counter() - started)
        return analyzer

    @staticmethod
    def _close_quietly(analyzer) -> None:
        if analyzer is None:
            return
        try:
            analyzer.close()
        except Exception:
            log.debug("Analyzer close failed", exc_info=True)

    def _detect_pose(self, rgb: np.ndarray, timestamp_ms: int) -> Optional[List[np.ndarray]]:
        if self._pose_failed:
            return None
        if self._pose_tracker is None:
            try:
                from .pose_tracker import create_pose_tracker
            except ImportError:
                from pose_tracker import create_pose_tracker
            self._pose_tracker = create_pose_tracker(self.pose_model, self.pose_max_people)
            if self._pose_tracker is None:
                self._pose_failed = True
                return None
        return self._pose_tracker.detect(rgb, timestamp_ms)

    def _tick_fps(self, now: float) -> None:
        if not hasattr(self, "_last_tick"):
            self._last_tick = now
            return
        dt = max(now - self._last_tick, 1e-4)
        self._last_tick = now
        instant = 1.0 / dt
        self.fps = instant if self.fps == 0.0 else self.fps * 0.9 + instant * 0.1

    def _face_from_analysis(self, analysis, primary: bool) -> dict:
        metrics = analysis.metrics
        points = analysis.points
        left_eye, right_eye = points[33], points[263]
        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        roll = math.degrees(math.atan2(dy, max(abs(dx), 1e-6)))
        return {
            "id": analysis.face_id,
            "box": tuple(float(v) for v in analysis.bbox),
            "points": points,
            "emo": {key: float(metrics.get(key, 0.0)) for key in EMOTION_KEYS},
            "label": analysis.top_label,
            "age": analysis.age_years,
            "ageState": analysis.age_state,
            "dwell": analysis.dwell_ms,
            "roll": roll,
            "mouth": float(metrics.get("mouth_open", 0.0)),
            "track": float(metrics.get("tracking_confidence", 0.0)),
            "primary": primary,
        }

    def _motion(self, face: dict) -> float:
        x0, y0, x1, y1 = face["box"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        scale = max(x1 - x0, y1 - y0, 1.0)
        previous = self._prev_faces.get(face["id"])
        self._prev_faces[face["id"]] = (cx, cy, scale)
        if previous is None:
            return 1.0
        pcx, pcy, pscale = previous
        mean_scale = max((scale + pscale) / 2.0, 1.0)
        center_motion = math.hypot(cx - pcx, cy - pcy) / mean_scale
        scale_motion = abs(scale - pscale) / mean_scale
        return max(center_motion, scale_motion * 0.85)

    def _publish(
        self,
        frame_bgr: Optional[np.ndarray],
        faces: List[dict],
        poses: Optional[List[np.ndarray]],
        now: float,
    ) -> None:
        now_ms = int(now * 1000)
        jpeg = None
        if frame_bgr is not None:
            frame_h, frame_w = frame_bgr.shape[:2]
            scale = self.stream_width / float(frame_w) if frame_w > self.stream_width else 1.0
            stream_w, stream_h = int(round(frame_w * scale)), int(round(frame_h * scale))
            small = frame_bgr if scale == 1.0 else cv2.resize(frame_bgr, (stream_w, stream_h), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            jpeg = encoded.tobytes() if ok else None
        else:
            scale, stream_w, stream_h = 1.0, 0, 0

        new_visitors = self.people.update(((f["id"], f["box"]) for f in faces), now_ms)
        self.counters.add_visitors(new_visitors)
        self.counters.maybe_save(now)
        live_ids = {f["id"] for f in faces}
        for stale in [key for key in self._prev_faces if key not in live_ids]:
            del self._prev_faces[stale]

        face_headers = []
        landmark_blocks = []
        for index, face in enumerate(faces):
            x0, y0, x1, y1 = face["box"]
            points = face["points"]
            landmark_blocks.append(encode_landmarks(points, scale))
            face_headers.append(
                {
                    "id": face["id"],
                    "box": [round(x0 * scale, 1), round(y0 * scale, 1), round(x1 * scale, 1), round(y1 * scale, 1)],
                    "n": int(len(points)),
                    "emo": {key: round(float(face["emo"].get(key, 0.0)), 3) for key in EMOTION_KEYS},
                    "label": face["label"],
                    "age": None if face["age"] is None else round(float(face["age"]), 1),
                    "ageState": face["ageState"],
                    "dwell": int(face["dwell"]),
                    "roll": round(float(face["roll"]), 1),
                    "motion": round(self._motion(face), 4),
                    "mouth": round(float(face["mouth"]), 3),
                    "track": round(float(face["track"]), 3),
                    "primary": bool(face.get("primary", index == 0)),
                }
            )

        pose_headers = None
        if poses is not None:
            pose_headers = [
                [[round(float(x) * scale, 1), round(float(y) * scale, 1), round(float(v), 2)] for x, y, v in person]
                for person in poses
            ]

        header = {
            "v": PROTOCOL_VERSION,
            "t": now_ms,
            "frame": {"w": stream_w, "h": stream_h},
            "faces": face_headers,
            "people": self.people.count,
            "pose": pose_headers,
            "stats": {
                "camera": self.camera_status,
                "fps": round(self.fps, 1),
                "analysisMs": round(self.analysis_ms, 1),
                "age": self._age_stats,
                "errors": self.errors,
                "warnings": self.warnings,
            },
            "counters": self.counters.snapshot(),
        }
        landmarks = np.concatenate(landmark_blocks) if landmark_blocks else None
        packet = encode_packet(header, landmarks, jpeg)
        with self._lock:
            self._seq += 1
            self._packet = packet
        self.last_packet_at = now
        if self.on_packet is not None:
            try:
                self.on_packet()
            except Exception:
                log.debug("on_packet callback failed", exc_info=True)
