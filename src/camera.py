import logging
import platform
import threading
import time
from typing import Optional, Tuple

import cv2

try:
    from .config import AppConfig
except ImportError:
    from config import AppConfig

log = logging.getLogger(__name__)


class CameraSource:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.capture = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stop_requested = threading.Event()
        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._latest_frame = None
        self.frame_seq = 0
        self.last_frame_time = 0.0

    def open(self) -> None:
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if self.capture is not None:
                self.capture.release()
                self.capture = None

            self.capture = self._open_capture()
            if self.capture.isOpened():
                if getattr(self.config, "camera_mjpg", True):
                    # USB webcams only deliver 1080p at 30 fps in MJPG; raw YUY2 drops to ~5 fps.
                    self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                camera_fps = float(getattr(self.config, "camera_fps", 0) or 0)
                if camera_fps > 0:
                    self.capture.set(cv2.CAP_PROP_FPS, camera_fps)
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._start_reader()
                return

            time.sleep(0.25)

        raise RuntimeError("Camera could not be opened.")

    def _open_capture(self):
        backends = []
        if platform.system() == "Windows":
            if hasattr(cv2, "CAP_DSHOW"):
                backends.append(cv2.CAP_DSHOW)
            if hasattr(cv2, "CAP_MSMF"):
                backends.append(cv2.CAP_MSMF)
        elif platform.system() == "Darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(None)

        indices = [self.config.camera_index]
        for fallback in (0, 1, 2):
            if fallback not in indices:
                indices.append(fallback)

        for index in indices:
            for backend in backends:
                capture = (
                    cv2.VideoCapture(index, backend)
                    if backend is not None
                    else cv2.VideoCapture(index)
                )
                if capture.isOpened():
                    ok, _ = capture.read()
                    if ok:
                        self.config.camera_index = index
                        return capture
                capture.release()

        return cv2.VideoCapture()

    def read(self):
        if self.capture is None:
            return None
        if not self._frame_ready.wait(timeout=1.0):
            return None
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def read_latest(self) -> Tuple[int, Optional[object]]:
        """(sequence number, frame) of the newest frame without waiting."""
        with self._frame_lock:
            if self._latest_frame is None:
                return self.frame_seq, None
            return self.frame_seq, self._latest_frame

    def actual_size(self) -> Tuple[int, int]:
        if self.capture is None:
            return 0, 0
        return (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def release(self) -> None:
        self._stop_reader()
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _start_reader(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self._stop_requested.clear()
        self._frame_ready.clear()
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="camera-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _stop_reader(self) -> None:
        self._stop_requested.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None
        self._frame_ready.clear()
        with self._frame_lock:
            self._latest_frame = None

    def _reader_loop(self) -> None:
        while not self._stop_requested.is_set():
            if self.capture is None:
                time.sleep(0.01)
                continue

            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.01)
                continue

            with self._frame_lock:
                self._latest_frame = frame
                self.frame_seq += 1
                self.last_frame_time = time.monotonic()
            self._frame_ready.set()


class CameraSupervisor:
    """Keeps a camera running for days: reopens it when it fails or goes silent.

    read() never raises. It returns a new frame, or None while the camera is
    missing (status "waiting"), so the exhibit can show a calm waiting screen.
    """

    def __init__(self, config: AppConfig, stale_after_s: float = 3.0) -> None:
        self.config = config
        self.stale_after_s = stale_after_s
        self.camera: Optional[CameraSource] = None
        self.status = "starting"
        self.reconnects = 0
        self._next_attempt = 0.0
        self._backoff = 1.0
        self._opened_at = 0.0
        self._last_seq = 0

    def read(self, timeout_s: float = 0.5):
        now = time.monotonic()
        if self.camera is None:
            if now < self._next_attempt:
                time.sleep(min(0.1, self._next_attempt - now))
                return None
            self._try_open()
            return None

        deadline = now + timeout_s
        while True:
            seq, frame = self.camera.read_latest()
            if frame is not None and seq != self._last_seq:
                self._last_seq = seq
                self.status = "ok"
                return frame.copy()
            last = self.camera.last_frame_time or self._opened_at
            if time.monotonic() - last > self.stale_after_s:
                log.warning("Kameradan %.0f sn goruntu gelmedi, yeniden aciliyor", self.stale_after_s)
                self._drop()
                return None
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.003)

    def _try_open(self) -> None:
        camera = CameraSource(self.config)
        try:
            camera.open()
        except Exception as exc:
            camera.release()
            self.status = "waiting"
            self._next_attempt = time.monotonic() + self._backoff
            log.warning("Kamera acilamadi (%s); %.0f sn sonra tekrar denenecek", exc, self._backoff)
            self._backoff = min(self._backoff * 2.0, 10.0)
            return
        self.camera = camera
        self._opened_at = time.monotonic()
        self._last_seq = 0
        self._backoff = 1.0
        width, height = camera.actual_size()
        log.info("Kamera acildi: index %s, %dx%d", self.config.camera_index, width, height)

    def _drop(self) -> None:
        if self.camera is not None:
            try:
                self.camera.release()
            except Exception:
                log.debug("Camera release failed", exc_info=True)
        self.camera = None
        self.status = "waiting"
        self.reconnects += 1
        self._next_attempt = time.monotonic() + 1.0

    def release(self) -> None:
        if self.camera is not None:
            self.camera.release()
            self.camera = None
