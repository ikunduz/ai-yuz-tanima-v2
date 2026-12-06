import time
import unittest
from unittest import mock

import numpy as np

from src import camera as camera_module
from src.camera import CameraSupervisor
from src.config import AppConfig


class FakeCamera:
    """Stands in for CameraSource: can refuse to open and can go silent."""

    fail_opens = 0
    instances = []

    def __init__(self, config):
        self.frame_seq = 0
        self.last_frame_time = 0.0
        self.silent = False
        self.released = False
        FakeCamera.instances.append(self)

    def open(self):
        if FakeCamera.fail_opens > 0:
            FakeCamera.fail_opens -= 1
            raise RuntimeError("kamera yok")

    def release(self):
        self.released = True

    def actual_size(self):
        return 1920, 1080

    def read_latest(self):
        if not self.silent:
            self.frame_seq += 1
            self.last_frame_time = time.monotonic()
        if self.frame_seq == 0:
            return 0, None
        return self.frame_seq, np.zeros((4, 4, 3), dtype=np.uint8)


class CameraSupervisorTest(unittest.TestCase):
    def setUp(self):
        FakeCamera.fail_opens = 0
        FakeCamera.instances = []
        patcher = mock.patch.object(camera_module, "CameraSource", FakeCamera)
        patcher.start()
        self.addCleanup(patcher.stop)

    def retry_now(self, supervisor):
        supervisor._next_attempt = 0.0

    def test_waits_and_retries_when_camera_is_missing(self):
        FakeCamera.fail_opens = 2
        supervisor = CameraSupervisor(AppConfig(), stale_after_s=0.05)
        self.assertIsNone(supervisor.read())
        self.assertEqual(supervisor.status, "waiting")
        self.assertTrue(FakeCamera.instances[0].released)
        self.retry_now(supervisor)
        self.assertIsNone(supervisor.read())
        self.assertEqual(supervisor._backoff, 4.0, "backoff doubles: 1 -> 2 -> 4")
        self.retry_now(supervisor)
        supervisor.read()  # opens
        frame = supervisor.read()
        self.assertIsNotNone(frame)
        self.assertEqual(supervisor.status, "ok")
        self.assertEqual(supervisor._backoff, 1.0)

    def test_reopens_a_camera_that_goes_silent(self):
        supervisor = CameraSupervisor(AppConfig(), stale_after_s=0.05)
        supervisor.read()
        self.assertIsNotNone(supervisor.read())
        first = FakeCamera.instances[-1]
        first.silent = True
        self.assertIsNone(supervisor.read(timeout_s=0.5))
        self.assertEqual(supervisor.status, "waiting")
        self.assertEqual(supervisor.reconnects, 1)
        self.assertTrue(first.released)
        self.retry_now(supervisor)
        supervisor.read()
        self.assertIsNotNone(supervisor.read())
        self.assertIsNot(FakeCamera.instances[-1], first)

    def test_same_frame_is_not_returned_twice(self):
        supervisor = CameraSupervisor(AppConfig(), stale_after_s=5.0)
        supervisor.read()
        self.assertIsNotNone(supervisor.read())
        FakeCamera.instances[-1].silent = True
        self.assertIsNone(supervisor.read(timeout_s=0.05))
        self.assertEqual(supervisor.status, "ok", "a short pause is not a failure")


if __name__ == "__main__":
    unittest.main()
