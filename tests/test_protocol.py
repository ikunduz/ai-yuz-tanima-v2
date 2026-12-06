import struct
import unittest

import numpy as np

from src.protocol import LANDMARK_SCALE, decode_packet, encode_landmarks, encode_packet


class ProtocolTest(unittest.TestCase):
    def test_round_trip(self):
        points = np.array([[10.25, 20.5, 0.0], [1279.75, 719.0, 0.0]], dtype=np.float32)
        landmarks = encode_landmarks(points, scale_to_stream=1.0)
        header = {"v": 1, "faces": [{"id": 3, "label": "Mutlu ğüşiöç"}]}
        packet = encode_packet(header, landmarks, b"\xff\xd8jpeg")
        decoded_header, decoded_landmarks, jpeg = decode_packet(packet)
        self.assertEqual(decoded_header, header)
        self.assertEqual(jpeg, b"\xff\xd8jpeg")
        xy = decoded_landmarks.reshape(-1, 2) / LANDMARK_SCALE
        np.testing.assert_allclose(xy, points[:, :2], atol=1.0 / LANDMARK_SCALE)

    def test_scaling_to_stream(self):
        landmarks = encode_landmarks(np.array([[1920.0, 1080.0]]), scale_to_stream=1280 / 1920)
        self.assertEqual(landmarks.tolist(), [[1280 * LANDMARK_SCALE, 720 * LANDMARK_SCALE]])

    def test_values_are_clipped_to_int16(self):
        landmarks = encode_landmarks(np.array([[1e9, -1e9]]), scale_to_stream=1.0)
        self.assertEqual(landmarks.tolist(), [[32767, -32768]])

    def test_empty_packet(self):
        packet = encode_packet({"faces": []}, None, None)
        header, landmarks, jpeg = decode_packet(packet)
        self.assertEqual(header, {"faces": []})
        self.assertEqual(landmarks.size, 0)
        self.assertEqual(jpeg, b"")

    def test_layout_is_little_endian_lengths(self):
        packet = encode_packet({"a": 1}, np.zeros((1, 2), dtype="<i2"), b"J")
        (header_length,) = struct.unpack_from("<I", packet, 0)
        self.assertEqual(packet[4 : 4 + header_length], b'{"a":1}')
        (landmark_length,) = struct.unpack_from("<I", packet, 4 + header_length)
        self.assertEqual(landmark_length, 4)
        self.assertEqual(packet[-1:], b"J")


if __name__ == "__main__":
    unittest.main()
