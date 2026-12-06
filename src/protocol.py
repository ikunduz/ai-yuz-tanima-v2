"""Binary packet sent to the browser for every camera frame.

Layout (little endian), so the picture and the face data always belong together:

    uint32  header_length
    bytes   header (UTF-8 JSON)
    uint32  landmark_length (bytes)
    int16[] landmarks: x, y pairs in stream pixels * LANDMARK_SCALE, face after face
    bytes   JPEG frame (may be empty when there is no camera picture)
"""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

PROTOCOL_VERSION = 1
LANDMARK_SCALE = 4  # quarter-pixel precision fits easily in int16 for a 1280 px stream


def encode_landmarks(points: np.ndarray, scale_to_stream: float) -> np.ndarray:
    scaled = np.asarray(points, dtype=np.float32)[:, :2] * (scale_to_stream * LANDMARK_SCALE)
    return np.clip(np.rint(scaled), -32768, 32767).astype("<i2")


def encode_packet(header: Dict[str, Any], landmarks: Optional[np.ndarray], jpeg: Optional[bytes]) -> bytes:
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    landmark_bytes = b"" if landmarks is None else np.ascontiguousarray(landmarks, dtype="<i2").tobytes()
    return b"".join(
        (
            struct.pack("<I", len(header_bytes)),
            header_bytes,
            struct.pack("<I", len(landmark_bytes)),
            landmark_bytes,
            jpeg or b"",
        )
    )


def decode_packet(packet: bytes) -> Tuple[Dict[str, Any], np.ndarray, bytes]:
    (header_length,) = struct.unpack_from("<I", packet, 0)
    offset = 4
    header = json.loads(packet[offset : offset + header_length].decode("utf-8"))
    offset += header_length
    (landmark_length,) = struct.unpack_from("<I", packet, offset)
    offset += 4
    landmarks = np.frombuffer(packet[offset : offset + landmark_length], dtype="<i2")
    offset += landmark_length
    return header, landmarks, packet[offset:]
