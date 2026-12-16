"""Model-sized RGB input for /ws/infer: lossless or optional JPEG transport."""

from __future__ import annotations

import io
import json
import struct
import zlib

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

MAGIC = b"TIF1"


def pack_frame(rgb: np.ndarray, metadata: dict, *, compress: bool = True, jpeg_quality: int | None = None) -> bytes:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected HWC uint8 RGB")
    encoding = "zlib-rgb8" if compress else "rgb8"
    if jpeg_quality is not None:
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        encoding = "jpeg"
        if _cv2 is not None:
            ok, encoded = _cv2.imencode(
                ".jpg",
                _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR),
                [int(_cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
            )
            if not ok:
                raise ValueError("Failed to encode JPEG frame")
            payload = encoded.tobytes()
        else:
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=jpeg_quality)
            payload = buffer.getvalue()
    else:
        raw = np.ascontiguousarray(rgb).tobytes()
        payload = zlib.compress(raw, level=1) if compress else raw
    header = json.dumps({**metadata, "encoding": encoding},
                        allow_nan=False, separators=(",", ":")).encode()
    if len(header) > 65536:
        raise ValueError("Frame header is too large")
    return MAGIC + struct.pack("<I", len(header)) + header + payload


def unpack_frame(data: bytes, size_hw: tuple[int, int]) -> tuple[dict, np.ndarray]:
    if len(data) < 8 or data[:4] != MAGIC:
        raise ValueError("Expected TIF1 binary frame")
    length = struct.unpack("<I", data[4:8])[0]
    if length > 65536 or len(data) < 8 + length:
        raise ValueError("Invalid frame header length")
    header = json.loads(data[8:8 + length])
    if not isinstance(header, dict):
        raise ValueError("Frame header must be an object")
    payload = data[8 + length:]
    expected = int(size_hw[0]) * int(size_hw[1]) * 3
    if header.get("encoding") == "zlib-rgb8":
        inflater = zlib.decompressobj()
        raw = inflater.decompress(payload, expected + 1)
        if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            raise ValueError("Invalid compressed frame")
    elif header.get("encoding") == "rgb8":
        raw = payload
    elif header.get("encoding") == "jpeg":
        if _cv2 is not None:
            bgr = _cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), _cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != size_hw:
                raise ValueError("JPEG size does not match model input")
            raw = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB).tobytes()
        else:
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "JPEG" or image.size != (size_hw[1], size_hw[0]):
                    raise ValueError("JPEG size does not match model input")
                raw = np.asarray(image.convert("RGB"), dtype=np.uint8).tobytes()
    else:
        raise ValueError("Unsupported frame encoding")
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} RGB bytes, got {len(raw)}")
    return header, np.frombuffer(raw, dtype=np.uint8).reshape(*size_hw, 3)
