"""Domain-agnostic raw frame/video reader ([AI - IMMEDIATE]).

Supports both video files (via OpenCV) and directories of image frames (via Pillow).
Contains zero domain assumptions (no intersection, tracking, or conflict logic).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class FramePacket:
    """Raw frame container emitted by FrameReader."""

    frame_id: int
    timestamp_ms: float
    image_rgb: np.ndarray  # H x W x 3 uint8 RGB
    width: int
    height: int


class FrameReader:
    """Iterate over RGB frames from a video file or an image directory."""

    def __init__(
        self,
        source_path: str | Path,
        max_frames: int | None = None,
        stride: int = 1,
        fallback_fps: float = 30.0,
        start_frame: int = 0,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if start_frame < 0:
            raise ValueError("start_frame must be nonnegative")
        if max_frames is not None and max_frames < 1:
            raise ValueError(f"max_frames must be >= 1 or None, got {max_frames}")

        self.source_path = Path(source_path)
        self.max_frames = max_frames
        self.stride = stride
        self.fallback_fps = fallback_fps
        self.start_frame = start_frame

        if not self.source_path.exists():
            raise FileNotFoundError(f"Input source not found: {self.source_path}")

        self._is_dir = self.source_path.is_dir()

    def __iter__(self) -> Iterator[FramePacket]:
        if self._is_dir:
            yield from self._iter_image_dir()
        else:
            yield from self._iter_video_file()

    def _iter_image_dir(self) -> Iterator[FramePacket]:
        from PIL import Image

        files = sorted(
            p for p in self.source_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        emitted = 0
        for idx, img_path in enumerate(files):
            if idx < self.start_frame:
                continue
            if idx % self.stride != 0:
                continue
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            h, w = rgb.shape[:2]
            yield FramePacket(
                frame_id=idx,
                timestamp_ms=(idx / self.fallback_fps) * 1000.0,
                image_rgb=rgb,
                width=w,
                height=h,
            )
            emitted += 1
            if self.max_frames is not None and emitted >= self.max_frames:
                break

    def _iter_video_file(self) -> Iterator[FramePacket]:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "OpenCV (cv2) is required to read video files. "
                "Install `opencv-python` or extract frames into a directory."
            ) from exc

        cap = cv2.VideoCapture(str(self.source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.source_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = self.fallback_fps

        if self.start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame):
            cap.release()
            raise RuntimeError(f"Cannot seek to frame {self.start_frame}")
        if self.start_frame and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - self.start_frame) > 0.5:
            cap.release()
            raise RuntimeError("Video seek did not reach the requested frame")
        idx = self.start_frame
        emitted = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % self.stride == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if ts_ms <= 0 and idx > 0:
                        ts_ms = (idx / fps) * 1000.0
                    yield FramePacket(
                        frame_id=idx,
                        timestamp_ms=float(ts_ms),
                        image_rgb=rgb,
                        width=w,
                        height=h,
                    )
                    emitted += 1
                    if self.max_frames is not None and emitted >= self.max_frames:
                        break
                idx += 1
        finally:
            cap.release()
