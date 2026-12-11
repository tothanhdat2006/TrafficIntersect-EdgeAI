"""Video/frame overlay renderer ([AI - DEFERRED] AD-1, UNLOCKED).

Directly consumes Detection and ConflictEvent from src.core.schema.
Uses Pillow (python3-pil) for zero-OpenCV compatibility on Arduino VENTUNO Q.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from src.core.schema import ConflictEvent, Detection


class OverlayRenderer:
    """Draw tracked detections and ConflictEvent alerts onto an RGB frame."""

    NORMAL_COLOR = (255, 165, 0)
    CONFLICT_COLOR = (239, 68, 68)
    TEXT_BG = (15, 23, 42)

    @classmethod
    def render(
        cls,
        image_rgb: np.ndarray,
        detections: list[Detection],
        track_ids: list[int],
        events: list[ConflictEvent],
        fps: float | None = None,
    ) -> np.ndarray:
        im = Image.fromarray(image_rgb)
        draw = ImageDraw.Draw(im)

        conflict_ids = {ev.id_a for ev in events} | {ev.id_b for ev in events}
        for det, tid in zip(detections, track_ids):
            x1, y1, x2, y2 = det.xyxy_px
            is_conflict = tid in conflict_ids
            color = cls.CONFLICT_COLOR if is_conflict else cls.NORMAL_COLOR
            width = 3 if is_conflict else 2
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            tag = f"#{tid} {det.cls} {det.conf:.2f}"
            draw.text((x1 + 2, max(0.0, y1 - 12.0)), tag, fill=color)

        status = f"Tracks: {len(detections)} | Conflicts: {len(events)}"
        if events:
            min_ttc = min(ev.ttc_s for ev in events)
            status += f" (min TTC={min_ttc:.2f}s)"
        if fps is not None:
            status += f" | {fps:.1f} FPS"

        draw.rectangle([0, 0, min(image_rgb.shape[1], 460), 22], fill=cls.TEXT_BG)
        draw.text((8, 5), status, fill=cls.CONFLICT_COLOR if events else (255, 255, 255))
        return np.asarray(im, dtype=np.uint8)
