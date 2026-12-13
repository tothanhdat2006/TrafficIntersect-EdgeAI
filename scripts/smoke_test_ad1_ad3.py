"""Smoke test for AD-1 (OverlayRenderer) and AD-3 (run_ventunoq helpers)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ventunoq import decode_yolo_to_detections, letterbox_rgb
from src.core.schema import ConflictEvent, Detection
from src.overlay_renderer import OverlayRenderer


def main() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    x, r, px, py = letterbox_rgb(img, (640, 640))
    assert x.shape == (1, 3, 640, 640)

    # Synthetic YOLO26 [1, 2, 6] output with class 2 ('car')
    fake_out = [np.array([[[100, 100, 180, 150, 0.9, 2], [200, 200, 260, 240, 0.85, 2]]], dtype=np.float32)]
    dets = decode_yolo_to_detections(0, fake_out, r, px, py)
    assert len(dets) == 2 and all(d.cls == "car" for d in dets)

    ev = ConflictEvent(frame_id=0, id_a=1, id_b=2, ttc_s=1.2, closing_mps=4.5, point_m=(12.0, 8.0))
    vis = OverlayRenderer.render(img, dets, [1, 2], [ev], fps=27.3)
    assert vis.shape == img.shape
    print("[OK] AD-1 & AD-3 smoke test passed.")


if __name__ == "__main__":
    main()
