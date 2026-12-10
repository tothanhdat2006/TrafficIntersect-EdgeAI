"""Smoke test for integrated IntersectionPipeline (Detection -> Tracker -> ConflictEvent)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration, Detection


def main() -> None:
    # Identity homography (1 px == 1 m) for synthetic collision test
    calib = Calibration(
        video_id="synthetic_cross",
        H_img_to_ground=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    )
    pipe = IntersectionPipeline(calib=calib, video_fps=10.0)

    all_events = []
    latencies = []
    # Two cars approaching (10, 10) at 5 m/s (0.5 m/frame at 10 FPS)
    for f in range(8):
        d1 = Detection(frame_id=f, cls="car", conf=0.9, xyxy_px=(f * 0.5 - 1, 9.0, f * 0.5 + 1, 11.0))
        d2 = Detection(frame_id=f, cls="car", conf=0.9, xyxy_px=(9.0, f * 0.5 - 1, 11.0, f * 0.5 + 1))
        events, lat = pipe.step(frame_id=f, detections=[d1, d2], latency_detect_ms=5.75, latency_nms_ms=1.5)
        all_events.extend(events)
        latencies.append(lat)

    assert len(all_events) >= 1, "Expected at least one ConflictEvent on converging cars"
    avg_trk = sum(l.latency_tracking for l in latencies) / len(latencies)
    avg_cnf = sum(l.latency_conflict_process for l in latencies) / len(latencies)
    print(f"[OK] Integration smoke test passed: {len(all_events)} ConflictEvents")
    print(f"     avg tracking={avg_trk:.3f} ms | avg conflict={avg_cnf:.3f} ms | sample={all_events[0]}")


if __name__ == "__main__":
    main()
