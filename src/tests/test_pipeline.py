"""Unit tests for src.core.pipeline and src.core.schema."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.conflict.conflict_net import ConflictNetPredictor, MAX_PAIRS
from src.core.pipeline import IntersectionPipeline, project_centers_to_ground
from src.core.schema import Calibration, ConflictParams, Detection, TrackerParams


def _identity_calib() -> Calibration:
    return Calibration(video_id="unit", H_img_to_ground=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))


class TestPipeline(unittest.TestCase):
    def test_project_centers_to_ground(self) -> None:
        calib = Calibration(video_id="u", H_img_to_ground=(0.5, 0.0, 1.0, 0.0, 0.25, 2.0, 0.0, 0.0, 1.0))
        empty = project_centers_to_ground(np.empty((0, 4)), calib)
        self.assertEqual(empty.shape, (0, 2))
        pts = project_centers_to_ground(np.array([[10.0, 20.0, 30.0, 40.0]]), calib)
        # center (20, 30) -> (11, 9.5)
        np.testing.assert_allclose(pts, [[11.0, 9.5]])

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            IntersectionPipeline(calib=_identity_calib(), mode="unknown")

    def test_ttc_head_on_emits_after_persist_hits(self) -> None:
        pipe = IntersectionPipeline(
            calib=_identity_calib(),
            video_fps=10.0,
            tracker_params=TrackerParams(match_gate_m=5.0),
            conflict_params=ConflictParams(min_hits=3, persist_hits=2, persist_window=4, ttc_max_s=3.0),
            mode="ttc",
        )
        # Two cars approaching head-on from x=0 and x=12 at 0.5 m/frame (5 m/s)
        all_events = []
        for f in range(8):
            x_a = f * 0.5
            x_b = 12.0 - f * 0.5
            dets = [
                Detection(f, "car", 0.9, (x_a - 1, -1, x_a + 1, 1)),
                Detection(f, "car", 0.9, (x_b - 1, -1, x_b + 1, 1)),
            ]
            events, lat = pipe.step(f, dets, latency_detect_ms=5.0, latency_nms_ms=1.0)
            self.assertEqual(lat.latency_detect, 5.0)
            all_events.extend(events)

        self.assertTrue(all_events)
        self.assertIsNotNone(all_events[0].ttc_s)
        self.assertIsNone(all_events[0].probability)

    def test_ttc_dgt_and_slow_heading_and_empty_frame(self) -> None:
        pipe = IntersectionPipeline(
            calib=_identity_calib(),
            video_fps=10.0,
            conflict_params=ConflictParams(min_hits=2, persist_hits=1, persist_window=3, dgt_max_s=2.0),
            mode="ttc_dgt",
        )
        events, _ = pipe.step(0, [])
        self.assertEqual(events, [])

        # Stationary cars -> hits slow-speed heading branch (< heading_min_speed_mps)
        for f in range(3):
            dets = [
                Detection(f, "car", 0.9, (0.0, 0.0, 2.0, 2.0)),
                Detection(f, "car", 0.9, (5.0, 0.0, 7.0, 2.0)),
            ]
            events, _ = pipe.step(f, dets)
            self.assertEqual(events, [])

        # Diverging pair after being tracked clears _pair_history
        pipe.enable_conflicts = False
        events, _ = pipe.step(3, [Detection(3, "car", 0.9, (0.0, 0.0, 2.0, 2.0))])
        self.assertEqual(events, [])

    def test_conflict_net_mode_and_history_pruning(self) -> None:
        flag = {"logit": 3.0}

        def fake_infer(_batch: np.ndarray) -> np.ndarray:
            out = np.full(MAX_PAIRS, -5.0, dtype=np.float32)
            out[0] = flag["logit"]
            return out

        pred = ConflictNetPredictor(infer_fn=fake_infer, prob_th=0.5)
        pipe = IntersectionPipeline(
            calib=_identity_calib(),
            video_fps=10.0,
            conflict_params=ConflictParams(min_hits=2, persist_hits=1, persist_window=2, pregate_m=30.0),
            mode="conflict_net",
            conflict_net=pred,
        )
        hits = []
        for f in range(3):
            dets = [
                Detection(f, "car", 0.9, (f * 0.5, 0.0, f * 0.5 + 2.0, 2.0)),
                Detection(f, "car", 0.9, (8.0, 0.0, 10.0, 2.0)),
            ]
            ev, _ = pipe.step(f, dets)
            hits.extend(ev)
        self.assertTrue(hits)
        self.assertIsNotNone(hits[0].probability)
        self.assertIsNone(hits[0].ttc_s)

        # Flip score negative long enough to trigger _pair_history deletion
        flag["logit"] = -5.0
        for f in range(3, 6):
            dets = [
                Detection(f, "car", 0.9, (f * 0.5, 0.0, f * 0.5 + 2.0, 2.0)),
                Detection(f, "car", 0.9, (8.0, 0.0, 10.0, 2.0)),
            ]
            ev, _ = pipe.step(f, dets)
            self.assertEqual(ev, [])
        self.assertEqual(pipe._pair_history, {})


if __name__ == "__main__":
    unittest.main()
