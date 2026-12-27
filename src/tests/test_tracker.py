"""Unit tests for GreedyTracker, KalmanTracker, and ByteTrackTracker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import create_tracker
from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration, Detection, TrackerParams
from src.core.tracking.tracker import (
    BaseTracker,
    ByteTrackTracker,
    GreedyTracker,
    KalmanTracker,
)


def _empty_pos() -> np.ndarray:
    return np.empty((0, 2), dtype=float)


class TestGreedyTracker(unittest.TestCase):
    def test_constant_velocity_keeps_id_and_tracks_velocity(self) -> None:
        trk = GreedyTracker()
        ids = []
        for f in range(6):
            pos = np.array([[f * 1.0, 2.0]], dtype=float)
            ids.append(trk.update(f, pos, ["car"])[0])

        self.assertEqual(ids, [0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(trk.tracks[0]["vel"], [1.0, 0.0], atol=1e-6)

    def test_light_class_gate_blocks_cross_match(self) -> None:
        trk = GreedyTracker()
        id_car = trk.update(0, np.array([[5.0, 5.0]]), ["car"])[0]
        id_moped = trk.update(1, np.array([[5.0, 5.0]]), ["moped"])[0]
        self.assertNotEqual(id_car, id_moped)

    def test_prunes_stale_tracks(self) -> None:
        params = TrackerParams(max_age_frames=3)
        trk = GreedyTracker(params)
        trk.update(0, np.array([[0.0, 0.0]]), ["car"])
        self.assertIn(0, trk.tracks)
        # Age = 5 > max_age_frames + 1 (= 4)
        trk.update(5, _empty_pos(), [])
        self.assertEqual(trk.tracks, {})


class TestKalmanTracker(unittest.TestCase):
    def test_predict_and_correct_math(self) -> None:
        trk = KalmanTracker()
        x0 = np.array([1.0, 2.0, 0.5, -0.5], dtype=float)
        P0 = trk.P_init.copy()

        x_pred, P_pred = trk._predict(x0, P0, num_passed_frames=2.0)
        np.testing.assert_allclose(x_pred, [2.0, 1.0, 0.5, -0.5])
        self.assertTrue(P_pred[0, 0] > P0[0, 0])

        z = np.array([2.2, 0.9], dtype=float)
        x_new, P_new = trk._correct(x_pred, P_pred, z)
        self.assertTrue(x_pred[0] < x_new[0] < z[0])
        self.assertTrue(z[1] < x_new[1] < x_pred[1])
        self.assertTrue(P_new[0, 0] < P_pred[0, 0])

    def test_empty_frames_do_not_crash(self) -> None:
        trk = KalmanTracker()
        self.assertEqual(trk.update(0, _empty_pos(), []), [])
        self.assertEqual(trk.update(1, np.array([[1.0, 1.0]]), ["car"]), [0])
        self.assertEqual(trk.update(2, _empty_pos(), []), [])

    def test_tracks_jittery_moving_car_and_keeps_pipeline_contract(self) -> None:
        rng = np.random.default_rng(42)
        trk = KalmanTracker()
        ids = []
        for f in range(15):
            true_pos = np.array([f * 1.0, 0.0], dtype=float)
            noisy_pos = true_pos + rng.normal(0.0, 0.1, size=2)
            ids.append(trk.update(f, noisy_pos[None, :], ["car"])[0])

        self.assertEqual(len(set(ids)), 1)
        state = trk.tracks[ids[0]]
        for key in ("frames", "pos", "vel", "cls", "x", "P"):
            self.assertIn(key, state)
        self.assertEqual(state["vel"].shape, (2,))
        self.assertTrue(np.all(np.isfinite(state["vel"])))
        np.testing.assert_allclose(state["vel"], [1.0, 0.0], atol=0.35)

    def test_hungarian_handles_reordered_detections(self) -> None:
        trk = KalmanTracker()
        id_a, id_b = trk.update(0, np.array([[0.0, 0.0], [10.0, 0.0]]), ["car", "car"])
        # Reverse order on next frame
        out = trk.update(1, np.array([[10.4, 0.0], [0.4, 0.0]]), ["car", "car"])
        self.assertEqual(out, [id_b, id_a])

    def test_light_class_gate_blocks_cross_match(self) -> None:
        trk = KalmanTracker()
        id_car = trk.update(0, np.array([[5.0, 5.0]]), ["car"])[0]
        id_moped = trk.update(1, np.array([[5.0, 5.0]]), ["moped"])[0]
        self.assertNotEqual(id_car, id_moped)

    def test_gate_rejects_far_detection_and_spawns_new_track(self) -> None:
        trk = KalmanTracker(TrackerParams(match_gate_m=2.5))
        id_0 = trk.update(0, np.array([[0.0, 0.0]]), ["car"])[0]
        id_1 = trk.update(1, np.array([[6.0, 0.0]]), ["car"])[0]
        self.assertNotEqual(id_0, id_1)

    def test_short_occlusion_recovery(self) -> None:
        trk = KalmanTracker(TrackerParams(max_age_frames=10, match_gate_m=2.5))
        for f in range(5):
            tid = trk.update(f, np.array([[f * 1.0, 0.0]]), ["car"])[0]
        # Skip frames 5 and 6 (occluded), reappear near predicted x=7.0 on frame 7
        self.assertEqual(trk.update(5, _empty_pos(), []), [])
        self.assertEqual(trk.update(6, _empty_pos(), []), [])
        recovered = trk.update(7, np.array([[7.0, 0.0]]), ["car"])[0]
        self.assertEqual(recovered, tid)

    def test_prunes_stale_tracks(self) -> None:
        trk = KalmanTracker(TrackerParams(max_age_frames=3))
        trk.update(0, np.array([[0.0, 0.0]]), ["car"])
        trk.update(5, _empty_pos(), [])
        self.assertEqual(trk.tracks, {})

    def test_gating_before_hungarian_prevents_far_det_stealing_match(self) -> None:
        trk = KalmanTracker(TrackerParams(match_gate_m=2.5))
        t0, t1 = trk.update(0, np.array([[2.0, 0.0], [0.0, 0.0]]), ["car", "car"])
        # D0 is closer to t0 (0.5m) than t1 (1.5m); D1 is far out-of-gate for both
        # (18m from t0, 20m from t1). Without pre-gating, Hungarian picks t0->D1
        # (dropped by gate) and t1->D0 because 18.0 + 1.5 < 0.5 + 20.0.
        out = trk.update(1, np.array([[1.5, 0.0], [20.0, 0.0]]), ["car", "car"])
        self.assertEqual(out[0], t0)
        self.assertNotEqual(out[1], t0)
        self.assertNotEqual(out[1], t1)


class TestByteTrackTracker(unittest.TestCase):
    def test_none_confs_falls_back_to_kalman(self) -> None:
        trk = ByteTrackTracker()
        id_0 = trk.update(0, np.array([[0.0, 0.0]]), ["car"], confs=None)[0]
        id_1 = trk.update(1, np.array([[0.8, 0.0]]), ["car"], confs=None)[0]
        self.assertEqual(id_0, id_1)

    def test_low_conf_detection_rescues_occluded_track(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        ids = []
        for f in range(5):
            ids.append(trk.update(f, np.array([[f * 1.0, 0.0]]), ["moped"], np.array([0.85]))[0])
        # Frame 5: confidence drops into [0.10, 0.25)
        low_id = trk.update(5, np.array([[5.1, 0.0]]), ["moped"], np.array([0.15]))[0]
        # Frame 6: confidence recovers
        hi_id = trk.update(6, np.array([[6.0, 0.0]]), ["moped"], np.array([0.80]))[0]

        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(low_id, ids[0])
        self.assertEqual(hi_id, ids[0])

    def test_low_conf_does_not_spawn_ghost_track(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        out = trk.update(0, np.array([[3.0, 4.0]]), ["car"], np.array([0.15]))
        self.assertEqual(out, [-1])
        self.assertEqual(len(trk.tracks), 0)

    def test_below_low_conf_threshold_is_ignored(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        tid = trk.update(0, np.array([[0.0, 0.0]]), ["car"], np.array([0.90]))[0]
        out = trk.update(1, np.array([[0.1, 0.0]]), ["car"], np.array([0.05]))
        self.assertEqual(out, [-1])
        self.assertEqual(trk.tracks[tid]["frames"], [0])

    def test_stage1_matched_track_not_overwritten_by_stage2(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        tid = trk.update(0, np.array([[0.0, 0.0]]), ["car"], np.array([0.90]))[0]
        # One high-conf and one low-conf near the same track
        pos = np.array([[0.2, 0.0], [0.1, 0.0]])
        cls = ["car", "car"]
        confs = np.array([0.85, 0.15])
        out = trk.update(1, pos, cls, confs)
        self.assertEqual(out, [tid, -1])
        self.assertEqual(len(trk.tracks), 1)

    def test_stage2_respects_light_class_gate(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        trk.update(0, np.array([[2.0, 2.0]]), ["moped"], np.array([0.80]))
        # Low-conf car at the same spot must not match the moped track
        out = trk.update(1, np.array([[2.0, 2.0]]), ["car"], np.array([0.15]))
        self.assertEqual(out, [-1])

    def test_mixed_unmatched_high_spawns_and_low_ignored(self) -> None:
        trk = ByteTrackTracker(TrackerParams(high_conf_th=0.25, low_conf_th=0.10))
        tid0 = trk.update(0, np.array([[0.0, 0.0]]), ["car"], np.array([0.90]))[0]
        pos = np.array([[0.2, 0.0], [20.0, 20.0], [50.0, 50.0]])
        cls = ["car", "car", "car"]
        confs = np.array([0.80, 0.75, 0.15])
        out = trk.update(1, pos, cls, confs)
        self.assertEqual(out[0], tid0)
        self.assertGreaterEqual(out[1], 0)
        self.assertNotEqual(out[1], tid0)
        self.assertEqual(out[2], -1)
        self.assertEqual(len(trk.tracks), 2)


class TestTrackerFactory(unittest.TestCase):
    def test_base_tracker_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            BaseTracker()  # type: ignore[abstract]

    def test_create_tracker_returns_expected_subclasses(self) -> None:
        params = TrackerParams(match_gate_m=3.0)
        for mode, cls in (
            ("greedy", GreedyTracker),
            ("kalman", KalmanTracker),
            ("bytetrack", ByteTrackTracker),
        ):
            trk = create_tracker(mode, params)
            self.assertIsInstance(trk, BaseTracker)
            self.assertIsInstance(trk, cls)
            self.assertEqual(trk.p.match_gate_m, 3.0)

    def test_create_tracker_rejects_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            create_tracker("unknown_mode")


class TestIntersectionPipelineTracker(unittest.TestCase):
    def _calib(self) -> Calibration:
        return Calibration(
            video_id="unit_test",
            H_img_to_ground=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        )

    def test_pipeline_supports_all_tracker_modes_and_ignores_untracked(self) -> None:
        for mode in ("greedy", "kalman", "bytetrack"):
            pipe = IntersectionPipeline(calib=self._calib(), tracker_mode=mode)
            det_hi = Detection(frame_id=0, cls="car", conf=0.90, xyxy_px=(0.0, 0.0, 2.0, 2.0))
            det_lo = Detection(frame_id=0, cls="car", conf=0.15, xyxy_px=(20.0, 20.0, 22.0, 22.0))
            events, _ = pipe.step(frame_id=0, detections=[det_hi, det_lo])
            self.assertEqual(events, [])
            self.assertGreaterEqual(pipe.last_track_ids[0], 0)
            if mode == "bytetrack":
                self.assertEqual(pipe.last_track_ids[1], -1)


if __name__ == "__main__":
    unittest.main()
