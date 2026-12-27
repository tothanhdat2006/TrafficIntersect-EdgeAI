"""Unit tests for src.core.conflict (physics rules and ConflictNet)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.conflict.conflict import (
    MAX_CIRCLES,
    find_conflicts,
    find_conflicts_with_dgt,
    footprint_circles,
)
from src.core.conflict.conflict_net import (
    MAX_PAIRS,
    NUM_FEATURES,
    WINDOW_T,
    ConflictNetPredictor,
    compute_pair_features_batch,
    compute_pair_step_features,
)
from src.core.schema import ConflictParams


class TestConflictPhysics(unittest.TestCase):
    def test_footprint_circles_shapes_and_padding(self) -> None:
        pos = np.array([[0.0, 0.0], [10.0, 5.0]])
        hdg = np.array([0.0, np.pi / 2])
        circ, rad = footprint_circles(pos, hdg, ["pedestrian", "trailer"])
        self.assertEqual(circ.shape, (2, MAX_CIRCLES, 2))
        self.assertEqual(rad.shape, (2,))
        # pedestrian: single circle at center
        np.testing.assert_allclose(circ[0, 0], [0.0, 0.0])
        self.assertTrue(np.isnan(circ[0, 1:]).all())
        self.assertAlmostEqual(rad[0], 0.25)
        # trailer: 14 / 2.5 -> ceil = 6 circles aligned along +y
        self.assertFalse(np.isnan(circ[1, :6]).any())
        np.testing.assert_allclose(circ[1, :, 0], 10.0, atol=1e-6)
        self.assertAlmostEqual(rad[1], 1.25)

    def test_find_conflicts_edge_cases_and_head_on(self) -> None:
        params = ConflictParams()
        self.assertEqual(find_conflicts(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros(1), ["car"], params), [])

        # Diverging vehicles -> no conflict
        pos = np.array([[0.0, 0.0], [10.0, 0.0]])
        vel = np.array([[-5.0, 0.0], [5.0, 0.0]])
        self.assertEqual(find_conflicts(pos, vel, np.array([np.pi, 0.0]), ["car", "car"], params), [])

        # Stopped vehicles -> skipped
        self.assertEqual(
            find_conflicts(pos, np.array([[0.2, 0.0], [-0.2, 0.0]]), np.array([0.0, np.pi]), ["car", "car"], params),
            [],
        )

        # Out of pregate -> skipped
        far_pos = np.array([[0.0, 0.0], [100.0, 0.0]])
        head_vel = np.array([[5.0, 0.0], [-5.0, 0.0]])
        self.assertEqual(find_conflicts(far_pos, head_vel, np.array([0.0, np.pi]), ["car", "car"], params), [])

        # Head-on collision within ttc_max_s
        hits = find_conflicts(pos, head_vel, np.array([0.0, np.pi]), ["car", "car"], params)
        self.assertEqual(len(hits), 1)
        i, j, ttc_s, closing = hits[0]
        self.assertEqual((i, j), (0, 1))
        self.assertGreater(ttc_s, 0.0)
        self.assertLessEqual(ttc_s, params.ttc_max_s)
        self.assertAlmostEqual(closing, 10.0, places=4)

    def test_find_conflicts_with_dgt(self) -> None:
        params = ConflictParams(ttc_max_s=1.0, dgt_max_s=1.5)
        self.assertEqual(
            find_conflicts_with_dgt(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros(1), ["car"], params),
            [],
        )

        # Crossing trajectories that reach (0, 0) at t=1.5s and t=2.0s (|dt|=0.5 <= 1.5)
        pos = np.array([[-9.0, 0.0], [0.0, -12.0]])
        vel = np.array([[6.0, 0.0], [0.0, 6.0]])
        hdg = np.array([0.0, np.pi / 2])
        hits = find_conflicts_with_dgt(pos, vel, hdg, ["car", "car"], params)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][:2], (0, 1))
        self.assertAlmostEqual(hits[0][2], 1.5, places=4)

        # Parallel paths -> det ~ 0 skipped
        p_par = np.array([[0.0, 0.0], [0.0, 6.0]])
        v_par = np.array([[5.0, 0.0], [5.0, 0.0]])
        self.assertEqual(find_conflicts_with_dgt(p_par, v_par, np.zeros(2), ["car", "car"], params), [])

        # Already hit by TTC -> not duplicated
        p_hit = np.array([[0.0, 0.0], [5.0, 0.0]])
        v_hit = np.array([[5.0, 0.0], [-5.0, 0.0]])
        hits_ttc = find_conflicts_with_dgt(p_hit, v_hit, np.array([0.0, np.pi]), ["car", "car"], params)
        self.assertEqual(len(hits_ttc), 1)


class TestConflictNet(unittest.TestCase):
    def test_step_and_batch_features_match(self) -> None:
        pos_a = np.array([[1.0, 2.0], [5.0, -3.0]])
        vel_a = np.array([[4.0, 0.0], [0.0, 6.0]])
        hdg_a = np.array([0.0, np.pi / 2])
        area_a = np.array([1.0, 3.0])  # > 2.0 should clip to 2.0
        pos_b = np.array([[7.0, 4.0], [2.0, 5.0]])
        vel_b = np.array([[-2.0, 1.0], [3.0, -1.0]])
        hdg_b = np.array([np.pi, -0.5])
        area_b = np.array([-0.5, 0.8])  # < 0.0 should clip to 0.0

        batch = compute_pair_features_batch(pos_a, vel_a, hdg_a, area_a, pos_b, vel_b, hdg_b, area_b)
        self.assertEqual(batch.shape, (2, NUM_FEATURES))
        for k in range(2):
            single = compute_pair_step_features(
                pos_a[k], vel_a[k], float(hdg_a[k]), float(area_a[k]),
                pos_b[k], vel_b[k], float(hdg_b[k]), float(area_b[k]),
            )
            np.testing.assert_allclose(batch[k], single, atol=1e-6)
        self.assertEqual(batch[0, 11], 0.0)
        self.assertEqual(batch[1, 10], 2.0)

    def test_predictor_empty_and_no_backend(self) -> None:
        pred = ConflictNetPredictor()
        self.assertEqual(pred.score_pairs([], []), [])
        feat = np.zeros(NUM_FEATURES, dtype=np.float32)
        self.assertEqual(pred.score_pairs([(1, 2)], [feat]), [])

    def test_predictor_infer_fn_buffering_and_cap(self) -> None:
        seen_shapes: list[tuple[int, ...]] = []

        def fake_infer(batch: np.ndarray) -> np.ndarray:
            seen_shapes.append(batch.shape)
            # First pair positive logit (~0.88), second negative (~0.12)
            out = np.full(MAX_PAIRS, -2.0, dtype=np.float32)
            out[0] = 2.0
            return out

        pred = ConflictNetPredictor(infer_fn=fake_infer, prob_th=0.5)
        pairs = [(i, i + 100) for i in range(MAX_PAIRS + 5)]
        feats = [np.full(NUM_FEATURES, float(i), dtype=np.float32) for i in range(len(pairs))]

        for _ in range(WINDOW_T + 1):
            hits = pred.score_pairs(pairs, feats)
        self.assertEqual(seen_shapes[-1], (MAX_PAIRS, NUM_FEATURES, 1, WINDOW_T))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][:2], (0, 100))
        self.assertGreater(hits[0][2], 0.85)

    def test_predictor_onnx_session_if_available(self) -> None:
        import importlib.util

        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("onnxruntime not installed")
        onnx_path = PROJECT_ROOT / "models" / "conflict_net" / "conflict_net.onnx"
        if not onnx_path.is_file():
            self.skipTest("conflict_net.onnx not present")
        pred = ConflictNetPredictor(model_path=onnx_path, prob_th=0.0)
        hits = pred.score_pairs([(1, 2)], [np.zeros(NUM_FEATURES, dtype=np.float32)])
        self.assertEqual(len(hits), 1)
        self.assertTrue(0.0 <= hits[0][2] <= 1.0)


if __name__ == "__main__":
    unittest.main()
