"""Smoke test for TTC+DGT baseline and ConflictNet feature/pipeline integration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.conflict import find_conflicts, find_conflicts_with_dgt
from src.core.conflict_net import ConflictNetPredictor, MAX_PAIRS, NUM_FEATURES, WINDOW_T
from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration, ConflictParams, Detection


def main() -> None:
    # Two perpendicular vehicles crossing (10, 10) staggered by 1.1s: TTC misses, DGT catches!
    pos = np.array([[5.0, 10.0], [10.0, -0.5]], dtype=np.float64)
    vel = np.array([[5.0, 0.0], [0.0, 5.0]], dtype=np.float64)  # ti=1.0s, tj=2.1s (DGT=1.1s)
    hdg = np.array([0.0, np.pi / 2], dtype=np.float64)
    cls = ["car", "car"]
    params = ConflictParams()

    ttc_hits = find_conflicts(pos, vel, hdg, cls, params)
    dgt_hits = find_conflicts_with_dgt(pos, vel, hdg, cls, params)
    assert len(ttc_hits) == 0 and len(dgt_hits) == 1, f"Expected DGT to catch staggered crossing: {ttc_hits}, {dgt_hits}"

    # Verify ConflictNetPredictor + IntersectionPipeline(mode="conflict_net")
    def mock_infer(batch: np.ndarray) -> np.ndarray:
        assert batch.shape == (MAX_PAIRS, NUM_FEATURES, 1, WINDOW_T)
        return np.full((MAX_PAIRS, 1), 2.0, dtype=np.float32)  # sigmoid(2.0) ~= 0.88

    calib = Calibration("test", (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    pipe = IntersectionPipeline(
        calib=calib,
        video_fps=10.0,
        mode="conflict_net",
        conflict_net=ConflictNetPredictor(infer_fn=mock_infer, prob_th=0.5),
    )
    events = []
    for f in range(8):
        d1 = Detection(f, "car", 0.9, (f * 0.5 - 1, 9.0, f * 0.5 + 1, 11.0))
        d2 = Detection(f, "car", 0.9, (9.0, f * 0.5 - 1, 11.0, f * 0.5 + 1))
        evs, _ = pipe.step(f, [d1, d2])
        events.extend(evs)
    assert len(events) >= 1
    assert all(e.probability is not None and e.ttc_s is None and e.closing_mps is None for e in events), "ConflictNet score must not be presented as TTC or closing speed"
    print(f"[OK] TTC+DGT & ConflictNet smoke test passed (DGT caught staggered crossing; ConflictNet emitted {len(events)} events).")


if __name__ == "__main__":
    main()
