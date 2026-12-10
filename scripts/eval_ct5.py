"""ID stability of the proposed tracker, fed with FLUID detections of one video."""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_ct2 import VEHICLES, fit_homography, load
from src.core.schema import TrackerParams
from src.core.tracker import GreedyTracker


def main() -> None:
    rows = load("20250525_video")
    H, _ = fit_homography(rows)
    ground = cv2.perspectiveTransform(np.float64([(r[3], r[4]) for r in rows])[None], H)[0]
    frames = defaultdict(list)
    for r, g in zip(rows, ground):
        frames[r[0]].append((r[1], r[2], g))
    base = TrackerParams()
    configs = [replace(base, max_age_frames=a) for a in (3, 10, 30)]
    configs += [replace(base, match_gate_m=g) for g in (1.5, 4.0)]
    for p in configs:
        tracker, seq, cost = GreedyTracker(p), defaultdict(list), []
        for f in sorted(frames):
            items = frames[f]
            pos, cls = np.array([i[2] for i in items]), [i[1] for i in items]
            t0 = time.perf_counter()
            ids = tracker.update(f, pos, cls)
            cost.append((time.perf_counter() - t0) * 1000)
            for (gt_id, name, _), tid in zip(items, ids):
                seq[gt_id].append((name, tid))
        line = f"max_age {p.max_age_frames:2d} gate {p.match_gate_m} m:"
        for label, group in (("vehicle", VEHICLES), ("moped/ped", {"moped", "pedestrian"})):
            tr = [[t for _, t in s] for s in seq.values() if s[0][0] in group and len(s) >= 10]
            switches = sum(sum(a != b for a, b in zip(s, s[1:])) for s in tr)
            clean = sum(len(set(s)) == 1 for s in tr)
            line += f"  {label}: {clean}/{len(tr)} keep one ID, {switches} switches"
        print(f"{line}  | median {np.median(cost):.2f} ms")


if __name__ == "__main__":
    main()
