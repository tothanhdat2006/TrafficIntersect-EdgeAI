"""How many FLUID conflict labels coincide with a truncated vehicle box?

Truncated: box area below 0.7 x the track's median area within +-5 frames of the
labelled frame. Chance level: the same test on random pairs of vehicles that are present together.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ct2 import VEHICLES, labels, load


def main() -> None:
    totals = np.zeros(2, dtype=int)
    rng = np.random.default_rng(0)
    chance_all = []
    for video in ("20250120_video", "20250525_video", "20250526_video"):
        tracks = defaultdict(dict)
        for r in load(video):
            if r[2] in VEHICLES:
                tracks[r[1]][r[0]] = r[5] * r[6]
        cut = {}
        for tid, areas in tracks.items():
            limit = 0.7 * np.median(list(areas.values()))
            cut[tid] = {f for f, a in areas.items() if a < limit}
        gt = labels(video)
        hit = sum(any(f in cut.get(t, ()) for t in pair for f in range(frame - 5, frame + 6))
                  for frame, pair, _ in gt)
        present = defaultdict(list)
        for tid, areas in tracks.items():
            for f in areas:
                present[f].append(tid)
        frames = [f for f, ids in present.items() if len(ids) >= 2]
        samples = []
        for f in rng.choice(frames, 5000):
            pair = rng.choice(present[f], 2, replace=False)
            samples.append(any(g in cut[t] for t in pair for g in range(f - 5, f + 6)))
        base = float(np.mean(samples))
        chance_all.append((base, len(gt)))
        totals += (hit, len(gt))
        print(f"{video}: {hit}/{len(gt)} labels have a truncated box; random pairs {base:.1%}")
    chance = sum(b * n for b, n in chance_all) / totals[1]
    print(f"all: {totals[0]}/{totals[1]} ({totals[0] / totals[1]:.0%}); random pairs {chance:.0%}")


if __name__ == "__main__":
    main()
