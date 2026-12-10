"""Run the proposed CT-2 rule on FLUID ground-truth trajectories of one video.

Detections and track IDs come from the dataset, so this isolates the rule itself
from detector and tracker errors. Dataset conflict labels are a reference, not truth.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.conflict import find_conflicts
from src.core.schema import FOOTPRINT_M, ConflictParams, TrackerParams

DATA = ROOT / "data/fluid/derived/derived_data"
FPS = 10.0
VEHICLES = {"car", "van", "truck", "bus", "trailer", "tricycle"}


def load(video: str):
    rows = []
    with open(DATA / "traj" / f"{video}_Traj.csv") as f:
        for r in csv.DictReader(f):
            if r["isReal"] != "1":
                continue
            cls = r["type"].replace("pedestrain", "pedestrian")
            rows.append((int(r["frame"]), int(r["id"]), cls, float(r["cx"]), float(r["cy"]),
                         float(r["w"]), float(r["h"]), float(r["cx_m"]), float(r["cy_m"])))
    return rows


def fit_homography(rows):
    px = np.float64([(r[3], r[4]) for r in rows[::50]])
    m = np.float64([(r[7], r[8]) for r in rows[::50]])
    H, _ = cv2.findHomography(px, m, cv2.RANSAC, 0.5)
    err = np.linalg.norm(cv2.perspectiveTransform(px[None], H)[0] - m, axis=1)
    return H, err


def run(rows, H, params: ConflictParams, tracker=TrackerParams(), mode="chain"):
    px = np.float64([(r[3], r[4]) for r in rows])
    ground = cv2.perspectiveTransform(px[None], H)[0]
    frames = defaultdict(list)
    for r, g in zip(rows, ground):
        frames[r[0]].append((r, g))
    hist, heading, hits = defaultdict(lambda: deque(maxlen=tracker.velocity_window)), {}, defaultdict(int)
    streak, events, cost_ms = {}, [], []
    areas = defaultdict(lambda: deque(maxlen=30))
    for frame in sorted(frames):
        ids, pos, vel, head, cls = [], [], [], [], []
        for r, g in frames[frame]:
            tid, name = r[1], r[2]
            if name not in FOOTPRINT_M:
                continue
            h = hist[tid]
            if h and frame - h[-1][0] > tracker.max_age_frames:
                h.clear()
            area = r[5] * r[6]
            cut = bool(areas[tid]) and area < tracker.min_area_ratio * np.median(areas[tid])
            areas[tid].append(area)
            if cut:
                continue
            h.append((frame, g))
            hits[tid] += 1
            if hits[tid] < params.min_hits or len(h) < 2:
                continue
            t = np.array([p[0] for p in h]) / FPS
            xy = np.array([p[1] for p in h])
            t = t - t.mean()
            v = (t @ (xy - xy.mean(0))) / (t @ t)
            if np.hypot(*v) >= tracker.heading_min_speed_mps:
                heading[tid] = np.arctan2(v[1], v[0])
            ids.append(tid)
            pos.append(g)
            vel.append(v)
            cls.append(name)
            head.append(heading.get(tid, 0.0 if r[5] >= r[6] else np.pi / 2))
        t0 = time.perf_counter()
        if mode == "chain":
            found = find_conflicts(np.array(pos), np.array(vel), np.array(head), cls, params) if ids else []
        else:  # baseline: centre distance only
            found = []
            if len(ids) > 1:
                p = np.array(pos)
                i, j = np.triu_indices(len(p), 1)
                near = np.linalg.norm(p[i] - p[j], axis=1) < 5.0
                found = [(a, b, 0.0, 0.0) for a, b in zip(i[near], j[near])]
        cost_ms.append((time.perf_counter() - t0) * 1000)
        for i, j, ttc, _ in found:
            key = tuple(sorted((ids[i], ids[j])))
            seen = [f for f in streak.get(key, []) if frame - f < params.persist_window] + [frame]
            streak[key] = seen
            if len(seen) == params.persist_hits:
                events.append((frame, key, {cls[i], cls[j]}, ttc))
    return events, np.array(cost_ms)


def labels(video: str):
    with open(DATA / "conflict" / "FIDRT_conflict.csv") as f:
        return [(int(r["Frame"]), tuple(sorted((int(r["Car 1 ID"]), int(r["Car 2 ID"])))), r["conflict_type"])
                for r in csv.DictReader(f) if r["Scene"] == f"{video}_Traj"]


def score(events, gt, window=20):
    veh = [e for e in events if e[2] <= VEHICLES]
    pairs = {e[1] for e in veh}
    found = [g for g in gt if any(e[1] == g[1] and abs(e[0] - g[0]) <= window for e in veh)]
    gt_pairs = {g[1] for g in gt}
    return {
        "recall": f"{len(found)}/{len(gt)}",
        "veh_pairs_flagged": len(pairs),
        "in_labels": len(pairs & gt_pairs),
        "pairs_with_moped_or_ped": len({e[1] for e in events} - pairs),
    }, found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="20250525_video")
    args = ap.parse_args()
    rows = load(args.video)
    H, err = fit_homography(rows)
    gt = labels(args.video)
    minutes = max(r[0] for r in rows) / FPS / 60
    print(f"{args.video}: {minutes:.1f} min, {len(rows)} detections, {len(gt)} labelled conflicts")
    print(f"homography error (m): median {np.median(err):.3f}, p95 {np.percentile(err, 95):.3f}")
    base = ConflictParams()
    configs = [("centre distance < 5 m (baseline)", base, "dist")]
    configs += [(f"TTC <= {t} s, {k} of {n}", replace(base, ttc_max_s=t, persist_hits=k, persist_window=n), "chain")
                for t in (1.5, 2.0) for k, n in ((1, 1), (2, 5), (3, 5))]
    for name, params, mode in configs:
        events, cost = run(rows, H, params, mode=mode)
        s, found = score(events, gt)
        print(f"{name:34s} {s}")
        if name == "TTC <= 2.0 s, 2 of 5":
            total, hit = defaultdict(int), defaultdict(int)
            for g in gt:
                total[g[2]] += 1
            for g in found:
                hit[g[2]] += 1
            print("   recall by type:", {k: f"{hit[k]}/{v}" for k, v in total.items()})
            print(f"   rule cost on this PC: median {np.median(cost):.2f} ms, p95 {np.percentile(cost, 95):.2f} ms")


if __name__ == "__main__":
    main()
