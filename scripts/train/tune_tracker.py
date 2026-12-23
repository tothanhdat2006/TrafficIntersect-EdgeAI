"""Tune GreedyTracker parameters on the output of a detector.

Parameters are chosen on one video segment (--tune) and reported on another (--test).
Reference IDs are FLUID track IDs, matched to detections by box overlap.

  python scripts/train/tune_tracker.py --weights data/yolo/runs/yolo26n_fluid/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from finetune_yolo import CLASSES, iou_matrix
from src.core.schema import TrackerParams
from src.core.tracking.tracker import GreedyTracker

DATA = ROOT / "data/fluid/sites/FIDRT/derived_data/traj"
VIDEOS = ROOT / "data/fluid/video"
GRID = {"match_gate_m": [1.0, 1.5, 2.5, 3.5, 5.0], "max_age_frames": [3, 10, 30], "velocity_window": [3, 5, 9]}


def segment(spec: str):
    """'video:first_frame:count' -> parts. Frames count from 1."""
    video, first, count = spec.split(":")
    return video, int(first), int(count)


def reference(video: str, first: int, count: int):
    """Per frame: [(id, box)], plus the homography fitted from the same file."""
    frames, px, ground = defaultdict(list), [], []
    with open(DATA / f"{video}_Traj.csv") as f:
        for n, r in enumerate(csv.DictReader(f)):
            if not (r["cx"] and r["cx_m"] and r["w"] and r["r"]) or r["isReal"] != "1":
                continue
            cx, cy, w, h, a = (float(r[k]) for k in ("cx", "cy", "w", "h", "r"))
            if n % 100 == 0:
                px.append((cx, cy))
                ground.append((float(r["cx_m"]), float(r["cy_m"])))
            frame = int(float(r["frame"]))
            if first <= frame < first + count:
                bw = abs(w * math.cos(a)) + abs(h * math.sin(a))
                bh = abs(w * math.sin(a)) + abs(h * math.cos(a))
                frames[frame].append((int(r["id"]), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
    H, _ = cv2.findHomography(np.float64(px), np.float64(ground), cv2.RANSAC, 0.5)
    return frames, H


def detect(model, video: str, first: int, count: int, imgsz: int, conf: float, device: str):
    cap = cv2.VideoCapture(str(VIDEOS / f"{video}.mp4"))
    for _ in range(first - 1):
        cap.grab()
    out = {}
    for frame in range(first, first + count):
        ok, img = cap.read()
        if not ok:
            break
        # Same downscale as the training images.
        small = cv2.resize(img, (1280, round(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
        res = model.predict(small, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy().reshape(-1, 4) * (img.shape[1] / 1280)
        out[frame] = (boxes, [CLASSES[int(c)] for c in res.boxes.cls.cpu().numpy()])
    return out


def run(dets, ref, H, params: TrackerParams) -> dict:
    tracker = GreedyTracker(params)
    seen: dict[int, list[int]] = defaultdict(list)  # reference id -> tracker ids over time
    for frame, (boxes, cls) in dets.items():
        if len(boxes):
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2
            pos = cv2.perspectiveTransform(np.float64(centres)[None], H)[0]
        else:
            pos = np.empty((0, 2))
        ids = tracker.update(frame, pos, cls)
        gt = ref.get(frame, [])
        if not len(boxes) or not gt:
            continue
        iou = iou_matrix(boxes, np.array([g[1] for g in gt]))
        used = set()
        for d, g in sorted(zip(*np.nonzero(iou >= 0.5)), key=lambda p: -iou[p]):
            if d not in used and gt[g][0] not in used:
                used.update((d, gt[g][0]))
                seen[gt[g][0]].append(ids[d])
    objects = [v for v in seen.values() if len(v) >= 10]  # at least 1 s of matched detections
    switches = sum(sum(a != b for a, b in zip(v, v[1:])) for v in objects)
    # share of matched detections carrying the object's most frequent tracker id
    kept = sum(Counter(v).most_common(1)[0][1] for v in objects) / max(sum(map(len, objects)), 1)
    return {"objects": len(objects), "id_switches": switches,
            "one_id_objects": sum(len(set(v)) == 1 for v in objects), "main_id_share": round(kept, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tune", default="20250526_video:15000:1200", help="video:first:count")
    ap.add_argument("--test", default="20250120_video:5000:1200")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "data/yolo/tracker_tuning.json"))
    args = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(args.weights)
    sets = {}
    for name in ("tune", "test"):
        video, first, count = segment(getattr(args, name))
        ref, H = reference(video, first, count)
        sets[name] = (detect(model, video, first, count, args.imgsz, args.conf, args.device), ref, H)
        print(name, video, first, "frames", len(sets[name][0]), flush=True)

    trials = []
    for values in itertools.product(*GRID.values()):
        params = TrackerParams(**dict(zip(GRID, values)))
        trials.append((dict(zip(GRID, values)), run(*sets["tune"], params)))
    best, tuned = min(trials, key=lambda t: (t[1]["id_switches"], -t[1]["one_id_objects"]))
    default = TrackerParams()
    result = {
        "best_params": best,
        "tune": {"default": run(*sets["tune"], default), "best": tuned},
        "test": {"default": run(*sets["test"], default), "best": run(*sets["test"], TrackerParams(**best))},
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
