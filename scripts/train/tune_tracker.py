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
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from finetune_yolo import CLASSES, iou_matrix
from src.core import TrackerParams, create_tracker
from src.core.conflict_net import ConflictNetPredictor
from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration, Detection

DATA = ROOT / "data/fluid/sites/FIDRT/derived_data/traj"
VIDEOS = ROOT / "data/fluid/video"
GRID = {"match_gate_m": [1.0, 1.5, 2.5, 3.5, 5.0], "max_age_frames": [3, 10, 30], "velocity_window": [3, 5, 9]}


def segment(spec: str) -> tuple[str, int, int]:
    """Parse a video segment specification string.

    Args:
        spec: Segment string formatted as ``"video:first_frame:count"`` (1-indexed frames).

    Returns:
        Tuple of ``(video_name, first_frame, frame_count)``.
    """
    video, first, count = spec.split(":")
    return video, int(first), int(count)


def reference(
    video: str, first: int, count: int,
) -> tuple[dict[int, list[tuple[int, tuple[float, float, float, float]]]], np.ndarray]:
    """Load ground-truth bounding boxes and fit a homography for a video segment.

    Args:
        video: Video stem name matching ``<video>_Traj.csv`` under ``DATA``.
        first: First frame index to include (1-indexed, inclusive).
        count: Number of consecutive frames to load.

    Returns:
        Tuple of ``(frames, H)`` where ``frames`` maps ``frame_id`` to a list of
        ``(gt_track_id, (x1, y1, x2, y2))`` axis-aligned boxes in full-res pixels,
        and ``H`` is the 3x3 RANSAC image-to-ground homography matrix.
    """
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


def detect(
    model, video: str, first: int, count: int, imgsz: int, conf: float, device: str,
) -> dict[int, tuple[np.ndarray, list[str], np.ndarray]]:
    """Run YOLO detection on a video segment and rescale boxes to full resolution.

    Args:
        model: Loaded Ultralytics YOLO model instance.
        video: Video stem name matching ``<video>.mp4`` under ``VIDEOS``.
        first: First frame index to process (1-indexed).
        count: Number of consecutive frames to read.
        imgsz: Inference image size passed to ``model.predict``.
        conf: Minimum confidence threshold for returned detections.
        device: Inference device string (e.g. ``"cpu"``, ``"0"``).

    Returns:
        Mapping from ``frame_id`` to ``(boxes_xyxy, class_names, confidences)`` where
        ``boxes_xyxy`` has shape ``(N, 4)`` in original video pixels.
    """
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
        confs = res.boxes.conf.cpu().numpy()
        out[frame] = (boxes, [CLASSES[int(c)] for c in res.boxes.cls.cpu().numpy()], confs)
    return out


def run(
    dets: dict[int, tuple[np.ndarray, list[str], np.ndarray]],
    ref: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    H: np.ndarray,
    tracker_mode: str,
    tracker_params: TrackerParams,
) -> dict[str, int | float]:
    """Evaluate a tracker on cached detections against ground-truth track IDs.

    Args:
        dets: Per-frame detections mapping ``frame_id`` to ``(boxes_xyxy, cls, confs)``.
        ref: Per-frame reference tracks mapping ``frame_id`` to ``[(gt_id, box_xyxy), ...]``.
        H: 3x3 image-to-ground homography matrix used to project box centers to metres.
        tracker_mode: Registered tracker key (``"greedy"``, ``"kalman"``, or ``"bytetrack"``).
        tracker_params: Hyperparameters passed to ``create_tracker``.

    Returns:
        Dict containing ``objects``, ``id_switches``, ``one_id_objects``, and ``main_id_share``.
    """
    tracker = create_tracker(tracker_mode, tracker_params)
    seen: dict[int, list[int]] = defaultdict(list)  # reference id -> tracker ids over time
    lat_ms = []
    for frame, (boxes, cls, confs) in dets.items():
        # Filter
        if tracker_mode == "bytetrack":
            mask = confs >= tracker_params.low_conf_th
        else:
            mask = confs >= tracker_params.high_conf_th
        boxes = boxes[mask]
        cls = [c for c, keep in zip(cls, mask) if keep]
        confs = confs[mask]

        if len(boxes):
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2
            pos = cv2.perspectiveTransform(np.float64(centres)[None], H)[0]
        else:
            pos = np.empty((0, 2))

        
        t0 = time.perf_counter()
        ids = tracker.update(frame, pos, cls, confs=confs)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        gt = ref.get(frame, [])
        if not len(boxes) or not gt:
            continue
        iou = iou_matrix(boxes, np.array([g[1] for g in gt]))
        used = set()
        for d, g in sorted(zip(*np.nonzero(iou >= 0.5)), key=lambda p: -iou[p]):
            if d not in used and gt[g][0] not in used:
                if ids[d] < 0:
                    continue
                used.update((d, gt[g][0]))
                seen[gt[g][0]].append(ids[d])
    objects = [v for v in seen.values() if len(v) >= 10]  # at least 1 s of matched detections
    switches = sum(sum(a != b for a, b in zip(v, v[1:])) for v in objects)
    # share of matched detections carrying the object's most frequent tracker id
    kept = sum(Counter(v).most_common(1)[0][1] for v in objects) / max(sum(map(len, objects)), 1)
    return {
        "objects": len(objects),
        "id_switches": switches,
        "one_id_objects": sum(len(set(v)) == 1 for v in objects),
        "main_id_share": round(kept, 4),
        "latency_mean_ms": round(float(np.mean(lat_ms)), 4) if lat_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 4) if lat_ms else 0.0,
    }


def load_gt_conflicts_json(gt_json_path: Path, frame_tol: int = 2) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    """Load ground-truth conflict pairs from a ``*_gt.json`` file.

    Args:
        gt_json_path: Path to a clip GT JSON containing ``frames[idx]["conflicts"]``.
        frame_tol: Half-width frame tolerance when matching predicted events to GT peaks.

    Returns:
        Tuple ``(exact_events, tolerant_events)`` of ``(frame_id, min_id, max_id)`` sets,
        where ``frame_id`` is 1-indexed relative to the clip start.
    """
    payload = json.loads(gt_json_path.read_text(encoding="utf-8"))
    exact: set[tuple[int, int, int]] = set()
    tolerant: set[tuple[int, int, int]] = set()
    for rel_idx_str, frame_data in payload.get("frames", {}).items():
        frame_id = int(rel_idx_str) + 1
        for conflict in frame_data.get("conflicts", []):
            a, b = int(conflict[0]), int(conflict[1])
            pair = (min(a, b), max(a, b))
            exact.add((frame_id, pair[0], pair[1]))
            for offset in range(-frame_tol, frame_tol + 1):
                tolerant.add((frame_id + offset, pair[0], pair[1]))
    return exact, tolerant


def evaluate_conflict_net(
    dets: dict[int, tuple[np.ndarray, list[str], np.ndarray]],
    ref: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    H: np.ndarray,
    tracker_mode: str,
    tracker_params: TrackerParams,
    gt_exact: set[tuple[int, int, int]],
    gt_tolerant: set[tuple[int, int, int]],
    conflict_model_path: Path,
    video_fps: float = 10.0,
) -> dict[str, int | float]:
    """Measure downstream ConflictNet Precision, Recall, and F1 for a given tracker.

    Args:
        dets: Per-frame detections mapping ``frame_id`` to ``(boxes_xyxy, cls, confs)``.
        ref: Per-frame GT boxes mapping ``frame_id`` to ``[(gt_id, box_xyxy), ...]``.
        H: 3x3 image-to-ground homography matrix.
        tracker_mode: Registered tracker key (``"greedy"``, ``"kalman"``, or ``"bytetrack"``).
        tracker_params: Hyperparameters passed to ``IntersectionPipeline``.
        gt_exact: Exact ``(frame_id, id_a, id_b)`` GT conflict peak events for Recall.
        gt_tolerant: Tolerance-expanded GT conflict events for Precision.
        conflict_model_path: Path to ``conflict_net.onnx``.
        video_fps: Video frame rate in FPS.

    Returns:
        Dict with ``cnet_precision``, ``cnet_recall``, ``cnet_f1``, ``tp``, ``fp``, ``fn``.
    """
    calib = Calibration(video_id="benchmark", H_img_to_ground=tuple(float(v) for v in H.reshape(-1)))
    predictor = ConflictNetPredictor(model_path=conflict_model_path)
    pipe = IntersectionPipeline(
        calib=calib,
        video_fps=video_fps,
        tracker_params=tracker_params,
        tracker_mode=tracker_mode,
        mode="conflict_net",
        conflict_net=predictor,
    )

    pred_events: set[tuple[int, int, int]] = set()
    for frame in sorted(dets):
        boxes, cls, confs = dets[frame]
        min_conf = tracker_params.low_conf_th if tracker_mode == "bytetrack" else tracker_params.high_conf_th
        mask = confs >= min_conf
        boxes = boxes[mask]
        cls = [c for c, keep in zip(cls, mask) if keep]
        confs = confs[mask]

        det_objs = [
            Detection(frame_id=frame, cls=c, conf=float(cf), xyxy_px=tuple(float(v) for v in box))
            for box, c, cf in zip(boxes, cls, confs)
        ]
        events, _ = pipe.step(frame, det_objs)
        track_ids = pipe.last_track_ids

        # Map tracker IDs on this frame to GT track IDs via IoU >= 0.5
        tid_to_gt: dict[int, int] = {}
        gt = ref.get(frame, [])
        if len(boxes) and gt:
            iou = iou_matrix(boxes, np.array([g[1] for g in gt]))
            used = set()
            for d, g in sorted(zip(*np.nonzero(iou >= 0.5)), key=lambda p: -iou[p]):
                if d not in used and gt[g][0] not in used:
                    tid = track_ids[d]
                    if tid < 0:
                        continue
                    used.update((d, gt[g][0]))
                    tid_to_gt[tid] = gt[g][0]

        for ev in events:
            if ev.id_a in tid_to_gt and ev.id_b in tid_to_gt:
                ga, gb = tid_to_gt[ev.id_a], tid_to_gt[ev.id_b]
                pred_events.add((frame, min(ga, gb), max(ga, gb)))

    tp_prec = sum(1 for e in pred_events if e in gt_tolerant)
    fp = len(pred_events) - tp_prec
    tp_rec = sum(
        1 for (gf, ga, gb) in gt_exact
        if any((gf + d, ga, gb) in pred_events for d in range(-2, 3))
    )
    fn = len(gt_exact) - tp_rec
    precision = tp_prec / max(tp_prec + fp, 1)
    recall = tp_rec / max(tp_rec + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    return {
        "cnet_precision": round(precision, 4),
        "cnet_recall": round(recall, 4),
        "cnet_f1": round(f1, 4),
        "tp": tp_rec,
        "fp": fp,
        "fn": fn,
    }


def format_comparison_table(rows: list[dict[str, int | float | str]]) -> str:
    """Format benchmark rows into a Markdown comparison table.

    Args:
        rows: List of per-tracker metric dicts containing tracking and ConflictNet stats.

    Returns:
        Formatted Markdown table string.
    """
    headers = [
        "Tracker", "Objects", "ID Switches", "1-ID Objects",
        "Main ID Share", "Mean (ms)", "P95 (ms)", "CNet P", "CNet R", "CNet F1",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        def _fmt(key: str) -> str:
            val = r.get(key)
            return "-" if val is None else str(val)

        lines.append(
            f"| {r['tracker']} | {_fmt('objects')} | {_fmt('id_switches')} | {_fmt('one_id_objects')} "
            f"| {_fmt('main_id_share')} | {_fmt('latency_mean_ms')} | {_fmt('latency_p95_ms')} "
            f"| {_fmt('cnet_precision')} | {_fmt('cnet_recall')} | {_fmt('cnet_f1')} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Parse CLI arguments, tune or benchmark trackers, and save evaluation JSON.

    Args:
        None. Reads configuration from command-line arguments.

    Returns:
        None. Writes results to ``--out`` and prints a summary table / JSON to stdout.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tracker_mode", type=str, default="greedy")
    ap.add_argument("--benchmark", action="store_true", help="Compare greedy, kalman, and bytetrack on --test")
    ap.add_argument("--conflict-model", default=str(ROOT / "models/conflict_net/conflict_net.onnx"))
    ap.add_argument("--gt-conflicts-json", default=None, help="Optional *_gt.json for ConflictNet P/R/F1")
    ap.add_argument("--tune", default="20250526_video:15000:1200", help="video:first:count")
    ap.add_argument("--test", default="20250120_video:5000:1200")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "data/yolo/tracker_tuning.json"))
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    if args.benchmark:
        video, first, count = segment(args.test)
        ref, H = reference(video, first, count)
        dets = detect(model, video, first, count, args.imgsz, args.conf, args.device)
        gt_exact, gt_tolerant = (set(), set())
        if args.gt_conflicts_json:
            gt_exact, gt_tolerant = load_gt_conflicts_json(Path(args.gt_conflicts_json))
        cnet_path = Path(args.conflict_model)
        default = TrackerParams()

        rows: list[dict[str, int | float | str]] = []
        for mode in ("greedy", "kalman", "bytetrack"):
            row: dict[str, int | float | str] = {"tracker": mode}
            row.update(run(dets, ref, H, mode, default))
            if gt_exact and cnet_path.is_file():
                row.update(evaluate_conflict_net(dets, ref, H, mode, default, gt_exact, gt_tolerant, cnet_path))
            rows.append(row)

        table = format_comparison_table(rows)
        print(table)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"test": args.test, "results": rows}, indent=2), encoding="utf-8")
        return

    sets = {}
    for name in ("tune", "test"):
        video, first, count = segment(getattr(args, name))
        ref, H = reference(video, first, count)
        sets[name] = (detect(model, video, first, count, args.imgsz, args.conf, args.device), ref, H)
        print(name, video, first, "frames", len(sets[name][0]), flush=True)

    trials = []
    for values in itertools.product(*GRID.values()):
        params = TrackerParams(**dict(zip(GRID, values)))
        trials.append((dict(zip(GRID, values)), run(*sets["tune"], args.tracker_mode, params)))
    best, tuned = min(trials, key=lambda t: (t[1]["id_switches"], -t[1]["one_id_objects"]))
    default = TrackerParams()
    result = {
        "best_params": best,
        "tune": {"default": run(*sets["tune"], args.tracker_mode, default), "best": tuned},
        "test": {"default": run(*sets["test"], args.tracker_mode, default), "best": run(*sets["test"], args.tracker_mode, TrackerParams(**best))},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
