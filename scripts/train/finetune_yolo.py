"""Finetune YOLO26n on FLUID and compare it with the COCO weights on a held-out video.

  python scripts/train/finetune_yolo.py prepare --traj data/fluid/sites --videos data/fluid/video --site FIDRT
  python scripts/train/finetune_yolo.py train --epochs 30
  python scripts/train/finetune_yolo.py eval

FLUID boxes are rotated (w = length, h = width, r = angle in radians) and label frame N
is the N-th video frame counting from 1. Both are handled in `read_labels` / `extract`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "tricycle", "van", "truck", "bus", "trailer", "pedestrian", "moped"]
# COCO id -> FLUID class, for scoring the pretrained weights.
COCO_TO_FLUID = {0: "pedestrian", 1: "moped", 2: "car", 3: "moped", 5: "bus", 7: "truck"}
# Never used for training. FIDRT 0525/0526 were used to tune the CT-2 rule, so they train.
TEST_VIDEOS = {
    "FIDRT/20250120_video",
    "FI/20250530_video-2",
    "FI/20250121_video-3",
    "TI/20250529_video-3",
}
SAVE_WIDTH = 1280
VAL_TAIL = 0.15  # last share of each training video, used only to pick the best epoch
ROOT = Path(__file__).resolve().parents[2]


def read_labels(traj_csv: Path, wanted: set[int]) -> dict[int, list[tuple[str, float, float, float, float]]]:
    """frame -> [(class, x1, y1, x2, y2)]: axis-aligned box enclosing each rotated label."""
    out = defaultdict(list)
    with open(traj_csv) as f:
        for r in csv.DictReader(f):
            frame = int(float(r["frame"]))
            if frame not in wanted or r["isReal"] != "1" or not (r["cx"] and r["w"] and r["r"]):
                continue
            cls = r["type"].strip().replace("pedestrain", "pedestrian")
            if cls not in CLASSES:
                continue
            cx, cy, w, h, a = (float(r[k]) for k in ("cx", "cy", "w", "h", "r"))
            bw = abs(w * math.cos(a)) + abs(h * math.sin(a))
            bh = abs(w * math.sin(a)) + abs(h * math.cos(a))
            out[frame].append((cls, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def extract(video: Path, traj_csv: Path, stride: int, out: Path, key: str) -> dict[str, int]:
    """Write every stride-th frame and its YOLO label file. Returns image count per split."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    labels = read_labels(traj_csv, set(range(1, total + 1, stride)))
    counts: dict[str, int] = defaultdict(int)
    for frame in range(1, total + 1):
        if not cap.grab():
            break
        if frame not in labels:
            continue
        img = cap.retrieve()[1]
        height, width = img.shape[:2]
        split = "test" if key in TEST_VIDEOS else ("val" if frame > total * (1 - VAL_TAIL) else "train")
        name = f"{key.replace('/', '_')}_{frame:06d}"
        small = cv2.resize(img, (SAVE_WIDTH, round(height * SAVE_WIDTH / width)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = []
        for cls, x1, y1, x2, y2 in labels[frame]:
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            lines.append(f"{CLASSES.index(cls)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                         f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        counts[split] += 1
    return counts


def write_data_yaml(out: Path) -> None:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")


def prepare(args) -> None:
    out = Path(args.data)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    traj_dir = Path(args.traj) / args.site / "derived_data/traj"
    for traj in sorted(traj_dir.glob("*_Traj.csv")):
        scene = traj.stem.removesuffix("_Traj")
        video = Path(args.videos) / f"{scene}.mp4"
        if not video.exists():
            print("skip, no video:", args.site, scene)
            continue
        key = f"{args.site}/{scene}"
        stride = args.test_stride if key in TEST_VIDEOS else args.stride
        print(key, "stride", stride, dict(extract(video, traj, stride, out, key)), flush=True)
    write_data_yaml(out)


def train(args) -> None:
    from ultralytics import YOLO

    YOLO(args.weights).train(
        data=str(Path(args.data) / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=8, time=args.hours, cache=args.cache or False, project=str(Path(args.runs).resolve()),
        name=args.name, exist_ok=True, seed=0, patience=15, flipud=0.5, degrees=10.0,  # top-down view
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def score(weights: str, coco: bool, args) -> dict:
    """Greedy one-to-one match at IoU >= 0.5, same procedure for both models."""
    from ultralytics import YOLO

    model = YOLO(weights)
    tp, fp, total = defaultdict(int), defaultdict(int), defaultdict(int)
    errors = []  # centre error of matched boxes, in pixels of the original 3840-wide frame
    scale = 3840 / SAVE_WIDTH
    for path in sorted((Path(args.data) / "images/test").glob("*.jpg")):
        res = model.predict(str(path), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        h, w = res.orig_shape
        gt_cls, gt = [], []
        for line in (Path(args.data) / "labels/test" / f"{path.stem}.txt").read_text().splitlines():
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            gt_cls.append(CLASSES[int(c)])
            gt.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        for c in gt_cls:
            total[c] += 1
        gt = np.array(gt).reshape(-1, 4)
        boxes = res.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        ids = res.boxes.cls.cpu().numpy().astype(int)
        names = [COCO_TO_FLUID.get(i) if coco else CLASSES[i] for i in ids]
        iou = iou_matrix(boxes, gt) if len(boxes) and len(gt) else np.zeros((len(boxes), len(gt)))
        used: set[int] = set()
        for k in np.argsort(-res.boxes.conf.cpu().numpy()):
            cls = names[k]
            if cls is None:
                continue
            free = [(iou[k, j], j) for j in range(len(gt)) if j not in used and gt_cls[j] == cls and iou[k, j] >= 0.5]
            if not free:
                fp[cls] += 1
                continue
            j = max(free)[1]
            used.add(j)
            tp[cls] += 1
            errors.append(np.hypot(*((boxes[k, :2] + boxes[k, 2:]) - (gt[j, :2] + gt[j, 2:])) / 2) * scale)
    rows = {c: {"labels": total[c], "recall": tp[c] / total[c] if total[c] else None,
                "precision": tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else None} for c in CLASSES}
    n_tp, n_fp, n = sum(tp.values()), sum(fp.values()), sum(total.values())
    rows["all"] = {"labels": n, "recall": n_tp / max(n, 1), "precision": n_tp / max(n_tp + n_fp, 1),
                   "centre_error_px_median": float(np.median(errors)) if errors else None}
    return rows


def evaluate(args) -> None:
    best = Path(args.runs) / args.name / "weights/best.pt"
    result = {"coco": score(args.weights, True, args), "finetuned": score(str(best), False, args)}
    (Path(args.runs) / args.name / "compare.json").write_text(json.dumps(result, indent=2))
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    print(f"{'class':12s} {'labels':>7s} | {'COCO R':>7s} {'P':>6s} | {'tuned R':>7s} {'P':>6s}")
    for c in CLASSES + ["all"]:
        a, b = result["coco"][c], result["finetuned"][c]
        print(f"{c:12s} {a['labels']:7d} | {fmt(a['recall']):>7s} {fmt(a['precision']):>6s} | "
              f"{fmt(b['recall']):>7s} {fmt(b['precision']):>6s}")
    for k in result:
        print(f"{k}: median centre error {fmt(result[k]['all']['centre_error_px_median'])} px (4K)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "train", "eval"])
    ap.add_argument("--data", default=str(ROOT / "data/yolo/fluid"))
    ap.add_argument("--runs", default=str(ROOT / "data/yolo/runs"))
    ap.add_argument("--name", default="yolo26n_fluid")
    ap.add_argument("--traj", default=str(ROOT / "data/fluid/sites"), help="holds <site>/derived_data/traj")
    ap.add_argument("--videos", default=str(ROOT / "data/fluid/video"))
    ap.add_argument("--site", default="FIDRT", choices=["FI", "FIDRT", "TI"])
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--test-stride", type=int, default=60)
    ap.add_argument("--weights", default=str(ROOT / "data/yolo/yolo26n.pt"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default="", choices=["", "ram", "disk"])
    ap.add_argument("--hours", type=float, default=None, help="stop training after this many hours")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    {"prepare": prepare, "train": train, "eval": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
