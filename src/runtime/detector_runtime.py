"""Shared detector preprocessing, QNN CLI inference, NMS decoding, and calibration helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

from src.core.pipeline import COCO_TO_FLUID
from src.core.schema import Calibration, Detection

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
]
FLUID_CLASSES = ["car", "tricycle", "van", "truck", "bus", "trailer", "pedestrian", "moped"]


def detect_content_roi(
    image_rgb: np.ndarray,
    threshold: int = 15,
) -> tuple[int, int, int, int]:
    """Find the axis-aligned non-black content ROI ``(x1, y1, x2, y2)``.

    Falls back to the full image when every pixel is at or below ``threshold``.
    """
    h, w = image_rgb.shape[:2]
    mask = image_rgb.max(axis=2) > threshold
    if not np.any(mask):
        return (0, 0, w, h)
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def crop_roi(
    image_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int]]:
    """Slice ``image_rgb`` to ``roi=(x1, y1, x2, y2)`` and return ``(cropped, (x1, y1))``."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = roi
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(x1 + 1, min(int(x2), w))
    y2 = max(y1 + 1, min(int(y2), h))
    return image_rgb[y1:y2, x1:x2], (x1, y1)


def letterbox_rgb_u8(image_rgb: np.ndarray, size_hw: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Resize RGB image with aspect ratio preserved (gray 114 padding) as uint8."""
    th, tw = size_hw
    ih, iw = image_rgb.shape[:2]
    r = min(tw / iw, th / ih)
    w, h = round(iw * r), round(ih * r)
    pad_x, pad_y = (tw - w) // 2, (th - h) // 2
    if _cv2 is not None:
        resized = _cv2.resize(image_rgb, (w, h), interpolation=_cv2.INTER_LINEAR)
        canvas = _cv2.copyMakeBorder(
            resized,
            pad_y, th - h - pad_y,
            pad_x, tw - w - pad_x,
            _cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return np.ascontiguousarray(canvas, dtype=np.uint8), r, pad_x, pad_y
    im = Image.fromarray(image_rgb)
    canvas = Image.new("RGB", (tw, th), (114, 114, 114))
    canvas.paste(im.resize((w, h), Image.BILINEAR), (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), r, pad_x, pad_y


def letterbox_rgb(image_rgb: np.ndarray, size_hw: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, float, int, int]:
    """Resize RGB image with aspect ratio preserved (gray 114 padding) -> NCHW float32."""
    canvas, r, pad_x, pad_y = letterbox_rgb_u8(image_rgb, size_hw)
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1))[None].astype(np.float32) * np.float32(1.0 / 255.0)
    return x, r, pad_x, pad_y


def run_qnn_dlc(dlc_path: Path, x: np.ndarray, backend_lib: str, tmp_dir: Path) -> list[np.ndarray]:
    """Execute one tensor on Arduino VENTUNO Q via qnn-net-run."""
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_in = tmp_dir / "in.raw"
    lst = tmp_dir / "inputs.txt"
    out_dir = tmp_dir / "out"
    np.ascontiguousarray(x, dtype=np.float32).tofile(raw_in)
    lst.write_text(str(raw_in.resolve()) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "qnn-net-run",
            "--backend", backend_lib,
            "--dlc_path", str(dlc_path),
            "--input_list", str(lst),
            "--output_dir", str(out_dir),
            # Keep QNN's float32 file I/O so it handles model quantization itself.
            "--perf_profile", "burst",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res_dir = out_dir / "Result_0"
    return [np.frombuffer(p.read_bytes(), dtype=np.float32) for p in sorted(res_dir.iterdir())]


def greedy_nms_by_class(
    xyxy: np.ndarray, confs: np.ndarray, cids: np.ndarray, iou_th: float, max_candidates: int = 1000,
) -> list[int]:
    """Greedy per-class NMS with one vectorized IoU matrix instead of nested Python loops."""
    if len(confs) == 0:
        return []
    order = np.argsort(-confs, kind="stable")[:max_candidates]
    boxes, classes = xyxy[order], cids[order]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = (x2 - x1) * (y2 - y1)
    inter_w = np.maximum(np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0)
    inter_h = np.maximum(np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]), 0)
    inter = inter_w * inter_h
    union = area[:, None] + area[None, :] - inter
    suppress = (inter / np.maximum(union, 1e-6) >= iou_th) & (classes[:, None] == classes[None, :])
    removed = np.zeros(len(order), dtype=bool)
    keep: list[int] = []
    for i in range(len(order)):
        if removed[i]:
            continue
        keep.append(int(order[i]))
        removed |= suppress[i]
    return keep


def decode_yolo_to_detections(
    frame_id: int,
    outs: list[np.ndarray],
    r: float,
    pad_x: int,
    pad_y: int,
    conf_th: float = 0.25,
    iou_th: float = 0.45,
    roi_offset: tuple[int, int] = (0, 0),
) -> list[Detection]:
    """Decode YOLO26 outputs, apply per-class NMS, and map to FLUID Detection objects."""
    # 1. Decode raw model outputs into (xyxy, confs, cids) in letterbox coordinates
    num_classes = 80
    if len(outs) == 1:
        raw = np.asarray(outs[0])
        arr = raw[0] if raw.ndim >= 3 else raw
        if arr.ndim == 2 and arr.shape[1] == 6:
            # End-to-end [x1, y1, x2, y2, conf, class_id] output
            m = arr[:, 4] > conf_th
            xyxy, confs, cids = arr[m, :4], arr[m, 4], arr[m, 5].astype(int)
        else:
            # Raw YOLO head: ensure rows are anchors [N, 4 + num_classes]
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            sc = arr[:, 4:]
            num_classes = sc.shape[1]
            cids, confs = sc.argmax(1), sc.max(1)
            m = confs > conf_th
            cx, cy, bw, bh = arr[m, :4].T
            xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            cids, confs = cids[m], confs[m]
    else:
        # Split head (separate boxes and scores tensors to preserve quantization scale)
        outs_sorted = sorted((np.asarray(o).ravel() for o in outs), key=len)
        boxes = outs_sorted[0].reshape(4, -1)
        num_classes = len(outs_sorted[1]) // boxes.shape[1]
        scores = outs_sorted[1].reshape(num_classes, boxes.shape[1])
        cids, confs = scores.argmax(0), scores.max(0)
        m = confs > conf_th
        cx, cy, bw, bh = boxes[:, m]
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        cids, confs = cids[m], confs[m]

    if len(xyxy) == 0:
        return []

    # 2. Un-letterbox inside ROI space, then shift back to full-frame coordinates
    xyxy = (xyxy - np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)) / r
    ox, oy = roi_offset
    if ox or oy:
        xyxy += np.array([ox, oy, ox, oy], dtype=np.float32)

    # 3. Run per-class greedy NMS to remove duplicate overlapping boxes
    keep = greedy_nms_by_class(xyxy, confs, cids, iou_th)

    # 4. Map class IDs to FLUID taxonomy and drop degenerate boxes
    dets: list[Detection] = []
    for i in keep:
        if num_classes == len(FLUID_CLASSES):
            fluid_cls = FLUID_CLASSES[cids[i]] if cids[i] < len(FLUID_CLASSES) else None
        else:
            coco_name = COCO_NAMES[cids[i]] if cids[i] < len(COCO_NAMES) else ""
            fluid_cls = COCO_TO_FLUID.get(coco_name)
        if not fluid_cls:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        dets.append(Detection(frame_id=frame_id, cls=fluid_cls, conf=float(confs[i]), xyxy_px=(x1, y1, x2, y2)))
    return dets


def load_calibration(source: Path, calib_json: Path | None) -> Calibration:
    default_H = (0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0)
    if calib_json and calib_json.is_file():
        data = json.loads(calib_json.read_text(encoding="utf-8"))
        site = next((p.upper() for p in source.parts if p.upper() in {"FI", "FIDRT", "TI"}), None)
        if site is None and "fluid/video" in source.as_posix():
            site = "FIDRT"
        key = f"{site}/{source.stem}" if site else None
        if key in data:
            return Calibration(video_id=source.stem, H_img_to_ground=tuple(float(v) for v in data[key]))
        for key, H in data.items():
            if "/" not in key and key in source.stem:
                return Calibration(video_id=key, H_img_to_ground=tuple(float(v) for v in H))
    return Calibration(video_id=source.stem, H_img_to_ground=default_H)
