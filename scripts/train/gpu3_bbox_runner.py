#!/usr/bin/env python3
"""Run YOLO26n (+ ConflictNet / TTC) on NVIDIA GPU 3 with GPU NMS, GPU ConflictNet, and async prefetch."""

from __future__ import annotations

import os

# Pin CPU thread pools and GPU 3 BEFORE importing numpy / cv2 / torch.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU3_DEVICE", "3")

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

cv2.setNumThreads(2)
torch.set_num_threads(2)

_here = Path(__file__).resolve()
PROJECT_ROOT = next((p for p in _here.parents if (p / "src").is_dir()), _here.parents[2])
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector_runtime import FLUID_CLASSES, load_calibration
from src.core.conflict_net import ConflictNetPredictor, build_conflict_net
from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration, Detection
from src.frame_results import make_frame_record

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def letterbox_bgr_fast(
    bgr: np.ndarray, size_hw: tuple[int, int] = (384, 640)
) -> tuple[np.ndarray, float, int, int]:
    """Resize BGR image with aspect ratio preserved (114 padding) into NCHW uint8 RGB."""
    th, tw = size_hw
    orig_h, orig_w = bgr.shape[:2]
    r = min(tw / orig_w, th / orig_h)
    nw, nh = round(orig_w * r), round(orig_h * r)
    pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas = np.full((3, th, tw), 114, dtype=np.uint8)
    canvas[:, pad_y : pad_y + nh, pad_x : pad_x + nw] = rgb.transpose(2, 0, 1)
    return canvas, r, pad_x, pad_y


def _iter_video_frames(source_path: Path, fallback_fps: float, max_frames: int):
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {source_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = fallback_fps
    idx = 0
    prev_ts = 0.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            raw_ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if raw_ts <= 0.0 and idx > 0:
                raw_ts = (idx / fps) * 1000.0
            ts_ms = max(prev_ts, raw_ts)
            prev_ts = ts_ms
            h, w = bgr.shape[:2]
            yield idx, ts_ms, w, h, bgr, None
            idx += 1
            if max_frames > 0 and idx >= max_frames:
                break
    finally:
        cap.release()


def _list_image_files(source_dir: Path) -> list[Path]:
    return [
        Path(entry.path)
        for entry in sorted(os.scandir(source_dir), key=lambda e: e.name)
        if entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS
    ]


def _iter_dir_frames(
    files: list[Path],
    fps: float,
    max_frames: int,
    dataset_root: Path | None,
):
    for idx, img_path in enumerate(files):
        if max_frames > 0 and idx >= max_frames:
            break
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        h, w = bgr.shape[:2]
        ts_ms = (idx / fps) * 1000.0
        rel_path = (
            img_path.relative_to(dataset_root).as_posix()
            if dataset_root is not None
            else img_path.name
        )
        yield idx, ts_ms, w, h, bgr, rel_path


def _load_yolo_cuda(model_path: Path, device: torch.device, imgsz: tuple[int, int]):
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = model.float().eval().to(device)
    dummy = torch.zeros((1, 3, imgsz[0], imgsz[1]), dtype=torch.float32, device=device)
    with torch.no_grad():
        _ = model(dummy)
    torch.cuda.synchronize(device)
    return model


def _load_conflict_net_cuda(pt_path: Path, device: torch.device):
    net = build_conflict_net().eval()
    state = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net = net.to(device)
    dummy = torch.zeros((1, 12, 1, 5), dtype=torch.float32, device=device)
    with torch.no_grad():
        _ = net(dummy)
    torch.cuda.synchronize(device)
    return net


def decode_yolo_batch_gpu(
    y0: torch.Tensor,
    metas: list[tuple[int, float, int, int, float, float, int, int, str | None]],
    conf_th: float,
    iou_th: float,
) -> list[list[Detection]]:
    """Decode (B, 12, 5040) YOLO outputs using GPU batched_nms and return per-frame Detections."""
    boxes_cxcywh = y0[:, :4, :]
    scores_all = y0[:, 4:, :]
    confs_all, cids_all = scores_all.max(dim=1)  # (B, 5040)

    batch_dets: list[list[Detection]] = []
    for b, (fid, _, _, _, _, r, px, py, _) in enumerate(metas):
        confs_b = confs_all[b]
        m = confs_b > conf_th
        if not bool(m.any()):
            batch_dets.append([])
            continue

        sel_boxes = boxes_cxcywh[b, :, m]  # (4, K)
        sel_confs = confs_b[m]
        sel_cids = cids_all[b, m]

        cx, cy, bw, bh = sel_boxes[0], sel_boxes[1], sel_boxes[2], sel_boxes[3]
        xyxy = torch.stack(
            [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh],
            dim=1,
        )
        pad_t = torch.tensor([px, py, px, py], dtype=torch.float32, device=y0.device)
        xyxy = (xyxy - pad_t) / float(r)

        keep = batched_nms(xyxy, sel_confs, sel_cids, iou_th)
        if keep.numel() == 0:
            batch_dets.append([])
            continue

        xyxy_cpu = xyxy[keep].cpu().numpy()
        confs_cpu = sel_confs[keep].cpu().numpy()
        cids_cpu = sel_cids[keep].cpu().numpy()

        dets: list[Detection] = []
        for idx in range(len(xyxy_cpu)):
            cid = int(cids_cpu[idx])
            if cid >= len(FLUID_CLASSES):
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy_cpu[idx])
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            dets.append(
                Detection(
                    frame_id=fid,
                    cls=FLUID_CLASSES[cid],
                    conf=float(confs_cpu[idx]),
                    xyxy_px=(x1, y1, x2, y2),
                )
            )
        batch_dets.append(dets)
    return batch_dets


def _write_summary(
    summary_path: Path,
    *,
    source: str,
    remote_source: str,
    source_uri: str | None,
    frames: int,
    input_file_count: int,
    backend: str,
    elapsed_s: float,
    total_detections: int,
    total_conflicts: int,
    metrics: dict[str, list[float]],
) -> None:
    payload = {
        "source": source,
        "remote_source": remote_source,
        "source_uri": source_uri,
        "frames": frames,
        "input_file_count": input_file_count,
        "backend": backend,
        "elapsed_s": elapsed_s,
        "wall_fps": frames / elapsed_s if elapsed_s > 0 else 0.0,
        "total_detections": total_detections,
        "total_conflicts": total_conflicts,
        "latency_ms": {
            key: {
                "mean": float(np.mean(vals)),
                "p95": float(np.percentile(vals, 95)),
            }
            for key, vals in metrics.items()
            if vals
        },
    }
    tmp = summary_path.with_suffix(".summary.json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(summary_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Video file or image directory on GPU host")
    parser.add_argument("--output-jsonl", required=True, help="Destination JSONL path")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models/yolo26n/best.pt"))
    parser.add_argument(
        "--conflict-model",
        default=str(PROJECT_ROOT / "models/conflict_net/conflict_net.onnx"),
    )
    parser.add_argument(
        "--conflict-pt",
        default=str(PROJECT_ROOT / "models/conflict_net/conflict_net.pt"),
    )
    parser.add_argument("--conflict-mode", choices=["ttc", "ttc_dgt", "conflict_net"], default="conflict_net")
    parser.add_argument("--calib-json", default=None)
    parser.add_argument("--record-source", default=None, help="Source path written into JSONL rows")
    parser.add_argument("--source-uri", default=None)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--backend-label", default="GPU3-CUDA (NVIDIA L4, YOLO26n + ConflictNet)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    parser.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing to fall back to CPU.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    source_path = Path(args.source).resolve()
    out_jsonl = Path(args.output_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    part_jsonl = out_jsonl.with_name(out_jsonl.name + ".part")
    summary_path = out_jsonl.with_suffix(".summary.json")

    is_dir = source_path.is_dir()
    source_kind = "image_directory" if is_dir else "video"
    record_source_str = args.record_source or str(source_path)
    dataset_root = Path(args.dataset_root).resolve() if args.dataset_root else None

    if is_dir:
        dir_files = _list_image_files(source_path)
        if not dir_files:
            raise RuntimeError(f"No images found in directory: {source_path}")
        input_file_count = len(dir_files)
        frame_iter = _iter_dir_frames(dir_files, args.fps, args.max_frames, dataset_root)
    else:
        input_file_count = 1
        frame_iter = _iter_video_frames(source_path, args.fps, args.max_frames)

    if args.calib_json:
        calib = load_calibration(Path(record_source_str), Path(args.calib_json))
    else:
        calib = Calibration(
            video_id=source_path.stem,
            H_img_to_ground=(0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
        )

    cnet_pred = None
    if args.conflict_mode == "conflict_net":
        cnet_pt = Path(args.conflict_pt)
        if cnet_pt.is_file():
            cnet_gpu = _load_conflict_net_cuda(cnet_pt, device)

            def _infer_cnet_gpu(batch_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    t = torch.from_numpy(batch_np).to(device)
                    return cnet_gpu(t).cpu().numpy()

            cnet_pred = ConflictNetPredictor(infer_fn=_infer_cnet_gpu)
        else:
            cnet_pred = ConflictNetPredictor(model_path=Path(args.conflict_model))
    pipe = IntersectionPipeline(calib=calib, video_fps=args.fps, mode=args.conflict_mode, conflict_net=cnet_pred)

    size_hw = (args.imgsz[0], args.imgsz[1])
    model = _load_yolo_cuda(Path(args.model), device, size_hw)
    print(
        f"[START] {source_path.name} -> {out_jsonl.name} | device={gpu_name} | "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | batch={args.batch_size}",
        flush=True,
    )

    batch_queue: queue.Queue = queue.Queue(maxsize=4)
    stop_event = threading.Event()

    def _producer() -> None:
        canvases: list[np.ndarray] = []
        metas: list[tuple[int, float, int, int, float, float, int, int, str | None]] = []
        try:
            for fid, ts_ms, w, h, bgr, img_rel in frame_iter:
                if stop_event.is_set():
                    break
                tp0 = time.perf_counter()
                canvas, r, px, py = letterbox_bgr_fast(bgr, size_hw)
                prep_ms = (time.perf_counter() - tp0) * 1000.0
                canvases.append(canvas)
                metas.append((fid, ts_ms, w, h, prep_ms, r, px, py, img_rel))
                if len(canvases) >= args.batch_size:
                    batch_queue.put((np.stack(canvases, axis=0), metas))
                    canvases = []
                    metas = []
            if canvases and not stop_event.is_set():
                batch_queue.put((np.stack(canvases, axis=0), metas))
        except Exception as exc:
            batch_queue.put(exc)
        finally:
            batch_queue.put(None)

    producer = threading.Thread(target=_producer, daemon=True)
    producer.start()

    metrics: dict[str, list[float]] = {}
    total_detections = 0
    total_conflicts = 0
    record_idx = 0
    run_start = time.perf_counter()

    try:
        with part_jsonl.open("w", encoding="utf-8") as f_out:
            while True:
                item = batch_queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                canvases_u8, metas = item

                t0 = time.perf_counter()
                tensor = torch.from_numpy(canvases_u8).to(device).float().div_(255.0)
                with torch.no_grad():
                    y0, _ = model(tensor)
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                batch_dets = decode_yolo_batch_gpu(y0, metas, args.conf, args.iou)
                torch.cuda.synchronize(device)
                t2 = time.perf_counter()

                per_frame_detect_ms = ((t1 - t0) * 1000.0) / len(metas)
                per_frame_nms_ms = ((t2 - t1) * 1000.0) / len(metas)

                for (fid, ts_ms, w, h, prep_ms, _, _, _, img_rel), dets in zip(metas, batch_dets):
                    events, lat = pipe.step(
                        frame_id=fid,
                        detections=dets,
                        latency_detect_ms=per_frame_detect_ms,
                        latency_nms_ms=per_frame_nms_ms,
                    )
                    record = make_frame_record(
                        source=record_source_str,
                        source_kind=source_kind,
                        backend=args.backend_label,
                        record_index=record_idx,
                        frame_id=fid,
                        timestamp_ms=ts_ms,
                        image_size=(w, h),
                        conflict_mode=pipe.mode,
                        track_epoch=0,
                        preprocess_ms=prep_ms,
                        latency=lat,
                        detections=dets,
                        track_ids=pipe.last_track_ids,
                        events=events,
                    )
                    record["remote_source"] = str(source_path)
                    if args.source_uri:
                        record["source_uri"] = args.source_uri
                    if img_rel is not None:
                        record["image_path"] = img_rel
                    f_out.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                    for k, v in record["latency_ms"].items():
                        metrics.setdefault(k, []).append(v)
                    total_detections += len(dets)
                    total_conflicts += len(events)
                    record_idx += 1

            f_out.flush()
            os.fsync(f_out.fileno())
    except Exception:
        stop_event.set()
        part_jsonl.unlink(missing_ok=True)
        raise

    if record_idx == 0:
        part_jsonl.unlink(missing_ok=True)
        raise RuntimeError(f"No frames processed from {source_path}")

    part_jsonl.replace(out_jsonl)
    elapsed_s = time.perf_counter() - run_start
    _write_summary(
        summary_path,
        source=record_source_str,
        remote_source=str(source_path),
        source_uri=args.source_uri,
        frames=record_idx,
        input_file_count=input_file_count,
        backend=args.backend_label,
        elapsed_s=elapsed_s,
        total_detections=total_detections,
        total_conflicts=total_conflicts,
        metrics=metrics,
    )
    print(
        f"[DONE] {out_jsonl.name}: {record_idx} frames in {elapsed_s:.2f}s "
        f"({record_idx / elapsed_s:.2f} FPS) | dets={total_detections} conflicts={total_conflicts}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
