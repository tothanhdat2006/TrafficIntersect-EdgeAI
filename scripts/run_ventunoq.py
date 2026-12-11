"""End-to-end application for Arduino VENTUNO Q ([AI - DEFERRED] AD-3, UNLOCKED).

Runs YOLO26n (.dlc via qnn-net-run NPU/CPU or .onnx via ONNX Runtime CPU)
-> NMS -> IntersectionPipeline (GreedyTracker + ConflictEvent) -> OverlayRenderer.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.pipeline import COCO_TO_FLUID, IntersectionPipeline
from src.core.schema import Calibration, Detection
from src.evaluation_report import EvaluationReportExporter, EvaluationResult, ProcessLatency
from src.frame_reader import FrameReader
from src.overlay_renderer import OverlayRenderer

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
]


def letterbox_rgb(image_rgb: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    """Resize RGB image with aspect ratio preserved (gray 114 padding) -> NCHW float32."""
    im = Image.fromarray(image_rgb)
    r = size / max(im.size)
    w, h = round(im.width * r), round(im.height * r)
    pad_x, pad_y = (size - w) // 2, (size - h) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im.resize((w, h), Image.BILINEAR), (pad_x, pad_y))
    x = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    return x, r, pad_x, pad_y


def run_qnn_dlc(dlc_path: Path, x: np.ndarray, backend_lib: str, tmp_dir: Path) -> list[np.ndarray]:
    """Execute one tensor on Arduino VENTUNO Q via qnn-net-run."""
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_in = tmp_dir / "in.raw"
    lst = tmp_dir / "inputs.txt"
    out_dir = tmp_dir / "out"
    x.tofile(raw_in)
    lst.write_text(str(raw_in.resolve()) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "qnn-net-run",
            "--backend", backend_lib,
            "--dlc_path", str(dlc_path),
            "--input_list", str(lst),
            "--output_dir", str(out_dir),
            "--use_native_input_files",
            "--use_native_output_files",
            "--perf_profile", "burst",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res_dir = out_dir / "Result_0"
    return [np.frombuffer(p.read_bytes(), dtype=np.float32) for p in sorted(res_dir.iterdir())]


def decode_yolo_to_detections(
    frame_id: int,
    outs: list[np.ndarray],
    r: float,
    pad_x: int,
    pad_y: int,
    conf_th: float = 0.25,
    iou_th: float = 0.45,
) -> list[Detection]:
    """Decode YOLO26 outputs, apply per-class NMS, and map to FLUID Detection objects."""
    if len(outs) == 1:
        arr = np.asarray(outs[0]).reshape(-1, 6) if outs[0].size % 6 == 0 else np.asarray(outs[0])[0]
        if arr.ndim == 2 and arr.shape[1] == 6:
            m = arr[:, 4] > conf_th
            xyxy, confs, cids = arr[m, :4], arr[m, 4], arr[m, 5].astype(int)
        else:
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            sc = arr[:, 4:]
            cids, confs = sc.argmax(1), sc.max(1)
            m = confs > conf_th
            cx, cy, bw, bh = arr[m, :4].T
            xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            cids, confs = cids[m], confs[m]
    else:
        outs_sorted = sorted((np.asarray(o).ravel() for o in outs), key=len)
        boxes = outs_sorted[0].reshape(4, -1)
        scores = outs_sorted[1].reshape(len(outs_sorted[1]) // boxes.shape[1], boxes.shape[1])
        cids, confs = scores.argmax(0), scores.max(0)
        m = confs > conf_th
        cx, cy, bw, bh = boxes[:, m]
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        cids, confs = cids[m], confs[m]

    if len(xyxy) == 0:
        return []

    xyxy = (xyxy - np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)) / r
    keep: list[int] = []
    for i in np.argsort(-confs):
        bi = xyxy[i]
        ok = True
        for j in keep:
            if cids[j] != cids[i]:
                continue
            bj = xyxy[j]
            inter = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0])) * max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
            union = (bi[2] - bi[0]) * (bi[3] - bi[1]) + (bj[2] - bj[0]) * (bj[3] - bj[1]) - inter
            if inter / max(union, 1e-6) >= iou_th:
                ok = False
                break
        if ok:
            keep.append(int(i))

    dets: list[Detection] = []
    for i in keep:
        coco_name = COCO_NAMES[cids[i]] if cids[i] < len(COCO_NAMES) else ""
        fluid_cls = COCO_TO_FLUID.get(coco_name)
        if not fluid_cls:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        dets.append(Detection(frame_id=frame_id, cls=fluid_cls, conf=float(confs[i]), xyxy_px=(x1, y1, x2, y2)))
    return dets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FLUID intersection pipeline on Arduino VENTUNO Q.")
    parser.add_argument("--source", required=True, help="Input video file or frame directory")
    parser.add_argument("--model", required=True, help="Path to .dlc or .onnx model")
    parser.add_argument("--backend", choices=["npu", "cpu", "onnx"], default="npu")
    parser.add_argument("--output-dir", default="outputs/ventunoq_demo")
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ort_sess = None
    ort_inp = ""
    if args.backend == "onnx":
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        ort_inp = ort_sess.get_inputs()[0].name

    calib = Calibration(
        video_id=Path(args.source).stem,
        H_img_to_ground=(0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0),
    )
    pipe = IntersectionPipeline(calib=calib, video_fps=10.0)
    reader = FrameReader(args.source, max_frames=args.max_frames)

    lat_list: list[ProcessLatency] = []
    for pkt in reader:
        x, r, px, py = letterbox_rgb(pkt.image_rgb, 640)
        t0 = time.perf_counter()
        if args.backend == "onnx":
            outs = ort_sess.run(None, {ort_inp: x})
        else:
            lib = "libQnnHtp.so" if args.backend == "npu" else "libQnnCpu.so"
            outs = run_qnn_dlc(model_path, x, lib, Path("tmp_qnn"))
        t1 = time.perf_counter()
        dets = decode_yolo_to_detections(pkt.frame_id, outs, r, px, py, args.conf, args.iou)
        t2 = time.perf_counter()

        events, lat = pipe.step(
            frame_id=pkt.frame_id,
            detections=dets,
            latency_detect_ms=(t1 - t0) * 1000.0,
            latency_nms_ms=(t2 - t1) * 1000.0,
        )
        lat_list.append(lat)
        tids = [0] * len(dets)
        vis = OverlayRenderer.render(pkt.image_rgb, dets, tids, events, fps=1000.0 / max(lat.total_ms, 1e-3))
        Image.fromarray(vis).save(out_dir / f"frame_{pkt.frame_id:04d}.jpg")

    avg = ProcessLatency(
        latency_detect=float(np.mean([l.latency_detect for l in lat_list])),
        latency_nms=float(np.mean([l.latency_nms for l in lat_list])),
        latency_tracking=float(np.mean([l.latency_tracking for l in lat_list])),
        latency_conflict_process=float(np.mean([l.latency_conflict_process for l in lat_list])),
    )
    res = EvaluationResult(IoU=0.0, dist_mse=0.0, latency=avg, fps=1000.0 / max(avg.total_ms, 1e-3))
    runs = {f"ventunoq_{args.backend}": res}
    EvaluationReportExporter.save_json(runs, out_dir / "ventunoq_report.json")
    print(EvaluationReportExporter.to_markdown_table(runs))


if __name__ == "__main__":
    main()
