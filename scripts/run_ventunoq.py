"""End-to-end application for Arduino VENTUNO Q ([AI - DEFERRED] AD-3, UNLOCKED).

Runs YOLO26n (.dlc via qnn-net-run NPU/CPU or .onnx via ONNX Runtime CPU)
-> NMS -> IntersectionPipeline (GreedyTracker + ConflictEvent) -> OverlayRenderer -> MP4.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.conflict_net import ConflictNetPredictor
from src.core.pipeline import COCO_TO_FLUID, IntersectionPipeline
from src.core.schema import Calibration, Detection
from src.evaluation_report import EvaluationReportExporter, EvaluationResult, ProcessLatency
from src.frame_reader import FrameReader
from src.overlay_renderer import OverlayRenderer

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
]
FLUID_CLASSES = ["car", "tricycle", "van", "truck", "bus", "trailer", "pedestrian", "moped"]


def letterbox_rgb(image_rgb: np.ndarray, size_hw: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, float, int, int]:
    """Resize RGB image with aspect ratio preserved (gray 114 padding) -> NCHW float32."""
    th, tw = size_hw
    im = Image.fromarray(image_rgb)
    r = min(tw / im.width, th / im.height)
    w, h = round(im.width * r), round(im.height * r)
    pad_x, pad_y = (tw - w) // 2, (th - h) // 2
    canvas = Image.new("RGB", (tw, th), (114, 114, 114))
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
    num_classes = 80
    if len(outs) == 1:
        raw = np.asarray(outs[0])
        arr = raw[0] if raw.ndim >= 3 else raw
        if arr.ndim == 2 and arr.shape[1] == 6:
            m = arr[:, 4] > conf_th
            xyxy, confs, cids = arr[m, :4], arr[m, 4], arr[m, 5].astype(int)
        else:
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


def export_demo_video(frame_paths: list[Path], out_video: Path, fps: float = 10.0) -> bool:
    """Assemble rendered overlay frames into an MP4 video (OpenCV or ffmpeg fallback)."""
    if not frame_paths:
        return False
    out_video.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        first = cv2.imread(str(frame_paths[0]))
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for fp in frame_paths:
            writer.write(cv2.imread(str(fp)))
        writer.release()
        return out_video.is_file()
    except ImportError:
        pass

    if shutil.which("ffmpeg"):
        pattern = str(frame_paths[0].parent / "frame_%04d.jpg")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_video)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_video.is_file()

    print("[WARN] Neither cv2 nor ffmpeg found; kept rendered frames as JPG only.")
    return False


def load_calibration(source: Path, calib_json: Path | None) -> Calibration:
    default_H = (0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0)
    if calib_json and calib_json.is_file():
        data = json.loads(calib_json.read_text(encoding="utf-8"))
        for key, H in data.items():
            if key in source.stem:
                return Calibration(video_id=key, H_img_to_ground=tuple(float(v) for v in H))
    return Calibration(video_id=source.stem, H_img_to_ground=default_H)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FLUID intersection pipeline on Arduino VENTUNO Q.")
    parser.add_argument("--source", required=True, help="Input video file or frame directory")
    parser.add_argument("--model", required=True, help="Path to .dlc or .onnx model")
    parser.add_argument("--backend", choices=["npu", "cpu", "onnx"], default="npu")
    parser.add_argument("--output-dir", default="outputs/ventunoq_demo")
    parser.add_argument("--output-video", default=None, help="Optional output MP4 path (e.g. outputs/demo.mp4)")
    parser.add_argument("--calib-json", default=None, help="Optional calibrations.json exported from FLUID")
    parser.add_argument("--conflict-mode", choices=["ttc", "ttc_dgt", "conflict_net"], default="ttc")
    parser.add_argument("--conflict-model", default=None, help="Path to conflict_net .dlc or .onnx")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ort_sess = None
    ort_inp = ""
    size_hw = (args.imgsz[0], args.imgsz[1])
    if args.backend == "onnx":
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp_meta = ort_sess.get_inputs()[0]
        ort_inp = inp_meta.name
        if len(inp_meta.shape) == 4 and all(isinstance(v, int) for v in inp_meta.shape[2:]):
            size_hw = (inp_meta.shape[2], inp_meta.shape[3])

    calib = load_calibration(Path(args.source), Path(args.calib_json) if args.calib_json else None)
    lib = "libQnnHtp.so" if args.backend == "npu" else "libQnnCpu.so"
    cnet_pred = None
    if args.conflict_mode == "conflict_net":
        assert args.conflict_model, "--conflict-model is required when --conflict-mode conflict_net"
        cpath = Path(args.conflict_model)
        if cpath.suffix.lower() == ".dlc":
            cnet_pred = ConflictNetPredictor(infer_fn=lambda batch: run_qnn_dlc(cpath, batch, lib, Path("tmp_qnn_cnet"))[0])
        else:
            cnet_pred = ConflictNetPredictor(model_path=cpath)
    pipe = IntersectionPipeline(calib=calib, video_fps=10.0, mode=args.conflict_mode, conflict_net=cnet_pred)
    reader = FrameReader(args.source, max_frames=args.max_frames)

    lat_list: list[ProcessLatency] = []
    saved_frames: list[Path] = []
    for seq_idx, pkt in enumerate(reader):
        x, r, px, py = letterbox_rgb(pkt.image_rgb, size_hw)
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
        vis = OverlayRenderer.render(pkt.image_rgb, dets, pipe.last_track_ids, events, fps=1000.0 / max(lat.total_ms, 1e-3))
        frame_out = out_dir / f"frame_{seq_idx:04d}.jpg"
        Image.fromarray(vis).save(frame_out)
        saved_frames.append(frame_out)

    if args.output_video:
        ok = export_demo_video(saved_frames, Path(args.output_video), fps=10.0)
        if ok:
            print(f"[OK] Demo video exported -> {args.output_video}")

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
