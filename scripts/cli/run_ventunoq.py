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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.conflict.conflict_net import ConflictNetPredictor
from src.core.pipeline import IntersectionPipeline
from src.eval.evaluation_report import EvaluationReportExporter, EvaluationResult, ProcessLatency
from src.io.frame_reader import FrameReader
from src.io.frame_results import FrameResultWriter
from src.runtime.detector_runtime import (
    crop_roi,
    decode_yolo_to_detections,
    detect_content_roi,
    letterbox_rgb,
    load_calibration,
    run_qnn_dlc,
)
from src.viz.overlay_renderer import OverlayRenderer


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


def parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments for the VENTUNO Q runner."""
    parser = argparse.ArgumentParser(description="Run FLUID intersection pipeline on Arduino VENTUNO Q.")
    parser.add_argument("--source", required=True, help="Input video file or frame directory")
    parser.add_argument("--model", required=True, help="Path to .dlc or .onnx model")
    parser.add_argument("--backend", choices=["npu", "cpu", "onnx"], default="npu")
    parser.add_argument("--output-dir", default="outputs/ventunoq_demo")
    parser.add_argument("--output-video", default=None, help="Optional output MP4 path (e.g. outputs/demo.mp4)")
    parser.add_argument("--no-render", action="store_true", help="Save per-frame results without rendering JPEG or MP4 overlays")
    parser.add_argument("--stream-json", action="store_true", help="Also emit one compact JSON record per frame on stdout (for SSH streaming)")
    parser.add_argument("--calib-json", default=None, help="Optional calibrations.json exported from FLUID")
    parser.add_argument("--conflict-mode", choices=["ttc", "ttc_dgt", "conflict_net"], default="ttc")
    parser.add_argument("--tracker-mode", choices=["greedy", "kalman", "bytetrack"], default="greedy")
    parser.add_argument("--conflict-model", default=None, help="Path to conflict_net .dlc or .onnx")
    parser.add_argument("--max-frames", type=int, default=150, help="Maximum frames to process (0 for the whole source)")
    parser.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    parser.add_argument("--roi-crop", action="store_true", help="Crop black borders on the first frame before letterboxing")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()
    if args.stream_json and not args.no_render:
        parser.error("--stream-json requires --no-render")
    if args.no_render and args.output_video:
        parser.error("--output-video requires overlay rendering and cannot be used with --no-render")
    return args


def build_detector(
    model_path: Path,
    backend: str,
    imgsz: list[int],
    backend_lib: str,
):
    """Initialize detector inference callable and return ``(detect_fn, size_hw)``."""
    size_hw = (imgsz[0], imgsz[1])
    if backend == "onnx":
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp_meta = ort_sess.get_inputs()[0]
        ort_inp = inp_meta.name
        if len(inp_meta.shape) == 4 and all(isinstance(v, int) for v in inp_meta.shape[2:]):
            size_hw = (inp_meta.shape[2], inp_meta.shape[3])
        return lambda x: ort_sess.run(None, {ort_inp: x}), size_hw
    return lambda x: run_qnn_dlc(model_path, x, backend_lib, Path("tmp_qnn")), size_hw


def build_pipeline(args: argparse.Namespace, backend_lib: str) -> IntersectionPipeline:
    """Load homography calibration, optional ConflictNet, and construct IntersectionPipeline."""
    calib = load_calibration(Path(args.source), Path(args.calib_json) if args.calib_json else None)
    cnet_pred = None
    if args.conflict_mode == "conflict_net":
        assert args.conflict_model, "--conflict-model is required when --conflict-mode conflict_net"
        cpath = Path(args.conflict_model)
        if cpath.suffix.lower() == ".dlc":
            cnet_pred = ConflictNetPredictor(
                infer_fn=lambda batch: run_qnn_dlc(cpath, batch, backend_lib, Path("tmp_qnn_cnet"))[0]
            )
        else:
            cnet_pred = ConflictNetPredictor(model_path=cpath)
    return IntersectionPipeline(
        calib=calib,
        video_fps=10.0,
        tracker_mode=args.tracker_mode,
        mode=args.conflict_mode,
        conflict_net=cnet_pred,
    )


def run_inference_loop(
    args: argparse.Namespace,
    reader: FrameReader,
    detect_fn,
    size_hw: tuple[int, int],
    pipe: IntersectionPipeline,
    decode_conf: float,
    out_dir: Path,
) -> tuple[list[ProcessLatency], list[Path], float]:
    """Process frames through ROI crop, letterbox, detect, decode, track, and output writing."""
    lat_list: list[ProcessLatency] = []
    saved_frames: list[Path] = []
    source_kind = "image_directory" if reader.source_path.is_dir() else "video"
    cached_roi: tuple[int, int, int, int] | None = None
    log_stream = sys.stderr if args.stream_json else sys.stdout

    run_start = time.perf_counter()
    with FrameResultWriter(out_dir, source=args.source, source_kind=source_kind, backend=args.backend) as results:
        for seq_idx, pkt in enumerate(reader):
            # 1. Optional ROI crop (cached on the first frame) and letterbox preprocessing
            preprocess_start = time.perf_counter()
            if args.roi_crop:
                if cached_roi is None:
                    cached_roi = detect_content_roi(pkt.image_rgb)
                frame_in, roi_offset = crop_roi(pkt.image_rgb, cached_roi)
            else:
                frame_in, roi_offset = pkt.image_rgb, (0, 0)
            x, r, px, py = letterbox_rgb(frame_in, size_hw)

            # 2. Run detector inference and decode boxes back to full-frame coordinates
            t0 = time.perf_counter()
            outs = detect_fn(x)
            t1 = time.perf_counter()
            dets = decode_yolo_to_detections(
                pkt.frame_id, outs, r, px, py, decode_conf, args.iou, roi_offset=roi_offset,
            )
            t2 = time.perf_counter()

            # 3. Track objects and evaluate conflicts
            events, lat = pipe.step(
                frame_id=pkt.frame_id,
                detections=dets,
                latency_detect_ms=(t1 - t0) * 1000.0,
                latency_nms_ms=(t2 - t1) * 1000.0,
            )
            lat_list.append(lat)

            # 4. Write JSONL record, optional stdout stream, and optional overlay JPEG
            record = results.write(
                frame_id=pkt.frame_id, timestamp_ms=pkt.timestamp_ms,
                image_size=(pkt.width, pkt.height), conflict_mode=pipe.mode,
                preprocess_ms=(t0 - preprocess_start) * 1000.0, latency=lat,
                detections=dets, track_ids=pipe.last_track_ids, events=events,
            )
            if args.stream_json:
                print(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)
            if not args.no_render:
                vis = OverlayRenderer.render(
                    pkt.image_rgb, dets, pipe.last_track_ids, events,
                    fps=1000.0 / max(lat.total_ms, 1e-3), conflict_mode=pipe.mode,
                )
                frame_out = out_dir / f"frame_{seq_idx:04d}.jpg"
                Image.fromarray(vis).save(frame_out)
                saved_frames.append(frame_out)
    elapsed = time.perf_counter() - run_start
    print(f"[OK] Per-frame latency and detections -> {results.path}", file=log_stream)
    return lat_list, saved_frames, elapsed


def write_summary_report(
    args: argparse.Namespace,
    lat_list: list[ProcessLatency],
    saved_frames: list[Path],
    elapsed: float,
    out_dir: Path,
) -> None:
    """Export optional demo MP4, save ventunoq_report.json, and print latency table."""
    log_stream = sys.stderr if args.stream_json else sys.stdout
    if args.output_video and export_demo_video(saved_frames, Path(args.output_video), fps=10.0):
        print(f"[OK] Demo video exported -> {args.output_video}", file=log_stream)
    if not lat_list:
        raise SystemExit(f"No frames processed from {args.source}")
    print(f"[OK] {len(lat_list)} frames in {elapsed:.2f}s ({len(lat_list) / elapsed:.2f} FPS before MP4 export)", file=log_stream)

    avg = ProcessLatency(
        latency_detect=float(np.mean([l.latency_detect for l in lat_list])),
        latency_nms=float(np.mean([l.latency_nms for l in lat_list])),
        latency_tracking=float(np.mean([l.latency_tracking for l in lat_list])),
        latency_conflict_process=float(np.mean([l.latency_conflict_process for l in lat_list])),
    )
    res = EvaluationResult(IoU=0.0, dist_mse=0.0, latency=avg, fps=1000.0 / max(avg.total_ms, 1e-3))
    runs = {f"ventunoq_{args.backend}": res}
    EvaluationReportExporter.save_json(runs, out_dir / "ventunoq_report.json")
    print(EvaluationReportExporter.to_markdown_table(runs), file=log_stream)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend_lib = "libQnnHtp.so" if args.backend == "npu" else "libQnnCpu.so"

    detect_fn, size_hw = build_detector(Path(args.model), args.backend, args.imgsz, backend_lib)
    pipe = build_pipeline(args, backend_lib)
    # Decode at low_conf_th so ByteTrack's second stage receives [low_conf_th, high_conf_th) boxes.
    decode_conf = min(args.conf, pipe.tracker.p.low_conf_th) if args.tracker_mode == "bytetrack" else args.conf
    reader = FrameReader(args.source, max_frames=args.max_frames or None)

    lat_list, saved_frames, elapsed = run_inference_loop(args, reader, detect_fn, size_hw, pipe, decode_conf, out_dir)
    write_summary_report(args, lat_list, saved_frames, elapsed, out_dir)


if __name__ == "__main__":
    main()
