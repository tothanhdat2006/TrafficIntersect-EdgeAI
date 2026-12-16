"""FastAPI + WebSocket server for realtime Edge AI Traffic Conflict Visualization.

Runs directly on Arduino VENTUNO Q (Persistent C-QNN NPU worker when available)
or on PC (ONNX Runtime CPU fallback for local testing).
Access via SSH port-forward: ssh -L 8000:localhost:8000 -p 2222 arduino@localhost
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import struct
import subprocess
import sys
import time
import threading
from pathlib import Path
from typing import Any
from collections import Counter
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ventunoq import (
    decode_yolo_to_detections,
    letterbox_rgb,
    load_calibration,
    run_qnn_dlc,
)
from src.core.conflict_net import ConflictNetPredictor
from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration
from src.frame_results import FrameResultWriter
from src.overlay_renderer import OverlayRenderer
from web.engineering import install_engineering_routes
from web.metadata_stream import install_metadata_routes
from web.recordings import install_recording_routes
from web.recorded_replay import install_replay_routes

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class PersistentNpuWorker:
    """Communicate with compiled c_worker/npu_worker over stdin/stdout."""

    def __init__(self, binary_path: Path, dlc_path: Path) -> None:
        self.proc = subprocess.Popen(
            [str(binary_path), str(dlc_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        assert self.proc.stdout is not None
        raw = self.proc.stdout.read(4)
        if len(raw) != 4:
            raise RuntimeError(f"Failed to start npu_worker for {dlc_path}")
        self.in_elems = struct.unpack("<I", raw)[0]

    def infer(self, x: np.ndarray) -> list[np.ndarray]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.size != self.in_elems:
            raise ValueError(f"NPU worker expected {self.in_elems} input values, got {arr.size}")
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()

        n_out = struct.unpack("<I", self._read_exact(4))[0]
        outs: list[np.ndarray] = []
        for _ in range(n_out):
            ne = struct.unpack("<I", self._read_exact(4))[0]
            buf = self._read_exact(ne * 4)
            outs.append(np.frombuffer(buf, dtype=np.float32).copy())
        return outs

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        chunks = []
        rem = n
        while rem > 0:
            c = self.proc.stdout.read(rem)
            if not c:
                raise EOFError("npu_worker terminated unexpectedly")
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)


class InferenceEngine:
    """Unified NPU (Persistent C-QNN / qnn-net-run) and PC ONNX CPU engine."""

    def __init__(self, det_model: Path, cnet_model: Path | None, backend: str, size_hw: tuple[int, int]) -> None:
        self.backend = backend
        self._infer_lock = threading.RLock()
        self.size_hw = size_hw
        self.det_model = det_model
        self.cnet_model = cnet_model
        self.worker: PersistentNpuWorker | None = None
        self.ort_sess = None
        self.ort_inp = ""
        self.cnet_worker: PersistentNpuWorker | None = None

        c_bin = PROJECT_ROOT / "c_worker" / "npu_worker"
        if backend == "onnx":
            import onnxruntime as ort
            self.ort_sess = ort.InferenceSession(str(det_model), providers=["CPUExecutionProvider"])
            meta = self.ort_sess.get_inputs()[0]
            self.ort_inp = meta.name
            if len(meta.shape) == 4 and all(isinstance(v, int) for v in meta.shape[2:]):
                self.size_hw = (meta.shape[2], meta.shape[3])
            self.runtime_label = "ONNX CPU"
        elif c_bin.is_file() and os.access(c_bin, os.X_OK):
            self.worker = PersistentNpuWorker(c_bin, det_model)
            if cnet_model and cnet_model.suffix.lower() == ".dlc":
                self.cnet_worker = PersistentNpuWorker(c_bin, cnet_model)
            self.runtime_label = "NPU (C-QNN Persistent)"
        else:
            self.runtime_label = "NPU (qnn-net-run)"

    def detect(self, x: np.ndarray) -> list[np.ndarray]:
        with self._infer_lock:
            if self.ort_sess is not None:
                return self.ort_sess.run(None, {self.ort_inp: x})
            if self.worker is not None:
                return self.worker.infer(x)
            return run_qnn_dlc(self.det_model, x, "libQnnHtp.so", Path("tmp_web_qnn"))

    def _infer_conflict(self, batch: np.ndarray) -> np.ndarray:
        with self._infer_lock:
            if self.cnet_worker is not None:
                return self.cnet_worker.infer(batch)[0]
            return run_qnn_dlc(self.cnet_model, batch, "libQnnHtp.so", Path("tmp_web_cnet"))[0]

    def make_conflict_predictor(self) -> ConflictNetPredictor | None:
        if self.cnet_model is None or not self.cnet_model.is_file():
            return None
        if self.cnet_worker is not None:
            return ConflictNetPredictor(infer_fn=self._infer_conflict)
        if self.cnet_model.suffix.lower() == ".dlc":
            return ConflictNetPredictor(infer_fn=self._infer_conflict)
        return ConflictNetPredictor(model_path=self.cnet_model)


app = FastAPI(title="TrafficIntersect Edge AI")
app.mount("/assets", StaticFiles(directory=Path(__file__).parent / "assets"), name="assets")
STATE: dict[str, Any] = {}
install_metadata_routes(app, STATE)
install_recording_routes(app, STATE, PROJECT_ROOT)
install_replay_routes(app, STATE, PROJECT_ROOT)


def _find_videos() -> list[dict[str, Any]]:
    search_dirs = [PROJECT_ROOT / "data", PROJECT_ROOT.parent / "data"]
    calib_path = _find_calib_json()
    calibrations = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path else {}
    seen: set[Path] = set()
    items: list[dict[str, Any]] = []
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov"} and p.resolve() not in seen:
                seen.add(p.resolve())
                gt_f = _find_gt_json(p)
                c_cnt = sum(len(v.get("conflicts", [])) for v in gt_f.values())
                site = _video_site(p)
                label = f"{site} / {p.name}" if site else p.name
                calibrated = f"{site}/{p.stem}" in calibrations if site else any("/" not in k and k in p.stem for k in calibrations)
                items.append({"name": label, "path": str(p.resolve()), "gt_conflicts": c_cnt, "site": site, "calibrated": calibrated})
    uit_manifest = PROJECT_ROOT / "outputs" / "uit-adrone" / "uit_adrone_manifest.json"
    if uit_manifest.is_file():
        try:
            manifest = json.loads(uit_manifest.read_text(encoding="utf-8"))
            for src in manifest.get("sources", []):
                rel = src.get("rel")
                if rel:
                    items.append({
                        "name": f"UIT-ADrone / {rel}",
                        "path": f"uit_adrone/{rel}",
                        "gt_conflicts": 0,
                        "site": "UIT-ADrone",
                        "calibrated": False,
                    })
        except (OSError, ValueError):
            pass
    return items


def _find_calib_json() -> Path | None:
    for cand in [
        PROJECT_ROOT / "data" / "calibrations.json",
        PROJECT_ROOT.parent / "data" / "calibrations.json",
    ]:
        if cand.is_file():
            return cand
    return None


def _video_site(source_path: Path) -> str | None:
    site = next((p.upper() for p in source_path.parts if p.upper() in {"FI", "FIDRT", "TI"}), None)
    if site is None and "fluid/video" in source_path.as_posix():
        return "FIDRT"
    return site


def _find_gt_json(source_path: Path) -> dict[str, Any]:
    stem = source_path.stem
    site = _video_site(source_path)
    if site:
        exact = PROJECT_ROOT / "data" / "fluid" / "web_metadata" / f"{site}_{stem}_gt.json"
        if exact.is_file():
            return json.loads(exact.read_text(encoding="utf-8")).get("frames", {})
        return {}
    search_dirs = [PROJECT_ROOT / "data", PROJECT_ROOT.parent / "data"]
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*_gt.json")):
            key = p.stem.removesuffix("_gt")
            if key in stem or stem in key:
                return json.loads(p.read_text(encoding="utf-8")).get("frames", {})
    return {}


def _frame_iou(preds: list[Any], gt_boxes: list[tuple[int, str, float, float, float, float]]) -> float:
    if not preds or not gt_boxes:
        return 0.0
    ious = []
    for _, _, gx1, gy1, gx2, gy2 in gt_boxes:
        best = 0.0
        for det in preds:
            px1, py1, px2, py2 = det.xyxy_px
            inter = max(0.0, min(px2, gx2) - max(px1, gx1)) * max(0.0, min(py2, gy2) - max(py1, gy1))
            union = (px2 - px1) * (py2 - py1) + (gx2 - gx1) * (gy2 - gy1) - inter
            best = max(best, inter / max(union, 1e-6))
        ious.append(best)
    return round(float(np.mean(ious)), 3)


def _encode_jpeg_b64(rgb: np.ndarray, max_width: int = 1280) -> str:
    try:
        import cv2
        h, w = rgb.shape[:2]
        if w > max_width:
            nh = round(h * (max_width / w))
            rgb = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    except ImportError:
        pass
    im = Image.fromarray(rgb)
    if im.width > max_width:
        nh = round(im.height * (max_width / im.width))
        im = im.resize((max_width, nh), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _active_gt_frame(
    gt_frames: dict[str, Any], frame_id: int, before: int = 0, after: int = 10
) -> tuple[dict[str, Any] | None, bool]:
    """Return GT frame data if frame_id is within [cf - before, cf + after] of a GT conflict."""
    cur = gt_frames.get(str(frame_id))
    if cur and cur.get("conflicts"):
        return cur, True
    for offset in range(1, max(before, after) + 1):
        for cand_id, ok in ((frame_id - offset, offset <= after), (frame_id + offset, offset <= before)):
            if not ok:
                continue
            cand = gt_frames.get(str(cand_id))
            if cand and cand.get("conflicts"):
                cur_boxes = {b[0]: b for b in (cur or {}).get("boxes", [])}
                cand_boxes = {b[0]: b for b in cand.get("boxes", [])}
                merged = [cur_boxes.get(b_id, cand_boxes[b_id]) for b_id in cand_boxes]
                return {"boxes": merged, "conflicts": cand["conflicts"]}, False
    return cur, False


def _process_one_frame(
    engine: InferenceEngine,
    pipe: IntersectionPipeline,
    H_inv: np.ndarray | None,
    frame_id: int,
    rgb: np.ndarray,
    conf_th: float,
    last_state: dict[str, Any] | None = None,
    gt_frame: dict[str, Any] | None = None,
    show_conflict_zone: bool = True,
    gt_is_peak: bool = True,
    results: FrameResultWriter | None = None,
    timestamp_ms: float = 0.0,
    track_epoch: int = 0,
) -> dict[str, Any]:
    preprocess_start = time.perf_counter()
    x, r, px, py = letterbox_rgb(rgb, engine.size_hw)
    t0 = time.perf_counter()
    outs = engine.detect(x)
    t1 = time.perf_counter()
    dets = decode_yolo_to_detections(frame_id, outs, r, px, py, conf_th=conf_th, iou_th=0.45)
    t2 = time.perf_counter()

    events, lat = pipe.step(
        frame_id=frame_id,
        detections=dets,
        latency_detect_ms=(t1 - t0) * 1000.0,
        latency_nms_ms=(t2 - t1) * 1000.0,
    )
    if results is not None:
        results.write(
            frame_id=frame_id, timestamp_ms=timestamp_ms, image_size=(rgb.shape[1], rgb.shape[0]),
            conflict_mode=pipe.mode, track_epoch=track_epoch,
            preprocess_ms=(t0 - preprocess_start) * 1000.0, latency=lat,
            detections=dets, track_ids=pipe.last_track_ids, events=events,
        )

    # Compute short heading vectors in image pixels & vehicle speeds (km/h) for visualization
    vectors_px: dict[int, tuple[float, float]] = {}
    speeds_kmh: dict[int, float] = {}
    if H_inv is not None:
        for tid in pipe.last_track_ids:
            trk = pipe.tracker.tracks.get(tid)
            if trk and len(trk["frames"]) >= 2:
                spd = float(np.linalg.norm(trk["vel"]) * 3.6)
                if np.isfinite(spd) and 0.0 <= spd <= 140.0:
                    speeds_kmh[tid] = spd
                p0 = trk["pos"][-1]
                p1 = p0 + trk["vel"] * 5.0
                q0 = H_inv @ np.array([p0[0], p0[1], 1.0])
                q1 = H_inv @ np.array([p1[0], p1[1], 1.0])
                if abs(q0[2]) > 1e-6 and abs(q1[2]) > 1e-6:
                    vectors_px[tid] = (float(q1[0] / q1[2] - q0[0] / q0[2]), float(q1[1] / q1[2] - q0[1] / q0[2]))

    gt_confs = [tuple(c) for c in gt_frame.get("conflicts", [])] if gt_frame else []
    gt_conf_boxes = None
    gt_boxes_by_id: dict[int, tuple[float, float, float, float]] = {}
    if gt_confs and gt_frame:
        conf_ids = {cid for c in gt_confs for cid in (c[0], c[1])}
        gt_conf_boxes = [tuple(b) for b in gt_frame.get("boxes", []) if b[0] in conf_ids]
        gt_boxes_by_id = {b[0]: (float(b[2]), float(b[3]), float(b[4]), float(b[5])) for b in gt_conf_boxes}

    h_img, w_img = rgb.shape[:2]
    boxes_by_tid = {tid: det.xyxy_px for det, tid in zip(dets, pipe.last_track_ids)}
    pred_zones: list[tuple[Any, tuple[int, int, int, int] | None]] = []
    for ev in events:
        ba, bb = boxes_by_tid.get(ev.id_a), boxes_by_tid.get(ev.id_b)
        z = OverlayRenderer.expand_conflict_zone(ba, bb, w_img, h_img, 1.75) if (ba and bb) else None
        pred_zones.append((ev, z))
    gt_zones: list[tuple[tuple[int, int, str], tuple[int, int, int, int] | None]] = []
    for gc in gt_confs:
        ba, bb = gt_boxes_by_id.get(gc[0]), gt_boxes_by_id.get(gc[1])
        z = OverlayRenderer.expand_conflict_zone(ba, bb, w_img, h_img, 1.75) if (ba and bb) else None
        gt_zones.append((gc, z))
    all_zones = [z for _, z in pred_zones if z is not None] + [z for _, z in gt_zones if z is not None]

    fps = 1000.0 / max(lat.total_ms, 1e-3)
    vis = OverlayRenderer.render(
        rgb, dets, pipe.last_track_ids, events, fps=fps,
        track_vectors_px=vectors_px, H_ground_to_img=H_inv,
        gt_conflicts=gt_confs or None, gt_conflict_boxes=gt_conf_boxes,
        conflict_zones=all_zones if show_conflict_zone else None,
        conflict_mode=pipe.mode,
        track_speeds_kmh=speeds_kmh or None,
    )
    if last_state is not None:
        last_state.update({
            "frame_id": frame_id, "rgb": rgb, "dets": dets, "tids": list(pipe.last_track_ids),
            "events": events, "fps": fps, "vectors_px": vectors_px, "H_inv": H_inv,
            "gt_confs": gt_confs or None, "gt_conf_boxes": gt_conf_boxes,
            "conflict_zones": all_zones, "show_gt": False, "gt_boxes": None,
        })

    def _crop_b64(zone: tuple[int, int, int, int] | None) -> str | None:
        if zone is None:
            return None
        zx1, zy1, zx2, zy2 = zone
        return _encode_jpeg_b64(vis[zy1:zy2, zx1:zx2], max_width=480)

    return {
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
        "track_epoch": track_epoch,
        "image_b64": _encode_jpeg_b64(vis),
        "runtime": engine.runtime_label,
        "mode": pipe.mode,
        "tracks": len(dets),
        "image_tracks": [
            {"id": tid, "class": det.cls,
             "pos": [(det.xyxy_px[0] + det.xyxy_px[2]) / (2 * w_img),
                     (det.xyxy_px[1] + det.xyxy_px[3]) / (2 * h_img)],
             "conflict": any(tid in (ev.id_a, ev.id_b) for ev in events)}
            for det, tid in zip(dets, pipe.last_track_ids)
        ],
        "map_tracks": [
            {"id": tid, "class": det.cls, "pos": [float(x) for x in pipe.tracker.tracks[tid]["pos"][-1]],
             "conflict": any(tid in (ev.id_a, ev.id_b) for ev in events)}
            for det, tid in zip(dets, pipe.last_track_ids) if tid in pipe.tracker.tracks
        ],
        "conflicts": [
            {
                "id_a": ev.id_a, "id_b": ev.id_b,
                "ttc_s": round(ev.ttc_s, 2) if ev.ttc_s is not None else None,
                "closing_mps": round(ev.closing_mps, 2) if ev.closing_mps is not None else None,
                "probability": round(ev.probability, 3) if ev.probability is not None else None,
                "crop_b64": _crop_b64(z),
            }
            for ev, z in pred_zones
        ],
        "gt_conflicts": [
            {"id_a": gc[0], "id_b": gc[1], "type": gc[2], "crop_b64": _crop_b64(z)}
            for gc, z in gt_zones
        ] if gt_is_peak else [],
        "latency": {
            "detect": round(lat.latency_detect, 2),
            "nms": round(lat.latency_nms, 2),
            "tracking": round(lat.latency_tracking, 2),
            "conflict": round(lat.latency_conflict_process, 2),
            "total": round(lat.total_ms, 2),
            "fps": round(fps, 1),
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))


@app.get("/replay", response_class=HTMLResponse)
def replay_page() -> HTMLResponse:
    return HTMLResponse((Path(__file__).parent / "replay.html").read_text(encoding="utf-8"))


@app.get("/api/videos")
def list_videos() -> JSONResponse:
    engine = STATE.get("engine")
    return JSONResponse({"videos": _find_videos(), "runtime": engine.runtime_label if engine else "Replay only"})


@app.get("/api/maps/{site}")
def map_metadata(site: str) -> JSONResponse:
    path = PROJECT_ROOT / "data" / "fluid" / "maps" / f"{site}.json"
    if site not in {"FI", "FIDRT", "TI"} or not path.is_file():
        return JSONResponse({"available": False}, status_code=404)
    return JSONResponse({"available": True, "site": site, **json.loads(path.read_text()), "image_url": f"/api/maps/{site}/image"})


@app.get("/api/maps/{site}/image")
def map_image(site: str) -> FileResponse:
    from fastapi import HTTPException
    path = PROJECT_ROOT / "data" / "fluid" / "maps" / f"{site}.jpg"
    if site not in {"FI", "FIDRT", "TI"} or not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/jpeg")


@lru_cache(maxsize=1)
def _analysis_catalog() -> dict[tuple[str, str], dict[str, Any]]:
    path = PROJECT_ROOT / "data" / "fluid" / "traffic_analysis.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(v["site"], v["video"]): v for v in data["videos"]}


install_engineering_routes(app, STATE, PROJECT_ROOT, _analysis_catalog)


@app.get("/api/analysis")
def traffic_analysis(site: str, video: str, start: float = 0, end: float | None = None, kind: str = "all", max_ttc: float | None = None) -> JSONResponse:
    record = _analysis_catalog().get((site, video))
    if record is None:
        return JSONResponse({"error": "Không có dữ liệu phân tích cho video này."}, status_code=404)
    if not np.isfinite(start) or (end is not None and not np.isfinite(end)) or (max_ttc is not None and (not np.isfinite(max_ttc) or max_ttc < 0)):
        return JSONResponse({"error": "Khoảng thời gian không hợp lệ."}, status_code=400)
    duration = record["duration_s"]
    begin = max(0.0, min(start, duration))
    stop = max(0.0, min(end if end is not None else duration, duration))
    if stop <= begin:
        return JSONResponse({"error": "Thời gian kết thúc phải lớn hơn thời gian bắt đầu."}, status_code=400)
    all_events = [e for e in record["events"] if begin <= e["time_s"] < stop]
    events = [e for e in all_events if (kind == "all" or e["type"] == kind)
              and (max_ttc is None or (e["ttc_s"] is not None and e["ttc_s"] <= max_ttc))]
    movements = [m for m in record["movements"] if m["time_s"] is not None and begin <= m["time_s"] < stop]
    direction = Counter(m["entry"] or "Không rõ" for m in movements)
    types = Counter(m["class"] or "Không rõ" for m in movements)
    turns = Counter(m["turn"] or "Không rõ" for m in movements)
    states = Counter(m["signal"] or "Không rõ" for m in movements)
    travel_times = [m["out_time_s"] - m["time_s"] for m in movements
                    if m["out_time_s"] is not None and m["out_time_s"] >= m["time_s"]]
    histogram = Counter(int(e["time_s"] // 60) for e in events)
    signal_intervals = [s for s in record["signals"] if s["start"] is not None and s["end"] is not None and s["start"] < stop and s["end"] > begin]
    return JSONResponse({
        "site": site, "video": video, "fps": record["fps"], "duration_s": duration,
        "start_s": begin, "end_s": stop, "kind": kind,
        "events": events,
        "summary": {"conflicts_in_window": len(all_events), "filtered_conflicts": len(events),
                    "conflict_types": dict(Counter(e["type"] for e in all_events)),
                    "conflicts_per_minute": len(events) / ((stop - begin) / 60),
                    "movement_count": len(movements),
                    "movement_rate_per_hour": len(movements) * 3600 / (stop - begin),
                    "directions": dict(direction), "vehicle_classes": dict(types), "turns": dict(turns),
                    "median_travel_time_s": float(np.median(travel_times)) if travel_times else None,
                    "travel_time_sample": len(travel_times),
                    "entry_signal_states": dict(states), "signal_interval_count": len(signal_intervals)},
        "histogram": [{"minute": minute, "count": count} for minute, count in sorted(histogram.items())],
    })


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
    dst = UPLOAD_DIR / Path(file.filename or "uploaded.mp4").name
    dst.write_bytes(await file.read())
    return JSONResponse({"name": dst.name, "path": str(dst.resolve())})


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    engine: InferenceEngine | None = STATE.get("engine")
    if engine is None:
        await ws.send_json({"action": "live_error", "message": "Server đang chạy ở chế độ phát lại."})
        await ws.close(code=1013)
        return
    calib_json = _find_calib_json()
    cfg = {"conflict_mode": "conflict_net", "conf": 0.25, "fps": 10.0, "paused": False, "show_conflict_zone": True}
    pipe: IntersectionPipeline | None = None
    H_inv: np.ndarray | None = None
    cap = None
    current_video: str | None = None
    frame_id = 0
    frame_started_at = 0.0
    streaming_video = False
    streaming_live = False
    camera_live = False
    live_calibrated = False
    previous_live_time: float | None = None
    live_start: float | None = None
    gt_frames: dict[str, Any] = {}
    conflict_frames: list[int] = []
    last_state: dict[str, Any] = {}
    results_dir: Path | None = STATE.get("results_dir")
    results: FrameResultWriter | None = None
    track_epoch = -1

    def _close_results() -> None:
        nonlocal results
        if results is not None:
            results.close()
            results = None

    def _frame_writer(source: str, kind: str) -> FrameResultWriter | None:
        nonlocal results
        if results is not None and (results.source, results.source_kind) != (source, kind):
            _close_results()
        if results is None and results_dir is not None:
            results = FrameResultWriter(results_dir, source=source, source_kind=kind, backend=engine.runtime_label)
            print(f"[recording] {results.path}", flush=True)
        return results

    def _init_pipe(source_path: Path, mode: str, calibration: Calibration | None = None, allow_conflicts: bool = True) -> None:
        nonlocal pipe, H_inv, track_epoch
        calib = calibration or load_calibration(source_path, calib_json)
        H = np.asarray(calib.H_img_to_ground, dtype=np.float64).reshape(3, 3)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            H_inv = None
        cnet = engine.make_conflict_predictor() if mode == "conflict_net" else None
        if mode == "conflict_net" and cnet is None:
            mode = "ttc_dgt"
        pipe = IntersectionPipeline(calib=calib, video_fps=10.0, mode=mode, conflict_net=cnet)
        pipe.enable_conflicts = allow_conflicts
        track_epoch += 1

    def _live_calibration(value: Any) -> Calibration | None:
        if value is None or value == "":
            return None
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.size != 9 or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix.reshape(3, 3))) < 1e-12:
            raise ValueError("Ma trận hiệu chỉnh cần 9 số hữu hạn và phải khả nghịch.")
        return Calibration(video_id="live", H_img_to_ground=tuple(matrix.reshape(-1)))

    def _update_live_clock() -> float:
        nonlocal previous_live_time, live_start
        now = time.monotonic()
        if live_start is None:
            live_start = now
        if previous_live_time is not None and pipe is not None:
            elapsed = now - previous_live_time
            if elapsed > 0:
                pipe.video_fps = min(60.0, 1.0 / elapsed)
        previous_live_time = now
        return (now - live_start) * 1000.0

    try:
        while True:
            active = (streaming_video or streaming_live) and not cfg["paused"]
            due_at = frame_started_at + 1.0 / max(cfg["fps"], 1.0) if active else 0.0
            timeout = max(0.001, due_at - time.monotonic()) if active else 10.0
            try:
                raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=timeout)
                msg = json.loads(raw_msg)
                act = msg.get("action")

                if act == "start_video":
                    _close_results()
                    streaming_live = False
                    camera_live = False
                    vpath = Path(msg["video"])
                    if cap is not None:
                        cap.release()
                    import cv2
                    cap = cv2.VideoCapture(str(vpath))
                    current_video = str(vpath)
                    frame_id = 0
                    frame_started_at = 0.0
                    cfg["conflict_mode"] = msg.get("conflict_mode", cfg["conflict_mode"])
                    cfg["conf"] = float(msg.get("conf", cfg["conf"]))
                    cfg["fps"] = float(msg.get("fps", cfg["fps"]))
                    cfg["paused"] = False
                    gt_frames = _find_gt_json(vpath)
                    conflict_frames = sorted(int(k) for k, v in gt_frames.items() if v.get("conflicts"))
                    _init_pipe(vpath, cfg["conflict_mode"])
                    if conflict_frames and (msg.get("jump_to_conflict") or "TI_" in vpath.stem):
                        start_idx = max(0, conflict_frames[0] - 10)
                        cap.set(1, start_idx)
                        frame_id = start_idx
                    streaming_video = True

                elif act == "next_conflict":
                    streaming_live = False
                    camera_live = False
                    req_video = msg.get("video")
                    if (cap is None or (req_video and req_video != current_video)) and req_video:
                        if cap is not None:
                            cap.release()
                        import cv2
                        vpath = Path(req_video)
                        cap = cv2.VideoCapture(str(vpath))
                        current_video = str(vpath)
                        gt_frames = _find_gt_json(vpath)
                        conflict_frames = sorted(int(k) for k, v in gt_frames.items() if v.get("conflicts"))
                        _init_pipe(vpath, msg.get("conflict_mode", cfg["conflict_mode"]))
                        frame_id = -999
                    if cap is not None and conflict_frames and pipe is not None:
                        nxt = next((cf for cf in conflict_frames if cf > frame_id + 10), conflict_frames[0])
                        start_idx = max(0, nxt - 10)
                        cap.set(1, start_idx)
                        frame_id = start_idx
                        cfg["paused"] = False
                        frame_started_at = 0.0
                        _init_pipe(Path(current_video), cfg["conflict_mode"])
                        streaming_video = True

                elif act == "seek_event":
                    streaming_live = False
                    camera_live = False
                    vpath = Path(msg.get("video", ""))
                    available = {item["path"] for item in _find_videos()}
                    requested = int(msg.get("frame", -1))
                    frames = _find_gt_json(vpath) if str(vpath) in available else {}
                    if requested >= 0 and frames.get(str(requested), {}).get("conflicts"):
                        if cap is not None:
                            cap.release()
                        import cv2
                        cap = cv2.VideoCapture(str(vpath))
                        if not cap.isOpened():
                            cap.release()
                            cap = None
                            continue
                        current_video = str(vpath)
                        gt_frames = frames
                        conflict_frames = sorted(int(k) for k, v in frames.items() if v.get("conflicts"))
                        cfg["conflict_mode"] = msg.get("conflict_mode", cfg["conflict_mode"])
                        cfg["paused"] = False
                        last_state.clear()
                        _init_pipe(vpath, cfg["conflict_mode"])
                        frame_id = max(0, requested - 20)  # two seconds for tracker warm-up at 10 FPS
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                        frame_started_at = 0.0
                        streaming_video = True

                elif act == "pause":
                    cfg["paused"] = True
                elif act == "resume":
                    cfg["paused"] = False
                    previous_live_time = None
                    frame_started_at = 0.0
                elif act == "toggle_gt":
                    if last_state:
                        show_gt = bool(msg.get("show_gt", True))
                        f_gt = gt_frames.get(str(last_state["frame_id"]), {}) if show_gt else None
                        gt_boxes = [tuple(b) for b in f_gt.get("boxes", [])] if f_gt is not None else None
                        gt_confs = [tuple(c) for c in f_gt.get("conflicts", [])] if f_gt is not None else None
                        last_state["show_gt"] = show_gt
                        last_state["gt_boxes"] = gt_boxes
                        vis = OverlayRenderer.render(
                            last_state["rgb"], last_state["dets"], last_state["tids"], last_state["events"],
                            fps=last_state["fps"], track_vectors_px=last_state["vectors_px"],
                            H_ground_to_img=last_state["H_inv"], gt_boxes=gt_boxes,
                            gt_conflicts=gt_confs if show_gt else last_state.get("gt_confs"),
                            gt_conflict_boxes=None if show_gt else last_state.get("gt_conf_boxes"),
                            conflict_zones=last_state.get("conflict_zones") if cfg["show_conflict_zone"] else None,
                            conflict_mode=pipe.mode if pipe else "ttc",
                        )
                        gt_info = None
                        if show_gt:
                            gt_info = {
                                "available": bool(gt_frames),
                                "gt_boxes": len(gt_boxes or []),
                                "pred_boxes": len(last_state["dets"]),
                                "gt_conflicts": len(gt_confs or []),
                                "mean_iou": _frame_iou(last_state["dets"], gt_boxes or []),
                            }
                        await ws.send_text(json.dumps({"action": "gt_frame", "image_b64": _encode_jpeg_b64(vis), "gt_stats": gt_info}))
                elif act == "toggle_conflict_zone":
                    cfg["show_conflict_zone"] = bool(msg.get("show_conflict_zone", True))
                    if last_state:
                        show_gt = bool(last_state.get("show_gt"))
                        vis = OverlayRenderer.render(
                            last_state["rgb"], last_state["dets"], last_state["tids"], last_state["events"],
                            fps=last_state["fps"], track_vectors_px=last_state["vectors_px"],
                            H_ground_to_img=last_state["H_inv"],
                            gt_boxes=last_state.get("gt_boxes") if show_gt else None,
                            gt_conflicts=last_state.get("gt_confs"),
                            gt_conflict_boxes=None if show_gt else last_state.get("gt_conf_boxes"),
                            conflict_zones=last_state.get("conflict_zones") if cfg["show_conflict_zone"] else None,
                            conflict_mode=pipe.mode if pipe else "ttc",
                        )
                        await ws.send_text(json.dumps({"action": "zone_frame", "image_b64": _encode_jpeg_b64(vis)}))
                elif act == "start_live":
                    from urllib.parse import urlsplit
                    source_type = msg.get("source_type")
                    address = str(msg.get("url", "")).strip()
                    try:
                        calibration = _live_calibration(msg.get("calibration"))
                    except (ValueError, TypeError):
                        await ws.send_text(json.dumps({"action": "live_error", "message": "Ma trận hiệu chỉnh không hợp lệ: cần 9 số hữu hạn và khả nghịch."}))
                        continue
                    if source_type not in {"camera", "rtsp"}:
                        await ws.send_text(json.dumps({"action": "live_error", "message": "Nguồn trực tiếp không hợp lệ."}))
                        continue
                    if source_type == "rtsp":
                        try:
                            parsed = urlsplit(address)
                            valid_url = parsed.scheme.lower() in {"rtsp", "rtsps"} and bool(parsed.hostname)
                        except ValueError:
                            valid_url = False
                        if not valid_url:
                            await ws.send_text(json.dumps({"action": "live_error", "message": "Nhập địa chỉ bắt đầu bằng rtsp:// hoặc rtsps://."}))
                            continue
                    streaming_video = False
                    streaming_live = False
                    camera_live = False
                    if cap is not None:
                        cap.release()
                        cap = None
                    current_video = None
                    previous_live_time = None
                    live_start = None
                    frame_started_at = 0.0
                    _close_results()
                    frame_id = 0
                    gt_frames = {}
                    conflict_frames = []
                    last_state.clear()
                    cfg["conflict_mode"] = msg.get("conflict_mode", cfg["conflict_mode"])
                    cfg["conf"] = float(msg.get("conf", cfg["conf"]))
                    cfg["fps"] = float(msg.get("fps", cfg["fps"]))
                    cfg["paused"] = False
                    live_calibrated = calibration is not None
                    _init_pipe(Path("live_camera"), cfg["conflict_mode"], calibration, allow_conflicts=live_calibrated)
                    if source_type == "rtsp":
                        import cv2
                        def open_rtsp():
                            return cv2.VideoCapture(address, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
                        try:
                            cap = await asyncio.to_thread(open_rtsp)
                        except cv2.error:
                            cap = None
                        if cap is None or not cap.isOpened():
                            if cap is not None:
                                cap.release()
                            cap = None
                            await ws.send_text(json.dumps({"action": "live_error", "message": "Không kết nối được luồng RTSP. Kiểm tra địa chỉ, tài khoản camera và mạng."}))
                            continue
                        streaming_live = True
                    else:
                        camera_live = True
                    await ws.send_text(json.dumps({"action": "live_ready", "calibrated": live_calibrated, "source_type": source_type}))

                elif act == "stop":
                    _close_results()
                    streaming_video = False
                    streaming_live = False
                    camera_live = False
                    if cap is not None:
                        cap.release()
                        cap = None
                elif act == "config":
                    new_mode = msg.get("conflict_mode", cfg["conflict_mode"])
                    cfg["conf"] = float(msg.get("conf", cfg["conf"]))
                    cfg["fps"] = float(msg.get("fps", cfg["fps"]))
                    if new_mode != cfg["conflict_mode"] and pipe is not None:
                        cfg["conflict_mode"] = new_mode
                        if streaming_live or camera_live:
                            _init_pipe(Path("live_camera"), new_mode, pipe.calib, allow_conflicts=live_calibrated)
                        else:
                            _init_pipe(Path(current_video) if current_video else Path("live_camera.mp4"), new_mode)

                elif act == "frame":
                    # Live browser webcam / video canvas stream
                    streaming_video = False
                    if pipe is None or not camera_live:
                        continue
                    timestamp_ms = _update_live_clock()
                    raw_b64 = msg["image_b64"].split(",")[-1]
                    req_conf = float(msg.get("conf", cfg["conf"]))

                    def _handle_browser_frame() -> dict:
                        img_bytes = base64.b64decode(raw_b64)
                        rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
                        return _process_one_frame(
                            engine, pipe, H_inv, frame_id, rgb, req_conf,
                            last_state, show_conflict_zone=cfg["show_conflict_zone"],
                            results=_frame_writer("Browser Cam", "camera"), timestamp_ms=timestamp_ms,
                            track_epoch=track_epoch,
                        )

                    payload = await asyncio.to_thread(_handle_browser_frame)
                    payload["map_site"] = None
                    payload["live_calibrated"] = live_calibrated
                    frame_id += 1
                    await ws.send_text(json.dumps(payload))
            except asyncio.TimeoutError:
                pass

            if (streaming_video or streaming_live) and not cfg["paused"] and cap is not None and pipe is not None:
                now = time.monotonic()
                if now < frame_started_at + 1.0 / max(cfg["fps"], 1.0):
                    continue
                frame_started_at = now
                ok, bgr = await asyncio.to_thread(cap.read)
                if not ok:
                    if streaming_live:
                        streaming_live = False
                        cap.release()
                        cap = None
                        _close_results()
                        await ws.send_text(json.dumps({"action": "live_error", "message": "Luồng RTSP đã ngắt hoặc không đọc được khung hình."}))
                        continue
                    cap.set(1, 0)  # CAP_PROP_POS_FRAMES: loop from the first frame
                    frame_id = 0
                    _init_pipe(Path(current_video), cfg["conflict_mode"])
                    continue
                import cv2
                writer = None
                timestamp_ms = 0.0
                if streaming_live:
                    timestamp_ms = _update_live_clock()
                    writer = _frame_writer("RTSP", "rtsp")
                elif results_dir is not None and current_video is not None:
                    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if not np.isfinite(timestamp_ms) or (timestamp_ms <= 0 and frame_id > 0):
                        video_fps = cap.get(cv2.CAP_PROP_FPS)
                        timestamp_ms = 1000.0 * frame_id / (video_fps if video_fps > 0 else 10.0)
                    writer = _frame_writer(current_video, "video")
                active_gt, gt_is_peak = _active_gt_frame(gt_frames, frame_id)

                def _handle_cap_frame() -> dict:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    return _process_one_frame(
                        engine, pipe, H_inv, frame_id, rgb, cfg["conf"], last_state,
                        gt_frame=active_gt,
                        show_conflict_zone=cfg["show_conflict_zone"],
                        gt_is_peak=gt_is_peak,
                        results=writer, timestamp_ms=timestamp_ms, track_epoch=track_epoch,
                    )

                payload = await asyncio.to_thread(_handle_cap_frame)
                payload["gt_conflict_count"] = len(conflict_frames)
                payload["map_site"] = _video_site(Path(current_video)) if current_video else None
                if streaming_live:
                    payload["live_calibrated"] = live_calibrated
                frame_id += 1
                await ws.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    finally:
        try:
            if cap is not None:
                cap.release()
        finally:
            _close_results()


def main() -> None:
    parser = argparse.ArgumentParser(description="TrafficIntersect Edge AI Web Server")
    parser.add_argument("--det-model", default=None, help="Path to detector .dlc or .onnx")
    parser.add_argument("--cnet-model", default=None, help="Path to ConflictNet .dlc or .onnx")
    parser.add_argument("--backend", choices=["auto", "npu", "onnx"], default="auto")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--results-dir", type=Path, help="Save per-frame latency and detections as JSON Lines")
    parser.add_argument("--replay-only", action="store_true", help="Serve the local video/JSONL player without loading any model")
    parser.add_argument("--recordings-dir", type=Path, default=PROJECT_ROOT / "outputs/stream-runs", help="Local JSONL directory to watch on /replay")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        dlc_default = PROJECT_ROOT / "models" / "yolo26n_fluid" / "yolo26n_fluid_w8a16.dlc"
        backend = "npu" if (dlc_default.is_file() and os.name != "nt") else "onnx"

    if args.det_model:
        det_path = Path(args.det_model)
    elif backend == "onnx":
        det_path = PROJECT_ROOT / "models" / "yolo26n_fluid" / "best.onnx"
    else:
        det_path = PROJECT_ROOT / "models" / "yolo26n_fluid" / "yolo26n_fluid_w8a16.dlc"

    if args.cnet_model:
        cnet_path: Path | None = Path(args.cnet_model)
    else:
        cand = (
            PROJECT_ROOT / "models" / "conflict_net_kaggle" / "conflict_net_work" / ("conflict_net.onnx" if backend == "onnx" else "conflict_net_w8a16.dlc")
        )
        alt = PROJECT_ROOT / "models" / ("conflict_net.onnx" if backend == "onnx" else "conflict_net_w8a16.dlc")
        cnet_path = cand if cand.is_file() else (alt if alt.is_file() else None)

    STATE["replay_only"] = args.replay_only
    STATE["engine"] = None if args.replay_only else InferenceEngine(det_path, cnet_path, backend=backend, size_hw=(384, 640))
    STATE["results_dir"] = args.results_dir
    STATE["recordings_dir"] = args.recordings_dir
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
