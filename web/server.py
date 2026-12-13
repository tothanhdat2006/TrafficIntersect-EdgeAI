"""FastAPI + WebSocket server for realtime Edge AI Traffic Conflict Visualization.

Runs directly on Arduino VENTUNO Q (Persistent C-QNN NPU worker, ~3 ms/frame)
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
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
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
from src.overlay_renderer import OverlayRenderer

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
        if self.ort_sess is not None:
            return self.ort_sess.run(None, {self.ort_inp: x})
        if self.worker is not None:
            return self.worker.infer(x)
        return run_qnn_dlc(self.det_model, x, "libQnnHtp.so", Path("tmp_web_qnn"))

    def make_conflict_predictor(self) -> ConflictNetPredictor | None:
        if self.cnet_model is None or not self.cnet_model.is_file():
            return None
        if self.cnet_worker is not None:
            return ConflictNetPredictor(infer_fn=lambda b: self.cnet_worker.infer(b)[0])
        if self.cnet_model.suffix.lower() == ".dlc":
            return ConflictNetPredictor(infer_fn=lambda b: run_qnn_dlc(self.cnet_model, b, "libQnnHtp.so", Path("tmp_web_cnet"))[0])
        return ConflictNetPredictor(model_path=self.cnet_model)


app = FastAPI(title="TrafficIntersect Edge AI")
STATE: dict[str, Any] = {}


def _find_videos() -> list[dict[str, Any]]:
    search_dirs = [PROJECT_ROOT / "data", PROJECT_ROOT.parent / "data"]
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
                items.append({"name": p.name, "path": str(p.resolve()), "gt_conflicts": c_cnt})
    return items


def _find_calib_json() -> Path | None:
    for cand in [
        PROJECT_ROOT / "data" / "calibrations.json",
        PROJECT_ROOT.parent / "data" / "calibrations.json",
    ]:
        if cand.is_file():
            return cand
    return None


def _find_gt_json(source_path: Path) -> dict[str, Any]:
    stem = source_path.stem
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
) -> dict[str, Any]:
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

    # Compute short heading vectors in image pixels for visualization
    vectors_px: dict[int, tuple[float, float]] = {}
    if H_inv is not None:
        for tid in pipe.last_track_ids:
            trk = pipe.tracker.tracks.get(tid)
            if trk and len(trk["frames"]) >= 2:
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
        "image_b64": _encode_jpeg_b64(vis),
        "runtime": engine.runtime_label,
        "mode": pipe.mode,
        "tracks": len(dets),
        "conflicts": [
            {
                "id_a": ev.id_a, "id_b": ev.id_b,
                "ttc_s": round(ev.ttc_s, 2), "closing_mps": round(ev.closing_mps, 2),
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
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/videos")
def list_videos() -> JSONResponse:
    return JSONResponse({"videos": _find_videos(), "runtime": STATE["engine"].runtime_label})


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
    dst = UPLOAD_DIR / Path(file.filename or "uploaded.mp4").name
    dst.write_bytes(await file.read())
    return JSONResponse({"name": dst.name, "path": str(dst.resolve())})


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    engine: InferenceEngine = STATE["engine"]
    calib_json = _find_calib_json()
    cfg = {"conflict_mode": "conflict_net", "conf": 0.25, "fps": 10.0, "paused": False, "show_conflict_zone": True}
    pipe: IntersectionPipeline | None = None
    H_inv: np.ndarray | None = None
    cap = None
    current_video: str | None = None
    frame_id = 0
    streaming_video = False
    gt_frames: dict[str, Any] = {}
    conflict_frames: list[int] = []
    last_state: dict[str, Any] = {}

    def _init_pipe(source_path: Path, mode: str) -> None:
        nonlocal pipe, H_inv
        calib = load_calibration(source_path, calib_json)
        H = np.asarray(calib.H_img_to_ground, dtype=np.float64).reshape(3, 3)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            H_inv = None
        cnet = engine.make_conflict_predictor() if mode == "conflict_net" else None
        if mode == "conflict_net" and cnet is None:
            mode = "ttc_dgt"
        pipe = IntersectionPipeline(calib=calib, video_fps=10.0, mode=mode, conflict_net=cnet)

    try:
        while True:
            timeout = (1.0 / max(cfg["fps"], 1.0)) if (streaming_video and not cfg["paused"]) else 10.0
            try:
                raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=timeout)
                msg = json.loads(raw_msg)
                act = msg.get("action")

                if act == "start_video":
                    vpath = Path(msg["video"])
                    if cap is not None:
                        cap.release()
                    import cv2
                    cap = cv2.VideoCapture(str(vpath))
                    current_video = str(vpath)
                    frame_id = 0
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
                        _init_pipe(Path(pipe.calib.video_id), cfg["conflict_mode"])
                        streaming_video = True

                elif act == "pause":
                    cfg["paused"] = True
                elif act == "resume":
                    cfg["paused"] = False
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
                        )
                        await ws.send_text(json.dumps({"action": "zone_frame", "image_b64": _encode_jpeg_b64(vis)}))
                elif act == "stop":
                    streaming_video = False
                elif act == "config":
                    new_mode = msg.get("conflict_mode", cfg["conflict_mode"])
                    cfg["conf"] = float(msg.get("conf", cfg["conf"]))
                    cfg["fps"] = float(msg.get("fps", cfg["fps"]))
                    if new_mode != cfg["conflict_mode"] and pipe is not None:
                        cfg["conflict_mode"] = new_mode
                        _init_pipe(Path(pipe.calib.video_id), new_mode)

                elif act == "frame":
                    # Live browser webcam / video canvas stream
                    streaming_video = False
                    if pipe is None:
                        _init_pipe(Path("live_camera.mp4"), msg.get("conflict_mode", cfg["conflict_mode"]))
                    img_bytes = base64.b64decode(msg["image_b64"].split(",")[-1])
                    rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
                    payload = _process_one_frame(
                        engine, pipe, H_inv, frame_id, rgb, float(msg.get("conf", cfg["conf"])),
                        last_state, show_conflict_zone=cfg["show_conflict_zone"],
                    )
                    frame_id += 1
                    await ws.send_text(json.dumps(payload))
            except asyncio.TimeoutError:
                pass

            if streaming_video and not cfg["paused"] and cap is not None and pipe is not None:
                ok, bgr = cap.read()
                if not ok:
                    cap.set(0, 0)  # loop video for continuous demo
                    frame_id = 0
                    _init_pipe(Path(pipe.calib.video_id), cfg["conflict_mode"])
                    continue
                import cv2
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                active_gt, gt_is_peak = _active_gt_frame(gt_frames, frame_id)
                payload = _process_one_frame(
                    engine, pipe, H_inv, frame_id, rgb, cfg["conf"], last_state,
                    gt_frame=active_gt,
                    show_conflict_zone=cfg["show_conflict_zone"],
                    gt_is_peak=gt_is_peak,
                )
                payload["gt_conflict_count"] = len(conflict_frames)
                frame_id += 1
                await ws.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    finally:
        if cap is not None:
            cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="TrafficIntersect Edge AI Web Server")
    parser.add_argument("--det-model", default=None, help="Path to detector .dlc or .onnx")
    parser.add_argument("--cnet-model", default=None, help="Path to ConflictNet .dlc or .onnx")
    parser.add_argument("--backend", choices=["auto", "npu", "onnx"], default="auto")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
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

    STATE["engine"] = InferenceEngine(det_path, cnet_path, backend=backend, size_hw=(384, 640))
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
