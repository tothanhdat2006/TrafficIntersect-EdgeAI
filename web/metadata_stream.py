"""Inference without overlays: model-sized input in, bbox/latency JSON out."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from src.core.pipeline import IntersectionPipeline
from src.core.schema import Calibration
from src.io.frame_results import FrameResultWriter, make_frame_record
from src.io.stream_protocol import unpack_frame
from src.runtime.detector_runtime import decode_yolo_to_detections


def install_metadata_routes(app, state: dict) -> None:
    @app.websocket("/ws/infer")
    async def infer_stream(ws: WebSocket) -> None:
        await ws.accept()
        engine = state.get("engine")
        if engine is None:
            await ws.send_json({"action": "error", "message": "Inference is disabled on this replay server"})
            await ws.close(code=1013)
            return
        writer = None
        try:
            config = await ws.receive_json()
            fps = float(config.get("source_fps", 10.0))
            conf = float(config.get("conf", 0.25))
            mode = config.get("conflict_mode", "ttc")
            if not np.isfinite(fps) or fps <= 0 or not np.isfinite(conf) or not 0 <= conf <= 1:
                raise ValueError("Invalid source_fps or confidence")
            calibration = config.get("calibration")
            calibrated = calibration is not None
            matrix = np.asarray(calibration if calibrated else np.diag([0.05, 0.05, 1.0]), dtype=np.float64)
            if matrix.size != 9 or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix.reshape(3, 3))) < 1e-12:
                raise ValueError("Calibration must be an invertible 3x3 matrix")
            cnet = engine.make_conflict_predictor() if mode == "conflict_net" else None
            if mode == "conflict_net" and cnet is None:
                raise ValueError("ConflictNet is unavailable on this server")
            source = str(config.get("source", "remote_stream"))
            pipe = IntersectionPipeline(
                calib=Calibration(video_id=Path(source).stem, H_img_to_ground=tuple(matrix.reshape(-1))),
                video_fps=fps, mode=mode, conflict_net=cnet,
            )
            pipe.enable_conflicts = calibrated
            if state.get("results_dir") is not None:
                writer = FrameResultWriter(state["results_dir"], source=source, source_kind="tensor_stream", backend=engine.runtime_label)
            await ws.send_json({"action": "ready", "size_hw": engine.size_hw, "backend": engine.runtime_label,
                                "calibrated": calibrated, "encodings": ["zlib-rgb8", "rgb8", "jpeg"],
                                "pipelined": True,
                                "results_file": writer.path.name if writer else None})
            record_index = 0
            last_frame = -1
            last_timestamp = -1.0
            scale = np.float32(1.0 / 255.0)
            th, tw = engine.size_hw

            def prepare(data: bytes) -> tuple[int, float, int, int, tuple[int, int, int, int], np.ndarray, float, float]:
                start = time.perf_counter()
                header, rgb = unpack_frame(data, engine.size_hw)
                frame_id = int(header["frame_id"])
                timestamp = float(header["timestamp_ms"])
                width, height = int(header["width"]), int(header["height"])
                if width <= 0 or height <= 0 or not np.isfinite(timestamp) or timestamp < 0:
                    raise ValueError("Frame IDs and source timestamps must increase; dimensions must be positive")
                raw_roi = header.get("roi_xyxy")
                if raw_roi is not None:
                    rx1, ry1, rx2, ry2 = (int(v) for v in raw_roi)
                    if not (0 <= rx1 < rx2 <= width and 0 <= ry1 < ry2 <= height):
                        raise ValueError("Invalid roi_xyxy in frame header")
                    roi_xyxy = (rx1, ry1, rx2, ry2)
                else:
                    roi_xyxy = (0, 0, width, height)
                x = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None].astype(np.float32) * scale
                t0 = time.perf_counter()
                return frame_id, timestamp, width, height, roi_xyxy, x, (t0 - start) * 1000.0, start

            def infer_and_track(
                frame_id: int, timestamp: float, width: int, height: int,
                roi_xyxy: tuple[int, int, int, int],
                x: np.ndarray, preprocess_ms: float, start: float,
            ) -> str:
                nonlocal last_frame, last_timestamp, record_index
                if frame_id <= last_frame or timestamp < last_timestamp:
                    raise ValueError("Frame IDs and source timestamps must increase; dimensions must be positive")
                # 1. Compute letterbox scale/padding from cropped ROI size (not full frame)
                rx1, ry1, rx2, ry2 = roi_xyxy
                roi_w, roi_h = rx2 - rx1, ry2 - ry1
                ratio = min(tw / roi_w, th / roi_h)
                px, py = (tw - round(roi_w * ratio)) // 2, (th - round(roi_h * ratio)) // 2

                # 2. Run detector inference on model-sized input tensor
                t0 = time.perf_counter()
                outputs = engine.detect(x)
                t1 = time.perf_counter()

                # 3. Decode outputs, un-letterbox, and map back to full-frame coordinates
                dets = decode_yolo_to_detections(
                    frame_id, outputs, ratio, px, py, conf_th=conf, roi_offset=(rx1, ry1),
                )
                t2 = time.perf_counter()

                # 4. Run tracking + conflict detection in full-frame ground coordinates
                events, lat = pipe.step(frame_id=frame_id, detections=dets,
                                        latency_detect_ms=(t1 - t0) * 1000, latency_nms_ms=(t2 - t1) * 1000)
                fields = dict(frame_id=frame_id, timestamp_ms=timestamp, image_size=(width, height),
                              conflict_mode=mode, preprocess_ms=preprocess_ms,
                              latency=lat, detections=dets, track_ids=pipe.last_track_ids, events=events)
                if writer is not None:
                    record = writer.write(**fields)
                else:
                    record = make_frame_record(source=source, source_kind="tensor_stream", backend=engine.runtime_label,
                                               record_index=record_index, **fields)
                record["latency_ms"]["server_processing"] = round((time.perf_counter() - start) * 1000, 4)
                record["calibrated"] = calibrated
                last_frame, last_timestamp = frame_id, timestamp
                record_index += 1
                return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

            recv_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=16)
            prep_queue: asyncio.Queue[tuple | None] = asyncio.Queue(maxsize=4)
            stop_requested = False

            async def receiver() -> None:
                nonlocal stop_requested
                while True:
                    message = await ws.receive()
                    if message["type"] == "websocket.disconnect":
                        await recv_queue.put(None)
                        return
                    if message.get("text") is not None:
                        if json.loads(message["text"]).get("action") == "stop":
                            stop_requested = True
                            await recv_queue.put(None)
                            return
                        raise ValueError("Expected a binary frame or stop")
                    if message.get("bytes") is None:
                        raise ValueError("Expected a binary frame")
                    await recv_queue.put(message["bytes"])

            async def preparer() -> None:
                while True:
                    data = await recv_queue.get()
                    if data is None:
                        await prep_queue.put(None)
                        return
                    item = await asyncio.to_thread(prepare, data)
                    await prep_queue.put(item)

            async def worker() -> None:
                while True:
                    item = await prep_queue.get()
                    if item is None:
                        if stop_requested:
                            await ws.send_json({"action": "done", "frames": record_index})
                        return
                    payload_text = await asyncio.to_thread(infer_and_track, *item)
                    await ws.send_text(payload_text)

            tasks = [
                asyncio.create_task(receiver()),
                asyncio.create_task(preparer()),
                asyncio.create_task(worker()),
            ]
            try:
                done_tasks, pending_tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                for t in done_tasks:
                    if t.exception() is not None:
                        raise t.exception()
                await asyncio.gather(*pending_tasks)
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        except WebSocketDisconnect:
            pass
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            await ws.send_json({"action": "error", "message": str(exc)})
            await ws.close(code=1008)
        except Exception as exc:
            await ws.send_json({"action": "error", "message": f"Inference failed: {exc}"})
            await ws.close(code=1011)
        finally:
            if writer is not None:
                writer.close()
