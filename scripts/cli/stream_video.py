"""Decode video locally, stream model-sized input, and save bbox + timings."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.io.frame_reader import FrameReader
from src.io.hf_video import parse_bucket_video, resolve_video
from src.io.stream_protocol import pack_frame
from src.runtime.detector_runtime import crop_roi, detect_content_roi, letterbox_rgb_u8, load_calibration


def calibration_for(source: Path, path: Path | None) -> list[float] | None:
    if path is None:
        return None
    data = json.loads(path.read_text())
    site = next((p.upper() for p in source.parts if p.upper() in {"FI", "FIDRT", "TI"}), None)
    if site is None and "fluid/video" in source.as_posix():
        site = "FIDRT"
    matched = f"{site}/{source.stem}" in data or any("/" not in key and key in source.stem for key in data)
    return list(load_calibration(source, path).H_img_to_ground) if matched else None


async def stream_source(args, source: Path, source_uri: str | None = None, source_prepare_s: float = 0.0) -> Path:
    started = time.perf_counter()
    import cv2
    import websockets

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Cannot determine source FPS: {source}")
    bucket_source = parse_bucket_video(source_uri) if source_uri else None
    calibration_source = ROOT / "data/fluid" / bucket_source[1] if bucket_source else source
    calibration = calibration_for(calibration_source, args.calib_json)
    start_frame = getattr(args, "start_frame", 0)
    track_epoch = getattr(args, "track_epoch", 0)
    reader = iter(FrameReader(source, max_frames=args.max_frames or None, fallback_fps=fps, start_frame=start_frame))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = args.output_file or args.output_dir / f"stream_{source.parent.name}_{source.stem}_{stamp}_{uuid4().hex[:8]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    samples: dict[str, list[float]] = {}
    count = 0
    inflight = max(1, int(getattr(args, "inflight", 8)))
    try:
        async with websockets.connect(args.url, max_size=8 * 1024 * 1024, open_timeout=15, close_timeout=5, compression=None) as ws:
            await ws.send(json.dumps({"source": str(source.resolve()), "source_fps": fps, "conf": args.conf,
                                      "conflict_mode": args.conflict_mode, "calibration": calibration}))
            ready = json.loads(await asyncio.wait_for(ws.recv(), args.timeout))
            if ready.get("action") != "ready":
                raise RuntimeError(ready.get("message", "Server did not accept stream"))
            if args.require_npu and not ready["backend"].startswith("NPU"):
                raise RuntimeError(f"NPU required; server reports {ready['backend']}")
            size_hw = tuple(int(v) for v in ready["size_hw"])
            print(f"[connected] {ready['backend']} | input {size_hw} | calibrated={ready['calibrated']} | inflight={inflight}", flush=True)
            loop = asyncio.get_running_loop()
            packed_queue: asyncio.Queue = asyncio.Queue()
            prefetch_cap = threading.Semaphore(max(inflight * 2, 16))
            stop_producer = threading.Event()
            inflight_sem = asyncio.Semaphore(inflight)
            expected_ids: deque[int] = deque()
            pending: dict[int, tuple[float, float, float, float, int]] = {}

            def producer() -> None:
                cached_roi: tuple[int, int, int, int] | None = None
                try:
                    while not stop_producer.is_set():
                        prefetch_cap.acquire()
                        if stop_producer.is_set():
                            break
                        frame_start = time.perf_counter()
                        try:
                            packet = next(reader)
                        except StopIteration:
                            loop.call_soon_threadsafe(packed_queue.put_nowait, ("eof", None))
                            return
                        decode_end = time.perf_counter()
                        if args.roi_crop:
                            if cached_roi is None:
                                cached_roi = detect_content_roi(packet.image_rgb)
                            frame_in, _ = crop_roi(packet.image_rgb, cached_roi)
                            roi_meta = list(cached_roi)
                        else:
                            frame_in = packet.image_rgb
                            roi_meta = None
                        rgb, _, _, _ = letterbox_rgb_u8(frame_in, size_hw)
                        meta = {
                            "frame_id": packet.frame_id,
                            "timestamp_ms": packet.timestamp_ms,
                            "width": packet.width,
                            "height": packet.height,
                        }
                        if roi_meta is not None:
                            meta["roi_xyxy"] = roi_meta
                        payload = pack_frame(
                            rgb,
                            meta,
                            jpeg_quality=args.jpeg_quality if args.encoding == "jpeg" else None,
                        )
                        pack_end = time.perf_counter()
                        item = (
                            packet.frame_id,
                            payload,
                            frame_start,
                            (decode_end - frame_start) * 1000.0,
                            (pack_end - decode_end) * 1000.0,
                        )
                        loop.call_soon_threadsafe(packed_queue.put_nowait, ("frame", item))
                except Exception as exc:
                    loop.call_soon_threadsafe(packed_queue.put_nowait, ("error", exc))

            producer_thread = threading.Thread(target=producer, daemon=True)
            producer_thread.start()

            with path.open("x", encoding="utf-8", buffering=1) as output:
                async def sender() -> None:
                    last_send = 0.0
                    while True:
                        kind, data = await packed_queue.get()
                        if kind == "error":
                            raise data
                        if kind == "eof":
                            await ws.send(json.dumps({"action": "stop"}))
                            return
                        prefetch_cap.release()
                        frame_id, payload, frame_start, decode_ms, preprocess_ms = data
                        await inflight_sem.acquire()
                        if args.realtime and last_send > 0.0:
                            delay = (1.0 / fps) - (time.perf_counter() - last_send)
                            if delay > 0:
                                await asyncio.sleep(delay)
                        send_start = time.perf_counter()
                        last_send = send_start
                        expected_ids.append(frame_id)
                        pending[frame_id] = (send_start, frame_start, decode_ms, preprocess_ms, len(payload))
                        await ws.send(payload)

                async def receiver() -> None:
                    nonlocal count
                    while True:
                        record = json.loads(await asyncio.wait_for(ws.recv(), args.timeout))
                        received = time.perf_counter()
                        act = record.get("action")
                        if act == "error":
                            raise RuntimeError(record.get("message", "Inference failed"))
                        if act == "done":
                            if record.get("frames") != count or expected_ids:
                                raise RuntimeError("Server frame count does not match saved results")
                            return
                        if not expected_ids or record.get("frame_id") != expected_ids[0]:
                            raise RuntimeError("Response frame ID does not match the request")
                        fid = expected_ids.popleft()
                        send_start, frame_start, decode_ms, preprocess_ms, payload_bytes = pending.pop(fid)
                        inflight_sem.release()
                        metrics = record["latency_ms"]
                        metrics["client_decode"] = round(decode_ms, 4)
                        metrics["client_preprocess"] = round(preprocess_ms, 4)
                        metrics["roundtrip"] = round((received - send_start) * 1000, 4)
                        metrics["client_frame_total"] = round((received - frame_start) * 1000, 4)
                        record["stream_bytes"] = payload_bytes
                        record["stream_encoding"] = args.encoding
                        if args.encoding == "jpeg":
                            record["jpeg_quality"] = args.jpeg_quality
                        record["client_send_elapsed_ms"] = round((send_start - started) * 1000, 4)
                        record["client_received_elapsed_ms"] = round((received - started) * 1000, 4)
                        record["source_fps"] = fps
                        record["track_epoch"] = track_epoch
                        record["model_input_hw"] = size_hw
                        record["calibration"] = calibration
                        if source_uri is not None:
                            record["source_uri"] = source_uri
                        output.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                        count += 1
                        for key, value in metrics.items():
                            samples.setdefault(key, []).append(value)
                        if count == 1 or count % 50 == 0:
                            wall = count / max(received - started, 1e-6)
                            print(f"[stream] {source.name} {count} frames ({wall:.2f} FPS) | detector {metrics['detect']:.1f} ms | RTT {metrics['roundtrip']:.1f} ms", flush=True)

                send_task = asyncio.create_task(sender())
                recv_task = asyncio.create_task(receiver())
                try:
                    done_tasks, pending_tasks = await asyncio.wait([send_task, recv_task], return_when=asyncio.FIRST_EXCEPTION)
                    for t in done_tasks:
                        if t.exception() is not None:
                            raise t.exception()
                    await asyncio.gather(*pending_tasks)
                finally:
                    stop_producer.set()
                    prefetch_cap.release()
                    for t in (send_task, recv_task):
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(send_task, recv_task, return_exceptions=True)
                    producer_thread.join(timeout=2.0)
    finally:
        reader.close()
    elapsed = time.perf_counter() - started
    summary = {"source": str(source), "frames": count, "start_frame": start_frame,
               "track_epoch": track_epoch, "backend": ready["backend"],
               "elapsed_s": elapsed, "wall_fps": count / elapsed,
               "source_prepare_s": source_prepare_s, "total_elapsed_s": source_prepare_s + elapsed,
               "latency_ms": {key: {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
                              for key, values in samples.items()}}
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[OK] {count} frames in {elapsed:.2f}s ({count / elapsed:.2f} FPS) -> {path}", flush=True)
    print(f"[OK] Total including source download/cache: {source_prepare_s + elapsed:.2f}s", flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8002/ws/infer", help="Device WebSocket via SSH port forwarding")
    parser.add_argument("--source", nargs="+", required=True, help="Local video paths or hf://buckets/owner/bucket/path.mp4")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/hf-cache"), help="Cache for selected HF Bucket videos")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stream-runs"))
    parser.add_argument("--output-file", type=Path, help="Explicit JSONL output path for one source")
    parser.add_argument("--calib-json", type=Path, default=None, help="Original-pixel homographies; unmatched videos run without conflicts")
    parser.add_argument("--conflict-mode", choices=["ttc", "ttc_dgt", "conflict_net"], default="conflict_net")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--roi-crop", action="store_true", help="Crop black borders on the first frame before letterboxing")
    parser.add_argument("--max-frames", type=int, default=0, help="Per video; 0 processes every frame")
    parser.add_argument("--start-frame", type=int, default=0, help="First source frame, for restarting an interrupted recording")
    parser.add_argument("--track-epoch", type=int, default=0, help="Independent tracker segment after reconnecting")
    parser.add_argument("--realtime", action="store_true", help="Pace frames at source FPS; otherwise process as fast as possible")
    parser.add_argument("--encoding", choices=["lossless", "jpeg"], default="lossless", help="Lossless preserves model input; JPEG reduces bandwidth but can change predictions")
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--inflight", type=int, default=8, help="Max frames in flight for pipelined streaming (1 = sequential)")
    parser.add_argument("--require-npu", action="store_true", help="Reject a server reporting CPU inference")
    parser.add_argument("--timeout", type=float, default=120, help="Maximum seconds to wait for each response")
    args = parser.parse_args()
    if args.output_file and len(args.source) != 1:
        parser.error("--output-file accepts exactly one source")
    if min(args.max_frames, args.start_frame, args.track_epoch) < 0 or args.inflight < 1 or args.timeout <= 0 or not np.isfinite(args.timeout) or not 1 <= args.jpeg_quality <= 100:
        parser.error("max-frames must be nonnegative; inflight >= 1; timeout positive; JPEG quality between 1 and 100")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    async def run():
        for name in args.source:
            preparing = time.perf_counter()
            source = await asyncio.to_thread(resolve_video, str(name), args.cache_dir, ROOT / "data/fluid")
            prepare_s = time.perf_counter() - preparing
            await stream_source(args, source, str(name) if str(name).startswith(("hf://", "https://")) else None, prepare_s)

    asyncio.run(run())


if __name__ == "__main__":
    main()
