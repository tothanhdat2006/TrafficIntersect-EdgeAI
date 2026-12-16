"""Exercise the actual WebSocket protocol, original-coordinate bbox, and JSONL logs."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import uvicorn
import websockets
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ventunoq import letterbox_rgb, letterbox_rgb_u8
from src.stream_protocol import pack_frame, unpack_frame
from web.metadata_stream import install_metadata_routes


async def check() -> None:
    class FakeEngine:
        size_hw = (384, 640)
        runtime_label = "Synthetic test backend"
        calls = 0

        def make_conflict_predictor(self):
            return None

        def detect(self, tensor):
            assert tensor.shape == (1, 3, 384, 640)
            np.testing.assert_array_equal(tensor, expected_tensor)
            self.calls += 1
            if self.calls == 1:
                return [np.array([[[200, 180, 220, 200, 0.9, 2]]], dtype=np.float32)]
            return [np.zeros((1, 1, 6), dtype=np.float32)]

    rgb = np.full((2160, 3840, 3), 72, dtype=np.uint8)
    canvas, _, _, _ = letterbox_rgb_u8(rgb, (384, 640))
    expected_tensor = letterbox_rgb(rgb, (384, 640))[0]
    header = dict(frame_id=0, timestamp_ms=0, width=3840, height=2160)
    for compress in (False, True):
        encoded = pack_frame(canvas, header, compress=compress)
        decoded, restored = unpack_frame(encoded, (384, 640))
        np.testing.assert_array_equal(restored, canvas)
        assert decoded["frame_id"] == 0
        for bad in (b"garbage", encoded[:-5]):
            try:
                unpack_frame(bad, (384, 640))
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted a truncated frame")
    jpeg = pack_frame(canvas, header, jpeg_quality=90)
    jpeg_header, decoded_jpeg = unpack_frame(jpeg, (384, 640))
    assert jpeg_header["encoding"] == "jpeg" and decoded_jpeg.shape == canvas.shape

    with tempfile.TemporaryDirectory() as folder:
        app = FastAPI()
        engine = FakeEngine()
        install_metadata_routes(app, {"engine": engine, "results_dir": Path(folder)})
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for _ in range(300):
                if server.started:
                    break
                await asyncio.sleep(0.01)
            assert server.started, "Test server did not start"
            url = f"ws://127.0.0.1:{port}/ws/infer"
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"source": "synthetic.mp4", "source_fps": 10, "conflict_mode": "ttc"}))
                ready = json.loads(await ws.recv())
                assert ready["action"] == "ready" and ready["calibrated"] is False
                await ws.send(pack_frame(canvas, header))
                first = json.loads(await ws.recv())
                assert first["frame_id"] == 0 and first["backend"] == engine.runtime_label
                assert "image_b64" not in first and first["conflicts"] == []
                np.testing.assert_allclose(first["detections"][0]["xyxy_px"], [1200, 1008, 1320, 1128], atol=0.01)
                await ws.send(pack_frame(canvas, {**header, "frame_id": 1, "timestamp_ms": 100}))
                empty = json.loads(await ws.recv())
                assert empty["detections"] == [] and empty["record_index"] == 1
                await ws.send(json.dumps({"action": "stop"}))
                assert json.loads(await ws.recv()) == {"action": "done", "frames": 2}
            paths = list(Path(folder).glob("*.jsonl"))
            assert len(paths) == 1
            logged = [json.loads(line) for line in paths[0].read_text().splitlines()]
            assert len(logged) == 2 and logged[1]["detections"] == []
            assert logged[0]["timestamp_ms"] == 0

            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"conflict_mode": "ttc"}))
                assert json.loads(await ws.recv())["action"] == "ready"
                await ws.send(pack_frame(canvas, header))
                await ws.recv()
                await ws.send(pack_frame(canvas, header))
                assert json.loads(await ws.recv())["action"] == "error", "Duplicate frame ID was accepted"
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"conflict_mode": "conflict_net"}))
                assert json.loads(await ws.recv())["action"] == "error", "Missing ConflictNet was silently substituted"
        finally:
            server.should_exit = True
            await task
            sock.close()
    print("[OK] Lossless input matches direct preprocessing; WebSocket bbox maps to original pixels")
    print("[OK] Empty frames saved; no overlay bytes; duplicates and missing model rejected")


if __name__ == "__main__":
    asyncio.run(check())
