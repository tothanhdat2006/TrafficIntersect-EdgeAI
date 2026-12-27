"""Unit tests for src.io (frame_reader, frame_results, hf_video, stream_protocol)."""

from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.schema import ConflictEvent, Detection
from src.eval.evaluation_report import ProcessLatency
from src.io import stream_protocol as sp
from src.io.frame_reader import FrameReader
from src.io.frame_results import FrameResultWriter, make_frame_record
from src.io.hf_video import parse_bucket_video, resolve_video


class TestFrameReader(unittest.TestCase):
    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                FrameReader(p, stride=0)
            with self.assertRaises(ValueError):
                FrameReader(p, start_frame=-1)
            with self.assertRaises(ValueError):
                FrameReader(p, max_frames=0)
            with self.assertRaises(FileNotFoundError):
                FrameReader(p / "nope")

    def test_iter_image_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for i in range(5):
                Image.fromarray(np.full((16, 24, 3), i * 20, dtype=np.uint8)).save(d / f"f_{i:02d}.png")
            (d / "ignore.txt").write_text("x", encoding="utf-8")

            pkts = list(FrameReader(d, start_frame=1, stride=2, max_frames=1, fallback_fps=10.0))
            self.assertEqual(len(pkts), 1)
            self.assertEqual(pkts[0].frame_id, 2)
            self.assertEqual((pkts[0].width, pkts[0].height), (24, 16))
            self.assertAlmostEqual(pkts[0].timestamp_ms, 200.0)

    def test_iter_video_file(self) -> None:
        if cv2 is None:
            self.skipTest("opencv-python (cv2) not installed")
        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "clip.avi"
            writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
            for i in range(6):
                writer.write(np.full((24, 32, 3), i * 30, dtype=np.uint8))
            writer.release()

            pkts = list(FrameReader(vp, start_frame=2, stride=2, max_frames=2, fallback_fps=10.0))
            self.assertEqual([p.frame_id for p in pkts], [2, 4])
            self.assertEqual(pkts[0].image_rgb.shape, (24, 32, 3))

            bad = Path(tmp) / "bad.avi"
            bad.write_bytes(b"not a video")
            with self.assertRaises(RuntimeError):
                list(FrameReader(bad))

            # Missing cv2 raises ImportError
            with mock.patch.dict(sys.modules, {"cv2": None}):
                with self.assertRaises(ImportError):
                    list(FrameReader(vp))

            # Failed seek raises RuntimeError
            fake_cap = mock.MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.return_value = 0.0
            fake_cap.set.return_value = False
            with mock.patch("cv2.VideoCapture", return_value=fake_cap):
                with self.assertRaises(RuntimeError):
                    list(FrameReader(vp, start_frame=5))

            fake_cap.set.return_value = True
            with mock.patch("cv2.VideoCapture", return_value=fake_cap):
                with self.assertRaises(RuntimeError):
                    list(FrameReader(vp, start_frame=5))


class TestFrameResults(unittest.TestCase):
    def test_writer_filters_untracked_and_writes_jsonl(self) -> None:
        det_ok = Detection(1, "car", 0.9, (1.0, 2.0, 10.0, 20.0))
        det_drop = Detection(1, "moped", 0.12, (3.0, 4.0, 8.0, 9.0))
        ev = ConflictEvent(1, 5, 6, 1.2, 3.4, (4.0, 5.0))
        lat = ProcessLatency(10.0, 2.0, 1.0, 0.5)

        rec = make_frame_record(
            source="src.mp4", source_kind="video", backend="onnx",
            record_index=0, frame_id=1, timestamp_ms=100.0, image_size=(640, 384),
            conflict_mode="ttc", preprocess_ms=1.5, latency=lat,
            detections=[det_ok, det_drop], track_ids=[5, -1], events=[ev],
        )
        self.assertEqual(len(rec["detections"]), 1)
        self.assertEqual(rec["detections"][0]["track_id"], 5)
        self.assertEqual(len(rec["conflicts"]), 1)
        self.assertAlmostEqual(rec["latency_ms"]["pipeline_total"], 15.0)

        with tempfile.TemporaryDirectory() as tmp:
            with FrameResultWriter(Path(tmp), source="src.mp4", source_kind="video", backend="onnx") as w:
                w.write(
                    frame_id=1, timestamp_ms=100.0, image_size=(640, 384),
                    conflict_mode="ttc", preprocess_ms=1.5, latency=lat,
                    detections=[det_ok, det_drop], track_ids=[5, -1], events=[ev],
                )
            lines = w.path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["detections"][0]["track_id"], 5)


class TestStreamProtocol(unittest.TestCase):
    def test_roundtrip_zlib_raw_and_jpeg(self) -> None:
        rgb = np.full((16, 32, 3), 120, dtype=np.uint8)
        meta = {"frame_id": 7}

        # zlib-rgb8
        packed = sp.pack_frame(rgb, meta, compress=True)
        hdr, out = sp.unpack_frame(packed, (16, 32))
        self.assertEqual(hdr["encoding"], "zlib-rgb8")
        np.testing.assert_array_equal(out, rgb)

        # rgb8 raw
        raw_packed = sp.pack_frame(rgb, meta, compress=False)
        hdr, out = sp.unpack_frame(raw_packed, (16, 32))
        self.assertEqual(hdr["encoding"], "rgb8")
        np.testing.assert_array_equal(out, rgb)

        # jpeg via cv2 (when available)
        if cv2 is not None:
            jpg_packed = sp.pack_frame(rgb, meta, jpeg_quality=90)
            hdr, out = sp.unpack_frame(jpg_packed, (16, 32))
            self.assertEqual(hdr["encoding"], "jpeg")
            self.assertEqual(out.shape, (16, 32, 3))

        # jpeg via PIL fallback
        with mock.patch.object(sp, "_cv2", None):
            jpg_pil = sp.pack_frame(rgb, meta, jpeg_quality=90)
            hdr, out = sp.unpack_frame(jpg_pil, (16, 32))
        self.assertEqual(hdr["encoding"], "jpeg")
        self.assertEqual(out.shape, (16, 32, 3))

    def test_pack_and_unpack_errors(self) -> None:
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sp.pack_frame(rgb.astype(np.float32), {})
        with self.assertRaises(ValueError):
            sp.pack_frame(rgb, {}, jpeg_quality=0)
        with self.assertRaises(ValueError):
            sp.pack_frame(rgb, {"big": "x" * 70000})
        with self.assertRaises(ValueError):
            sp.unpack_frame(b"BAD!", (8, 8))
        with self.assertRaises(ValueError):
            sp.unpack_frame(sp.MAGIC + struct.pack("<I", 70000), (8, 8))
        non_dict = sp.MAGIC + struct.pack("<I", 2) + b"[]"
        with self.assertRaises(ValueError):
            sp.unpack_frame(non_dict, (8, 8))
        bad_enc = sp.MAGIC + struct.pack("<I", 16) + b'{"encoding":"x"}'
        with self.assertRaises(ValueError):
            sp.unpack_frame(bad_enc, (8, 8))
        bad_zlib = sp.MAGIC + struct.pack("<I", 24) + b'{"encoding":"zlib-rgb8"}' + b"corrupt"
        with self.assertRaises(Exception):
            sp.unpack_frame(bad_zlib, (8, 8))
        # Valid zlib stream with trailing unused bytes triggers ValueError
        import zlib
        extra_zlib = sp.MAGIC + struct.pack("<I", 24) + b'{"encoding":"zlib-rgb8"}' + zlib.compress(bytes(8 * 8 * 3)) + b"extra"
        with self.assertRaises(ValueError):
            sp.unpack_frame(extra_zlib, (8, 8))
        short_raw = sp.MAGIC + struct.pack("<I", 19) + b'{"encoding":"rgb8"}' + b"123"
        with self.assertRaises(ValueError):
            sp.unpack_frame(short_raw, (8, 8))
        jpg_packed = sp.pack_frame(rgb, {}, jpeg_quality=80)
        if cv2 is not None:
            with self.assertRaises(ValueError):
                sp.unpack_frame(jpg_packed, (16, 16))
        with mock.patch.object(sp, "_cv2", None):
            with self.assertRaises(ValueError):
                sp.unpack_frame(jpg_packed, (16, 16))


class _FakeResp(io.BytesIO):
    def __init__(self, data: bytes, headers: dict[str, str], status: int = 200) -> None:
        super().__init__(data)
        self.headers = headers
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TestHfVideo(unittest.TestCase):
    def test_parse_bucket_video(self) -> None:
        self.assertIsNone(parse_bucket_video("local/video.mp4"))
        self.assertEqual(
            parse_bucket_video("hf://buckets/owner/bkt/dir/clip.mp4"),
            ("owner/bkt", "dir/clip.mp4"),
        )
        self.assertEqual(
            parse_bucket_video("https://huggingface.co/buckets/owner/bkt/resolve/dir/clip.mp4"),
            ("owner/bkt", "dir/clip.mp4"),
        )
        for bad in (
            "https://huggingface.co/buckets/owner/bkt/tree/main",
            "hf://buckets/owner/bkt",
            "hf://buckets/owner/bkt/../clip.mp4",
            "hf://buckets/owner/bkt/file.txt",
        ):
            with self.assertRaises(ValueError):
                parse_bucket_video(bad)

    def test_resolve_video_local_download_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            local = Path(tmp) / "local"
            self.assertEqual(resolve_video("a.mp4", cache), Path("a.mp4"))
            with self.assertRaises(ValueError):
                resolve_video("ftp://example.com/a.mp4", cache)

            uri = "hf://buckets/bibocat/fluid-edgeai-dataset/FI/clip.mp4"
            payload = b"0123456789"
            head_resp = _FakeResp(b"", {"Content-Length": str(len(payload)), "ETag": '"e1"'})

            # Reuse local dataset file if size matches
            local_file = local / "FI" / "clip.mp4"
            local_file.parent.mkdir(parents=True)
            local_file.write_bytes(payload)
            with mock.patch("src.io.hf_video.urlopen", return_value=head_resp):
                self.assertEqual(resolve_video(uri, cache, local_data=local), local_file)

            # Fresh download + subsequent cache hit
            def fake_open_fresh(req, timeout=30):
                if req.get_method() == "HEAD":
                    return _FakeResp(b"", {"Content-Length": str(len(payload)), "ETag": '"e1"'})
                return _FakeResp(payload, {}, status=200)

            with mock.patch("src.io.hf_video.urlopen", side_effect=fake_open_fresh):
                got = resolve_video(uri, cache)
                self.assertEqual(got.read_bytes(), payload)
                # Cache hit (only HEAD called)
                self.assertEqual(resolve_video(uri, cache), got)

            # Resume from partial download
            uri2 = "hf://buckets/owner/bkt/clip2.mp4"
            part = cache / "owner/bkt/clip2.mp4.part"
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(payload[:4])

            def fake_open_resume(req, timeout=30):
                if req.get_method() == "HEAD":
                    return _FakeResp(b"", {"Content-Length": str(len(payload)), "ETag": '"e2"'})
                return _FakeResp(payload[4:], {"Content-Range": f"bytes 4-9/{len(payload)}"}, status=206)

            with mock.patch("src.io.hf_video.urlopen", side_effect=fake_open_resume):
                got2 = resolve_video(uri2, cache)
                self.assertEqual(got2.read_bytes(), payload)

            # Error branches: changed remote, oversized partial, rejected resume, incomplete download
            part3 = cache / "owner/bkt/clip3.mp4.part"
            part3.parent.mkdir(parents=True, exist_ok=True)
            part3.write_bytes(payload[:3])
            part3.with_suffix(part3.suffix + ".json").write_text(json.dumps({"url": "old", "size": 1, "etag": ""}))
            with mock.patch("src.io.hf_video.urlopen", return_value=_FakeResp(b"", {"Content-Length": "10", "ETag": '"new"'})):
                with self.assertRaises(ValueError):
                    resolve_video("hf://buckets/owner/bkt/clip3.mp4", cache)

            part4 = cache / "owner/bkt/clip4.mp4.part"
            part4.write_bytes(b"0" * 20)
            with mock.patch("src.io.hf_video.urlopen", return_value=_FakeResp(b"", {"Content-Length": "10", "ETag": '"e"'})):
                with self.assertRaises(ValueError):
                    resolve_video("hf://buckets/owner/bkt/clip4.mp4", cache)

            part5 = cache / "owner/bkt/clip5.mp4.part"
            part5.write_bytes(b"0123")
            def fake_no_206(req, timeout=30):
                if req.get_method() == "HEAD":
                    return _FakeResp(b"", {"Content-Length": "10", "ETag": '"e"'})
                return _FakeResp(b"0123456789", {}, status=200)
            with mock.patch("src.io.hf_video.urlopen", side_effect=fake_no_206):
                with self.assertRaises(ValueError):
                    resolve_video("hf://buckets/owner/bkt/clip5.mp4", cache)

            def fake_short(req, timeout=30):
                if req.get_method() == "HEAD":
                    return _FakeResp(b"", {"Content-Length": "10", "ETag": '"e"'})
                return _FakeResp(b"012", {}, status=200)
            with mock.patch("src.io.hf_video.urlopen", side_effect=fake_short):
                with self.assertRaises(ValueError):
                    resolve_video("hf://buckets/owner/bkt/clip6.mp4", cache)


if __name__ == "__main__":
    unittest.main()
