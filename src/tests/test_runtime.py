"""Unit tests for src.runtime (config_loader and detector_runtime)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import detector_runtime as dr
from src.runtime.config_loader import load_config


class TestConfigLoader(unittest.TestCase):
    def test_load_yaml_json_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jp = root / "cfg.json"
            jp.write_text(json.dumps({"a": 1}), encoding="utf-8")
            self.assertEqual(load_config(jp), {"a": 1})

            yp = root / "cfg.yaml"
            yp.write_text("ra1:\n  low_conf_th: 0.1\n", encoding="utf-8")
            self.assertEqual(load_config(yp)["ra1"]["low_conf_th"], 0.1)

            bad_ext = root / "cfg.txt"
            bad_ext.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_ext)

            list_json = root / "list.json"
            list_json.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(list_json)

            with self.assertRaises(FileNotFoundError):
                load_config(root / "missing.yaml")

            with mock.patch.dict(sys.modules, {"yaml": None}):
                with self.assertRaises(ImportError):
                    load_config(yp)


class TestDetectorRuntime(unittest.TestCase):
    def test_letterbox_cv2_and_pil_fallback(self) -> None:
        img = np.full((100, 200, 3), 200, dtype=np.uint8)
        u8_cv, r_cv, px_cv, py_cv = dr.letterbox_rgb_u8(img, (128, 128))
        self.assertEqual(u8_cv.shape, (128, 128, 3))
        self.assertAlmostEqual(r_cv, 128 / 200)
        self.assertEqual((px_cv, py_cv), (0, 32))

        with mock.patch.object(dr, "_cv2", None):
            u8_pil, r_pil, px_pil, py_pil = dr.letterbox_rgb_u8(img, (128, 128))
        self.assertEqual(u8_pil.shape, (128, 128, 3))
        self.assertAlmostEqual(r_pil, r_cv)
        self.assertEqual((px_pil, py_pil), (px_cv, py_cv))

        x, r, px, py = dr.letterbox_rgb(img, (128, 128))
        self.assertEqual(x.shape, (1, 3, 128, 128))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(0.0 <= float(x.min()) <= float(x.max()) <= 1.0)
        self.assertEqual((px, py), (0, 32))
        self.assertAlmostEqual(r, r_cv)

    def test_greedy_nms_by_class(self) -> None:
        self.assertEqual(dr.greedy_nms_by_class(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), 0.5), [])
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],  # overlaps box 0, same class -> suppressed
            [0.0, 0.0, 10.0, 10.0],  # overlaps box 0, different class -> kept
        ])
        confs = np.array([0.9, 0.8, 0.7])
        cids = np.array([0, 0, 1])
        keep = dr.greedy_nms_by_class(boxes, confs, cids, iou_th=0.5)
        self.assertEqual(keep, [0, 2])

    def test_decode_yolo_variants(self) -> None:
        # 1. End-to-end 6-col format (COCO class 2 -> car)
        e2e = np.array([[[10.0, 20.0, 50.0, 60.0, 0.9, 2.0], [0.0, 0.0, 10.0, 10.0, 0.1, 2.0]]], dtype=np.float32)
        dets = dr.decode_yolo_to_detections(1, [e2e], r=1.0, pad_x=0, pad_y=0, conf_th=0.25)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].cls, "car")

        # 2. Single-output raw head (1, 12, 20) -> transposed inside decoder, 8 FLUID classes
        raw = np.zeros((1, 12, 20), dtype=np.float32)
        raw[0, :4, 0] = [50.0, 50.0, 20.0, 10.0]
        raw[0, 4 + 7, 0] = 0.8  # moped
        # degenerate box (width 0) -> skipped
        raw[0, :4, 1] = [50.0, 50.0, 0.0, 10.0]
        raw[0, 4 + 0, 1] = 0.9
        dets_raw = dr.decode_yolo_to_detections(2, [raw], r=0.5, pad_x=10, pad_y=10, conf_th=0.25)
        self.assertEqual(len(dets_raw), 1)
        self.assertEqual(dets_raw[0].cls, "moped")
        # x1 = (40 - 10) / 0.5 = 60, x2 = (60 - 10) / 0.5 = 100
        self.assertAlmostEqual(dets_raw[0].xyxy_px[0], 60.0)
        self.assertAlmostEqual(dets_raw[0].xyxy_px[2], 100.0)

        # 3. Two-output split head (boxes, scores)
        boxes = np.array([[50.0, 50.0, 20.0, 20.0]], dtype=np.float32).T.reshape(1, 4, 1)
        scores = np.zeros((1, 8, 1), dtype=np.float32)
        scores[0, 0, 0] = 0.75  # car
        dets_split = dr.decode_yolo_to_detections(3, [scores, boxes], r=1.0, pad_x=0, pad_y=0, conf_th=0.25)
        self.assertEqual(len(dets_split), 1)
        self.assertEqual(dets_split[0].cls, "car")

        # 4. Empty above conf threshold
        self.assertEqual(dr.decode_yolo_to_detections(4, [scores, boxes], r=1.0, pad_x=0, pad_y=0, conf_th=0.99), [])

        # 5. Unmapped COCO class -> filtered out
        unmapped = np.array([[[10.0, 20.0, 50.0, 60.0, 0.9, 4.0]]], dtype=np.float32)  # airplane
        self.assertEqual(dr.decode_yolo_to_detections(5, [unmapped], r=1.0, pad_x=0, pad_y=0, conf_th=0.25), [])

    def test_load_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "calib.json"
            h_fi = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            h_sub = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]
            h_fidrt = [3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]
            cp.write_text(json.dumps({"FI/clip1": h_fi, "special": h_sub, "FIDRT/vid": h_fidrt}), encoding="utf-8")

            self.assertEqual(dr.load_calibration(Path("data/FI/clip1.mp4"), cp).H_img_to_ground, tuple(h_fi))
            self.assertEqual(dr.load_calibration(Path("data/my_special_clip.mp4"), cp).H_img_to_ground, tuple(h_sub))
            self.assertEqual(dr.load_calibration(Path("data/fluid/video/vid.mp4"), cp).H_img_to_ground, tuple(h_fidrt))
            self.assertEqual(dr.load_calibration(Path("data/unknown.mp4"), cp).H_img_to_ground[0], 0.05)
            self.assertEqual(dr.load_calibration(Path("data/unknown.mp4"), None).H_img_to_ground[0], 0.05)

    def test_run_qnn_dlc_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "qnn"

            def fake_run(cmd, check, stdout):
                res_dir = tmp_dir / "out" / "Result_0"
                res_dir.mkdir(parents=True, exist_ok=True)
                np.array([1.0, 2.0, 3.0], dtype=np.float32).tofile(res_dir / "out0.raw")

            with mock.patch("subprocess.run", side_effect=fake_run) as m_run:
                outs = dr.run_qnn_dlc(Path("m.dlc"), np.zeros((1, 3), dtype=np.float32), "libQnnHtp.so", tmp_dir)
            m_run.assert_called_once()
            self.assertEqual(len(outs), 1)
            np.testing.assert_allclose(outs[0], [1.0, 2.0, 3.0])

    def test_detect_crop_roi_and_decode_roundtrip(self) -> None:
        # All-black image falls back to full frame
        black = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(dr.detect_content_roi(black), (0, 0, 200, 100))

        # Black borders on left/right (200 px each), content in [200..800, 0..400]
        img = np.zeros((400, 1000, 3), dtype=np.uint8)
        img[:, 200:800] = 80
        roi = dr.detect_content_roi(img, threshold=15)
        self.assertEqual(roi, (200, 0, 800, 400))

        cropped, offset = dr.crop_roi(img, roi)
        self.assertEqual(cropped.shape, (400, 600, 3))
        self.assertEqual(offset, (200, 0))

        # Round-trip a ground-truth box (300, 150, 340, 190) in full-frame coords
        _, r, px, py = dr.letterbox_rgb_u8(cropped, (384, 640))
        x1_lb = (300 - offset[0]) * r + px
        y1_lb = (150 - offset[1]) * r + py
        x2_lb = (340 - offset[0]) * r + px
        y2_lb = (190 - offset[1]) * r + py
        pred = np.array([[[x1_lb, y1_lb, x2_lb, y2_lb, 0.9, 2.0]]], dtype=np.float32)

        dets = dr.decode_yolo_to_detections(1, [pred], r, px, py, conf_th=0.25, roi_offset=offset)
        self.assertEqual(len(dets), 1)
        np.testing.assert_allclose(dets[0].xyxy_px, (300.0, 150.0, 340.0, 190.0), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
