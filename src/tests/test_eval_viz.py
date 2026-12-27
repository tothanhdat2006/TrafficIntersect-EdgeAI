"""Unit tests for src.eval (evaluation_report, latency_profiler) and src.viz (overlay_renderer)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.schema import ConflictEvent, Detection
from src.eval.evaluation_report import EvaluationReportExporter, EvaluationResult, ProcessLatency
from src.eval.latency_profiler import LatencyProfiler
from src.viz.overlay_renderer import OverlayRenderer


class TestEvaluationReport(unittest.TestCase):
    def test_markdown_json_and_csv_export(self) -> None:
        lat = ProcessLatency(10.0, 2.0, 1.5, 0.5)
        self.assertAlmostEqual(lat.total_ms, 14.0)
        runs = {"npu": EvaluationResult(IoU=0.81, dist_mse=0.12, latency=lat, fps=71.4)}

        md = EvaluationReportExporter.to_markdown_table(runs)
        self.assertIn("npu", md)
        self.assertIn("14.00", md)

        with tempfile.TemporaryDirectory() as tmp:
            jp = Path(tmp) / "report.json"
            cp = Path(tmp) / "report.csv"
            EvaluationReportExporter.save_json(runs, jp)
            EvaluationReportExporter.save_csv(runs, cp)
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertAlmostEqual(data["npu"]["total_ms"], 14.0)
            self.assertIn("npu,0.81,0.12", cp.read_text(encoding="utf-8"))


class TestLatencyProfiler(unittest.TestCase):
    def test_errors_and_summary_and_save(self) -> None:
        with self.assertRaises(ValueError):
            LatencyProfiler(warmup_frames=-1)

        prof = LatencyProfiler(warmup_frames=1)
        with self.assertRaises(RuntimeError):
            prof.end_frame()
        with self.assertRaises(RuntimeError):
            with prof.measure("detect"):
                pass

        # Only warmup frame recorded -> empty summary
        prof.start_frame(0)
        with prof.measure("detect"):
            pass
        prof.end_frame()
        self.assertEqual(prof.summary(), {})

        # Active frames
        for f in (1, 2):
            prof.start_frame(f)
            with prof.measure("detect"):
                pass
            with prof.measure("detect"):  # accumulates
                pass
            prof.end_frame()

        stats = prof.summary()
        self.assertEqual(stats["detect_ms"]["count"], 2)
        self.assertIn("total_loop_ms", stats)

        with tempfile.TemporaryDirectory() as tmp:
            jp = Path(tmp) / "summary.json"
            cp = Path(tmp) / "frames.csv"
            prof.save(jp, cp)
            payload = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(payload["total_recorded_frames"], 3)
            self.assertEqual(len(cp.read_text(encoding="utf-8").splitlines()), 4)


class TestOverlayRenderer(unittest.TestCase):
    def test_expand_conflict_zone_clamps_and_min_size(self) -> None:
        z = OverlayRenderer.expand_conflict_zone((0, 0, 10, 10), (5, 5, 15, 15), 100, 100, factor=1.75)
        self.assertEqual(z[0], 0)
        self.assertEqual(z[1], 0)
        self.assertGreater(z[2] - z[0], 15)

    def test_render_all_branches(self) -> None:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        dets = [
            Detection(1, "car", 0.9, (20, 20, 80, 60)),
            Detection(1, "moped", 0.85, (100, 30, 140, 70)),
            Detection(1, "car", 0.12, (200, 200, 230, 230)),  # tid=-1 -> skipped
            Detection(1, "car", 0.7, (50, 50, 50, 50)),       # degenerate -> skipped
        ]
        tids = [1, 2, -1, 3]
        events = [
            ConflictEvent(1, 1, 2, 1.1, 2.5, (90.0, 50.0)),
            ConflictEvent(1, 1, 2, None, None, (90.0, 50.0), probability=0.77),
        ]
        out = OverlayRenderer.render(
            img,
            dets,
            tids,
            events,
            fps=15.0,
            track_vectors_px={1: (10.0, 5.0)},
            H_ground_to_img=np.eye(3),
            gt_boxes=[(10, "car", 18, 18, 82, 62), (11, "moped", 98, 28, 142, 72)],
            gt_conflicts=[(10, 11, "rear end")],
            conflict_zones=[(10, 10, 150, 80)],
            conflict_mode="ttc_dgt",
            track_speeds_kmh={1: 28.0},
        )
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(out.sum()), 0)

        # Branch: gt_boxes=None with gt_conflict_boxes
        out2 = OverlayRenderer.render(
            img, dets[:2], [1, 2], [],
            gt_boxes=None,
            gt_conflict_boxes=[(10, "car", 18, 18, 82, 62), (11, "moped", 98, 28, 142, 72)],
            gt_conflicts=[(10, 11, "cross")],
        )
        self.assertEqual(out2.shape, img.shape)


if __name__ == "__main__":
    unittest.main()
