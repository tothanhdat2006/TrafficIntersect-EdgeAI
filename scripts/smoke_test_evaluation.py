"""Smoke test for AD-2 EvaluationReportExporter using EvaluationResult & ProcessLatency."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import EvaluationReportExporter, EvaluationResult, ProcessLatency


def main() -> None:
    runs = {
        "yolo26_float_cpu": EvaluationResult(
            IoU=0.68,
            dist_mse=12.4,
            latency=ProcessLatency(
                latency_detect=84.4,
                latency_nms=2.1,
                latency_tracking=3.5,
                latency_conflict_process=1.2,
            ),
            fps=10.9,
        ),
        "yolo26_w8a16_npu": EvaluationResult(
            IoU=0.66,
            dist_mse=13.1,
            latency=ProcessLatency(
                latency_detect=5.8,
                latency_nms=2.0,
                latency_tracking=3.4,
                latency_conflict_process=1.1,
            ),
            fps=81.3,
        ),
    }

    md = EvaluationReportExporter.to_markdown_table(runs)
    assert "yolo26_w8a16_npu" in md and "IoU" in md

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        json_path = tmp / "eval.json"
        csv_path = tmp / "eval.csv"
        EvaluationReportExporter.save_json(runs, json_path)
        EvaluationReportExporter.save_csv(runs, csv_path)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["yolo26_w8a16_npu"]["IoU"] == 0.66
        assert csv_path.is_file()

    print("[OK] AD-2 smoke test passed:\n")
    print(md)


if __name__ == "__main__":
    main()
