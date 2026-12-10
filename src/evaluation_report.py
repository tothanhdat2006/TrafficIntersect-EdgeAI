"""Evaluation report exporter ([AI - DEFERRED] AD-2, UNLOCKED).

Strictly conforms to the human-defined ProcessLatency and EvaluationResult schemas.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class ProcessLatency:
    """Per-stage pipeline latency in milliseconds."""

    latency_detect: float
    latency_nms: float
    latency_tracking: float
    latency_conflict_process: float

    @property
    def total_ms(self) -> float:
        return (
            self.latency_detect
            + self.latency_nms
            + self.latency_tracking
            + self.latency_conflict_process
        )


@dataclass(frozen=True)
class EvaluationResult:
    """End-to-end evaluation metrics for a single model/runtime configuration."""

    IoU: float
    dist_mse: float
    latency: ProcessLatency
    fps: float


class EvaluationReportExporter:
    """Export EvaluationResult comparisons to Markdown, JSON, and CSV."""

    @staticmethod
    def to_markdown_table(runs: Mapping[str, EvaluationResult]) -> str:
        headers = [
            "Run",
            "IoU",
            "dist_mse",
            "detect (ms)",
            "nms (ms)",
            "tracking (ms)",
            "conflict (ms)",
            "total (ms)",
            "FPS",
        ]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |",
        ]
        for name, res in runs.items():
            lat = res.latency
            row = [
                name,
                f"{res.IoU:.4f}",
                f"{res.dist_mse:.4f}",
                f"{lat.latency_detect:.2f}",
                f"{lat.latency_nms:.2f}",
                f"{lat.latency_tracking:.2f}",
                f"{lat.latency_conflict_process:.2f}",
                f"{lat.total_ms:.2f}",
                f"{res.fps:.2f}",
            ]
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @staticmethod
    def save_json(runs: Mapping[str, EvaluationResult], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            name: {**asdict(res), "total_ms": round(res.latency.total_ms, 4)}
            for name, res in runs.items()
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def save_csv(runs: Mapping[str, EvaluationResult], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run",
            "IoU",
            "dist_mse",
            "latency_detect",
            "latency_nms",
            "latency_tracking",
            "latency_conflict_process",
            "total_ms",
            "fps",
        ]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for name, res in runs.items():
                writer.writerow(
                    {
                        "run": name,
                        "IoU": res.IoU,
                        "dist_mse": res.dist_mse,
                        "latency_detect": res.latency.latency_detect,
                        "latency_nms": res.latency.latency_nms,
                        "latency_tracking": res.latency.latency_tracking,
                        "latency_conflict_process": res.latency.latency_conflict_process,
                        "total_ms": round(res.latency.total_ms, 4),
                        "fps": res.fps,
                    }
                )
