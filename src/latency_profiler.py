"""Domain-agnostic stage-by-stage latency profiler ([AI - IMMEDIATE])."""

from __future__ import annotations

import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


class LatencyProfiler:
    """Measure and summarize per-frame stage latencies (ms) and loop FPS."""

    def __init__(self, warmup_frames: int = 5) -> None:
        if warmup_frames < 0:
            raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}")
        self.warmup_frames = warmup_frames
        self._records: list[dict[str, float]] = []
        self._current_frame: dict[str, float] | None = None
        self._frame_start: float | None = None

    def start_frame(self, frame_id: int) -> None:
        self._current_frame = {"frame_id": float(frame_id)}
        self._frame_start = time.perf_counter()

    def end_frame(self) -> None:
        if self._current_frame is None or self._frame_start is None:
            raise RuntimeError("end_frame() called before start_frame().")
        self._current_frame["total_loop_ms"] = (time.perf_counter() - self._frame_start) * 1000.0
        self._records.append(self._current_frame)
        self._current_frame = None
        self._frame_start = None

    @contextmanager
    def measure(self, stage_name: str) -> Iterator[None]:
        """Time a named stage inside an active start_frame/end_frame block."""
        if self._current_frame is None:
            raise RuntimeError("measure() must be called between start_frame() and end_frame().")
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            key = f"{stage_name}_ms"
            self._current_frame[key] = self._current_frame.get(key, 0.0) + elapsed_ms

    def summary(self) -> dict[str, dict[str, float]]:
        """Compute summary statistics excluding warmup frames."""
        active = self._records[self.warmup_frames:]
        if not active:
            return {}

        stage_keys = sorted(
            {k for rec in active for k in rec.keys() if k != "frame_id"}
        )
        stats: dict[str, dict[str, float]] = {}
        for key in stage_keys:
            vals = np.array([rec[key] for rec in active if key in rec], dtype=np.float64)
            if vals.size == 0:
                continue
            mean_ms = float(np.mean(vals))
            stats[key] = {
                "count": int(vals.size),
                "mean_ms": round(mean_ms, 3),
                "median_ms": round(float(np.median(vals)), 3),
                "p95_ms": round(float(np.percentile(vals, 95)), 3),
                "min_ms": round(float(np.min(vals)), 3),
                "max_ms": round(float(np.max(vals)), 3),
                "fps_equiv": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
            }
        return stats

    def save(self, summary_json: str | Path, per_frame_csv: str | Path | None = None) -> None:
        """Persist summary JSON and optional per-frame CSV logs."""
        json_path = Path(summary_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "warmup_frames": self.warmup_frames,
            "total_recorded_frames": len(self._records),
            "summary": self.summary(),
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if per_frame_csv is not None and self._records:
            csv_path = Path(per_frame_csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = ["frame_id"] + sorted(
                {k for rec in self._records for k in rec.keys() if k != "frame_id"}
            )
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self._records)
