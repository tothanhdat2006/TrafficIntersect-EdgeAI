"""Smoke test for [AI - IMMEDIATE] modules (config_loader, frame_reader, latency_profiler)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import FrameReader, LatencyProfiler, load_config


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    print("[OK] Loaded config for device:", cfg["aihub"]["device_name"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        for i in range(6):
            arr = np.full((64, 64, 3), i * 30, dtype=np.uint8)
            Image.fromarray(arr).save(frames_dir / f"frame_{i:04d}.png")

        reader = FrameReader(frames_dir, max_frames=5, stride=1)
        profiler = LatencyProfiler(warmup_frames=2)

        for pkt in reader:
            profiler.start_frame(pkt.frame_id)
            with profiler.measure("preprocess"):
                _ = pkt.image_rgb.astype(np.float32) / 255.0
            with profiler.measure("npu_infer"):
                _ = np.mean(_)
            profiler.end_frame()

        summary_json = tmp_path / "summary.json"
        per_frame_csv = tmp_path / "per_frame.csv"
        profiler.save(summary_json, per_frame_csv)

        saved = json.loads(summary_json.read_text(encoding="utf-8"))
        assert saved["total_recorded_frames"] == 5
        assert "total_loop_ms" in saved["summary"]
        print("[OK] Smoke test passed:", json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
