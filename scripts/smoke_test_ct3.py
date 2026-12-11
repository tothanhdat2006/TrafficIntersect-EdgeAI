"""Smoke test for CT-3 select_clean_test_split.py on synthetic FI/FIDRT/TI data."""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.select_clean_test_split import scan_dataset, select_clean_split


def _write_traj(path: Path, types: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "type", "isReal", "w", "h"])
        for i, t in enumerate(types):
            w.writerow([0, i + 1, t, 1, 40, 20])


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Excluded tuning videos (must never appear in clean split)
        _write_traj(root / "FIDRT" / "traj" / "20250525_video_Traj.csv", ["car", "bus", "truck", "van", "trailer", "tricycle", "pedestrain", "moped"])
        _write_traj(root / "FIDRT" / "traj" / "20250526_video_Traj.csv", ["car", "moped"])
        # Clean candidates across FI, FIDRT, TI
        _write_traj(root / "FIDRT" / "traj" / "20250120_video_Traj.csv", ["car", "bus", "truck", "van", "trailer", "tricycle", "pedestrain", "moped"])
        _write_traj(root / "FI" / "traj" / "fi_01_Traj.csv", ["car", "moped", "pedestrain"])
        _write_traj(root / "TI" / "traj" / "ti_01_Traj.csv", ["car", "bus", "moped"])

        stats = scan_dataset(root)
        selected = select_clean_split(stats, max_videos=3)
        ids = {s.video_id for s in selected}
        assert "20250525_video" not in ids and "20250526_video" not in ids
        assert {s.intersection for s in selected} == {"FI", "FIDRT", "TI"}
        assert set().union(*(s.classes_present for s in selected)) == {
            "car", "tricycle", "van", "truck", "bus", "trailer", "pedestrian", "moped"
        }
        print("[OK] CT-3 smoke test passed:", sorted(ids))


if __name__ == "__main__":
    main()
