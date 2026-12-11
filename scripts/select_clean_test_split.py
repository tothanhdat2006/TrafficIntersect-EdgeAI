"""CT-3 Stratified Clean Test Split Selector for FLUID (FI, FIDRT, TI).

Excludes Member 2's tuning videos (20250525_video, 20250526_video) to prevent data leakage,
checks truncated-bbox conflict labels, and selects a clean test split by:
  1. Full 8-class coverage
  2. All 3 intersection types (FI, FIDRT, TI)
  3. Conflict count
  4. Vehicle count diversity
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

FLUID_CLASSES = {
    "car",
    "tricycle",
    "van",
    "truck",
    "bus",
    "trailer",
    "pedestrian",
    "moped",
}
VEHICLES = {"car", "van", "truck", "bus", "trailer", "tricycle"}
EXCLUDED_VIDEOS = {"20250525_video", "20250526_video"}


@dataclass
class VideoStats:
    intersection: str
    video_id: str
    traj_path: str
    classes_present: list[str]
    num_classes: int
    num_tracks: int
    num_vehicles: int
    num_conflicts: int
    num_truncated_conflicts: int

    @property
    def clean_conflicts(self) -> int:
        return max(0, self.num_conflicts - self.num_truncated_conflicts)


def _find_data_root(cli_root: str | None) -> Path:
    if cli_root:
        return Path(cli_root)
    kaggle = list(Path("/kaggle/input").glob("*fluid*")) + list(Path("/kaggle/input").glob("*FLUID*"))
    if kaggle:
        return kaggle[0]
    return Path(__file__).resolve().parents[1] / "data" / "fluid"


def _load_conflict_map(intersection_dir: Path) -> dict[str, list[tuple[int, tuple[int, int]]]]:
    """Map video_id -> [(frame, (id1, id2)), ...] from *_conflict.csv if present."""
    by_video: dict[str, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for csv_path in intersection_dir.rglob("*conflict*.csv"):
        with csv_path.open(encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            cols = set(reader.fieldnames)
            vid_col = next((c for c in ("video", "video_id", "recording", "file") if c in cols), None)
            frm_col = next((c for c in ("frame", "frame_id") if c in cols), None)
            id1_col = next((c for c in ("id1", "id_1", "veh1", "track_id_1") if c in cols), None)
            id2_col = next((c for c in ("id2", "id_2", "veh2", "track_id_2") if c in cols), None)
            if not (frm_col and id1_col and id2_col):
                continue
            for r in reader:
                vid = r[vid_col].replace("_Traj.csv", "").replace(".mp4", "") if vid_col else ""
                try:
                    by_video[vid].append((int(float(r[frm_col])), (int(float(r[id1_col])), int(float(r[id2_col])))))
                except (ValueError, TypeError):
                    continue
    return by_video


def analyze_video(intersection: str, traj_csv: Path, conflicts: list[tuple[int, tuple[int, int]]]) -> VideoStats:
    video_id = traj_csv.stem.replace("_Traj", "")
    classes_seen: set[str] = set()
    track_areas: dict[int, dict[int, float]] = defaultdict(dict)
    track_cls: dict[int, str] = {}

    with traj_csv.open(encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            if r.get("isReal", "1") != "1":
                continue
            cls = r["type"].strip().replace("pedestrain", "pedestrian")
            if cls in FLUID_CLASSES:
                classes_seen.add(cls)
            tid = int(float(r["id"]))
            frm = int(float(r["frame"]))
            area = float(r["w"]) * float(r["h"])
            track_areas[tid][frm] = area
            track_cls[tid] = cls

    # Detect truncated boxes (area < 0.7 * median track area)
    cut_frames: dict[int, set[int]] = {}
    for tid, f_areas in track_areas.items():
        if track_cls.get(tid) not in VEHICLES:
            continue
        limit = 0.7 * float(np.median(list(f_areas.values())))
        cut_frames[tid] = {frm for frm, a in f_areas.items() if a < limit}

    n_trunc = sum(
        1
        for frm, pair in conflicts
        if any(g in cut_frames.get(tid, ()) for tid in pair for g in range(frm - 5, frm + 6))
    )
    n_veh = sum(1 for c in track_cls.values() if c in VEHICLES)

    return VideoStats(
        intersection=intersection,
        video_id=video_id,
        traj_path=str(traj_csv),
        classes_present=sorted(classes_seen),
        num_classes=len(classes_seen),
        num_tracks=len(track_cls),
        num_vehicles=n_veh,
        num_conflicts=len(conflicts),
        num_truncated_conflicts=n_trunc,
    )


def select_clean_split(stats: list[VideoStats], max_videos: int = 6) -> list[VideoStats]:
    """Select clean test videos using the 4-tier CT-3 priority."""
    pool = [s for s in stats if s.video_id not in EXCLUDED_VIDEOS]
    if not pool:
        return []

    selected: list[VideoStats] = []
    covered_classes: set[str] = set()
    covered_intersections: set[str] = set()

    # Tier 1 & 2: Greedy set cover on (new classes, new intersection, clean conflicts, vehicle count)
    while len(selected) < max_videos and (
        covered_classes != FLUID_CLASSES or covered_intersections != {s.intersection for s in pool}
    ):
        rem = [s for s in pool if s not in selected]
        if not rem:
            break
        best = max(
            rem,
            key=lambda s: (
                len(set(s.classes_present) - covered_classes),
                int(s.intersection not in covered_intersections),
                s.clean_conflicts,
                s.num_vehicles,
            ),
        )
        selected.append(best)
        covered_classes |= set(best.classes_present)
        covered_intersections.add(best.intersection)

    # Tier 3 & 4: Ensure each intersection has a high-conflict/density representative if budget remains
    rem = sorted(
        [s for s in pool if s not in selected],
        key=lambda s: (s.clean_conflicts, s.num_vehicles),
        reverse=True,
    )
    for s in rem:
        if len(selected) >= max_videos:
            break
        selected.append(s)

    return selected


def scan_dataset(data_root: Path) -> list[VideoStats]:
    all_stats: list[VideoStats] = []
    for inter in ("FI", "FIDRT", "TI"):
        inter_dir = data_root / inter
        if not inter_dir.exists():
            continue
        c_map = _load_conflict_map(inter_dir)
        for traj_csv in sorted(inter_dir.rglob("*_Traj.csv")):
            vid = traj_csv.stem.replace("_Traj", "")
            all_stats.append(analyze_video(inter, traj_csv, c_map.get(vid, [])))
    return all_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="CT-3 clean test split selector for FLUID.")
    parser.add_argument("--data-root", type=str, default=None, help="Root folder containing FI, FIDRT, TI")
    parser.add_argument("--max-videos", type=int, default=6)
    parser.add_argument("--out", type=str, default="configs/clean_test_split.json")
    args = parser.parse_args()

    root = _find_data_root(args.data_root)
    stats = scan_dataset(root)
    assert stats, f"No *_Traj.csv found under {root}"

    selected = select_clean_split(stats, max_videos=args.max_videos)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "excluded_videos": sorted(EXCLUDED_VIDEOS),
        "selected_videos": [asdict(s) for s in selected],
        "all_videos_summary": [asdict(s) for s in stats],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Scanned {len(stats)} videos | Selected {len(selected)} clean test videos -> {out_path}")
    for s in selected:
        print(
            f"  [{s.intersection:5s}] {s.video_id:18s} | cls={s.num_classes}/8 | "
            f"veh={s.num_vehicles:4d} | conflicts={s.num_conflicts} (trunc={s.num_truncated_conflicts})"
        )


if __name__ == "__main__":
    main()
