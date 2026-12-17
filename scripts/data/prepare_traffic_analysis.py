"""Build compact FLUID event, movement and signal data for the web dashboard."""
from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {"FI": "64179085.zip", "FIDRT": "64179082.zip", "TI": "64179079.zip"}
OUT = ROOT / "data/fluid/traffic_analysis.json"
csv.field_size_limit(50_000_000)


def number(value: str) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def rows_from_zip(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))


def main() -> None:
    videos = []
    for site, archive_name in ARCHIVES.items():
        conflict_path = ROOT / "data/fluid/sites" / site / "derived_data/conflict" / f"{site}_conflict.csv"
        grouped = defaultdict(list)
        with conflict_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                grouped[row["Scene"].removesuffix("_Traj")].append(row)
        with zipfile.ZipFile(ROOT / "data/fluid/derived_zips" / archive_name) as archive:
            traj_dir = ROOT / "data/fluid/sites" / site / "derived_data/traj"
            for traj in sorted(traj_dir.glob("*_Traj.csv")):
                name = traj.stem.removesuffix("_Traj")
                path = ROOT / "data/fluid/video" / site / (name + ".mp4")
                if site == "FIDRT" and not path.exists():
                    path = ROOT / "data/fluid/video" / (name + ".mp4")
                cap = cv2.VideoCapture(str(path))
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if not fps or not total_frames:
                    raise ValueError(f"Unable to read video: {path}")
                events = []
                for row in grouped[name]:
                    source_frame = int(float(row["Frame"]))
                    events.append({
                        "frame": source_frame, "seek_frame": source_frame - 1,
                        "time_s": (source_frame - 1) / fps,
                        "id_a": int(row["Car 1 ID"]), "id_b": int(row["Car 2 ID"]),
                        "type": row["conflict_type"], "ttc_s": number(row["TTC"]),
                        "mttc_s": number(row["MTTC"]), "dgt_pet_s": number(row["DGT/PET"]),
                        "pos_a": [number(row["Car 1 X"]), number(row["Car 1 Y"])],
                        "pos_b": [number(row["Car 2 X"]), number(row["Car 2 Y"])],
                    })
                movements = []
                for row in rows_from_zip(archive, f"derived_data/route/{name}_Route.csv"):
                    movements.append({
                        "id": row["id"], "time_s": number(row["in_time"]),
                        "out_time_s": number(row["out_time"]), "class": row["type"],
                        "entry": row["entry_direction"], "exit": row["exit_direction"],
                        "turn": row["turn"], "signal": row["in_state"],
                    })
                signals = []
                for row in rows_from_zip(archive, f"derived_data/signal/{name}_signal.csv"):
                    signals.append({"direction": row["direction"], "turn": row["turn"],
                                    "start": number(row["begin_time"]), "end": number(row["end_time"]),
                                    "state": row["state"], "cycle": row["cycle"]})
                videos.append({"site": site, "video": name, "fps": fps, "frames": total_frames,
                               "duration_s": total_frames / fps, "events": sorted(events, key=lambda e: e["frame"]),
                               "movements": movements, "signals": signals})
                print(site, name, len(events), "conflicts;", len(movements), "routes", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"videos": videos}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("Saved", OUT, flush=True)


if __name__ == "__main__":
    main()
