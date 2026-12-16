"""Prepare per-video FLUID calibrations and conflict annotations for the web app.

Calibration is fitted to dataset trajectories, not independently surveyed ground truth.
The trajectory and conflict CSVs must be under data/fluid/sites/<site>/derived_data/.
"""
from __future__ import annotations

import csv
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "data/fluid/sites"
OUT = ROOT / "data/fluid/web_metadata"
MAPS = ROOT / "data/fluid/maps"
ARCHIVES = {"FI": "64179085.zip", "FIDRT": "64179082.zip", "TI": "64179079.zip"}


def prepare_map(site: str) -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    folder = MAPS / site
    folder.mkdir(exist_ok=True)
    tif = folder / f"{site}.tif"
    if not tif.exists():
        with zipfile.ZipFile(ROOT / "data/fluid/derived_zips" / ARCHIVES[site]) as archive:
            with archive.open(f"derived_data/map/{site}.tif") as src, tif.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst)
    with Image.open(tif) as image:
        w, h = image.size
        transform = image.tag_v2.get(34264)
        if transform:
            affine = [transform[0], transform[1], transform[3], transform[4], transform[5], transform[7]]
        else:
            sx, sy, _ = image.tag_v2[33550]
            rx, ry, _, mx, my, _ = image.tag_v2[33922]
            affine = [sx, 0, mx-rx*sx, 0, -sy, my+ry*sy]
        image.thumbnail((1600, 1600))
        image.convert("RGB").save(MAPS / f"{site}.jpg", quality=85)
        (MAPS / f"{site}.json").write_text(json.dumps({"width": w, "height": h, "image_to_ground": affine}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    calibrations = {}
    for site in ("FI", "FIDRT", "TI"):
        prepare_map(site)
        base = SITES / site / "derived_data"
        conflicts = defaultdict(lambda: defaultdict(list))
        with (base / "conflict" / f"{site}_conflict.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                video = row["Scene"].removesuffix("_Traj")
                frame = int(float(row["Frame"])) - 1
                conflicts[video][frame].append([int(row["Car 1 ID"]), int(row["Car 2 ID"]), row["conflict_type"]])
        for traj in sorted((base / "traj").glob("*_Traj.csv")):
            video = traj.stem.removesuffix("_Traj")
            peaks = conflicts[video]
            wanted = {frame + offset for frame in peaks for offset in range(-10, 11) if frame + offset >= 0}
            frames = {str(frame): {"boxes": [], "conflicts": values} for frame, values in peaks.items()}
            pts = []
            with traj.open(newline="") as f:
                for i, row in enumerate(csv.DictReader(f)):
                    if row.get("isReal") != "1":
                        continue
                    try:
                        frame = int(float(row["frame"])) - 1
                        cx, cy, x_m, y_m = (float(row[k]) for k in ("cx", "cy", "cx_m", "cy_m"))
                        if i % 100 == 0 and all(math.isfinite(v) for v in (cx, cy, x_m, y_m)):
                            pts.append((cx, cy, x_m, y_m))
                        if frame in wanted:
                            w, h, angle = (float(row[k]) for k in ("w", "h", "r"))
                            bw = abs(w * math.cos(angle)) + abs(h * math.sin(angle))
                            bh = abs(w * math.sin(angle)) + abs(h * math.cos(angle))
                            box = [int(row["id"]), row["type"].replace("pedestrain", "pedestrian"), cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2]
                            frames.setdefault(str(frame), {"boxes": [], "conflicts": []})["boxes"].append(box)
                    except (ValueError, KeyError, TypeError):
                        continue
            points = np.asarray(pts, dtype=np.float64)
            if len(points) < 10:
                raise ValueError(f"Not enough calibration points: {site}/{video}")
            H, inliers = cv2.findHomography(points[:, :2], points[:, 2:], cv2.RANSAC, 0.5)
            if H is None:
                raise ValueError(f"Could not fit homography: {site}/{video}")
            calibrations[f"{site}/{video}"] = H.reshape(-1).tolist()
            (OUT / f"{site}_{video}_gt.json").write_text(json.dumps({"frames": frames}, separators=(",", ":")))
            print(f"{site}/{video}: {len(points)} points, {int(inliers.sum())} inliers, {sum(map(len, peaks.values()))} conflicts", flush=True)
    (ROOT / "data/calibrations.json").write_text(json.dumps(calibrations, indent=2))


if __name__ == "__main__":
    main()
