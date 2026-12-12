"""End-to-end detector job on a Colab GPU VM: download FLUID, prepare, train, evaluate, tune tracker.

Expects the repo's scripts/ and src/ under /content/fluid. Progress goes to stdout;
/content/fluid/DONE or /content/fluid/FAILED is written at the end.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import traceback
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path("/content/fluid")
TMP = Path("/content/tmp")
API = "https://api.figshare.com/v2/articles/29974954"
DERIVED = {64179085: "FI", 64179082: "FIDRT", 64179079: "TI"}  # Figshare file id -> intersection
VIDEO_ZIPS = [57459310, 57423067, 61923796]


def log(*msg) -> None:
    print("[job]", *msg, flush=True)


def fetch(file_id: int, info: dict) -> Path:
    path = TMP / f"{file_id}.zip"
    log("download", file_id, info["name"], round(info["size"] / 1e9, 2), "GB")
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(path), info["download_url"]],
                   check=True)
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != info["computed_md5"]:
        raise RuntimeError(f"md5 mismatch for file {file_id}")
    return path


def members(zf: zipfile.ZipFile, suffix: str):
    return [i for i in zf.infolist() if i.filename.endswith(suffix) and "__MACOSX" not in i.filename
            and not Path(i.filename).name.startswith("._")]


def extract_flat(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zf.open(info) as src, open(dest / Path(info.filename).name, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 24)


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True, cwd=ROOT)


def main() -> None:
    TMP.mkdir(exist_ok=True)
    with urllib.request.urlopen(API) as r:
        files = {f["id"]: f for f in json.load(r)["files"]}

    scenes: dict[str, set[str]] = {}
    for file_id, site in DERIVED.items():
        path = fetch(file_id, files[file_id])
        with zipfile.ZipFile(path) as zf:
            for info in members(zf, ".csv"):
                if Path(info.filename).parent.name in ("traj", "conflict"):
                    folder = Path(info.filename).parent.name
                    extract_flat(zf, info, ROOT / "data/fluid/sites" / site / "derived_data" / folder)
        path.unlink()
        scenes[site] = {p.stem.removesuffix("_Traj") for p in (ROOT / "data/fluid/sites" / site).rglob("*_Traj.csv")}
        log(site, "scenes", sorted(scenes[site]))

    done_sites = []
    for file_id in VIDEO_ZIPS:
        path = fetch(file_id, files[file_id])
        with zipfile.ZipFile(path) as zf:
            videos = members(zf, ".mp4")
            stems = {Path(i.filename).stem for i in videos}
            site = max(scenes, key=lambda s: (len(stems & scenes[s]), -len(scenes[s] ^ stems)))
            log("zip", file_id, "-> site", site, "videos", sorted(stems))
            if site in done_sites or not stems & scenes[site]:
                raise RuntimeError(f"cannot assign video zip {file_id} to an intersection")
            done_sites.append(site)
            # FIDRT videos are kept for the tracker tuning step.
            video_dir = ROOT / "data/fluid/video" if site == "FIDRT" else TMP / f"video_{site}"
            for info in videos:
                extract_flat(zf, info, video_dir)
        path.unlink()
        run("finetune_yolo.py", "prepare", "--site", site, "--videos", str(video_dir), "--stride", "25")
        if site != "FIDRT":
            shutil.rmtree(video_dir)

    for split in ("train", "val", "test"):
        log(split, "images", len(list((ROOT / "data/yolo/fluid/images" / split).glob("*.jpg"))))
    run("finetune_yolo.py", "train", "--epochs", "50", "--device", "0", "--batch", "32", "--cache", "ram")
    run("finetune_yolo.py", "eval", "--device", "0")
    run("tune_tracker.py", "--weights", str(ROOT / "data/yolo/runs/yolo26n_fluid/weights/best.pt"), "--device", "0")


if __name__ == "__main__":
    try:
        main()
        (ROOT / "DONE").write_text("ok")
        log("DONE")
    except BaseException:
        traceback.print_exc()
        (ROOT / "FAILED").write_text(traceback.format_exc())
        raise
