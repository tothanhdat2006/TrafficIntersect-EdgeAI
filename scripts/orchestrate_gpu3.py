#!/usr/bin/env python3
"""Orchestrate full FLUID (14 videos) + UIT-ADrone bbox extraction strictly on GPU 3."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import argparse
import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/gpu3_bbox_runner.py"
LOCAL_FLUID_ROOT = "/home/phuc/Project/TrafficIntersect-EdgeAI/data/fluid/video"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

FLUID_CATALOG = [
    ("FIDRT", "20250120_video.mp4", "20250120_video.mp4"),
    ("FIDRT", "20250525_video.mp4", "20250525_video.mp4"),
    ("FIDRT", "20250526_video.mp4", "20250526_video.mp4"),
    ("FI", "FI/20250120_video.mp4", "FI/20250120_video.mp4"),
    ("FI", "FI/20250121_video-1.mp4", "FI/20250121_video-1.mp4"),
    ("FI", "FI/20250121_video-2.mp4", "FI/20250121_video-2.mp4"),
    ("FI", "FI/20250121_video-3.mp4", "FI/20250121_video-3.mp4"),
    ("FI", "FI/20250525_video-1.mp4", "FI/20250525_video-1.mp4"),
    ("FI", "FI/20250525_video-2.mp4", "FI/20250525_video-2.mp4"),
    ("FI", "FI/20250530_video-1.mp4", "FI/20250530_video-1.mp4"),
    ("FI", "FI/20250530_video-2.mp4", "FI/20250530_video-2.mp4"),
    ("TI", "TI/20250529_video-1.mp4", "TI/20250529_video-1.mp4"),
    ("TI", "TI/20250529_video-2.mp4", "TI/20250529_video-2.mp4"),
    ("TI", "TI/20250529_video-3.mp4", "TI/20250529_video-3.mp4"),
]


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_worker(cmd: list[str], log_path: Path) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "3"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"Worker failed ({proc.returncode}): {tail}")
    return {"elapsed_s": time.time() - t0}


def run_fluid_phase(fluid_dir: Path, out_dir: Path, workers: int, batch_size: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "fluid_manifest.json"
    tasks = []
    for site, rel, uri_rel in FLUID_CATALOG:
        remote_path = fluid_dir / rel
        if not remote_path.is_file():
            raise FileNotFoundError(f"Missing FLUID video on GPU host: {remote_path}")
        stem = remote_path.stem
        out_jsonl = out_dir / f"gpu3_{site}_{stem}.jsonl"
        summary_path = out_jsonl.with_suffix(".summary.json")
        tasks.append(
            {
                "site": site,
                "rel": rel,
                "size": remote_path.stat().st_size,
                "remote_path": str(remote_path),
                "local_source": f"{LOCAL_FLUID_ROOT}/{rel}",
                "source_uri": f"hf://buckets/bibocat/fluid-edgeai-dataset/video/{uri_rel}",
                "recording": out_jsonl.name,
                "output_jsonl": str(out_jsonl),
                "summary_path": str(summary_path),
                "status": "done" if (out_jsonl.is_file() and summary_path.is_file()) else "queued",
            }
        )

    tasks.sort(key=lambda t: t["size"])

    manifest_lock = threading.Lock()

    def write_manifest(status: str) -> None:
        with manifest_lock:
            done_count = sum(1 for t in tasks if t["status"] == "done")
            frames_done = 0
            for t in tasks:
                sp = Path(t["summary_path"])
                if sp.is_file():
                    try:
                        sdata = json.loads(sp.read_text(encoding="utf-8"))
                        t["frames"] = sdata.get("frames", 0)
                        t["wall_fps"] = round(float(sdata.get("wall_fps", 0.0)), 2)
                        t["elapsed_s"] = round(float(sdata.get("elapsed_s", 0.0)), 2)
                        frames_done += int(t["frames"])
                    except Exception:
                        pass
            save_json(
                manifest_path,
                {
                    "phase": "fluid",
                    "status": status,
                    "updated_at": time.time(),
                    "completed_videos": done_count,
                    "total_videos": len(tasks),
                    "frames_done": frames_done,
                    "videos": tasks,
                },
            )

    write_manifest("running")
    pending = [t for t in tasks if t["status"] != "done"]
    if not pending:
        write_manifest("done")
        print("[FLUID] All 14 videos already done.", flush=True)
        return

    print(f"[FLUID] Starting {len(pending)}/{len(tasks)} videos on GPU 3 (workers={workers})", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {}
        for task in pending:
            out_jsonl = Path(task["output_jsonl"])
            log_path = out_dir / "logs" / (out_jsonl.stem + ".log")
            cmd = [
                sys.executable,
                "-u",
                str(RUNNER),
                "--source",
                task["remote_path"],
                "--output-jsonl",
                task["output_jsonl"],
                "--calib-json",
                str(ROOT / "data/calibrations.json"),
                "--conflict-mode",
                "conflict_net",
                "--record-source",
                task["local_source"],
                "--source-uri",
                task["source_uri"],
                "--batch-size",
                str(batch_size),
            ]
            def _run_task(c=cmd, lp=log_path, t=task):
                t["status"] = "running"
                write_manifest("running")
                return run_worker(c, lp)
            future_map[pool.submit(_run_task)] = task

        for fut in concurrent.futures.as_completed(future_map):
            task = future_map[fut]
            try:
                fut.result()
                task["status"] = "done"
                print(f"[FLUID] Done {task['recording']}", flush=True)
            except Exception as exc:
                task["status"] = "failed"
                task["error"] = str(exc)
                print(f"[FLUID] Failed {task['recording']}: {exc}", flush=True)
                write_manifest("failed")
                raise
            write_manifest("running")

    write_manifest("done")
    print("[FLUID] Phase 1 complete (14/14 videos).", flush=True)


def discover_uit_adrone_sources(uit_dir: Path) -> list[tuple[str, Path, str, int]]:
    """Return sorted list of (kind, path, rel_posix, input_file_count)."""
    found: list[tuple[str, Path, str, int]] = []
    if not uit_dir.is_dir():
        return found
    stack: list[Path] = [uit_dir]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        img_count = 0
        subdirs: list[Path] = []
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if not entry.name.startswith("."):
                    subdirs.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                ext = Path(entry.name).suffix.lower()
                if ext in IMAGE_EXTENSIONS:
                    img_count += 1
                elif ext in VIDEO_EXTENSIONS:
                    p = Path(entry.path)
                    found.append(("video", p, p.relative_to(uit_dir).as_posix(), 1))
        if img_count > 0:
            found.append(("dir", current, current.relative_to(uit_dir).as_posix(), img_count))
        stack.extend(reversed(subdirs))
    found.sort(key=lambda item: item[2])
    return found


def run_uit_adrone_phase(
    uit_dir: Path,
    out_dir: Path,
    bucket_uri: str,
    workers: int,
    batch_size: int,
    poll_interval_s: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    uit_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "uit_adrone_manifest.json"
    api = HfApi()
    bucket_complete = False
    cycle = 0

    while True:
        cycle += 1
        print(f"[UIT-ADrone] Sync cycle #{cycle} from {bucket_uri}...", flush=True)
        try:
            api.sync_bucket(
                source=bucket_uri,
                dest=str(uit_dir),
                exclude=["kaggle.json", "**/kaggle.json"],
                quiet=False,
                verbose=False,
            )
            if (uit_dir / "UIT-ADrone-ATTRIBUTION.md").is_file() and not bucket_complete:
                print("[UIT-ADrone] Attribution sentinel found; running final verification sync...", flush=True)
                api.sync_bucket(
                    source=bucket_uri,
                    dest=str(uit_dir),
                    exclude=["kaggle.json", "**/kaggle.json"],
                    quiet=False,
                    verbose=False,
                )
                bucket_complete = True
        except Exception as exc:
            print(f"[UIT-ADrone] Sync warning (will retry): {exc}", flush=True)

        sources = discover_uit_adrone_sources(uit_dir)
        has_dirs = any(kind == "dir" for kind, _, _, _ in sources)
        if not bucket_complete and has_dirs and len(sources) > 1:
            # Hold back the lexicographically last source until next sync pass
            # because sync_bucket uploads alphabetically and the tail folder may be partial.
            eligible = sources[:-1]
            held_back = sources[-1][2]
        else:
            eligible = sources if (bucket_complete or not has_dirs) else []
            held_back = None if bucket_complete else (sources[-1][2] if sources else None)

        entries_state = []
        pending = []
        for kind, path, rel_posix, count in eligible:
            slug = rel_posix.replace("/", "__")
            out_jsonl = out_dir / f"{slug}.jsonl"
            summary_path = out_jsonl.with_suffix(".summary.json")
            already_done = False
            if out_jsonl.is_file() and summary_path.is_file():
                try:
                    sdata = json.loads(summary_path.read_text(encoding="utf-8"))
                    if int(sdata.get("input_file_count", -1)) == count:
                        already_done = True
                except Exception:
                    already_done = False
            item = {
                "kind": kind,
                "rel": rel_posix,
                "input_file_count": count,
                "recording": out_jsonl.name,
                "output_jsonl": str(out_jsonl),
                "summary_path": str(summary_path),
                "remote_path": str(path),
                "status": "done" if already_done else "queued",
            }
            entries_state.append(item)
            if not already_done:
                pending.append(item)

        uit_lock = threading.Lock()

        def write_uit_manifest(status: str) -> None:
            with uit_lock:
                done_n = sum(1 for e in entries_state if e["status"] == "done")
                frames_n = 0
                for e in entries_state:
                    sp = Path(e["summary_path"])
                    if sp.is_file():
                        try:
                            sdata = json.loads(sp.read_text(encoding="utf-8"))
                            e["frames"] = sdata.get("frames", 0)
                            e["wall_fps"] = round(float(sdata.get("wall_fps", 0.0)), 2)
                            frames_n += int(e["frames"])
                        except Exception:
                            pass
                save_json(
                    manifest_path,
                    {
                        "phase": "uit_adrone",
                        "status": status,
                        "bucket_complete": bucket_complete,
                        "held_back": held_back,
                        "updated_at": time.time(),
                        "discovered_sources": len(sources),
                        "eligible_sources": len(eligible),
                        "completed_sources": done_n,
                        "frames_done": frames_n,
                        "sources": entries_state,
                    },
                )

        write_uit_manifest("running" if pending else ("done" if bucket_complete else "waiting_for_bucket"))
        if pending:
            print(
                f"[UIT-ADrone] Processing {len(pending)} sources on GPU 3 (bucket_complete={bucket_complete})",
                flush=True,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {}
                for item in pending:
                    cmd = [
                        sys.executable,
                        "-u",
                        str(RUNNER),
                        "--source",
                        item["remote_path"],
                        "--output-jsonl",
                        item["output_jsonl"],
                        "--conflict-mode",
                        "ttc",
                        "--dataset-root",
                        str(uit_dir),
                        "--source-uri",
                        f"{bucket_uri}/{item['rel']}",
                        "--backend-label",
                        "GPU3-CUDA (NVIDIA L4, YOLO26n + TTC)",
                        "--batch-size",
                        str(max(batch_size, 64)),
                    ]
                    def _run_uit(c=cmd, lp=log_path, it=item):
                        it["status"] = "running"
                        write_uit_manifest("running")
                        return run_worker(c, lp)
                    future_map[pool.submit(_run_uit)] = item

                for fut in concurrent.futures.as_completed(future_map):
                    item = future_map[fut]
                    try:
                        fut.result()
                        item["status"] = "done"
                        print(f"[UIT-ADrone] Done {item['rel']} ({item['input_file_count']} files)", flush=True)
                    except Exception as exc:
                        item["status"] = "failed"
                        item["error"] = str(exc)
                        print(f"[UIT-ADrone] Failed {item['rel']}: {exc}", flush=True)
                    write_uit_manifest("running")

        if bucket_complete and not pending:
            write_uit_manifest("done")
            print("[UIT-ADrone] All bucket sources processed.", flush=True)
            return

        write_uit_manifest("waiting_for_bucket")
        print(f"[UIT-ADrone] Waiting {poll_interval_s}s for next bucket sync...", flush=True)
        time.sleep(poll_interval_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fluid-dir", default="/home/test/phuc/datasets/FLUID/video")
    parser.add_argument("--uit-dir", default="/home/test/phuc/datasets/UIT-ADrone")
    parser.add_argument("--out-dir", default="/home/test/phuc/trafficintersect_bbox/outputs")
    parser.add_argument("--bucket-uri", default="hf://buckets/bibocat/uit-adrone-yolo/uit-adrone-yolo")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--poll-interval", type=int, default=180)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    run_fluid_phase(Path(args.fluid_dir), out_root / "fluid", args.workers, args.batch_size)
    run_uit_adrone_phase(
        Path(args.uit_dir),
        out_root / "uit_adrone",
        args.bucket_uri,
        args.workers,
        args.batch_size,
        args.poll_interval,
    )
    save_json(out_root / "DONE.json", {"status": "done", "completed_at": time.time()})
    print("[ALL DONE] FLUID + UIT-ADrone finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
