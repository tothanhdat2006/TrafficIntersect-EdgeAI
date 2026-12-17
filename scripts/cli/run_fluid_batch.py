"""Run complete videos sequentially, checkpointing every returned NPU frame.

The manifest is both a durable queue and the web progress feed. Each reconnect
starts a new tracker epoch, explicitly recorded in the merged per-video JSONL.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def recover_recording(path: Path, source: str) -> tuple[int, int]:
    """Keep complete, ordered rows; discard only an unfinished trailing write."""
    if not path.exists():
        return 0, -1
    count, epoch = 0, -1
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            row = json.loads(line)
            if row["frame_id"] != count or row["source_uri"] != source or not row["backend"].startswith("NPU"):
                raise ValueError(f"Cannot resume inconsistent recording {path}, row {count}")
            epoch = max(epoch, int(row.get("track_epoch", 0)))
            count += 1
    return count, epoch


def merge_rows(attempt: Path, output, offset: int, count: int, epoch: int, source: str) -> tuple[int, int]:
    if not attempt.exists():
        return offset, count
    with attempt.open("rb") as stream:
        stream.seek(offset)
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line or not line.endswith(b"\n"):
                return start, count
            row = json.loads(line)
            if row["frame_id"] != count or row.get("source_uri", row["source"]) != source or not row["backend"].startswith("NPU"):
                raise ValueError(f"Invalid frame from worker at {count}")
            row["record_index"] = count
            row["track_epoch"] = epoch
            row["source_uri"] = source
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            count += 1


def summarize(path: Path, video: dict) -> None:
    metrics: dict[str, list[float]] = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            for key, value in row["latency_ms"].items():
                metrics.setdefault(key, []).append(value)
    elapsed = video["processing_elapsed_s"]
    save_json(path.with_suffix(".summary.json"), {
        "source": video["local_path"], "source_uri": video["source"], "frames": video["frames_saved"],
        "backend": row["backend"], "elapsed_s": elapsed,
        "wall_fps": video["frames_saved"] / elapsed if elapsed else 0,
        "track_epochs": video["track_epoch"] + 1,
        "latency_ms": {key: {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
                       for key, values in metrics.items()},
    })


def run(path: Path) -> None:
    queue = json.loads(path.read_text())
    root = Path(queue["recordings_dir"])
    root.mkdir(parents=True, exist_ok=True)
    stopping = False
    process = None

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if process is not None and process.poll() is None:
            process.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    queue.update(pid=os.getpid(), status="running", updated_at=time.time())

    def checkpoint():
        queue["updated_at"] = time.time()
        queue["frames_saved"] = sum(v.get("frames_saved", 0) for v in queue["videos"])
        queue["completed_videos"] = sum(v.get("status") == "done" for v in queue["videos"])
        save_json(path, queue)

    try:
        for index, video in enumerate(queue["videos"]):
            if stopping:
                break
            output_path = root / video["recording"]
            count, epoch = recover_recording(output_path, video["source"])
            if count > video["expected_frames"]:
                raise ValueError("Recording exceeds expected video length")
            video["frames_saved"], video["track_epoch"] = count, epoch
            video.setdefault("processing_elapsed_s", 0.0)
            if count == video["expected_frames"]:
                video["status"] = "done"
                summarize(output_path, video)
                checkpoint()
                continue
            queue["active_video"] = index
            queue["recording"] = video["recording"]
            while count < video["expected_frames"] and not stopping:
                epoch += 1
                video["track_epoch"] = epoch
                video["attempts"] = video.get("attempts", 0) + 1
                parts = root / ".parts" / Path(video["recording"]).stem
                parts.mkdir(parents=True, exist_ok=True)
                attempt = parts / f"attempt_{video['attempts']:04d}.jsonl"
                log_path = attempt.with_suffix(".log")
                command = [sys.executable, "-u", str(ROOT / "scripts/cli/stream_video.py"),
                           "--source", video["source"], "--url", queue["url"],
                           "--output-file", str(attempt), "--calib-json", str(ROOT / "data/calibrations.json"),
                           "--conflict-mode", queue["conflict_mode"], "--encoding", queue["encoding"],
                           "--start-frame", str(count), "--track-epoch", str(epoch), "--require-npu"]
                before = count
                began = time.monotonic()
                queue["status"] = video["status"] = "running"
                queue["last_error"] = ""
                checkpoint()
                print(f"[start] {index+1}/{len(queue['videos'])} {video['source']} frame {count}/{video['expected_frames']} epoch {epoch}", flush=True)
                offset = 0
                with log_path.open("wb") as log, output_path.open("a", buffering=1) as output:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        while True:
                            code = process.poll()
                            offset, count = merge_rows(attempt, output, offset, count, epoch, video["source"])
                            if count > video["expected_frames"]:
                                raise ValueError("Worker exceeded expected frame count")
                            output.flush()
                            os.fsync(output.fileno())
                            video["frames_saved"] = count
                            video["attempt_elapsed_s"] = time.monotonic() - began
                            checkpoint()
                            if code is not None:
                                break
                            time.sleep(1)
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                video["processing_elapsed_s"] += time.monotonic() - began
                if count == video["expected_frames"]:
                    video["status"] = "done"
                    summarize(output_path, video)
                    checkpoint()
                    print(f"[done] {video['source']} {count} frames", flush=True)
                    break
                if stopping:
                    break
                error = log_path.read_bytes()[-1500:].decode(errors="replace")
                queue["last_error"] = error
                queue["status"] = video["status"] = "waiting"
                checkpoint()
                print(f"[retry] saved {count-before} frames; next start={count}. {error[-350:]}", flush=True)
                for _ in range(queue.get("retry_delay_s", 30)):
                    if stopping:
                        break
                    time.sleep(1)
            if stopping:
                video["status"] = "stopped"
        queue["status"] = "stopped" if stopping else "done"
    except Exception as exc:
        queue["status"] = "failed"
        queue["last_error"] = str(exc)
        raise
    finally:
        checkpoint()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.manifest)
