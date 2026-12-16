"""Browse growing JSONL files and start a local streaming/recording process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import urlopen
from uuid import uuid4

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from src.hf_video import parse_bucket_video


def install_recording_routes(app, state: dict, root: Path) -> None:
    jobs: dict = {}

    def folder() -> Path:
        return Path(state.get("recordings_dir", root / "outputs/stream-runs")).resolve()

    def batch_jobs() -> list[dict]:
        items = []
        for path in folder().glob("batch_*.json"):
            try:
                data = json.loads(path.read_text())
                pid = int(data["pid"])
                command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
                alive = "scripts/run_fluid_batch.py" in command and str(path) in command
            except (ValueError, KeyError, OSError):
                alive = False
                try:
                    data = json.loads(path.read_text())
                except (ValueError, OSError):
                    continue
            phase = data.get("status", "failed")
            status = "running" if alive and phase in {"running", "waiting"} else phase
            if status in {"running", "waiting"} and not alive:
                status = "stopped"
            items.append({"id": path.stem, "recording": data.get("recording", ""),
                          "source": data.get("videos", [{}])[data.get("active_video", 0)].get("source", ""),
                          "status": status, "phase": phase, "batch": True, "pid": data.get("pid"),
                          "frames_saved": data.get("frames_saved", 0), "total_frames": data.get("total_frames", 0),
                          "completed_videos": data.get("completed_videos", 0), "total_videos": len(data.get("videos", [])),
                          "active_video": data.get("active_video", 0) + 1,
                          "log": data.get("last_error", "")})
        return items

    def active_jobs() -> list[dict]:
        return [job_info(job) for job in list(jobs.values())] + batch_jobs()

    def uit_adrone_folder() -> Path:
        return (root / "outputs/uit-adrone").resolve()

    def recording(name: str) -> Path:
        if name.startswith("uit-adrone/"):
            base = uit_adrone_folder()
            path = (base / name.removeprefix("uit-adrone/")).resolve()
        else:
            base = folder()
            path = (base / name).resolve()
        if path.parent != base or path.suffix != ".jsonl" or not path.is_file():
            raise HTTPException(404, "Recording not found")
        return path

    def source_video(path: Path) -> Path | None:
        try:
            with path.open("rb") as stream:
                line = stream.readline(1024 * 1024)
            if not line.endswith(b"\n"):
                return None
            source = Path(json.loads(line)["source"]).resolve()
            allowed = any(source.is_relative_to(base) for base in (root / "data", root / "outputs"))
            if allowed and source.suffix.lower() in {".mp4", ".avi", ".mov"} and source.is_file():
                return source
        except (ValueError, OSError, KeyError, TypeError):
            pass
        return None

    def job_info(job: dict) -> dict:
        code = job["process"].poll()
        info = {"id": job["id"], "recording": job["recording"], "source": job["source"],
                "status": "running" if code is None else "stopped" if job.get("stopped") else "done" if code == 0 else "failed"}
        with job["log"].open("rb") as log:
            log.seek(max(0, job["log"].stat().st_size - 2000))
            info["log"] = log.read().decode(errors="replace")
        return info

    @app.get("/api/recordings")
    def list_recordings():
        items = []
        scan_dirs = [(folder(), "")]
        if uit_adrone_folder().is_dir():
            scan_dirs.append((uit_adrone_folder(), "uit-adrone/"))
        for scan_dir, prefix in scan_dirs:
            for path in sorted(scan_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    with path.open("rb") as stream:
                        row = json.loads(stream.readline(1024 * 1024))
                    if "frame_id" not in row:
                        continue
                except (OSError, ValueError):
                    continue
                rec_id = f"{prefix}{path.name}"
                has_hf = str(row.get("source_uri") or "").startswith("hf://buckets/") and bool(row.get("image_path"))
                vurl = f"/api/recordings/{rec_id}/video" if source_video(path) else (f"/api/recordings/{rec_id}/hf" if has_hf else None)
                items.append({"id": rec_id, "source": row.get("source"), "backend": row.get("backend"),
                              "bytes": path.stat().st_size, "video_url": vurl})
        return {"recordings": items, "jobs": active_jobs()}

    @app.get("/api/hf-videos")
    def hf_videos():
        bucket = "bibocat/fluid-edgeai-dataset"
        try:
            with urlopen(f"https://huggingface.co/api/buckets/{bucket}/tree?recursive=true", timeout=20) as response:
                tree = json.load(response)
        except OSError as exc:
            raise HTTPException(502, "Could not read the public HF Bucket") from exc
        return {"bucket": bucket, "videos": [
            {"path": item["path"], "size": item["size"], "uri": f"hf://buckets/{bucket}/{item['path']}"}
            for item in tree if item.get("type") == "file" and item["path"].lower().endswith((".mp4", ".avi", ".mov"))
        ]}

    @app.get("/api/recordings/{name}/tail")
    def tail_recording(name: str, offset: int = Query(0, ge=0)):
        if any(job["recording"] == name for job in active_jobs()) and not (folder() / name).exists():
            return {"records": [], "offset": 0, "more": False, "video_url": None, "waiting": True}
        path = recording(name)
        if offset > path.stat().st_size:
            raise HTTPException(400, "Offset exceeds file size")
        records = []
        with path.open("rb") as stream:
            stream.seek(offset)
            for _ in range(100):
                position = stream.tell()
                line = stream.readline(1024 * 1024)
                if not line or not line.endswith(b"\n"):
                    stream.seek(position)
                    break
                try:
                    records.append(json.loads(line))
                except ValueError as exc:
                    raise HTTPException(422, "Invalid JSONL record") from exc
            next_offset = stream.tell()
        complete = path.with_suffix(".summary.json").is_file() or any(
            job["recording"] == name and job["process"].poll() is not None for job in list(jobs.values())
        )
        return {"records": records, "offset": next_offset, "more": next_offset < path.stat().st_size, "complete": complete,
                "video_url": f"/api/recordings/{name}/video" if source_video(path) else None}

    @app.get("/api/recordings/{name}/video")
    def recording_video(name: str):
        source = source_video(recording(name))
        if source is None:
            raise HTTPException(404, "Select the original video file in the browser")
        return FileResponse(source)

    @app.get("/api/recordings/{name}/download")
    def download_recording(name: str):
        path = recording(name)
        with path.open("rb") as source:
            size = path.stat().st_size
            source.seek(max(0, size - 1024 * 1024))
            beginning = source.tell()
            last_newline = source.read().rfind(b"\n")
            end = beginning + last_newline + 1 if last_newline >= 0 else 0

        def chunks():
            with path.open("rb") as source:
                remaining = end
                while remaining:
                    chunk = source.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(chunks(), media_type="application/x-ndjson",
                                 headers={"Content-Length": str(end), "Content-Disposition": f"attachment; filename*=UTF-8''{quote(path.name)}"})

    @app.post("/api/stream-jobs")
    async def start_stream(config: dict):
        if any(job["status"] == "running" for job in active_jobs()):
            raise HTTPException(409, "A recording is already running")
        source = str(config.get("source", "")).strip()
        if not source:
            raise HTTPException(400, "Choose a video source")
        try:
            remote = parse_bucket_video(source)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if remote is None:
            local = Path(source).resolve()
            if not any(local.is_relative_to(base) for base in (root / "data", root / "outputs")) or not local.is_file() or local.suffix.lower() not in {".mp4", ".avi", ".mov"}:
                raise HTTPException(400, "Choose a local video under data/ or outputs/, or an HF Bucket video")
            source = str(local)
        address = str(config.get("url", "ws://127.0.0.1:8002/ws/infer"))
        parsed = urlsplit(address)
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname or parsed.username or parsed.password:
            raise HTTPException(400, "Invalid device WebSocket URL")
        try:
            limit = int(config.get("max_frames", 0))
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, "Invalid frame limit") from exc
        mode = config.get("conflict_mode", "conflict_net")
        encoding = config.get("encoding", "jpeg")
        if limit < 0 or mode not in {"ttc", "ttc_dgt", "conflict_net"} or encoding not in {"lossless", "jpeg"}:
            raise HTTPException(400, "Invalid stream options")
        identity = uuid4().hex[:16]
        folder().mkdir(parents=True, exist_ok=True)
        path = folder() / f"stream_{identity}.jsonl"
        log_path = folder() / f"stream_{identity}.log"
        command = [sys.executable, str(root / "scripts/stream_video.py"), "--source", source,
                   "--url", address, "--output-file", str(path), "--conflict-mode", mode,
                   "--max-frames", str(limit), "--encoding", encoding]
        calibration = root / "data/calibrations.json"
        if calibration.is_file():
            command.extend(["--calib-json", str(calibration)])
        if config.get("require_npu", True):
            command.append("--require-npu")
        with log_path.open("wb") as output:
            process = subprocess.Popen(command, cwd=root, stdout=output, stderr=subprocess.STDOUT)
        job = {"id": identity, "process": process, "recording": path.name, "source": source, "log": log_path}
        jobs[identity] = job
        return job_info(job)

    @app.get("/api/stream-jobs/{identity}")
    def get_job(identity: str):
        external = next((job for job in batch_jobs() if job["id"] == identity), None)
        if external is not None:
            return external
        if identity not in jobs:
            raise HTTPException(404, "Job not found")
        return job_info(jobs[identity])

    @app.post("/api/stream-jobs/{identity}/stop")
    def stop_job(identity: str):
        external = next((job for job in batch_jobs() if job["id"] == identity), None)
        if external is not None:
            if external["status"] == "running":
                os.kill(int(external["pid"]), signal.SIGTERM)
            return external
        if identity not in jobs:
            raise HTTPException(404, "Job not found")
        job = jobs[identity]
        if job["process"].poll() is None:
            job["stopped"] = True
            job["process"].terminate()
        return job_info(job)

    def stop_children():
        for job in jobs.values():
            if job["process"].poll() is None:
                job["process"].terminate()

    previous_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with previous_lifespan(application) as value:
            try:
                yield value
            finally:
                stop_children()

    app.router.lifespan_context = lifespan
