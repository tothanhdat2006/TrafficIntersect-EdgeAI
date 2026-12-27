"""Resolve public Hugging Face Bucket videos into a local, resumable cache."""

from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen


def parse_bucket_video(source: str) -> tuple[str, str] | None:
    parsed = urlsplit(source)
    if parsed.scheme == "hf" and parsed.netloc == "buckets":
        parts = unquote(parsed.path).strip("/").split("/", 2)
    elif parsed.scheme == "https" and parsed.hostname == "huggingface.co" and parsed.path.startswith("/buckets/"):
        parts = unquote(parsed.path[len("/buckets/"):]).split("/", 3)
        if len(parts) != 4 or parts[2] != "resolve":
            raise ValueError("Use a bucket file URI or its /resolve/ URL, not the bucket page")
        parts = [parts[0], parts[1], parts[3]]
    else:
        return None
    if len(parts) != 3 or not all(parts):
        raise ValueError("Expected hf://buckets/owner/bucket/video/path.mp4")
    owner, bucket, remote = parts
    if any(p in {"", ".", ".."} for p in remote.split("/")) or owner in {".", ".."} or bucket in {".", ".."}:
        raise ValueError("Invalid bucket path")
    if PurePosixPath(remote).suffix.lower() not in {".mp4", ".mov", ".avi"}:
        raise ValueError("Expected a video file in the bucket")
    return f"{owner}/{bucket}", remote


def resolve_video(source: str, cache_dir: Path, local_data: Path | None = None) -> Path:
    parsed = parse_bucket_video(source)
    if parsed is None:
        if "://" in source:
            raise ValueError("Expected a local video or public hf://buckets/... video URI")
        return Path(source)
    bucket, remote = parsed
    url = f"https://huggingface.co/buckets/{bucket}/resolve/{quote(remote, safe='')}"
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        size = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag", "")
    if local_data is not None and bucket == "bibocat/fluid-edgeai-dataset":
        existing = local_data / remote
        if existing.is_file() and existing.stat().st_size == size:
            print(f"[HF] Reusing local dataset file: {existing}", flush=True)
            return existing
    path = cache_dir / bucket / remote
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(path.suffix + ".download.json")
    identity = {"url": url, "size": size, "etag": etag}
    if path.is_file() and path.stat().st_size == size and metadata.is_file() and json.loads(metadata.read_text()) == identity:
        return path
    partial = path.with_suffix(path.suffix + ".part")
    partial_metadata = partial.with_suffix(partial.suffix + ".json")
    if partial_metadata.is_file() and json.loads(partial_metadata.read_text()) != identity:
        raise ValueError(f"Bucket video changed; inspect old partial download at {partial}")
    partial_metadata.write_text(json.dumps(identity))
    pos = partial.stat().st_size if partial.exists() else 0
    if pos > size:
        raise ValueError(f"Partial download is larger than remote file: {partial}")
    if pos < size:
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        print(f"[HF] Downloading selected video: {bucket}/{remote} ({size / 1e6:.1f} MB)", flush=True)
        with urlopen(Request(url, headers=headers), timeout=60) as response:
            if pos and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {pos}-")):
                raise ValueError("Server did not accept download resume")
            report = time.monotonic()
            with partial.open("ab" if pos else "wb") as output:
                while chunk := response.read(2 * 1024 * 1024):
                    output.write(chunk)
                    pos += len(chunk)
                    if time.monotonic() - report >= 15:
                        print(f"[HF] {pos / 1e6:.1f}/{size / 1e6:.1f} MB", flush=True)
                        report = time.monotonic()
    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete download retained for resume: {partial}")
    partial.replace(path)
    metadata.write_text(json.dumps(identity))
    partial_metadata.unlink(missing_ok=True)
    return path
