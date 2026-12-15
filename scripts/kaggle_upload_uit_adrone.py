#!/usr/bin/env python3
"""Sync the Kaggle UIT-ADrone-Yolo input into a Hugging Face Bucket.

Run this inside Kaggle after adding the dataset as an input. The input mount is
read-only, so the script streams files through huggingface_hub without making
another local copy. Re-running is safe: the bucket sync compares paths, sizes,
and modification times unless --ignore-times is supplied.

Kaggle Secrets required:
  HF_TOKEN: a Hugging Face write token for the destination bucket namespace.

Optional environment variables:
  UIT_ADRONE_INPUT=/kaggle/input/uit-adrone-yolo
  HF_BUCKET=bibocat/uit-adrone-yolo
  HF_PREFIX=uit-adrone-yolo
  HF_BUCKET_PRIVATE=0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_INPUT = "/kaggle/input/uit-adrone-yolo"
DEFAULT_BUCKET = "bibocat/uit-adrone-yolo"
DEFAULT_EXCLUDES = ("kaggle.json", "**/kaggle.json")
DATASET_MARKERS = (
    "data.yaml",
    "train.json",
    "test.json",
    "test_part1",
    "train_part1",
    "read_labels.py",
)


def in_notebook() -> bool:
    """Return True when executing inside an IPython/Jupyter kernel."""
    return "ipykernel" in sys.modules


def is_excluded(rel_posix: str) -> bool:
    """Exclude dataset credential files from manifests and uploads."""
    return Path(rel_posix).name == "kaggle.json"


def _parse_version(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in version_str.split(".")[:3]:
        match = re.match(r"(\d+)", token)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def resolve_hf_token() -> str:
    """Resolve HF_TOKEN from env vars or Kaggle Secrets."""
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.getenv(env_name, "").strip()
        if value:
            os.environ["HF_TOKEN"] = value
            return value

    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        UserSecretsClient = None

    if UserSecretsClient is not None:
        client = UserSecretsClient()
        for secret_name in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            try:
                value = (client.get_secret(secret_name) or "").strip()
            except Exception:
                continue
            if value:
                os.environ["HF_TOKEN"] = value
                return value

    raise RuntimeError(
        "Thiếu Kaggle Secret HF_TOKEN. Trên Kaggle: vào Add-ons → Secrets → "
        "tạo/bật tick cho 'HF_TOKEN' (write token Hugging Face) rồi chạy lại."
    )


def ensure_hf() -> None:
    """Ensure huggingface_hub>=1.15.0 and hf-xet>=1.4.3 are installed and loaded fresh."""
    needs_install = False
    try:
        hub_ver = _parse_version(importlib.metadata.version("huggingface_hub"))
        xet_ver = _parse_version(importlib.metadata.version("hf-xet"))
        if hub_ver < (1, 15, 0) or xet_ver < (1, 4, 3):
            needs_install = True
    except importlib.metadata.PackageNotFoundError:
        needs_install = True

    if needs_install:
        print("[INFO] Upgrading huggingface_hub>=1.15.0 and hf-xet>=1.4.3...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "huggingface_hub>=1.15.0",
                "hf-xet>=1.4.3",
            ]
        )
        importlib.invalidate_caches()
        for mod_name in list(sys.modules):
            if (
                mod_name == "huggingface_hub"
                or mod_name.startswith("huggingface_hub.")
                or mod_name == "hf_xet"
                or mod_name.startswith("hf_xet.")
            ):
                sys.modules.pop(mod_name, None)

    from huggingface_hub import HfApi

    if not hasattr(HfApi, "sync_bucket"):
        raise RuntimeError("huggingface_hub hiện tại không hỗ trợ HfApi.sync_bucket.")


def _looks_like_uit_adrone(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        entries = list(os.scandir(path))
    except OSError:
        return False
    if not entries:
        return False
    names = {entry.name for entry in entries}
    if "uit-adrone" in path.name.lower():
        return True
    if any(marker in names for marker in DATASET_MARKERS):
        return True
    return (path / "train").is_dir() and (path / "test").is_dir()


def _iter_child_dirs(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    try:
        dirs = [Path(e.path) for e in os.scandir(path) if e.is_dir(follow_symlinks=False)]
    except OSError:
        return []
    return sorted(dirs)


def discover_input(explicit: str | None, *, input_root: Path = Path("/kaggle/input")) -> Path:
    """Locate the UIT-ADrone dataset mount without traversing deep frame directories."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            input_root / "uit-adrone-yolo",
            input_root / "datasets" / "sepehrhonarparvar" / "uit-adrone-yolo",
        ]
    )

    depth1 = _iter_child_dirs(input_root)
    candidates.extend(depth1)

    datasets_dir = input_root / "datasets"
    if datasets_dir.is_dir():
        for owner_dir in _iter_child_dirs(datasets_dir):
            candidates.append(owner_dir)
            candidates.extend(_iter_child_dirs(owner_dir))

    for child in depth1:
        if child.name != "datasets":
            candidates.extend(_iter_child_dirs(child))

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if _looks_like_uit_adrone(candidate):
            return candidate

    non_empty_mounts = [d for d in depth1 if any(os.scandir(d))]
    if non_empty_mounts:
        print("[WARN] /kaggle/input top-level directories:", [str(d) for d in non_empty_mounts], flush=True)
    raise FileNotFoundError("Không tìm thấy UIT-ADrone trong /kaggle/input.")


def iter_files(source: Path):
    """Yield regular files under source sorted by directory entry name, excluding credentials."""
    stack: list[Path] = [source]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                subdirs.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                path = Path(entry.path)
                rel_posix = path.relative_to(source).as_posix()
                if is_excluded(rel_posix):
                    continue
                yield path, rel_posix, entry.stat(follow_symlinks=False).st_size
        stack.extend(reversed(subdirs))


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{value} B"


def write_manifest(source: Path, output: Path, *, sha256: bool = False) -> dict:
    files, total = [], 0
    for path, relative, size in iter_files(source):
        item = {"path": relative, "size": size}
        if sha256:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            item["sha256"] = digest.hexdigest()
        files.append(item)
        total += size
        if len(files) % 50000 == 0:
            print(f"[SCAN] {len(files):,} files ({human_bytes(total)})...", flush=True)
    manifest = {"source": str(source), "file_count": len(files), "total_bytes": total, "files": files}
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def attribution_text() -> bytes:
    return (
        b"# UIT-ADrone attribution\n\n"
        b"Source: UIT-ADrone-Yolo, https://www.kaggle.com/datasets/sepehrhonarparvar/uit-adrone-yolo\n"
        b"Original dataset: https://uit-together.github.io/datasets/UIT-ADrone/\n"
        b"License reported by the source: CC BY-NC-SA 4.0.\n\n"
        b"Please cite:\n"
        b"T. M. Tran, T. N. Vu, T. V. Nguyen and K. Nguyen, "
        b"\"UIT-ADrone: A Novel Drone Dataset for Traffic Anomaly Detection,\" "
        b"IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, "
        b"doi: 10.1109/JSTARS.2023.3285905.\n\n"
        b"This bucket is a mirror of the source dataset. Follow the source license "
        b"and attribution requirements before using or redistributing the files.\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=os.getenv("UIT_ADRONE_INPUT"), help="Kaggle input directory")
    parser.add_argument("--bucket", default=os.getenv("HF_BUCKET", DEFAULT_BUCKET), help="owner/bucket destination")
    parser.add_argument("--prefix", default=os.getenv("HF_PREFIX", "uit-adrone-yolo"), help="Remote prefix inside the bucket")
    default_manifest = (
        "/kaggle/working/uit-adrone-manifest.json"
        if Path("/kaggle/working").is_dir()
        else "uit-adrone-manifest.json"
    )
    parser.add_argument("--manifest", default=os.getenv("UIT_ADRONE_MANIFEST", default_manifest))
    parser.add_argument("--sha256", action="store_true", help="Hash every file while creating the manifest")
    parser.add_argument("--private", action="store_true", default=os.getenv("HF_BUCKET_PRIVATE") == "1")
    parser.add_argument("--dry-run", action="store_true", help="Create a plan without uploading")
    parser.add_argument("--ignore-times", action="store_true", help="Compare only file sizes")
    parser.add_argument("--verbose", action="store_true", help="Print per-file sync operations")
    parser.add_argument("--skip-manifest", action="store_true", help="Skip generating local JSON manifest")
    if argv is None and in_notebook():
        args = parser.parse_args([])
    else:
        args = parser.parse_args(argv)

    token = resolve_hf_token()
    source = discover_input(args.input)
    ensure_hf()
    from huggingface_hub import HfApi

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Source: {source}", flush=True)
    if not args.skip_manifest:
        manifest = write_manifest(source, manifest_path, sha256=args.sha256)
        print(f"[OK] Files: {manifest['file_count']:,} · Size: {human_bytes(manifest['total_bytes'])}", flush=True)
        print(f"[OK] Manifest: {manifest_path}", flush=True)

    prefix = args.prefix.strip("/")
    destination = f"hf://buckets/{args.bucket}/{prefix}/" if prefix else f"hf://buckets/{args.bucket}"
    plan_path = manifest_path.with_name("uit-adrone-sync-plan.jsonl")

    api = HfApi(token=token)
    api.create_bucket(args.bucket, private=args.private, exist_ok=True, token=token)
    kwargs = {
        "source": str(source),
        "dest": destination,
        "token": token,
        "ignore_times": args.ignore_times,
        "exclude": list(DEFAULT_EXCLUDES),
        "verbose": args.verbose,
    }
    if args.dry_run:
        kwargs["dry_run"] = True
    else:
        # Plan first, then apply the exact plan. This makes a large upload
        # inspectable and makes an interrupted run resumable.
        kwargs["plan"] = str(plan_path)
    plan = api.sync_bucket(**kwargs)
    if not args.dry_run:
        print(f"[OK] Sync plan: {plan_path}", flush=True)
    print(f"[OK] Sync plan summary: {plan.summary()}", flush=True)
    if args.dry_run:
        return 0

    answer = os.getenv("HF_UPLOAD_APPLY", "yes").lower()
    if answer not in {"1", "true", "yes", "y"}:
        print("[STOP] Plan created. Set HF_UPLOAD_APPLY=yes to apply it.", flush=True)
        return 0

    api.sync_bucket(apply=str(plan_path), token=token, verbose=args.verbose)
    attribution_path = f"{prefix}/UIT-ADrone-ATTRIBUTION.md" if prefix else "UIT-ADrone-ATTRIBUTION.md"
    api.batch_bucket_files(
        args.bucket,
        add=[(attribution_text(), attribution_path)],
        token=token,
    )
    print(f"[DONE] Uploaded to {destination}", flush=True)
    return 0


if __name__ == "__main__":
    rc = main([] if in_notebook() else None)
    if not in_notebook():
        raise SystemExit(rc)
    elif rc != 0:
        raise RuntimeError(f"Upload exited with non-zero status: {rc}")
