#!/usr/bin/env python3
"""Periodically sync completed JSONL/summary/manifest files from ssh gpu to local machine."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _rsync(src: str, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync",
        "-az",
        "--include=*/",
        "--include=*.jsonl",
        "--include=*.summary.json",
        "--include=*manifest.json",
        "--include=DONE.json",
        "--exclude=*",
        src,
        str(dst) + "/",
    ]
    subprocess.run(cmd, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="gpu")
    parser.add_argument("--remote-outputs", default="/home/test/phuc/trafficintersect_bbox/outputs")
    parser.add_argument("--fluid-local", default=str(ROOT / "outputs/stream-runs"))
    parser.add_argument("--uit-local", default=str(ROOT / "outputs/uit-adrone-runs"))
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    fluid_local = Path(args.fluid_local)
    uit_local = Path(args.uit_local)
    done_local = ROOT / "outputs/gpu3_DONE.json"

    while True:
        _rsync(f"{args.host}:{args.remote_outputs}/fluid/", fluid_local)
        _rsync(f"{args.host}:{args.remote_outputs}/uit_adrone/", uit_local)
        probe = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", args.host, f"test -f {args.remote_outputs}/DONE.json"],
            check=False,
        )
        if probe.returncode == 0:
            subprocess.run(
                ["scp", "-q", f"{args.host}:{args.remote_outputs}/DONE.json", str(done_local)],
                check=False,
            )
            _rsync(f"{args.host}:{args.remote_outputs}/fluid/", fluid_local)
            _rsync(f"{args.host}:{args.remote_outputs}/uit_adrone/", uit_local)
            print("[SYNC] DONE.json detected; final sync completed.", flush=True)
            return 0
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
