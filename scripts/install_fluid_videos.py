"""Install downloaded FLUID video archives into site-specific directories.

Use --wait while downloads are in progress. Existing videos are never overwritten.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {"FI": "video_61923796.zip", "TI": "video_57423067.zip"}


def install_available_partial(site: str, partial_archive: Path) -> None:
    """Install complete stored or deflated ZIP entries while an archive downloads."""
    target = ROOT / "data/fluid/video" / site
    expected = {p.stem.removesuffix("_Traj") for p in (ROOT / "data/fluid/sites" / site / "derived_data/traj").glob("*_Traj.csv")}
    target.mkdir(parents=True, exist_ok=True)
    with partial_archive.open("rb") as src:
        while True:
            header = src.read(30)
            if len(header) < 30 or header[:4] != b"PK\x03\x04":
                return
            _, _, flags, method, _, _, crc, compressed, size, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
            name = src.read(name_len).decode("utf-8")
            src.read(extra_len)
            begin = src.tell()
            if flags & 8 or compressed == 0xFFFFFFFF or begin + compressed > partial_archive.stat().st_size:
                return
            output = target / Path(name).name
            if name.endswith(".mp4") and Path(name).stem in expected and method in (0, 8) and not output.exists():
                tmp = output.with_suffix(".mp4.part")
                checksum, remaining = 0, compressed
                decoder = zlib.decompressobj(-15) if method == 8 else None
                with tmp.open("wb") as dst:
                    while remaining:
                        chunk = src.read(min(remaining, 4 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Incomplete ZIP entry: {name}")
                        remaining -= len(chunk)
                        content = decoder.decompress(chunk) if decoder else chunk
                        dst.write(content)
                        checksum = zlib.crc32(content, checksum)
                    if decoder:
                        content = decoder.flush()
                        dst.write(content)
                        checksum = zlib.crc32(content, checksum)
                        if not decoder.eof:
                            raise EOFError(f"Incomplete compressed ZIP entry: {name}")
                if checksum != crc or tmp.stat().st_size != size:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(f"Checksum failed: {name}")
                os.replace(tmp, output)
                print(f"Installed {site}/{output.name}", flush=True)
            src.seek(begin + compressed)


def install(site: str, archive: Path) -> None:
    target = ROOT / "data/fluid/video" / site
    target.mkdir(parents=True, exist_ok=True)
    expected = {p.stem.removesuffix("_Traj") for p in (ROOT / "data/fluid/sites" / site / "derived_data/traj").glob("*_Traj.csv")}
    with zipfile.ZipFile(archive) as zf:
        entries = [entry for entry in zf.infolist() if Path(entry.filename).suffix.lower() == ".mp4" and Path(entry.filename).stem in expected]
        names = [Path(entry.filename).stem for entry in entries]
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError(f"Unexpected {site} video contents: found {names}, expected {sorted(expected)}")
        for entry in entries:
            output = target / Path(entry.filename).name
            if output.exists():
                if output.stat().st_size != entry.file_size:
                    raise ValueError(f"Existing file has unexpected size: {output}")
                continue
            partial = output.with_suffix(".mp4.part")
            with zf.open(entry) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
            os.replace(partial, output)
            print(f"Installed {site}/{output.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    remaining = dict(ARCHIVES)
    while remaining:
        for site, name in list(remaining.items()):
            archive = ROOT / "data/fluid/zips" / name
            if archive.exists():
                install(site, archive)
                del remaining[site]
            else:
                partial = archive.with_suffix(".part")
                if partial.exists():
                    install_available_partial(site, partial)
        if remaining and not args.wait:
            raise FileNotFoundError(f"Archives not available: {', '.join(remaining.values())}")
        if remaining:
            time.sleep(10)
    print("All FI and TI videos installed.", flush=True)


if __name__ == "__main__":
    main()
