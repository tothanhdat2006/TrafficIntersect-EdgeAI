"""Download and verify the missing FI and TI FLUID archives, then install videos."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from install_fluid_videos import ROOT, install

API = "https://api.figshare.com/v2/articles/29974954"
FILES = {57423067: "TI", 61923796: "FI"}


def download(meta: dict, site: str) -> None:
    fid, size = meta["id"], meta["size"]
    folder = ROOT / "data/fluid/zips"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"video_{fid}.zip"
    partial = dest.with_suffix(".part")
    if not dest.exists():
        while not dest.exists():
            pos = partial.stat().st_size if partial.exists() else 0
            try:
                if pos < size:
                    headers = {"User-Agent": "python-requests/2.34.2"}
                    if pos:
                        headers["Range"] = f"bytes={pos}-"
                    url = meta["download_url"] + f"?fresh={time.time_ns()}"
                    with urlopen(Request(url, headers=headers), timeout=120) as response:
                        if pos and response.status != 206:
                            raise RuntimeError("Server did not accept resume")
                        with partial.open("ab" if pos else "wb") as out:
                            report = time.monotonic()
                            while chunk := response.read(4 * 1024 * 1024):
                                if chunk:
                                    out.write(chunk)
                                    pos += len(chunk)
                                if time.monotonic() - report >= 60:
                                    print(f"{site}: {pos / 1e9:.2f}/{size / 1e9:.2f} GB", flush=True)
                                    report = time.monotonic()
                if pos != size:
                    raise RuntimeError(f"Incomplete archive: {pos}/{size}")
                print(f"{site}: verifying download", flush=True)
                digest = hashlib.md5()
                with partial.open("rb") as source:
                    for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != meta["computed_md5"]:
                    raise RuntimeError(f"Checksum mismatch for {partial}; file retained for inspection")
                partial.replace(dest)
            except (URLError, OSError) as exc:
                print(f"{site}: {exc}; retrying in 15 seconds", flush=True)
                time.sleep(15)
    print(f"{site}: installing videos", flush=True)
    install(site, dest)
    print(f"{site}: ready", flush=True)


def main() -> None:
    with urlopen(API, timeout=30) as response:
        metadata = {f["id"]: f for f in json.load(response)["files"]}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pair: download(metadata[pair[0]], pair[1]), FILES.items()))
    print("All 14 FLUID videos are available.", flush=True)


if __name__ == "__main__":
    main()
