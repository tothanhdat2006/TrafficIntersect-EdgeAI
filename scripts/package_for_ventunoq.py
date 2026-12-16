"""Package minimal runtime files into dist/ventunoq_bundle.zip for SSH upload."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT / "dist" / "ventunoq_bundle.zip"
INCLUDE_DIRS = ["src", "configs", "web", "c_worker"]
INCLUDE_FILES = [
    "scripts/run_ventunoq.py",
    "scripts/stream_video.py",
    "scripts/run_fluid_batch.py",
    "scripts/replay_results.py",
    "scripts/qdc_setup.sh",
    "scripts/qdc_probe.py",
    "requirements.txt",
    "README.md",
    "docs/streaming.md",
    "docs/qdc-ventunoq.md",
]


def main() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d in INCLUDE_DIRS:
            for p in (ROOT / d).rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    zf.write(p, p.relative_to(ROOT))
                    count += 1
        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, rel)
                count += 1
        # Bundle lightweight ConflictNet models (< 25 KB each) if downloaded
        for cnet in (
            ROOT / "models" / "conflict_net_kaggle" / "conflict_net_work" / "conflict_net.onnx",
            ROOT / "models" / "conflict_net_kaggle" / "conflict_net_work" / "conflict_net_w8a16.dlc",
        ):
            if cnet.is_file():
                zf.write(cnet, f"models/{cnet.name}")
                count += 1
        for relative in (
            "models/yolo26n_fluid/yolo26n_fluid_w8a16.dlc",
            "data/calibrations.json",
            "data/fluid/traffic_analysis.json",
        ):
            path = ROOT / relative
            if path.is_file():
                zf.write(path, relative)
                count += 1
        for directory in (ROOT / "data/fluid/maps", ROOT / "data/fluid/web_metadata"):
            if directory.exists():
                for path in directory.glob("*"):
                    if path.is_file() and path.suffix in {".json", ".jpg"}:
                        zf.write(path, path.relative_to(ROOT))
                        count += 1
        # Keep empty data/ directory inside the bundle
        zf.writestr("data/.gitkeep", "")
    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"[OK] Packaged {count} files -> {OUT_ZIP} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
