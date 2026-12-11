"""Package minimal runtime files into dist/ventunoq_bundle.zip for SSH upload."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT / "dist" / "ventunoq_bundle.zip"
INCLUDE_DIRS = ["src", "configs"]
INCLUDE_FILES = ["scripts/run_ventunoq.py", "requirements.txt", "README.md"]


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
        # Keep empty models/ and data/ directories inside the bundle
        for empty_dir in ("models/.gitkeep", "data/.gitkeep"):
            zf.writestr(empty_dir, "")
    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"[OK] Packaged {count} files -> {OUT_ZIP} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
