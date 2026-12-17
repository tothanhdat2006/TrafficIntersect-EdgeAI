"""Package the complete Capstone submission archive according to Buoi8_de_bai_capstone.docx."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT / "dist" / "TrafficIntersect_EdgeAI_Submission.zip"
ARCHIVE_PREFIX = Path("TrafficIntersect-EdgeAI")
MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB limit per capstone rule

INCLUDE_DIRS = [
    "c_worker",
    "configs",
    "demo",
    "docs",
    "models",
    "notebooks",
    "scripts",
    "slides",
    "src",
    "web",
]
INCLUDE_ROOT_FILES = [
    ".gitignore",
    ".python-version",
    "LICENSE",
    "README.md",
    "README.en.md",
    "README.zh.md",
    "pyproject.toml",
    "requirements.txt",
]
SKIP_SUFFIXES = {".pyc", ".pyo", ".aux", ".log", ".nav", ".out", ".snm", ".toc"}
SECRET_PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9]{10,}"),
    re.compile(r"hf_[A-Za-z0-9]{15,}"),
    re.compile(r"v6sm[A-Za-z0-9]{10,}"),
    re.compile(r"api_token\s*=\s*['\"]?[A-Za-z0-9]{16,}"),
]


def _should_skip(path: Path) -> bool:
    if "__pycache__" in path.parts or ".ipynb_checkpoints" in path.parts:
        return True
    # Preserve training/AI-Hub logs inside models/
    if path.suffix in SKIP_SUFFIXES and not (path.suffix == ".log" and "models" in path.parts):
        return True
    return False


def main() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    candidates: list[Path] = []

    for rel in INCLUDE_ROOT_FILES:
        p = ROOT / rel
        if p.is_file():
            candidates.append(p)

    for d in INCLUDE_DIRS:
        dir_path = ROOT / d
        if not dir_path.is_dir():
            continue
        for p in sorted(dir_path.rglob("*")):
            if p.is_file() and not _should_skip(p):
                candidates.append(p)

    # Guard against >100 MB files or hardcoded tokens before archiving
    for p in candidates:
        size = p.stat().st_size
        if size >= MAX_FILE_BYTES:
            raise RuntimeError(f"File exceeds 100 MB capstone limit: {p} ({size / 1024 / 1024:.2f} MB)")
        if p.suffix.lower() in {".py", ".ipynb", ".md", ".yaml", ".yml", ".json", ".c", ".h", ".sh", ".js", ".html"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    raise RuntimeError(f"Potential secret/token detected in {p}")

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in candidates:
            zf.write(p, ARCHIVE_PREFIX / p.relative_to(ROOT))
        # Keep empty data directory placeholder with instructions
        zf.writestr(str(ARCHIVE_PREFIX / "data" / ".gitkeep"), "")

    zip_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"[OK] Packaged {len(candidates)} files -> {OUT_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
