"""Domain-agnostic YAML/JSON configuration loader ([AI - IMMEDIATE])."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML or JSON configuration file.

    Args:
        config_path: Path to a .yaml, .yml, or .json config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    suffix = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8")

    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load .yaml/.yml configs. "
                "Install it with `pip install pyyaml` or use a .json config."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported config format '{suffix}'. Use .yaml, .yml, or .json.")

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping/dict, got {type(data).__name__}.")

    return data
