"""Project path helpers and YAML config loading (PulseOps)."""
from __future__ import annotations

from pathlib import Path

import yaml

# src/utils/config.py -> parents[2] == project root (D:\pulseOps)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def project_path(*parts: str) -> Path:
    """Resolve a path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)


def load_config(name: str = "data") -> dict:
    """Load a YAML config file from configs/<name>.yaml."""
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
