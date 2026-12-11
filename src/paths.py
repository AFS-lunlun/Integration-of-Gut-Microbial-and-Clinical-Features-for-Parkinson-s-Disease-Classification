"""Repository-relative paths only (no machine-specific absolute paths)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
DEMO_DATA_DIR = DATA_DIR / "demo"
OUTPUT_DIR = REPO_ROOT / "outputs"


def ensure_output_dir(name: str | None = None) -> Path:
    """Return (and create) an outputs subdirectory."""
    out = OUTPUT_DIR if name is None else OUTPUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    return out
