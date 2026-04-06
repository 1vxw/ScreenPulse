from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def get_project_root() -> Path:
    """Return the repository root by walking up for pyproject/requirements."""
    start = Path(__file__).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "pyproject.toml").exists() or (candidate / "requirements.txt").exists():
            return candidate
    
    for parent in start.parents:
        if parent.name == "src":
            return parent.parent
    return start.parent
