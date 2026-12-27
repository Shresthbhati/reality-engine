"""Runtime integration for LightGlue DISK."""

from pathlib import Path
from typing import Optional

from reconstruction.matching.lightglue import LightGlueMatcher


def build_runtime(
    paths: Optional[dict] = None,
    max_side: int = 960,
    ransac_px: float = 1.0,
    device: Optional[str] = None,
) -> LightGlueMatcher:
    resolved_paths = {str(k): Path(v) for k, v in (paths or {}).items()}
    return LightGlueMatcher(
        paths=resolved_paths, max_side=max_side, ransac_px=ransac_px, device=device, features="disk"
    )
