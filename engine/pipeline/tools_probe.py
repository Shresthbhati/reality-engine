"""Read-only machine tool probes for API layers.

apps.api must not import reconstruction backends; this pipeline-layer adapter
exposes exactly the facts a settings page needs. Never guesses, never runs
COLMAP, never reports a tool that is not present.
"""
from __future__ import annotations

import os

__all__ = ["colmap_snapshot", "video_snapshot", "set_colmap_path"]


def colmap_snapshot() -> dict:
    """COLMAP discovery + message for this machine (see reconstruction.backend.locate)."""
    from reconstruction.backend.locate import locate_colmap, not_found_message

    loc = locate_colmap()
    out = loc.to_dict()
    if loc.found:
        out["message"] = f"COLMAP found: {loc.path}"
    else:
        out["message"] = not_found_message()
    return out


def video_snapshot() -> dict:
    """Video decode support (OpenCV), honestly unavailable rather than fake."""
    try:
        import cv2
        version = getattr(cv2, "__version__", "") or ""
        return {"available": True, "backend": f"OpenCV {version}".strip()}
    except Exception as exc:  # noqa: BLE001 - a probe must report, not raise
        return {"available": False, "backend": "OpenCV not installed", "reason": type(exc).__name__}


def set_colmap_path(value: str) -> dict:
    """Persist (``value`` non-empty) or clear (``value`` empty) the local COLMAP
    setting, after validating a real executable. Raises ValueError if invalid."""
    from reconstruction.backend.locate import as_binary, write_settings

    if not value.strip():
        write_settings({"colmap_path": None})
    else:
        candidate = os.path.expandvars(os.path.expanduser(value.strip()))
        resolved = as_binary(candidate)
        if resolved is None:
            raise ValueError(f"no COLMAP executable at {value!r} (a file, or a folder containing it)")
        write_settings({"colmap_path": str(resolved)})
    return colmap_snapshot()
