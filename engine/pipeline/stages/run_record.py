"""Run record: enough to say exactly what produced a result (RE-MLOPS-000001).

Per job: code commit, interpreter, seeds, every stage's status / inputs hash / output artifact hashes, the lineage graph,
and the sha256 of every model checkpoint that was ON DISK when the job ran. "Available", not "used": the registry
does not yet record which model each stage loaded, and this says so rather than implying it.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from engine.pipeline.stages.base import RunManifest

_HASH_CACHE: dict[str, str] = {}   # "path|mtime_ns|size" -> sha256; weights do not change between jobs


def _hash_cache_file() -> Path:
    """Kept on disk: hashing every checkpoint is gigabytes of reading, and each new process paid it on its first job."""
    return Path(os.environ.get("REALITY_HASH_CACHE") or Path.home() / ".reality_engine" / "sha256_cache.json")


def _saved_hashes() -> dict[str, str]:
    try:
        data = json.loads(_hash_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def git_commit(repo: Path | None = None) -> str | None:
    """HEAD of the code that ran, or None when git or the checkout is not there (an installed package)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo or Path(__file__).resolve().parents[3]),
                             capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path: Path) -> str:
    st = path.stat()
    key = f"{path}|{st.st_mtime_ns}|{st.st_size}"
    if key not in _HASH_CACHE:
        _HASH_CACHE.update(_saved_hashes())
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASH_CACHE[key] = h.hexdigest()
        try:  # best effort: an unwritable home only costs the next process a re-hash
            target = _hash_cache_file()
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({**_saved_hashes(), key: _HASH_CACHE[key]}), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            pass
    return _HASH_CACHE[key]


def models_available(specs: Mapping[str, object] | None = None, hasher: Callable[[Path], str] = file_sha256) -> list[dict]:
    """Active registered models whose checkpoint file exists, with the sha256 of the bytes on disk and, where the registry
    declares one, whether it matches."""
    if specs is None:
        from perception.model_registry import all_specs
        specs = all_specs()
    out = []
    for name in sorted(specs):
        s = specs[name]
        ck = getattr(s, "checkpoint", None)
        if getattr(s, "status", "active") != "active" or ck is None or not Path(ck).is_file():
            continue
        sha = hasher(Path(ck))
        rec = {"name": name, "checkpoint": str(ck), "sha256": sha}
        if getattr(s, "sha256", None):
            rec["declared_sha256_matches"] = sha == s.sha256.lower()
        out.append(rec)
    return out


_COLMAP_CACHE: dict[str, str] = {}


def colmap_info(binary: str = "colmap") -> dict:
    """Version string of the COLMAP binary on PATH and the seed the backend uses for its first mapper attempt.
    Later attempts (seeds 1, 2) only run when registration is weak; which one ran is in the job's attempts."""
    if binary not in _COLMAP_CACHE:
        version = "COLMAP (not found)"
        try:
            res = subprocess.run([binary, "version"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0 and res.stdout.strip():
                version = res.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
        _COLMAP_CACHE[binary] = version
    from reconstruction.backend.colmap_backend import COLMAP_SEED
    return {"version": _COLMAP_CACHE[binary], "seed": COLMAP_SEED}


def _stage_record(r) -> dict:
    """One stage as it actually ran: status and hashes, plus the timing, warnings, error and metrics the StageResult
    carries. Dropping those left a run record that could not answer "how long did this take and why did it degrade".
    Fields the runner did not record stay absent rather than being invented as zero."""
    rec: dict = {"name": r.name, "status": r.status, "inputs_hash": r.inputs_hash, "outputs": dict(r.outputs)}
    started, ended = getattr(r, "started_at", None), getattr(r, "ended_at", None)
    if started is not None and ended is not None:
        rec["duration_s"] = round((ended - started).total_seconds(), 2)
    if getattr(r, "warnings", None):
        rec["warnings"] = list(r.warnings)
    if getattr(r, "error", None):
        rec["error"] = r.error
    if getattr(r, "metrics", None):
        rec["metrics"] = dict(r.metrics)
    if getattr(r, "peak_rss_mb", None) is not None:
        rec["peak_rss_mb"] = r.peak_rss_mb
    return rec


def build_run_record(manifest: RunManifest, *, seeds: Mapping[str, int] | None = None, commit: str | None = None,
                     models: list[dict] | None = None, colmap: dict | None = None) -> dict:
    return {
        "code_commit": commit if commit is not None else git_commit(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "seeds": dict(seeds or {}),
        "colmap": colmap if colmap is not None else colmap_info(),
        "pipeline_profile": manifest.pipeline_profile, "pipeline_version": manifest.pipeline_version,
        "stages": [_stage_record(r) for r in manifest.stages],
        "lineage": manifest.lineage.to_dict(),
        "models_available": models if models is not None else models_available(),
    }
