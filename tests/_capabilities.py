"""Capability probes behind ``@pytest.mark.requires(...)``.

Contract (see ``docs/engineering/TEST_ENVIRONMENT_CONTRACT.md``):

* ``probe(name)`` -> ``(present, reason)``. ``reason`` says why a capability is
  missing, so a skip reads "requires: colmap (binary not found ...)" instead of
  a bare skip.
* ``unmet(declared)`` -> list of messages, one per missing capability.
* ``strict()`` -> ``RE_STRICT_REQUIREMENTS=1`` means a missing requirement is a
  failure, not a skip (native / GPU / physical-data lanes).

Supported capabilities:

* an importable module name (``torch``, ``pycolmap``, ``json``, ...)
* ``colmap``    â€” the native binary on ``PATH`` or at ``RE_COLMAP_BIN``
* ``cuda``      â€” torch reports a usable CUDA device, or ``nvidia-smi -L`` lists one
* ``dataset:<name>`` â€” ``datasets/<name>`` exists in this checkout
* ``hf_cache:<org/repo>`` â€” the model is already in the local Hugging Face cache

A probe never downloads, never installs, and never reports a capability it did
not observe.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

__all__ = ["probe", "unmet", "strict"]

_ROOT = Path(__file__).resolve().parents[1]


def strict() -> bool:
    """True when a missing requirement must fail the run instead of skipping."""
    return os.environ.get("RE_STRICT_REQUIREMENTS", "").strip().lower() in {"1", "true", "yes", "on"}


def _probe_module(name: str) -> tuple[bool, str]:
    try:
        if importlib.util.find_spec(name) is None:
            return False, f"module {name!r} is not importable"
    except (ImportError, ValueError) as exc:  # a broken parent package is still "missing"
        return False, f"module {name!r} is not importable ({exc})"
    return True, ""


def _probe_colmap() -> tuple[bool, str]:
    override = os.environ.get("RE_COLMAP_BIN", "").strip()
    if override:
        path = Path(override)
        if path.is_file():
            return True, ""
        return False, f"RE_COLMAP_BIN={override!r} does not exist"
    found = shutil.which("colmap")
    if found:
        return True, ""
    return False, "colmap binary not on PATH and RE_COLMAP_BIN is unset"


def _probe_cuda() -> tuple[bool, str]:
    try:
        import torch  # noqa: PLC0415 - optional, must not be imported at module level

        if torch.cuda.is_available():
            return True, ""
        return False, "torch is installed but reports no CUDA device"
    except Exception:  # torch missing or broken: fall through to the driver check
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            out = None
        if out is not None and out.returncode == 0 and "GPU" in out.stdout:
            return True, ""
    return False, "no CUDA device (torch absent and nvidia-smi lists no GPU)"


def _probe_dataset(name: str) -> tuple[bool, str]:
    path = _ROOT / "datasets" / name
    if path.is_dir():
        return True, ""
    return False, f"dataset {name!r} is not present at datasets/{name}"


def _probe_hf_cache(spec: str) -> tuple[bool, str]:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cached = root / ("models--" + spec.replace("/", "--"))
    if cached.is_dir() and any(cached.iterdir()):
        return True, ""
    return False, f"{spec!r} is not in the local Hugging Face cache ({cached})"


def probe(capability: str) -> tuple[bool, str]:
    """Return ``(present, reason)`` for one declared capability."""
    if capability == "colmap":
        return _probe_colmap()
    if capability == "cuda":
        return _probe_cuda()
    if capability.startswith("dataset:"):
        return _probe_dataset(capability.split(":", 1)[1])
    if capability.startswith("hf_cache:"):
        return _probe_hf_cache(capability.split(":", 1)[1])
    return _probe_module(capability)


def unmet(declared: tuple[str, ...] | list[str]) -> list[str]:
    """Messages for each declared capability that is not present."""
    messages: list[str] = []
    for capability in declared:
        present, reason = probe(capability)
        if present:
            continue
        messages.append(f"{capability} ({reason})" if reason else capability)
    return messages


if __name__ == "__main__":  # quick manual probe: python -m tests._capabilities colmap cuda
    for _cap in sys.argv[1:]:
        _ok, _why = probe(_cap)
        print(f"{_cap}: {'yes' if _ok else 'NO'} {_why}".rstrip())
