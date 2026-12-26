"""Checkpoint verification: checks hashes, file size and integrity."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class CheckpointResult:
    path: str
    ok: bool
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    error: Optional[str] = None


class CheckpointVerifier:
    def verify(self, path: str, expected_sha256: Optional[str] = None,
               expected_size: Optional[int] = None) -> CheckpointResult:
        if not os.path.exists(path):
            return CheckpointResult(path=path, ok=False, error="checkpoint not found")
        try:
            h = hashlib.sha256()
            size = 0
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
                    size += len(chunk)
            actual = h.hexdigest()
            if expected_sha256 is not None and actual != expected_sha256:
                return CheckpointResult(path=path, ok=False, sha256=actual, size_bytes=size,
                                        error="sha256 mismatch")
            if expected_size is not None and size != expected_size:
                return CheckpointResult(path=path, ok=False, sha256=actual, size_bytes=size,
                                        error="size mismatch")
            return CheckpointResult(path=path, ok=True, sha256=actual, size_bytes=size)
        except Exception as exc:  # noqa: BLE001
            return CheckpointResult(path=path, ok=False, error=str(exc))

    def verify_many(self, paths: Dict[str, Optional[str]],
                    expected_sizes: Optional[Dict[str, int]] = None) -> Dict[str, CheckpointResult]:
        results: Dict[str, CheckpointResult] = {}
        for path, expected in paths.items():
            size = None if expected_sizes is None else expected_sizes.get(path)
            results[path] = self.verify(path, expected_sha256=expected, expected_size=size)
        return results
