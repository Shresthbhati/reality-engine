"""The file name COLMAP sees for a photograph: ``<content hash>~<evidence id><suffix>`` (B12).

COLMAP reads images in filename order and evidence ids are random per upload, so the content hash leads:
the same photos get the same order. The id stays in the name, so a model or database is readable without a
side table. Read it back with these helpers, never with ``Path(name).stem``. Names without the prefix
(reference datasets, sessions committed earlier) come back unchanged.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from evidence.image_check import file_sha256

_PREFIX = re.compile(r"(^|/)[0-9a-f]{16}~")


def content_name(evidence_id: str, source: Path) -> str:
    source = Path(source)
    digest = file_sha256(source) if source.is_file() else hashlib.sha256(evidence_id.encode()).hexdigest()
    return f"{digest[:16]}~{evidence_id}{source.suffix or '.jpg'}"


def plain_name(name: str) -> str:
    """``name`` without the content prefix (a ``size_WxH/`` folder stays)."""
    return _PREFIX.sub(r"\1", name)


def evidence_id_of(name: str) -> str:
    return Path(plain_name(name)).stem
