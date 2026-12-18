"""Content-addressed, tamper-evident persistence of ``MeasuredRegistration`` records.

Record id = sha256 of the canonical JSON bytes (sorted keys, no whitespace, floats rounded to 9 dp, no volatile
fields such as timestamps) of the record body. Identical measurements therefore always land on the same id and
writing them again is a no-op. Reads recompute the hash; any mismatch raises ``EvidenceTamperedError``.

Layout: ``<root>/<world_id>/<source_version_id>/<target_version_id>/<record_id>.json`` plus a ``LATEST`` pointer
(the id most recently put for the pair). Writes go to a temp file then ``os.replace`` (atomic), so a reader sees
either the whole record or none; a crash leaves only an ignored ``.tmp-*`` file.

Tenancy: deliberately NOT enforced here. ``world_id`` is the only scope key; the API layer must authorise the
caller for the world before calling the store (later slice).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from adoption.registration.errors import EvidenceStoreError, EvidenceTamperedError
from adoption.registration.evidence import MeasuredRegistration

_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ID = re.compile(r"^[0-9a-f]{64}$")
RECORD_SCHEMA = "registration-evidence-record-v1"


@dataclass(frozen=True)
class StoredRecord:
    record_id: str
    world_id: str
    source_version_id: str
    target_version_id: str
    measurement: dict[str, Any]


class RegistrationEvidenceStore(Protocol):
    def put(self, world_id: str, measurement: MeasuredRegistration) -> StoredRecord: ...
    def get(self, world_id: str, source_version_id: str, target_version_id: str, record_id: str) -> StoredRecord | None: ...
    def latest_for_pair(self, world_id: str, source_version_id: str, target_version_id: str) -> StoredRecord | None: ...


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _check_key(*keys: str) -> None:
    for k in keys:
        if not isinstance(k, str) or not _KEY.match(k):
            raise EvidenceStoreError(f"invalid store key {k!r}")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        if tmp:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise EvidenceStoreError(f"could not write {path.name}: {exc}") from exc


class FileRegistrationEvidenceStore:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def _dir(self, world_id: str, source_version_id: str, target_version_id: str) -> Path:
        _check_key(world_id, source_version_id, target_version_id)
        return self._root / world_id / source_version_id / target_version_id

    def put(self, world_id: str, measurement: MeasuredRegistration) -> StoredRecord:
        src, tgt = measurement.source.world_version_id, measurement.target.world_version_id
        d = self._dir(world_id, src, tgt)
        body = {"schema": RECORD_SCHEMA, "world_id": world_id, "source_version_id": src, "target_version_id": tgt,
                "measurement": measurement.to_dict()}
        record_id = hashlib.sha256(canonical_bytes(body)).hexdigest()
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EvidenceStoreError(f"could not create {d}: {exc}") from exc
        path = d / f"{record_id}.json"
        if path.exists():
            self._read(path, world_id, src, tgt)  # idempotent re-put; still refuses a tampered existing file
        else:
            _atomic_write(path, canonical_bytes({"record_id": record_id, "record": body}))
        _atomic_write(d / "LATEST", record_id.encode("ascii"))
        return StoredRecord(record_id, world_id, src, tgt, body["measurement"])

    def get(self, world_id: str, source_version_id: str, target_version_id: str, record_id: str) -> StoredRecord | None:
        d = self._dir(world_id, source_version_id, target_version_id)
        if not _ID.match(record_id):
            raise EvidenceStoreError(f"invalid record id {record_id!r}")
        path = d / f"{record_id}.json"
        return self._read(path, world_id, source_version_id, target_version_id) if path.exists() else None

    def latest_for_pair(self, world_id: str, source_version_id: str, target_version_id: str) -> StoredRecord | None:
        pointer = self._dir(world_id, source_version_id, target_version_id) / "LATEST"
        if not pointer.exists():
            return None
        record_id = pointer.read_text(encoding="ascii").strip()
        record = self.get(world_id, source_version_id, target_version_id, record_id)
        if record is None:
            raise EvidenceTamperedError(f"LATEST points at missing record {record_id}")
        return record

    @staticmethod
    def _read(path: Path, world_id: str, src: str, tgt: str) -> StoredRecord:
        try:
            env = json.loads(path.read_bytes())
            record_id, body = env["record_id"], env["record"]
            actual = hashlib.sha256(canonical_bytes(body)).hexdigest()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EvidenceTamperedError(f"{path.name} is unreadable or malformed: {exc}") from exc
        if actual != record_id or actual != path.stem:
            raise EvidenceTamperedError(f"{path.name}: content hash {actual} does not match its record id")
        if (body.get("world_id"), body.get("source_version_id"), body.get("target_version_id")) != (world_id, src, tgt):
            raise EvidenceTamperedError(f"{path.name}: record names a different world/version pair")
        return StoredRecord(record_id, world_id, src, tgt, body["measurement"])
