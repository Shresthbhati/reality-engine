"""Durable adoption intents: who is adopting a version, how far it got, and until when it may keep going.

``<dir>/<version_id>.json`` is the file `apps/api/worldstore_service.begin_adoption` writes today:
``{world_id, version_id, parent, created_at}``. This module reads that LEGACY form unchanged (owner/lease unknown,
stage INTENT, ``legacy=True``) and writes an EXTENDED form that only ADDS keys, so the legacy reader (json.loads then
those four keys) keeps working. A malformed file is reported (`IntentCorruptError`), never ignored or deleted.

Concurrency: stage transitions are compare-and-swap under a per-intent lock, in-process only. Cross-process CAS
(one OS lock per intent) is a later slice; today exactly one process owns an intent (the one named in ``owner``).
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

from adoption.errors import AdoptionError, NotFoundError

SCHEMA_VERSION = 2
_VID_RE = re.compile(r"v-[A-Za-z0-9_-]{1,64}")
_PROCESS_START = str(time.time_ns())


class Stage(str, Enum):
    INTENT = "INTENT"
    STORED = "STORED"
    VERIFIED = "VERIFIED"
    HEAD_MOVED = "HEAD_MOVED"
    MIRRORED = "MIRRORED"
    FINISHED = "FINISHED"      # terminal, never persisted: the intent is removed
    ABANDONED = "ABANDONED"    # terminal, never persisted: the intent is removed


PERSISTED = (Stage.INTENT, Stage.STORED, Stage.VERIFIED, Stage.HEAD_MOVED, Stage.MIRRORED)


class IntentCorruptError(AdoptionError):
    code = "intent_corrupt"
    http_status = 500

    def __init__(self, message: str = "", version_id: str = "-") -> None:
        super().__init__(message)
        self.version_id = version_id


class IntentExistsError(AdoptionError):
    code = "intent_exists"
    http_status = 409


class StageConflictError(AdoptionError):
    """The intent is no longer at the stage the caller expected (another writer advanced it)."""

    code = "stage_conflict"
    http_status = 409


@dataclass(frozen=True)
class Owner:
    host: str
    pid: int
    process_start_token: str
    instance_id: str

    @property
    def key(self) -> str:
        return f"{self.host}:{self.pid}:{self.process_start_token}:{self.instance_id}"

    @classmethod
    def current(cls, instance_id: str = "main") -> Owner:
        return cls(socket.gethostname(), os.getpid(), _PROCESS_START, instance_id)


@dataclass(frozen=True)
class Lease:
    token: int
    expires_at: float


@dataclass(frozen=True)
class IntentRecord:
    version_id: str
    world_id: str
    parent: str | None
    created_at: str
    owner: Owner | None = None
    lease: Lease | None = None
    stage: Stage = Stage.INTENT
    schema_version: int = SCHEMA_VERSION
    legacy: bool = False

    def to_json(self) -> str:
        return json.dumps({
            "world_id": self.world_id, "version_id": self.version_id, "parent": self.parent,
            "created_at": self.created_at,
            "schema_version": SCHEMA_VERSION, "stage": self.stage.value,
            "owner": None if self.owner is None else vars(self.owner),
            "lease": None if self.lease is None else vars(self.lease),
        }, sort_keys=True)

    @classmethod
    def from_json(cls, text: str, *, stem: str) -> IntentRecord:
        try:
            d: Any = json.loads(text)
            if not isinstance(d, dict):
                raise TypeError("not an object")
            vid, wid, parent, created = d["version_id"], d["world_id"], d["parent"], d["created_at"]
            if not (isinstance(vid, str) and isinstance(wid, str) and isinstance(created, str)
                    and (parent is None or isinstance(parent, str))):
                raise TypeError("wrong field types")
            if vid != stem or not _VID_RE.fullmatch(vid):
                raise ValueError(f"version_id {vid!r} does not match file name {stem!r}")
            legacy = "schema_version" not in d
            stage = Stage(d.get("stage", "INTENT"))
            if stage not in PERSISTED:
                raise ValueError(f"stage {stage.value} is not a persisted stage")
            o, le = d.get("owner"), d.get("lease")
            return cls(vid, wid, parent, created,
                       Owner(str(o["host"]), int(o["pid"]), str(o["process_start_token"]), str(o["instance_id"]))
                       if o else None,
                       Lease(int(le["token"]), float(le["expires_at"])) if le else None,
                       stage, int(d.get("schema_version", 1)), legacy)
        except (ValueError, KeyError, TypeError) as exc:
            raise IntentCorruptError(f"intent {stem}: {type(exc).__name__}: {exc}", stem) from None


def atomic_write_text(path: Path, text: str, *, fsync: bool = True) -> None:
    """Temp file + fsync + os.replace; Windows' transient PermissionError (indexer/AV holding the target) is retried."""
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


class IntentStore:
    def __init__(self, directory: Path | str, *, fsync: bool = True) -> None:
        self.dir = Path(directory)
        self._fsync = fsync
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _path(self, version_id: str) -> Path:
        if not _VID_RE.fullmatch(version_id):
            raise ValueError(f"invalid version id {version_id!r}")
        return self.dir / f"{version_id}.json"

    def _lock(self, version_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(version_id, threading.Lock())

    def create(self, record: IntentRecord) -> None:
        path = self._path(record.version_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        with self._lock(record.version_id):
            if path.exists():
                raise IntentExistsError(f"intent {record.version_id} already exists")
            atomic_write_text(path, record.to_json(), fsync=self._fsync)

    def read(self, version_id: str) -> IntentRecord:
        path = self._path(version_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise NotFoundError(f"no intent for {version_id}") from None
        except (OSError, UnicodeDecodeError) as exc:
            raise IntentCorruptError(f"intent {version_id}: {type(exc).__name__}: {exc}", version_id) from None
        return IntentRecord.from_json(text, stem=version_id)

    def scan(self) -> tuple[list[IntentRecord], list[IntentCorruptError]]:
        """Every intent file: (parsed records, errors for the malformed ones). Nothing is deleted."""
        records: list[IntentRecord] = []
        errors: list[IntentCorruptError] = []
        for path in sorted(self.dir.glob("v-*.json")) if self.dir.is_dir() else []:
            try:
                records.append(self.read(path.stem))
            except IntentCorruptError as exc:
                errors.append(exc)
            except NotFoundError:           # removed between glob and read: it is gone, not corrupt
                pass
        return records, errors

    def record_stage(self, version_id: str, stage: Stage, *, expect_prior_stage: Stage) -> IntentRecord:
        """Compare-and-swap: move to `stage` only if the intent is still at `expect_prior_stage`."""
        if stage not in PERSISTED:
            raise ValueError(f"{stage.value} is terminal; remove the intent instead")
        with self._lock(version_id):
            current = self.read(version_id)
            if current.stage is not expect_prior_stage:
                raise StageConflictError(
                    f"intent {version_id} is at {current.stage.value}, expected {expect_prior_stage.value}")
            new = replace(current, stage=stage, legacy=False, schema_version=SCHEMA_VERSION)
            atomic_write_text(self._path(version_id), new.to_json(), fsync=self._fsync)
            return new

    def remove(self, version_id: str) -> None:
        with self._lock(version_id):
            self._path(version_id).unlink(missing_ok=True)
