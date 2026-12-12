"""Proposal persistence: the existing ``<root>/adoption-proposals/<adoption_id>.json`` layout, made safe.

Old files stay readable and new files stay readable by the current routes (records are plain dicts with the
legacy keys). Added: atomic writes (temp file + ``os.replace``), a compare-and-swap ``transition`` under a
per-proposal OS file lock (released by the OS if the process dies), and a world check on every read.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from adoption.errors import AdoptionError, NotFoundError, StaleProposalError
from worldgraph.contracts import ProposalStatus

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

log = logging.getLogger("reality.adoption.proposals")

_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_REQUIRED = ("adoption_id", "world_id", "parent_version_id", "change_set", "status", "created_at")
_RESERVED = frozenset({"adoption_id", "world_id", "status", "created_at", "parent_version_id"})
#: terminal states are immutable: only PROPOSED can move
_TRANSITIONS = {ProposalStatus.PROPOSED: frozenset({ProposalStatus.ADOPTED, ProposalStatus.REJECTED, ProposalStatus.STALE})}


class ProposalNotFoundError(NotFoundError):
    """No such proposal for this world (a proposal of another world is reported the same way)."""

    code = "proposal_not_found"


class ProposalStateError(StaleProposalError):
    """The proposal is not in the state the caller expected, or the move is not allowed."""

    code = "proposal_state_conflict"


class ProposalLockTimeout(AdoptionError):
    code = "proposal_locked"
    http_status = 503


class ProposalStore(Protocol):
    def create(self, record: dict[str, Any]) -> dict[str, Any]: ...
    def get(self, world_id: str, adoption_id: str) -> dict[str, Any]: ...
    def transition(
        self, world_id: str, adoption_id: str, expected_status: str, new_status: str, **fields: Any
    ) -> dict[str, Any]: ...
    def list_for_world(self, world_id: str, status: str | None = None) -> list[dict[str, Any]]: ...


def _status(v: Any) -> ProposalStatus:
    try:
        return ProposalStatus(v.value if isinstance(v, ProposalStatus) else v)
    except ValueError:
        raise ProposalStateError(f"unknown proposal status {v!r}") from None


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(40):  # Windows refuses to replace a file another thread is reading at that instant
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.025)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


@contextlib.contextmanager
def _file_lock(path: Path, timeout_s: float) -> Iterator[None]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                if sys.platform == "win32":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise ProposalLockTimeout(f"could not lock {path.name} within {timeout_s}s") from None
                time.sleep(0.005)
        try:
            yield
        finally:
            if sys.platform == "win32":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class FileProposalStore:
    """``root`` is the worldstore root; proposals live in ``root/adoption-proposals``."""

    def __init__(self, root: Path | str, *, lock_timeout_s: float = 10.0) -> None:
        self.dir = Path(root) / "adoption-proposals"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock_timeout_s = lock_timeout_s

    def _path(self, adoption_id: str) -> Path:
        if not isinstance(adoption_id, str) or not _ID.match(adoption_id):
            raise ProposalNotFoundError(f"Adoption proposal '{adoption_id}' not found")
        return self.dir / f"{adoption_id}.json"

    def _read(self, world_id: str, adoption_id: str) -> dict[str, Any]:
        path = self._path(adoption_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ProposalNotFoundError(f"Adoption proposal '{adoption_id}' not found") from None
        if data.get("world_id") != world_id:
            raise ProposalNotFoundError(f"Adoption proposal '{adoption_id}' not found")
        return data

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        missing = [k for k in _REQUIRED if k not in record]
        if missing:
            raise ValueError(f"proposal record is missing {missing}")
        _status(record["status"])
        path = self._path(record["adoption_id"])
        with _file_lock(path.with_suffix(".lock"), self.lock_timeout_s):
            if path.exists():
                raise ProposalStateError(f"Adoption proposal '{record['adoption_id']}' already exists")
            _atomic_write(path, record)
        return record

    def get(self, world_id: str, adoption_id: str) -> dict[str, Any]:
        return self._read(world_id, adoption_id)

    def transition(
        self, world_id: str, adoption_id: str, expected_status: str, new_status: str, **fields: Any
    ) -> dict[str, Any]:
        """Move PROPOSED -> ADOPTED/REJECTED/STALE iff the stored status is still ``expected_status``."""
        if _RESERVED & fields.keys():
            raise ValueError(f"cannot overwrite reserved fields {sorted(_RESERVED & fields.keys())}")
        expected, new = _status(expected_status), _status(new_status)
        path = self._path(adoption_id)
        with _file_lock(path.with_suffix(".lock"), self.lock_timeout_s):
            data = self._read(world_id, adoption_id)
            current = _status(data["status"])
            if current != expected:
                raise ProposalStateError(f"Adoption '{adoption_id}' is {current.value}, not {expected.value}")
            if new not in _TRANSITIONS.get(current, frozenset()):
                raise ProposalStateError(f"Adoption '{adoption_id}': {current.value} -> {new.value} is not allowed")
            data = {**data, **fields, "status": new.value}
            _atomic_write(path, data)
        return data

    def list_for_world(self, world_id: str, status: str | None = None) -> list[dict[str, Any]]:
        want = _status(status).value if status is not None else None
        out = []
        for p in self.dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("unreadable adoption proposal %s skipped", p.name)
                continue
            if data.get("world_id") == world_id and (want is None or data.get("status") == want):
                out.append(data)
        return sorted(out, key=lambda d: (str(d.get("created_at", "")), str(d.get("adoption_id", ""))))
