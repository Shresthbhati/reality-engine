"""Append-only, ordered, hash-chained feed of HEAD movements.

Guarantees: strictly monotonic gap-free ``seq`` (1, 2, 3, ...); each entry carries the previous entry's hash, so
``verify()`` detects an edited or removed entry anywhere before the tail. A reader keeps its own cursor (the last
seq it handled) and calls ``read(after_seq)``; re-reading after a crash returns the same entries again, i.e.
at-least-once, never skipping. Events carry ids only -- no tenant payloads.

Limits (deliberate): threads in ONE process are safe (a lock serialises append); cross-process writers are a later
slice (needs a file lock). Dropping the *tail* is only detectable against an externally kept ``head()``.
The in-memory index holds every entry; ``read`` is O(limit).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

VERSION_COMMITTED = "version_committed"
ADOPTION_COMMITTED = "adoption_committed"
REF_MOVED = "ref_moved"

GENESIS = "0" * 64


class FeedIntegrityError(Exception):
    pass


@dataclass(frozen=True)
class ChangeEvent:
    kind: str
    world_id: str
    version_id: str
    parent_version_id: str | None
    actor: str


@dataclass(frozen=True)
class FeedEntry:
    seq: int
    kind: str
    world_id: str
    version_id: str
    parent_version_id: str | None
    actor: str
    ts: str
    prev_hash: str
    hash: str

    def computed_hash(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ChangeFeed:
    """In-memory implementation; ``FileChangeFeed`` adds durability through ``_persist``."""

    def __init__(self, clock: Callable[[], datetime] = _utcnow) -> None:
        self._clock = clock
        self._entries: list[FeedEntry] = []
        self._lock = threading.Lock()

    def append(self, event: ChangeEvent) -> FeedEntry:
        for name in ("kind", "world_id", "version_id", "actor"):
            if not isinstance(getattr(event, name), str) or not getattr(event, name):
                raise ValueError(f"{name} must be a non-empty string")
        if event.parent_version_id is not None and not isinstance(event.parent_version_id, str):
            raise ValueError("parent_version_id must be a string or None")
        with self._lock:
            prev = self._entries[-1] if self._entries else None
            ts = self._clock().astimezone(timezone.utc).isoformat(timespec="microseconds")
            partial = FeedEntry(
                (prev.seq + 1) if prev else 1, event.kind, event.world_id, event.version_id,
                event.parent_version_id, event.actor, ts, prev.hash if prev else GENESIS, "")
            entry = FeedEntry(**{**asdict(partial), "hash": partial.computed_hash()})
            self._persist(entry)  # durable before visible: a reader never sees an entry a crash could lose
            self._entries.append(entry)
            return entry

    def read(self, after_seq: int = 0, limit: int = 100) -> list[FeedEntry]:
        """Entries with seq > after_seq in order. Entries are never rewritten, so seq is a stable index."""
        if after_seq < 0 or limit < 1:
            raise ValueError("after_seq must be >= 0 and limit >= 1")
        with self._lock:
            return self._entries[after_seq:after_seq + limit]

    def head(self) -> tuple[int, str]:
        """(seq, hash) of the newest entry -- keep it externally to also detect tail truncation."""
        with self._lock:
            return (self._entries[-1].seq, self._entries[-1].hash) if self._entries else (0, GENESIS)

    def verify(self) -> int:
        """Raise FeedIntegrityError on any edited, reordered or missing entry; else return the entry count."""
        with self._lock:
            entries = list(self._entries)
        prev_hash = GENESIS
        for i, e in enumerate(entries, start=1):
            if e.seq != i:
                raise FeedIntegrityError(f"gap or reorder: expected seq {i}, found {e.seq}")
            if e.prev_hash != prev_hash:
                raise FeedIntegrityError(f"seq {e.seq}: prev_hash does not match the previous entry")
            if e.hash != e.computed_hash():
                raise FeedIntegrityError(f"seq {e.seq}: entry content does not match its hash")
            prev_hash = e.hash
        return len(entries)

    def _persist(self, entry: FeedEntry) -> None:
        pass


class FileChangeFeed(ChangeFeed):
    """JSONL on disk: one entry per line, appended and fsynced as a whole line.

    A torn last line (a crash mid-write: bytes with no terminating newline) is ignored on load and overwritten by
    the next append. A malformed line anywhere else is corruption and raises FeedIntegrityError.
    """

    def __init__(self, path: str | Path, clock: Callable[[], datetime] = _utcnow) -> None:
        super().__init__(clock)
        self._path = Path(path)
        self._good = 0  # byte offset just past the last complete line
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.touch(exist_ok=True)
        data = self._path.read_bytes()
        complete = data[: data.rfind(b"\n") + 1]
        for lineno, line in enumerate(complete.splitlines(), start=1):
            try:
                self._entries.append(FeedEntry(**json.loads(line)))
            except (ValueError, TypeError) as exc:
                raise FeedIntegrityError(f"{self._path.name}: line {lineno} is not a feed entry") from exc
        self._good = len(complete)

    def _persist(self, entry: FeedEntry) -> None:
        line = json.dumps(asdict(entry), sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with open(self._path, "r+b") as f:
            f.seek(self._good)
            f.truncate()  # drops a torn tail left by a crash or a failed earlier write
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._good += len(line)
