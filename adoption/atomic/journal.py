"""Append-only, hash-chained JSONL journal of adoption OUTCOMES. It survives intent removal: it is the audit trail.

Entry: {seq, version_id, world_id, outcome, reason, actor, at, prev_hash, hash}. Modelled on
adoption/security/audit_log.py (same anchor + chain + fsync approach, kept local so the packages stay independent).

* Edit / delete / reorder of a line  -> `verify` reports hash_mismatch / seq_gap / prev_mismatch.
* Tail truncation (undetectable by a chain alone) -> the ``<journal>.head`` anchor records the last (seq, hash).
  An attacker who rewrites the journal AND the anchor consistently is not detected (ship the anchor off-box: later).
* A torn last line (crash mid-append, never acknowledged) is ignored on read, reported as ``torn_tail`` by `verify`,
  and dropped by the next `append`.
* Thread-safe in-process (one lock). Several processes appending to one file are NOT supported yet: they would fork
  the chain (later slice: an OS file lock around append, as fencing.py already does for leases).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adoption.errors import AdoptionError

GENESIS = "0" * 64
OUTCOMES = frozenset({"adopted", "quarantined", "abandoned", "cleared_stale", "recovery_error"})
_HEAD_RE = re.compile(rb"([0-9]{20}) ([0-9a-f]{64})\n")


class JournalError(AdoptionError):
    code = "journal_error"
    http_status = 500


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    entries: int
    issues: tuple[str, ...]
    torn_tail: bool = False


def _digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class Journal:
    def __init__(self, path: Path | str, *, clock: Callable[[], float] = time.time, fsync: bool = True) -> None:
        self.path = Path(path)
        self.head_path = self.path.with_name(self.path.name + ".head")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock, self._fsync = clock, fsync
        self._lock = threading.Lock()
        self._state: tuple[int, str] | None = None

    def _sync(self, f: Any) -> None:
        f.flush()
        if self._fsync:
            os.fsync(f.fileno())

    def _load_state(self) -> tuple[int, str]:
        data = self.path.read_bytes() if self.path.exists() else b""
        keep = data.rfind(b"\n") + 1
        if keep < len(data):                       # torn line: that append never returned, drop it
            with open(self.path, "r+b") as f:
                f.truncate(keep)
                self._sync(f)
        if keep == 0:
            return 0, GENESIS
        try:
            last = json.loads(data[:keep - 1].rsplit(b"\n", 1)[-1])
            return int(last["seq"]), str(last["hash"])
        except (ValueError, KeyError, TypeError):
            raise JournalError("journal tail is unreadable; run verify()") from None

    def append(self, version_id: str, world_id: str, outcome: str, reason: str, actor: str) -> dict[str, Any]:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}")
        with self._lock:
            seq, prev = self._state or self._load_state()
            entry: dict[str, Any] = {
                "seq": seq + 1, "version_id": version_id, "world_id": world_id, "outcome": outcome,
                "reason": reason, "actor": actor,
                "at": datetime.fromtimestamp(self._clock(), timezone.utc).isoformat(timespec="milliseconds"),
                "prev_hash": prev,
            }
            entry["hash"] = _digest(entry)
            line = (json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            try:
                with open(self.path, "ab") as f:
                    f.write(line)
                    self._sync(f)
            except BaseException:
                self._state = None                 # a partial line may exist: re-inspect before the next append
                raise
            self._state = (entry["seq"], entry["hash"])
            with open(self.head_path, "r+b" if self.head_path.exists() else "w+b") as f:
                f.write(f"{entry['seq']:020d} {entry['hash']}\n".encode("ascii"))
                self._sync(f)
            return entry

    def entries(self) -> list[dict[str, Any]]:
        """Complete, parseable lines in order (a torn last line is ignored; `verify` reports it)."""
        with self._lock:
            lines = self.path.read_bytes().split(b"\n")[:-1] if self.path.exists() else []
        out: list[dict[str, Any]] = []
        for raw in lines:
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if isinstance(e, dict):
                out.append(e)
        return out

    def verify(self) -> VerifyResult:
        with self._lock:
            issues: list[str] = []
            torn = False
            head: tuple[int, str] | None | str = None
            if self.head_path.exists():
                m = _HEAD_RE.fullmatch(self.head_path.read_bytes())
                head = (int(m.group(1)), m.group(2).decode()) if m else "corrupt"
                if head == "corrupt":
                    issues.append("head_corrupt")
            seq, prev, broken = 0, GENESIS, False
            if self.path.exists():
                with open(self.path, "rb") as f:
                    for n, raw in enumerate(f, 1):
                        if not raw.endswith(b"\n"):
                            torn = True
                            break
                        try:
                            e = json.loads(raw)
                            shaped = isinstance(e, dict) and isinstance(e.get("seq"), int) \
                                and isinstance(e.get("hash"), str)
                        except ValueError:
                            shaped = False
                        if not shaped:
                            issues.append(f"line {n}: unparsable")
                        elif e["seq"] != seq + 1:
                            issues.append(f"line {n}: seq_gap")
                        elif e.get("prev_hash") != prev:
                            issues.append(f"line {n}: prev_mismatch")
                        elif _digest(e) != e["hash"]:
                            issues.append(f"line {n}: hash_mismatch")
                        else:
                            seq, prev = e["seq"], e["hash"]
                            if isinstance(head, tuple) and seq == head[0] and head[1] != prev:
                                issues.append("anchor_hash_mismatch")
                            continue
                        broken = True
                        break
            if not broken:
                if head is None and seq > 0:
                    issues.append("head_missing")
                elif isinstance(head, tuple):
                    if head[0] > seq:
                        issues.append(f"truncated: journal ends at seq {seq}, anchor records seq {head[0]}")
                    elif seq - head[0] > 1:
                        issues.append(f"unanchored: {seq - head[0]} entries after the anchor")
            return VerifyResult(not issues, seq, tuple(issues), torn)
