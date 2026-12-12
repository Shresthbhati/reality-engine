"""Append-only, hash-chained JSONL audit log for adoption actions.

Each line is one entry: who (tenant/user ids), action, resource ids, outcome, reason code, request id, UTC
timestamp, ``seq``, ``prev`` (hash of the previous entry) and ``hash`` (sha256 over the entry minus ``hash``).
Only ids and reason codes are logged, never payload bodies; every field is sanitised to ``[A-Za-z0-9_.:@-]``.

Tamper evidence (``verify``): edited line (hash_mismatch), deleted/reordered line (seq_gap / prev_mismatch),
torn last line (torn_tail, reported, never silently accepted), and tail truncation, which a chain alone cannot
show: a fixed-width ``<log>.head`` anchor records the last (seq, hash) after each append. An attacker who rewrites
the log AND its anchor consistently is not detected; shipping the anchor to external storage is a later slice.

Crash safety: each append is one whole-line write + flush + fsync, then the anchor is rewritten in place (fixed
86 bytes) + fsync. A crash between the two leaves the log one entry ahead of the anchor, which ``verify`` accepts
(reported as ``unanchored``); a crash mid-line leaves a torn tail: appends then refuse until ``repair_torn_tail``.

Concurrency: thread-safe in-process (one lock). Multiple processes appending to one file are NOT supported (later
slice: file lock or one writer service); this log would then fork its chain.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adoption.errors import AdoptionError
from adoption.security.authz import Action, AdoptionPrincipal, AdoptionResource, Denied, authorize

GENESIS = "0" * 64
OUTCOMES = frozenset({"allowed", "denied", "failed", "succeeded"})
_HEAD_RE = re.compile(rb"([0-9]{20}) ([0-9a-f]{64})\n")
_BAD_CHARS = re.compile(r"[^A-Za-z0-9_.:@-]")
_TAIL_BYTES = 64 * 1024


class AuditLogError(AdoptionError):
    code = "audit_log_error"
    http_status = 500


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    entries: int
    issues: tuple[str, ...]


def _clean(v: Any) -> str:
    s = v if isinstance(v, str) else ("-" if v is None else "?")
    return _BAD_CHARS.sub("?", s[:128]) or "-"


def _digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AuditLog:
    def __init__(self, path: Path | str, *, clock: Callable[[], datetime] = _now, fsync: bool = True) -> None:
        self.path = Path(path)
        self.head_path = self.path.with_name(self.path.name + ".head")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock, self._fsync = clock, fsync
        self._lock = threading.Lock()
        self._state: tuple[int, str] | None = None  # (last seq, last hash); None = reload from disk

    # -- internals (lock held) ------------------------------------------------------------------------------
    def _sync(self, f: Any) -> None:
        f.flush()
        if self._fsync:
            os.fsync(f.fileno())

    def _load_state(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        with open(self.path, "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - _TAIL_BYTES))
            chunk = f.read()
        if not chunk.endswith(b"\n"):
            raise AuditLogError("audit log has a torn last line; run repair_torn_tail() before appending")
        try:
            last = json.loads(chunk[:-1].rsplit(b"\n", 1)[-1])
            return int(last["seq"]), str(last["hash"])
        except (ValueError, KeyError, TypeError):
            raise AuditLogError("audit log tail is unreadable; run verify()") from None

    def _write_head(self, seq: int, digest: str) -> None:
        with open(self.head_path, "r+b" if self.head_path.exists() else "w+b") as f:
            f.write(f"{seq:020d} {digest}\n".encode("ascii"))
            self._sync(f)

    def _read_head(self) -> tuple[int, str] | None | str:
        if not self.head_path.exists():
            return None
        m = _HEAD_RE.fullmatch(self.head_path.read_bytes())
        return (int(m.group(1)), m.group(2).decode()) if m else "corrupt"

    # -- public API -----------------------------------------------------------------------------------------
    def append(
        self,
        principal: AdoptionPrincipal | None,
        action: Action | str,
        outcome: str,
        reason: str,
        *,
        world_id: str | None = None,
        adoption_id: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}")
        with self._lock:
            seq, prev = self._state or self._load_state()
            entry: dict[str, Any] = {
                "seq": seq + 1,
                "ts": self._clock().astimezone(timezone.utc).isoformat(timespec="milliseconds"),
                "tenant_id": _clean(getattr(principal, "tenant_id", None)),
                "user_id": _clean(getattr(principal, "user_id", None)),
                "action": _clean(action.value if isinstance(action, Action) else action),
                "world_id": _clean(world_id),
                "adoption_id": _clean(adoption_id),
                "outcome": outcome,
                "reason": _clean(reason),
                "request_id": _clean(request_id),
                "prev": prev,
            }
            entry["hash"] = _digest(entry)
            line = (json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            try:
                with open(self.path, "ab") as f:
                    f.write(line)
                    self._sync(f)
            except BaseException:
                self._state = None  # a partial line may exist: re-inspect the tail before the next append
                raise
            self._state = (entry["seq"], entry["hash"])
            self._write_head(entry["seq"], entry["hash"])
            return entry

    def verify(self) -> VerifyResult:
        """Check the whole file (all tenants): chain, sequence, hashes, torn tail and the truncation anchor."""
        with self._lock:
            return self._verify()

    def _verify(self) -> VerifyResult:
        issues: list[str] = []
        head = self._read_head()
        if head == "corrupt":
            issues.append("head_corrupt")
        seq, prev = 0, GENESIS
        broken = False
        if self.path.exists():
            with open(self.path, "rb") as f:
                for n, raw in enumerate(f, 1):
                    if not raw.endswith(b"\n"):
                        issues.append(f"line {n}: torn_tail")
                        break
                    try:
                        e = json.loads(raw)
                        ok_shape = isinstance(e, dict) and isinstance(e.get("seq"), int) and isinstance(e.get("hash"), str)
                    except ValueError:
                        ok_shape = False
                    if not ok_shape:
                        issues.append(f"line {n}: unparsable")
                    elif e["seq"] != seq + 1:
                        issues.append(f"line {n}: seq_gap")
                    elif e.get("prev") != prev:
                        issues.append(f"line {n}: prev_mismatch")
                    elif _digest(e) != e["hash"]:
                        issues.append(f"line {n}: hash_mismatch")
                    else:
                        seq, prev = e["seq"], e["hash"]
                        if isinstance(head, tuple) and seq == head[0]:
                            if head[1] != prev:
                                issues.append("anchor_hash_mismatch")
                        continue
                    broken = True
                    break
        if not broken:
            if head is None and seq > 0:
                issues.append("head_missing")
            elif isinstance(head, tuple):
                if head[0] > seq:
                    issues.append(f"truncated: log ends at seq {seq}, anchor records seq {head[0]}")
                elif seq - head[0] > 1:
                    issues.append(f"unanchored: {seq - head[0]} entries after the anchor")
        return VerifyResult(not issues, seq, tuple(issues))

    def repair_torn_tail(self) -> int:
        """Drop an incomplete last line (explicit operator action). Returns the number of bytes removed."""
        with self._lock:
            data = self.path.read_bytes() if self.path.exists() else b""
            keep = data.rfind(b"\n") + 1
            if keep < len(data):
                with open(self.path, "r+b") as f:
                    f.truncate(keep)
                    self._sync(f)
            self._state = None
            return len(data) - keep

    def read(
        self,
        principal: AdoptionPrincipal,
        *,
        world_id: str | None = None,
        adoption_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Entries visible to ``principal``: its own tenant's, or all for a system admin. Requires EXPORT_AUDIT."""
        d = authorize(principal, Action.EXPORT_AUDIT, AdoptionResource("audit", getattr(principal, "tenant_id", None)))
        if not d.allowed:
            raise Denied(d)
        out: list[dict[str, Any]] = []
        with self._lock:
            lines = self.path.read_bytes().split(b"\n") if self.path.exists() else []
        for raw in lines:
            try:
                e = json.loads(raw)
            except ValueError:
                continue  # blank or torn lines are reported by verify(), not served
            if not isinstance(e, dict) or not (principal.is_system_admin or e.get("tenant_id") == principal.tenant_id):
                continue
            if (world_id is None or e.get("world_id") == world_id) and (adoption_id is None or e.get("adoption_id") == adoption_id):
                out.append(e)
        return out if limit is None else out[-limit:]
