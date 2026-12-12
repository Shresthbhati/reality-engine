"""Tenant-scoped storage addressing for adoption proposals.

Layout: ``<root>/adoption-proposals/<tenant>/<world>/<adoption_id>.json``. Every path component is a strict
ASCII allow-list (no separators, dots, ``%``, NUL, drive letters, unicode look-alikes, reserved Windows device
names, trailing dots/spaces) and must be LOWERCASE: Windows/macOS filesystems fold case, so ``Acme`` and
``acme`` would otherwise be the same directory (cross-tenant exposure). The final path is also resolved and
must stay inside ``root`` (catches symlinks/junctions planted inside the tree).

ponytail: containment is checked at path-build time; a link swapped in between check and open (TOCTOU) needs
O_NOFOLLOW/dir-fd opens, which a later slice can add where the store opens files.

Legacy unscoped files (``<root>/adoption-proposals/<id>.json``) are readable only through ``read_legacy``,
which proves the recorded world belongs to the caller's tenant via a caller-provided lookup.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adoption.errors import AdoptionError
from adoption.security.authz import Action, AdoptionPrincipal, AdoptionResource, authorize

SUBDIR = "adoption-proposals"
MAX_COMPONENT_LEN = 64
MAX_LEGACY_BYTES = 32 * 1024 * 1024
_COMPONENT = re.compile(r"[a-z0-9][a-z0-9_-]*")
_ADOPTION_ID = re.compile(r"adp_[0-9a-f]{12,32}")
_RESERVED = frozenset({"con", "prn", "aux", "nul", "conin", "conout", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))})


class ScopeError(AdoptionError):
    """An identifier or path failed validation. Reported as 404: a malformed id cannot name anything."""

    code = "invalid_scope"
    http_status = 404


def _component(value: Any, kind: str) -> str:
    # fullmatch (not ``$``) so a trailing newline cannot slip through; no re.IGNORECASE (it widens to unicode).
    if (
        not isinstance(value, str)
        or len(value) > MAX_COMPONENT_LEN
        or _COMPONENT.fullmatch(value) is None
        or value in _RESERVED  # no dots are allowed, so only the exact device name can be reserved
    ):
        raise ScopeError(f"invalid {kind}")
    return value


def validate_tenant_id(v: Any) -> str:
    return _component(v, "tenant id")


def validate_world_id(v: Any) -> str:
    return _component(v, "world id")


def validate_adoption_id(v: Any) -> str:
    if not isinstance(v, str) or _ADOPTION_ID.fullmatch(v) is None:
        raise ScopeError("invalid adoption id")
    return v


def is_valid_adoption_id(v: Any) -> bool:
    return isinstance(v, str) and _ADOPTION_ID.fullmatch(v) is not None


def new_adoption_id() -> str:
    """``adp_`` + 32 lowercase hex chars (128 bits from ``secrets``). Legacy ids were ``adp_`` + 12 hex (48 bits).
    Lowercase hex rather than token_urlsafe so ids are safe on case-folding filesystems."""
    return "adp_" + secrets.token_hex(16)


def _inside(root: Path, path: Path) -> Path:
    resolved_root = root.resolve()
    resolved = path.resolve()  # follows symlinks and junctions
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ScopeError("path escapes storage root")
    return path


def proposal_path(root: Path | str, tenant_id: str, world_id: str, adoption_id: str) -> Path:
    base = Path(root) / SUBDIR
    p = base / validate_tenant_id(tenant_id) / validate_world_id(world_id) / f"{validate_adoption_id(adoption_id)}.json"
    return _inside(Path(root), p)


def legacy_proposal_path(root: Path | str, adoption_id: str) -> Path:
    return _inside(Path(root), Path(root) / SUBDIR / f"{validate_adoption_id(adoption_id)}.json")


@dataclass(frozen=True)
class LegacyScope:
    readable: bool
    reason: str  # internal code; callers answer not_found for every unreadable case
    world_id: str | None = None
    path: Path | None = None
    record: dict[str, Any] | None = None  # only populated when readable


def read_legacy(
    root: Path | str,
    adoption_id: str,
    principal: AdoptionPrincipal,
    world_tenant: Callable[[str], str | None],
    *,
    world_id: str | None = None,
) -> LegacyScope:
    """Read an unscoped legacy proposal only if its recorded world belongs to ``principal``'s tenant.

    ``world_tenant(world_id)`` returns the owning tenant (None = unowned/unknown). Any failure (bad id, missing or
    malformed file, lookup error, world mismatch, authorization) yields ``readable=False``: fail closed.
    """
    try:
        path = legacy_proposal_path(root, adoption_id)
        if not path.is_file() or path.stat().st_size > MAX_LEGACY_BYTES:
            return LegacyScope(False, "missing_or_oversize")
        record = json.loads(path.read_text(encoding="utf-8"))
        recorded = record.get("world_id") if isinstance(record, dict) else None
        if not isinstance(recorded, str) or not recorded:
            return LegacyScope(False, "no_world")
        if world_id is not None and recorded != world_id:
            return LegacyScope(False, "world_mismatch")
        res = AdoptionResource(recorded, world_tenant(recorded), adoption_id=adoption_id)
    except (ScopeError, OSError, ValueError, TypeError, RecursionError):
        return LegacyScope(False, "unreadable")
    except Exception:  # a failing lookup must never grant access
        return LegacyScope(False, "lookup_failed")
    d = authorize(principal, Action.READ_PROPOSAL, res)
    if not d.allowed:
        return LegacyScope(False, d.reason, recorded)
    return LegacyScope(True, "ok", recorded, path, record)
