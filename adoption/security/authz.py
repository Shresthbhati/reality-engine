"""Tenant-aware authorization for adoption proposals (pure, stdlib only, fail closed).

Mirrors ``apps/api/auth.py`` + ``apps/api/tenancy.py`` semantics in plain dataclasses (a test pins the
mirror so it cannot drift):

* Role order VIEWER < EDITOR < ADMIN < SYSTEM_ADMIN (same numeric values as ``Role.rank``).
* "System admin" = SYSTEM_ADMIN, or ADMIN+ in the ``root``/``system`` tenant (``is_global_admin``).
* A resource owned by another tenant is reported exactly like a missing one (``kind="not_found"``,
  HTTP 404, generic message) so existence is never leaked. A resource with no owner (tenant ``None``,
  legacy) is visible only to a system admin (tenancy.py Phase 1 rule).
* A principal token scoped to one world (``project_id``) cannot touch any other world.
  Upstream answers 403 there; this answers not_found so a scoped token cannot probe other worlds.

There is no MEMBER role upstream, so "propose" needs EDITOR (the middleware already makes VIEWER
read-only). Least privilege matrix: ``MIN_ROLE``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

from adoption.errors import AdoptionError

GLOBAL_TENANTS = frozenset({"root", "system"})


class Role(IntEnum):
    VIEWER = 1
    EDITOR = 2
    ADMIN = 3
    SYSTEM_ADMIN = 4


class Action(str, Enum):
    PROPOSE = "propose"
    READ_PROPOSAL = "read_proposal"
    LIST_PROPOSALS = "list_proposals"
    REVIEW = "review"
    RESOLVE_CONFLICT = "resolve_conflict"
    COMMIT = "commit"
    REJECT = "reject"
    READ_EVIDENCE = "read_evidence"
    EXPORT_AUDIT = "export_audit"


#: Minimum role per action (least privilege). Every Action must appear here (tested).
MIN_ROLE: dict[Action, Role] = {
    Action.READ_PROPOSAL: Role.VIEWER,
    Action.LIST_PROPOSALS: Role.VIEWER,
    Action.REVIEW: Role.VIEWER,
    Action.READ_EVIDENCE: Role.VIEWER,
    Action.PROPOSE: Role.EDITOR,
    Action.RESOLVE_CONFLICT: Role.EDITOR,
    Action.COMMIT: Role.EDITOR,
    Action.REJECT: Role.ADMIN,  # any proposal; the owner may reject their own at OWNER_MIN_ROLE
    Action.EXPORT_AUDIT: Role.ADMIN,
}
#: Actions an owner may perform on their own proposal at a lower role.
OWNER_MIN_ROLE: dict[Action, Role] = {Action.REJECT: Role.EDITOR}

_PUBLIC_MESSAGE = {"not_found": "not found", "forbidden": "forbidden", "invalid": "invalid request"}
_STATUS = {"not_found": 404, "forbidden": 403, "invalid": 400}


@dataclass(frozen=True)
class AdoptionPrincipal:
    tenant_id: str
    user_id: str
    role: Role
    project_id: str | None = None  # world a scoped (share) token is limited to

    @property
    def is_system_admin(self) -> bool:
        return self.role == Role.SYSTEM_ADMIN or (self.role >= Role.ADMIN and self.tenant_id in GLOBAL_TENANTS)


@dataclass(frozen=True)
class AdoptionResource:
    world_id: str
    tenant_id: str | None  # owner of the world/proposal; None = unowned/legacy
    owner_user_id: str | None = None
    adoption_id: str | None = None


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str  # internal reason code (safe to log, never contains identifiers)
    kind: str | None = None  # None when allowed, else not_found | forbidden | invalid

    @property
    def status(self) -> int:
        return 200 if self.allowed else _STATUS[self.kind or "forbidden"]

    @property
    def public_message(self) -> str:
        return "ok" if self.allowed else _PUBLIC_MESSAGE[self.kind or "forbidden"]


class Denied(AdoptionError):
    """Raised by ``require``; the outward message and status never reveal why or whose resource it was."""

    code = "denied"

    def __init__(self, decision: Decision) -> None:
        super().__init__(decision.public_message)
        self.decision = decision
        self.kind = decision.kind
        self.reason = decision.reason
        self.http_status = decision.status


def _ok() -> Decision:
    return Decision(True, "allowed")


def _deny(kind: str, reason: str) -> Decision:
    return Decision(False, reason, kind)


def _nonempty(v: Any) -> bool:
    return isinstance(v, str) and bool(v) and v == v.strip()


def authorize(principal: Any, action: Any, resource: Any) -> Decision:
    """Decide whether ``principal`` may perform ``action`` on ``resource``. Never raises; malformed input denies."""
    p = principal
    if not (
        isinstance(p, AdoptionPrincipal)
        and _nonempty(p.tenant_id)
        and _nonempty(p.user_id)
        and type(p.role) is Role
        and (p.project_id is None or _nonempty(p.project_id))
    ):
        return _deny("invalid", "malformed_principal")
    try:
        act = action if isinstance(action, Action) else Action(action)
    except (ValueError, TypeError):
        return _deny("invalid", "unknown_action")
    r = resource
    if not (
        isinstance(r, AdoptionResource)
        and _nonempty(r.world_id)
        and (r.tenant_id is None or _nonempty(r.tenant_id))
        and (r.owner_user_id is None or isinstance(r.owner_user_id, str))
    ):
        return _deny("invalid", "malformed_resource")

    if p.project_id is not None and r.world_id != p.project_id:
        return _deny("not_found", "project_scope_mismatch")
    shared_link = p.tenant_id == "shared" and p.project_id is not None
    if not (p.is_system_admin or shared_link):
        if r.tenant_id is None:
            return _deny("not_found", "legacy_unowned")
        if r.tenant_id != p.tenant_id:
            return _deny("not_found", "cross_tenant")

    needed = MIN_ROLE[act]
    if p.role < needed:
        owner_min = OWNER_MIN_ROLE.get(act)
        if owner_min is None or p.role < owner_min:
            return _deny("forbidden", "role_insufficient")
        if r.owner_user_id is None or r.owner_user_id != p.user_id:
            return _deny("forbidden", "not_owner")
    return _ok()


def require(principal: Any, action: Any, resource: Any) -> Decision:
    """``authorize`` that raises ``Denied`` (map to ``exc.http_status``) instead of returning a denial."""
    d = authorize(principal, action, resource)
    if not d.allowed:
        raise Denied(d)
    return d
