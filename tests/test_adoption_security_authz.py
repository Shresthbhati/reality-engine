"""adoption.security.authz: role x action x tenant matrix, fail-closed behaviour and drift against apps.api.auth."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from adoption.errors import AdoptionError
from adoption.security.authz import (
    MIN_ROLE,
    Action,
    AdoptionPrincipal,
    AdoptionResource,
    Denied,
    Role,
    authorize,
    require,
)

ROLES = {"V": Role.VIEWER, "E": Role.EDITOR, "A": Role.ADMIN, "S": Role.SYSTEM_ADMIN}


def P(role: str, tenant: str = "t1", user: str = "u1", project: str | None = None) -> AdoptionPrincipal:
    return AdoptionPrincipal(tenant, user, ROLES[role], project)


def R(tenant: str | None = "t1", owner: str | None = None, world: str = "w1") -> AdoptionResource:
    return AdoptionResource(world, tenant, owner)


# --- generated from the data matrix -------------------------------------------------------------------------

def test_every_action_has_a_minimum_role():
    assert set(MIN_ROLE) == set(Action)


@pytest.mark.parametrize("role", list(Role))
@pytest.mark.parametrize("action", list(Action))
def test_generated_matrix(role, action):
    p = AdoptionPrincipal("t1", "u1", role)
    own = authorize(p, action, R("t1"))
    assert own.allowed == (role >= MIN_ROLE[action])
    if not own.allowed:
        owner_rule = role == Role.EDITOR and action == Action.REJECT  # editors may reject only their own
        assert (own.kind, own.status, own.reason) == ("forbidden", 403, "not_owner" if owner_rule else "role_insufficient")
    other = authorize(p, action, R("t2"))
    legacy = authorize(p, action, R(None))
    if role == Role.SYSTEM_ADMIN:
        assert other.allowed and legacy.allowed
    else:  # cross-tenant and unowned are ALWAYS outward not_found, whatever the role or action
        for d in (other, legacy):
            assert (d.allowed, d.kind, d.status, d.public_message) == (False, "not_found", 404, "not found")


# --- independent hand-written spot table --------------------------------------------------------------------
# (principal, action, resource, expected) with expected in ok | nf (404) | fb (403) | bad (400)
SPOT = [
    # own tenant, viewer
    (P("V"), "read_proposal", R(), "ok"), (P("V"), "list_proposals", R(), "ok"), (P("V"), "review", R(), "ok"),
    (P("V"), "read_evidence", R(), "ok"), (P("V"), "propose", R(), "fb"), (P("V"), "resolve_conflict", R(), "fb"),
    (P("V"), "commit", R(), "fb"), (P("V"), "reject", R(), "fb"), (P("V"), "export_audit", R(), "fb"),
    # own tenant, editor
    (P("E"), "read_proposal", R(), "ok"), (P("E"), "list_proposals", R(), "ok"), (P("E"), "review", R(), "ok"),
    (P("E"), "read_evidence", R(), "ok"), (P("E"), "propose", R(), "ok"), (P("E"), "resolve_conflict", R(), "ok"),
    (P("E"), "commit", R(), "ok"), (P("E"), "reject", R(), "fb"), (P("E"), "export_audit", R(), "fb"),
    # own tenant, admin
    (P("A"), "read_proposal", R(), "ok"), (P("A"), "propose", R(), "ok"), (P("A"), "resolve_conflict", R(), "ok"),
    (P("A"), "commit", R(), "ok"), (P("A"), "reject", R(), "ok"), (P("A"), "export_audit", R(), "ok"),
    (P("A"), "review", R(), "ok"), (P("A"), "read_evidence", R(), "ok"), (P("A"), "list_proposals", R(), "ok"),
    # cross tenant: never 403, never ok (existence is not leaked)
    (P("V"), "read_proposal", R("t2"), "nf"), (P("V"), "propose", R("t2"), "nf"), (P("E"), "commit", R("t2"), "nf"),
    (P("A"), "export_audit", R("t2"), "nf"), (P("A"), "reject", R("t2"), "nf"), (P("A"), "read_proposal", R("t2"), "nf"),
    (P("E"), "list_proposals", R("t2"), "nf"), (P("V"), "read_evidence", R("t2"), "nf"),
    # unowned / legacy: only a system admin sees them
    (P("V"), "read_proposal", R(None), "nf"), (P("E"), "commit", R(None), "nf"), (P("A"), "reject", R(None), "nf"),
    (P("A"), "export_audit", R(None), "nf"),
    # system admins (SYSTEM_ADMIN anywhere; ADMIN in root/system tenants); EDITOR/VIEWER there are NOT
    (P("S"), "commit", R("t2"), "ok"), (P("S"), "read_proposal", R(None), "ok"), (P("S"), "export_audit", R("t2"), "ok"),
    (P("A", "root"), "read_proposal", R("t2"), "ok"), (P("A", "system"), "commit", R(None), "ok"),
    (P("E", "root"), "read_proposal", R("t2"), "nf"), (P("V", "root"), "read_proposal", R("t2"), "nf"),
    (P("A", "roots"), "read_proposal", R("t2"), "nf"),
    # owner rule: an editor may reject only their own proposal
    (P("E"), "reject", R(owner="u1"), "ok"), (P("E"), "reject", R(owner="u2"), "fb"), (P("E"), "reject", R(owner=None), "fb"),
    (P("V"), "reject", R(owner="u1"), "fb"), (P("A"), "reject", R(owner="u2"), "ok"),
    # fail closed
    (P("A"), "frobnicate", R(), "bad"), (P("A"), None, R(), "bad"), (P("A"), 7, R(), "bad"),
    (AdoptionPrincipal("", "u1", Role.ADMIN), "read_proposal", R(), "bad"),
    (AdoptionPrincipal("t1", "", Role.ADMIN), "read_proposal", R(), "bad"),
    (AdoptionPrincipal("t1", "u1", 3), "read_proposal", R(), "bad"),
    (AdoptionPrincipal("t1", "u1", None), "read_proposal", R(), "bad"),
    (AdoptionPrincipal("t1", "u1", True), "read_proposal", R(), "bad"),
    (None, "read_proposal", R(), "bad"), (SimpleNamespace(tenant_id="t1", user_id="u", role=Role.ADMIN), "read_proposal", R(), "bad"),
    (P("A"), "read_proposal", None, "bad"), (P("A"), "read_proposal", AdoptionResource("", "t1"), "bad"),
    (P("A"), "read_proposal", AdoptionResource("w1", ""), "bad"),
    # world-scoped (share-link) principals
    (P("V", project="w1"), "read_proposal", R(world="w1"), "ok"), (P("V", project="w1"), "read_proposal", R(world="w2"), "nf"),
    (P("S", project="w1"), "read_proposal", R(world="w2"), "nf"),
    (P("V", "shared", project="w1"), "read_proposal", R("t2", world="w1"), "ok"),
    (P("V", "shared", project="w1"), "commit", R("t2", world="w1"), "fb"),
    (P("V", "shared"), "read_proposal", R("t2"), "nf"),
]
_EXPECT = {"ok": (True, None), "nf": (False, "not_found"), "fb": (False, "forbidden"), "bad": (False, "invalid")}


def test_spot_table_is_large_enough():
    assert len(SPOT) >= 60


@pytest.mark.parametrize("principal,action,resource,expected", SPOT)
def test_spot_table(principal, action, resource, expected):
    d = authorize(principal, action, resource)
    assert (d.allowed, d.kind) == _EXPECT[expected]
    assert d.status == {"ok": 200, "nf": 404, "fb": 403, "bad": 400}[expected]


def test_string_action_values_are_accepted():
    assert authorize(P("E"), "commit", R()).allowed


def test_decisions_never_leak_foreign_identifiers():
    secret = "tenant-secret-xyz"
    for res in (R(secret), R(None)):
        d = authorize(P("A"), Action.READ_PROPOSAL, res)
        assert secret not in repr(d) and secret not in d.public_message
        with pytest.raises(Denied) as ei:
            require(P("A"), Action.READ_PROPOSAL, res)
        assert ei.value.http_status == 404 and secret not in str(ei.value) and isinstance(ei.value, AdoptionError)
    with pytest.raises(Denied) as ei:
        require(P("V"), Action.COMMIT, R())
    assert ei.value.http_status == 403
    assert require(P("E"), Action.COMMIT, R()).allowed


def test_authorize_never_raises_on_hostile_input():
    class Boom:
        def __getattr__(self, _):
            raise RuntimeError("boom")

    for junk in (Boom(), object(), 5, "x", [], {}):
        assert not authorize(junk, junk, junk).allowed


# --- drift against the real API semantics ------------------------------------------------------------------

def test_role_mirror_cannot_drift():
    auth = pytest.importorskip("apps.api.auth")
    assert {r.name: int(r) for r in Role} == {r.name: r.rank for r in auth.Role}
    assert [r.name for r in sorted(Role)] == [r.name for r in sorted(auth.Role, key=lambda x: x.rank)]
    assert {r.name: r.value for r in auth.Role} == {r.name: r.name.lower() for r in auth.Role}


def test_system_admin_predicate_and_isolation_cannot_drift():
    auth = pytest.importorskip("apps.api.auth")
    from fastapi import HTTPException

    for name in (r.name for r in Role):
        for tenant in ("t1", "root", "system", "shared", "roots"):
            ours = AdoptionPrincipal(tenant, "u", Role[name])
            ctx = auth.AuthContext("u", tenant, auth.Role[name])
            assert ours.is_system_admin == auth.is_global_admin(ctx), (name, tenant)
            for res_tenant in ("t1", "t2", None):
                try:
                    auth.enforce_project_isolation(SimpleNamespace(id="w1", team_id=res_tenant), ctx)
                    upstream_visible = True
                except HTTPException as exc:
                    assert exc.status_code == 404
                    upstream_visible = False
                d = authorize(ours, Action.READ_PROPOSAL, AdoptionResource("w1", res_tenant))
                assert d.allowed == upstream_visible, (name, tenant, res_tenant)
