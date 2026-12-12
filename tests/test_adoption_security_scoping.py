"""adoption.security.scoping: strict ids, containment (incl. links/junctions), legacy reads and id generation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adoption.errors import AdoptionError
from adoption.security.authz import AdoptionPrincipal, Role
from adoption.security.scoping import (
    MAX_COMPONENT_LEN,
    ScopeError,
    is_valid_adoption_id,
    legacy_proposal_path,
    new_adoption_id,
    proposal_path,
    read_legacy,
    validate_adoption_id,
    validate_tenant_id,
    validate_world_id,
)

GOOD_ID = "adp_" + "a1" * 6
BAD_COMPONENTS = [
    "", ".", "..", "../x", "..\\x", "x/..", "a/b", "a\\b", "/abs", "\\abs", "\\\\unc\\share", "C:", "C:\\x", "c:/x", "x\0y", "\0",
    "%2e%2e", "%2e%2e%2f", "..%2f", "%5c", "x%00", "\uff0e\uff0e", "\uff0f", "\u2024\u2024", "\u0430dmin", "t\u212a",  # fullwidth dots, Cyrillic a, Kelvin sign
    "con", "prn", "aux", "nul", "com1", "lpt9", "nul.x", "con.txt", "x.", "x ", " x", "x\n", "x\t", "a b", "-x", "_x", "Acme", "TENANT", "tenAnt",
    "x" * (MAX_COMPONENT_LEN + 1), "x:y", "x*", "x?", "x|y", "x\"y", "x<y", "~", "~1", "a;b", 5, None, b"abc", ["a"],
]


@pytest.mark.parametrize("bad", BAD_COMPONENTS, ids=repr)
def test_traversal_corpus_rejected(bad, tmp_path):
    for fn in (validate_tenant_id, validate_world_id):
        with pytest.raises(ScopeError):
            fn(bad)
    with pytest.raises(ScopeError):
        proposal_path(tmp_path, bad, "wld_1", GOOD_ID)
    with pytest.raises(ScopeError):
        proposal_path(tmp_path, "t1", bad, GOOD_ID)
    with pytest.raises(ScopeError):
        proposal_path(tmp_path, "t1", "wld_1", bad)
    with pytest.raises(ScopeError):
        legacy_proposal_path(tmp_path, bad)


def test_scope_error_is_a_404_adoption_error():
    with pytest.raises(AdoptionError) as ei:
        validate_tenant_id("../x")
    assert ei.value.http_status == 404


@pytest.mark.parametrize("ok", ["t1", "default", "root", "wld_abc123def456", "a-b_c", "x" * MAX_COMPONENT_LEN, "9lives"])
def test_good_components_accepted(ok):
    assert validate_tenant_id(ok) == ok and validate_world_id(ok) == ok


def test_case_collisions_are_rejected_not_aliased(tmp_path):
    proposal_path(tmp_path, "acme", "wld_1", GOOD_ID)
    with pytest.raises(ScopeError):
        proposal_path(tmp_path, "Acme", "wld_1", GOOD_ID)
    with pytest.raises(ScopeError):
        validate_adoption_id(GOOD_ID.upper())


def test_proposal_path_layout_and_containment(tmp_path):
    p = proposal_path(tmp_path, "t1", "wld_1", GOOD_ID)
    assert p == tmp_path / "adoption-proposals" / "t1" / "wld_1" / f"{GOOD_ID}.json"
    assert legacy_proposal_path(tmp_path, GOOD_ID) == tmp_path / "adoption-proposals" / f"{GOOD_ID}.json"
    assert tmp_path.resolve() in p.resolve().parents


def _make_dir_link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip(f"cannot create a junction on this machine: {r.stderr.strip() or r.stdout.strip()}")
    else:
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create a symlink on this machine: {exc}")


def test_link_or_junction_escape_is_rejected(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "adoption-proposals").mkdir(parents=True)
    outside.mkdir()
    _make_dir_link(root / "adoption-proposals" / "t1", outside)  # tenant dir is a link out of the root
    with pytest.raises(ScopeError):
        proposal_path(root, "t1", "wld_1", GOOD_ID)
    assert proposal_path(root, "t2", "wld_1", GOOD_ID)  # unaffected tenants still work


def test_link_to_whole_proposals_dir_is_rejected(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    _make_dir_link(root / "adoption-proposals", outside)
    with pytest.raises(ScopeError):
        proposal_path(root, "t1", "wld_1", GOOD_ID)
    with pytest.raises(ScopeError):
        legacy_proposal_path(root, GOOD_ID)


# --- legacy reads -------------------------------------------------------------------------------------------

def _legacy(tmp_path, world="wld_a", adoption_id=GOOD_ID, text=None):
    d = tmp_path / "adoption-proposals"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{adoption_id}.json").write_text(text if text is not None else json.dumps({"adoption_id": adoption_id, "world_id": world}), encoding="utf-8")


def _pr(tenant, role=Role.EDITOR):
    return AdoptionPrincipal(tenant, "u1", role)


def test_legacy_readable_only_by_owning_tenant(tmp_path):
    _legacy(tmp_path)
    owners = {"wld_a": "t1"}.get
    ok = read_legacy(tmp_path, GOOD_ID, _pr("t1"), owners)
    assert ok.readable and ok.record["world_id"] == "wld_a" and ok.path.name == f"{GOOD_ID}.json"
    cross = read_legacy(tmp_path, GOOD_ID, _pr("t2", Role.ADMIN), owners)
    assert (cross.readable, cross.reason, cross.record) == (False, "cross_tenant", None)


def test_legacy_unowned_or_unknown_world_only_for_system_admin(tmp_path):
    _legacy(tmp_path)
    assert not read_legacy(tmp_path, GOOD_ID, _pr("t1", Role.ADMIN), lambda w: None).readable
    assert read_legacy(tmp_path, GOOD_ID, _pr("t9", Role.SYSTEM_ADMIN), lambda w: None).readable


def test_legacy_fails_closed(tmp_path):
    _legacy(tmp_path)
    owners = {"wld_a": "t1"}.get

    def boom(_):
        raise RuntimeError("db down")

    assert read_legacy(tmp_path, GOOD_ID, _pr("t1"), boom).reason == "lookup_failed"
    assert read_legacy(tmp_path, GOOD_ID, _pr("t1"), owners, world_id="wld_other").reason == "world_mismatch"
    assert read_legacy(tmp_path, GOOD_ID, _pr("t1"), owners, world_id="wld_a").readable
    assert read_legacy(tmp_path, "adp_" + "b" * 12, _pr("t1"), owners).reason == "missing_or_oversize"
    assert not read_legacy(tmp_path, "../../etc/passwd", _pr("t1"), owners).readable
    assert not read_legacy(tmp_path, GOOD_ID, AdoptionPrincipal("t1", "", Role.ADMIN), owners).readable
    for text in ("not json", "[]", "null", json.dumps({"world_id": 5}), json.dumps({"x": 1})):
        _legacy(tmp_path, text=text)
        assert not read_legacy(tmp_path, GOOD_ID, _pr("t1", Role.SYSTEM_ADMIN), owners).readable, text


# --- id generation and validators ---------------------------------------------------------------------------

def test_new_ids_are_unique_unguessable_and_case_safe():
    ids = [new_adoption_id() for _ in range(10_000)]
    assert len(set(ids)) == 10_000 and len({i.lower() for i in ids}) == 10_000
    assert all(is_valid_adoption_id(i) and i == i.lower() and len(i) == 36 for i in ids)


@pytest.mark.parametrize("v,ok", [
    ("adp_" + "0" * 12, True), ("adp_" + "f" * 32, True), ("adp_" + "0" * 11, False), ("adp_" + "0" * 33, False),
    ("adp_" + "G" * 12, False), ("ADP_" + "0" * 12, False), ("adp_" + "0" * 12 + "\n", False), ("adp_" + "0" * 12 + ".json", False),
    ("../adp_" + "0" * 12, False), (None, False), (12, False), ("", False),
])
def test_adoption_id_validator(v, ok):
    assert is_valid_adoption_id(v) is ok


# --- fuzz: validators never crash and never accept anything with a separator --------------------------------

_FORBIDDEN = set("/\\:\0.%* ?\"<>|;\n\r\t")


@settings(max_examples=400, deadline=None)
@given(st.one_of(st.text(), st.binary(), st.integers(), st.none(), st.text(alphabet="./\\:%0aA-_ \x00\uff0e", max_size=12)))
def test_fuzz_validators(value):
    for fn in (validate_tenant_id, validate_world_id, validate_adoption_id):
        try:
            out = fn(value)
        except ScopeError:
            continue
        assert isinstance(out, str) and not (_FORBIDDEN & set(out)) and out == out.lower() and out.isascii()
    assert is_valid_adoption_id(value) in (True, False)


@settings(max_examples=300, deadline=None)
@given(st.text(alphabet=st.characters(), max_size=40), st.text(max_size=40))
def test_fuzz_proposal_path_stays_inside_root(tenant, world):
    root = Path("scope-root-fuzz")
    try:
        p = proposal_path(root, tenant, world, GOOD_ID)
    except ScopeError:
        return
    assert root.resolve() in p.resolve().parents
    assert p.parts[-3:-1] == (tenant, world)
