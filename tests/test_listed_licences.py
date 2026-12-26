"""Every listed registry entry has a licence record, and no record claims a licence it does not have a source for."""

from __future__ import annotations

from engine.multiengine import master_registry as reg

KINDS = {"algorithm", "library", "learned model", "format", "commercial product", "other"}
UNKNOWN = {None, "unknown"}


def _listed_names() -> list[str]:
    return [e["name"] for g in reg.registry() for e in g["engines"] if e["status"] == "listed"]


def test_every_listed_entry_has_a_record():
    records = reg.listed_records()
    missing = [name for name in _listed_names() if name not in records]
    assert missing == []


def test_records_only_name_registry_entries_that_are_listed():
    listed = set(_listed_names())
    extra = set(reg.listed_records()) - listed
    assert extra == set()


def test_each_record_has_a_known_kind_and_a_check_date():
    for name, record in reg.listed_records().items():
        assert record["kind"] in KINDS, name
        assert record["checked_on"], name
        assert record["status"] == "listed", name


def test_a_licence_claim_names_its_source():
    for name, record in reg.listed_records().items():
        code = record.get("code")
        if code and code.get("licence") not in UNKNOWN:
            assert code.get("licence_source") or code.get("repo"), name
        weights = record.get("weights")
        if weights and weights.get("licence") not in UNKNOWN:
            assert weights.get("licence_source"), name


def test_an_absent_repository_never_has_a_licence():
    for name, record in reg.listed_records().items():
        code = record.get("code")
        if code and code.get("exists") is False:
            assert code["licence"] in UNKNOWN, name
            assert code["use_terms"] in UNKNOWN, name


def test_registry_exposes_kind_and_licence_for_listed_entries():
    engines = {e["name"]: e for g in reg.registry() for e in g["engines"]}
    assert engines["FFmpeg"]["kind"] == "library"
    assert "LGPL" in engines["FFmpeg"]["licence"]
    assert engines["Autodesk Revit"]["kind"] == "commercial product"
    assert engines["Autodesk Revit"]["licence"] == "unknown"
    assert engines["TripoSR"]["kind"] is None  # not listed: no record is claimed
