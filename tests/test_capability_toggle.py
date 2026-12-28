"""Tests for the independent capability toggle system (BUILD_SPEC sec 28.6).

Covered: declaration, set/enable/disable, resolution order (entity>job>world>project>global),
dependency-disabled propagation, persistence round-trip, history, unknown capability errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.capability.toggle import (
    CapabilityToggleSystem,
    CircularDependency,
    ToggleError,
    UnknownCapability,
)


def _sys(tmp_path: Path) -> CapabilityToggleSystem:
    return CapabilityToggleSystem(store_path=tmp_path / "toggles.json")


def test_declare_and_default_enabled(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    s.declare_capability("CAP-WTR-01", domain="water")
    assert s.is_enabled("CAP-WTR-05") is True
    assert s.is_enabled("CAP-WTR-01") is True


def test_disable_propagates_and_dependency_disabled_reason(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-01", domain="water")
    s.declare_capability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    s.disable("CAP-WTR-01", source="global", reason="no water photos in repo", set_by="owner")

    assert s.is_enabled("CAP-WTR-01") is False
    assert s.is_enabled("CAP-WTR-05") is False
    state = s.effective_state("CAP-WTR-05")
    assert state.enabled is False
    assert state.dependency_disabled == "CAP-WTR-01"


def test_resolution_order_entity_wins_over_global(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-TEX-05", domain="texture")
    s.disable("CAP-TEX-05", source="global", reason="albedo not derivable", set_by="owner")
    assert s.is_enabled("CAP-TEX-05") is False

    # per-entity override re-enables it
    s.enable("CAP-TEX-05", source="entity", reason="user measured albedo", set_by="user")
    assert s.is_enabled("CAP-TEX-05") is True


def test_source_floor_includes_global(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-LGT-07", domain="lighting")
    s.disable("CAP-LGT-07", source="global", reason="no inverse-rendering model", set_by="owner")
    assert s.is_enabled("CAP-LGT-07") is False

    # floor at "project" still sees global (global is less specific than project)
    assert s.is_enabled("CAP-LGT-07", source="project") is False

    # enabling at job level overrides global for that job (most specific wins)
    s.enable("CAP-LGT-07", source="job", reason="debug relighting", set_by="developer")
    assert s.is_enabled("CAP-LGT-07", source="job") is True
    # without a floor, the most specific toggle (job) wins over global
    assert s.is_enabled("CAP-LGT-07") is True


def test_unknown_capability_rejected(tmp_path):
    s = _sys(tmp_path)
    with pytest.raises(UnknownCapability):
        s.is_enabled("CAP-NOPE-99")
    with pytest.raises(UnknownCapability):
        s.disable("CAP-NOPE-99")
    with pytest.raises(UnknownCapability):
        s.enable("CAP-NOPE-99")


def test_invalid_source_rejected(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    with pytest.raises(ToggleError, match="invalid source"):
        s.disable("CAP-GEO-01", source="mars")


def test_persistence_round_trip(tmp_path):
    store = tmp_path / "toggles.json"
    s1 = _sys(tmp_path)
    s1.declare_capability("CAP-GEO-06", domain="depth")
    rec = s1.disable("CAP-GEO-06", source="project", reason="metric scale unestablished",
                      set_by="owner")

    s2 = CapabilityToggleSystem(store_path=store)
    s2.declare_capability("CAP-GEO-06", domain="depth")
    assert s2.is_enabled("CAP-GEO-06") is False
    state = s2.effective_state("CAP-GEO-06")
    assert state.enabled is False
    assert state.source == "project"
    assert state.version == rec.version
    assert state.reason == "metric scale unestablished"

    # file contains the record
    data = json.loads(store.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert len(data["records"]) == 1
    assert data["records"][0]["capability_id"] == "CAP-GEO-06"
    assert data["records"][0]["enabled"] is False


def test_append_only_history(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-12", domain="water")
    s.disable("CAP-WTR-12", source="global", reason="caustics not implemented", set_by="owner")
    s.enable("CAP-WTR-12", source="job", reason="debug run", set_by="developer")
    s.disable("CAP-WTR-12", source="global", reason="re-disable", set_by="owner")

    hist = s.history("CAP-WTR-12")
    assert len(hist) == 3
    assert hist[0].enabled is False and hist[0].source == "global"
    assert hist[1].enabled is True and hist[1].source == "job"
    assert hist[2].enabled is False and hist[2].source == "global"
    # versions are monotonic per source
    assert hist[2].version == hist[0].version + 1


def test_effective_state_disabled_dependency_without_explicit_toggle(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-WTR-01", domain="water")
    s.declare_capability("CAP-WTR-05", domain="water", depends_on=("CAP-WTR-01",))
    s.declare_capability("CAP-WTR-10", domain="water", depends_on=("CAP-WTR-05",))

    # WTR-01 disabled -> WTR-05 skipped -> WTR-10 skipped
    s.disable("CAP-WTR-01", source="global", reason="no water photos", set_by="owner")
    state_05 = s.effective_state("CAP-WTR-05")
    assert state_05.enabled is False
    assert state_05.dependency_disabled == "CAP-WTR-01"

    state_10 = s.effective_state("CAP-WTR-10")
    assert state_10.enabled is False
    assert state_10.dependency_disabled == "CAP-WTR-05"


def test_default_enabled_when_no_toggle_set(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    assert s.is_enabled("CAP-GEO-01") is True
    state = s.effective_state("CAP-GEO-01")
    assert state.enabled is True
    assert state.reason is None
    assert state.source == "global"
    assert state.version == 0


def test_domain_and_capabilities(tmp_path):
    s = _sys(tmp_path)
    s.declare_domain("water", ("CAP-WTR-01", "CAP-WTR-05", "CAP-WTR-12"))
    assert s.is_enabled("CAP-WTR-01") is True
    assert s.is_enabled("water") is True
    s.disable("water", source="global", reason="W1 only", set_by="owner")
    assert s.is_enabled("water") is False
    # domain disable does not silently flip individual caps; they resolve independently
    assert s.is_enabled("CAP-WTR-01") is True


def test_all_states_returns_every_declared_capability(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-GEO-01", domain="geometry")
    s.declare_capability("CAP-OBJ-01", domain="objects")
    states = s.all_states()
    assert set(states) == {"CAP-GEO-01", "CAP-OBJ-01"}
    assert states["CAP-GEO-01"].enabled is True
    assert states["CAP-OBJ-01"].enabled is True


def test_record_to_dict_shape(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-TEX-02", domain="texture")
    rec = s.enable("CAP-TEX-02", source="world", reason="surface atlas available",
                   set_by="pipeline")
    d = rec.to_dict()
    assert set(d) == {
        "capability_id", "enabled", "reason", "source", "version", "set_at", "set_by",
    }
    assert d["capability_id"] == "CAP-TEX-02"
    assert d["enabled"] is True
    assert d["source"] == "world"


def test_circular_dependency_rejected(tmp_path):
    s = _sys(tmp_path)
    s.declare_capability("CAP-A", domain="x", depends_on=("CAP-B",))
    s.declare_capability("CAP-B", domain="x", depends_on=("CAP-A",))
    with pytest.raises(CircularDependency):
        s.is_enabled("CAP-A")
