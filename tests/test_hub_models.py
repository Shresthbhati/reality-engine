"""The hub model list claims only what it can back: pinned sources, licences gate, status from evidence."""

import json

import numpy as np
import pytest

from engine.hardware.model_gate import ModelNotAllowed
from engine.multiengine import hub_models as hub

PERMISSIVE = {"apache-2.0", "mit"}


def test_every_entry_is_pinned_and_claims_no_unread_licence():
    assert len(hub.BY_KEY) == len(hub.MODELS)
    for m in hub.MODELS:
        assert m.revision and m.repo, m.key
        assert (m.commercial is True) == (m.licence in PERMISSIVE), m.key


@pytest.mark.parametrize("key", ["depth_pro", "superpoint", "mask2former_ade"])
def test_uncleared_weights_do_not_load_outside_developer_mode(key, monkeypatch):
    monkeypatch.delenv("REALITY_DEV_MODE", raising=False)
    with pytest.raises(ModelNotAllowed):
        hub.load(key)


def test_status_is_registered_until_something_was_observed(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "EVIDENCE", tmp_path / "evidence.json")
    assert {r["status"] for r in hub.status()} == {"registered"}
    hub.EVIDENCE.write_text(json.dumps({"zoedepth": {"status": "runs"}}))
    assert [r["key"] for r in hub.status() if r["status"] == "runs"] == ["zoedepth"]


def test_sanity_rejects_empty_or_broken_outputs():
    assert not hub.sanity("depth", {"depth": np.zeros((4, 4))})[0]
    assert not hub.sanity("depth", {"depth": np.full((4, 4), np.nan)})[0]
    assert not hub.sanity("detection", {"boxes": [], "labels": []})[0]
    assert not hub.sanity("matching", {"scores": [0.9] * 3})[0]
    assert hub.sanity("depth", {"depth": np.arange(16.0).reshape(4, 4)})[0]
