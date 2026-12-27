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


@pytest.mark.skipif(not hub.downloaded("efficientloftr"), reason="weights not downloaded")
def test_efficientloftr_recovers_a_known_sub_cell_shift():
    """transformers 5.23.0 returned positions on its coarse 8 px grid; a (13, 7) shift is off that grid."""
    noise = np.random.default_rng(0).integers(0, 255, (70, 85), dtype=np.uint8)
    texture = hub.Image.fromarray(noise).resize((340, 280), hub.Image.BICUBIC).convert("RGB")
    pair = [texture.crop((0, 0, 320, 240)), texture.crop((13, 7, 333, 247))]
    model, processor, device = hub.load("efficientloftr", device="cpu")
    processor.size = {"height": 256, "width": 320}  # the 480x640 default takes minutes on a CPU
    out = hub.infer("efficientloftr", (model, processor, device), pair)
    error = np.abs(out["keypoints1"] - out["keypoints0"] - (-13, -7)).max(axis=1)
    assert len(error) > 200 and (error <= 2).mean() > 0.9, f"{len(error)} matches, {(error <= 2).mean():.2f} within 2 px"
