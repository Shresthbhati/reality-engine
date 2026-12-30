"""Regression tests for independent-evidence and coordinate-frame integrity in fusion."""

from __future__ import annotations

import pytest

from engine.multiengine import evidence_fusion as ef
from engine.multiengine.observation import ObservationDraft, make_observation
from provenance import Provenance


def _obs(engine_id: str, predicted: dict, frame: str = "world:room", confidence=None, sigma_m=None):
    draft = ObservationDraft(
        task="depth", quantity="depth_value", source_id="photo_1",
        coordinate_system=frame, predicted=predicted,
        confidence=confidence,
        uncertainty={"sigma_m": sigma_m} if sigma_m is not None else None,
    )
    return make_observation(draft, engine_id=engine_id, model_version="1", execution_config={})


def test_confidence_and_score_are_never_fused_as_physical_values():
    assert "confidence" not in ef.SCALAR_PREDICT_KEYS
    assert "score" not in ef.SCALAR_PREDICT_KEYS
    o = _obs("detector", {"score": 0.9, "units": "meter"})
    with pytest.raises(ef.FusionError, match="no scalar value"):
        ef.fuse_observations([o], task="depth", quantity="depth_value")


def test_cross_frame_scalar_fusion_refuses_to_emit_a_number():
    a = _obs("e1", {"value": 2.0, "units": "meter", "sigma_m": 0.01}, frame="cam:img1", sigma_m=0.01)
    b = _obs("e2", {"value": 5.0, "units": "meter", "sigma_m": 0.01}, frame="cam:img2", sigma_m=0.01)
    fused = ef.fuse_observations([a, b], task="depth", quantity="depth_value")
    assert fused.value is None and fused.confidence is None
    assert fused.provenance is Provenance.CONFLICT
    assert fused.source_frame == "incompatible"
    assert len(fused.conflicts) == 1


def test_duplicate_content_hashed_observation_does_not_shrink_uncertainty():
    a = _obs("e1", {"value": 2.0, "units": "meter"}, sigma_m=0.01)
    once = ef.fuse_observations([a], task="depth", quantity="depth_value")
    twice = ef.fuse_observations([a, a], task="depth", quantity="depth_value")
    assert len(twice.contributing) == 1
    assert twice.fused_uncertainty == once.fused_uncertainty


def test_derived_fused_observation_is_refused_as_independent_evidence():
    a = _obs("e1", {"value": 2.0, "units": "meter"}, sigma_m=0.01)
    b = _obs("e2", {"value": 2.02, "units": "meter"}, sigma_m=0.01)
    fused = ef.fuse_observations([a, b], task="depth", quantity="depth_value")
    derived = make_observation(
        ObservationDraft(task="depth", quantity="depth_value", source_id="photo_1",
                         coordinate_system="world:room",
                         predicted={"fused_value": fused.value, "depth_value": fused.value},
                         confidence=fused.confidence),
        engine_id=ef.FUSION_ENGINE_ID, model_version="evidence_fusion/v1", execution_config={},
    )
    baseline = ef.fuse_observations([a, b], task="depth", quantity="depth_value")
    with_derived = ef.fuse_observations([a, b, derived], task="depth", quantity="depth_value")
    assert all(o.observation_id != derived.observation_id for o in with_derived.contributing)
    assert with_derived.fused_uncertainty == baseline.fused_uncertainty
    assert with_derived.value == baseline.value
    with pytest.raises(ef.FusionError, match="only derived"):
        ef.fuse_observations([derived], task="depth", quantity="depth_value")
