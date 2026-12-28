"""The legacy ``superglue`` engine adapter runs LightGlue, not the SuperGlue network.

Its spec, its correlation family and its outputs must say so, so fusion and consensus never treat it as independent
SuperGlue evidence. The genuine SuperGlue weights live separately in ``hub_models`` under a non-commercial licence.
"""

from __future__ import annotations

from engine.multiengine.adapters.lightglue import ENGINE_SPEC as LIGHTGLUE_SPEC
from engine.multiengine.adapters.superglue import ENGINE_SPEC as SUPERGLUE_SPEC
from engine.multiengine.adapters.superglue import SuperglueEngineAdapter
from engine.multiengine.contract import EngineRequest


def test_spec_names_lightglue_and_does_not_claim_genuine_superglue():
    name = SUPERGLUE_SPEC.name.lower()
    assert "lightglue" in name
    assert "not genuine superglue" in name
    assert all("superglue" in lim.lower() for lim in SUPERGLUE_SPEC.limitations[:1]) or any(
        "not the superglue" in lim.lower() for lim in SUPERGLUE_SPEC.limitations
    )
    assert SUPERGLUE_SPEC.family == LIGHTGLUE_SPEC.family == "lightglue"  # correlated, never independent evidence


def test_virtual_outputs_declare_the_real_model():
    adapter = SuperglueEngineAdapter(SUPERGLUE_SPEC)
    drafts = adapter.infer(EngineRequest(sources=("virtual:a", "virtual:b")))
    assert len(drafts) == 2
    pred = drafts[0].predicted
    assert pred["engine_id"] == "lightglue"
    assert pred["registry_engine_id"] == "superglue"
    assert pred["is_genuine_superglue"] is False
    assert pred["is_test_double"] is True
