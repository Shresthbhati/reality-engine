"""Contract test for the LightGlue DISK model adapter."""

from __future__ import annotations

from engine_groups.feature_matching.models.lightglue_disk.adapter import LightGlueDiskModelAdapter


def test_adapter_contract_fields() -> None:
    adapter = LightGlueDiskModelAdapter()
    assert adapter.adapter_id == "lightglue_disk_adapter"
    assert adapter.model_id() == "lightglue_disk"
    assert adapter.port_id() == "feature_matching_port_001"
    caps = adapter.declare_capabilities()
    assert caps["task"] == "feature_matching"
    resources = adapter.declare_resources()
    assert resources.gpu_required is False
