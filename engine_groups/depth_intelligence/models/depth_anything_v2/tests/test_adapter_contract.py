"""Contract test for the Depth Anything V2 model adapter."""

from __future__ import annotations

from engine_groups.depth_intelligence.models.depth_anything_v2.adapter import DepthAnythingV2ModelAdapter


def test_adapter_contract_fields() -> None:
    adapter = DepthAnythingV2ModelAdapter()
    assert adapter.adapter_id == "depth_anything_v2_adapter"
    assert adapter.model_id() == "depth_anything_v2"
    assert adapter.port_id() == "depth_port_001"
    caps = adapter.declare_capabilities()
    assert caps["task"] == "monocular_depth_estimation"
    resources = adapter.declare_resources()
    assert resources.gpu_required is False
