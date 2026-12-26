"""Contract test for the MiDaS DPT-Hybrid model adapter."""

from __future__ import annotations

from engine_groups.depth_intelligence.models.midas_dpt.adapter import MidasDPTModelAdapter


def test_adapter_contract_fields() -> None:
    adapter = MidasDPTModelAdapter()
    assert adapter.adapter_id == "midas_dpt_adapter"
    assert adapter.model_id() == "midas_dpt"
    assert adapter.port_id() == "depth_port_001"
    caps = adapter.declare_capabilities()
    assert caps["task"] == "monocular_depth_estimation"
    resources = adapter.declare_resources()
    assert resources.gpu_required is False
