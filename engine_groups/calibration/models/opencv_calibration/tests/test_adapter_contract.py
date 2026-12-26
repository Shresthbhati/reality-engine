"""Contract test for the OpenCV calibration model adapter."""

from __future__ import annotations

from engine_groups.calibration.models.opencv_calibration.adapter import OpenCvCalibrationAdapter


def test_adapter_contract_fields() -> None:
    adapter = OpenCvCalibrationAdapter()
    assert adapter.adapter_id == "opencv_calibration_adapter"
    assert adapter.model_id() == "opencv_calibration"
    assert adapter.port_id() == "calibration_port_001"
    caps = adapter.declare_capabilities()
    assert caps["task"] == "intrinsic_calibration"
    resources = adapter.declare_resources()
    assert resources.gpu_required is False
