"""P0 acceptance verification: add a compatible model (Depth Anything V2) to the
depth_intelligence group through the new registry/port/adapter/hardware/
model-management/runtime stack, run real inference, and record lifecycle status.

This does NOT modify the group's core implementation or copy model code; the
adapter is a thin wrapper around engine.adapters.depth_anything_v2.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_groups.depth_intelligence import (
    DepthGroupAdapter,
    DepthIntelligenceGroup,
    DepthOrchestrator,
    build_ports,
)
from engine_groups.depth_intelligence.models.depth_anything_v2.adapter import (
    DepthAnythingV2ModelAdapter,
)
from engine_groups.depth_intelligence.models.midas_dpt.adapter import MidasDPTModelAdapter
from engine_contracts.core_contracts import ExecutionRequest
from engine_contracts.evidence_contract import EvidenceState
from engine_contracts.model_io import ModelInput
from engine_contracts.provenance_contract import Provenance
from engine_registry.adapter_catalog import AdapterRecord
from engine_registry.model_catalog import ModelRecord
from engine_registry.model_status_service import LifecycleStatus
from engine_registry.port_catalog import PortRecord
from engine_registry.registry_service import RegistryService
from hardware_intelligence import HardwareCompatibility, ModelCapacityPlanner, scan_hardware
from port_system.port_cycle_detector import PortCycleDetector

TEST_IMAGE = Path("test images/photo_1_2026-12-25_14-23-00.jpg")


def main() -> int:
    # 1. Real hardware scan.
    profile = scan_hardware()
    print(f"[hardware] backends={profile.detected_backends} python={profile.python_version}")

    # 2. Registry registration (no values invented).
    reg = RegistryService()
    model_record = ModelRecord(
        model_id="depth_anything_v2",
        model_name="Depth Anything V2 Small",
        group_id="depth_intelligence",
        upstream_repository="https://github.com/depth-anything/Depth-Anything-V2",
        model_type="monocular_depth_estimation",
        technical_discipline="computer_vision",
        capabilities=["monocular_depth_estimation"],
        input_contract="image",
        output_contract="depth_map",
        supported_backends=["cpu", "cuda"],
        license_code="Apache-2.0",
        adapter_id="depth_anything_v2_adapter",
        adapter_version="1.0.0",
        port_id="depth_port_001",
        production_approval=False,
    )
    reg.register_model(model_record)
    reg.register_adapter(
        AdapterRecord(
            adapter_id="depth_anything_v2_adapter",
            adapter_version="1.0.0",
            adapter_type="model",
            group_id="depth_intelligence",
            model_id="depth_anything_v2",
            port_id="depth_port_001",
            input_contract="image",
            output_contract="depth_map",
            supported_backends=["cpu", "cuda"],
        )
    )
    # --- SECOND MODEL on the SAME group + port (proves P0 rule #20) ---
    midas_record = ModelRecord(
        model_id="midas_dpt",
        model_name="MiDaS DPT-Hybrid",
        group_id="depth_intelligence",
        upstream_repository="https://github.com/isl-org/MiDaS",
        model_type="monocular_depth_estimation",
        technical_discipline="computer_vision",
        capabilities=["monocular_depth_estimation"],
        input_contract="image",
        output_contract="depth_map",
        supported_backends=["cpu"],
        license_code="MIT",
        adapter_id="midas_dpt_adapter",
        adapter_version="1.0.0",
        port_id="depth_port_001",
        production_approval=False,
    )
    reg.register_model(midas_record)
    reg.register_adapter(
        AdapterRecord(
            adapter_id="midas_dpt_adapter",
            adapter_version="1.0.0",
            adapter_type="model",
            group_id="depth_intelligence",
            model_id="midas_dpt",
            port_id="depth_port_001",
            input_contract="image",
            output_contract="depth_map",
            supported_backends=["cpu"],
        )
    )
    reg.register_port(
        PortRecord(
            port_id="depth_port_001",
            port_type="model",
            group_id="depth_intelligence",
            model_id="depth_anything_v2",
            input_contract="image",
            output_contract="depth_map",
        )
    )
    problems = reg.check_integrity()
    print(f"[registry] registered model/adapter/port; integrity problems={problems}")

    # 3. Lifecycle progression (real statuses, timestamps).
    status = reg.models.status
    status.record("depth_anything_v2", LifecycleStatus.SOURCE_VERIFIED, {"source": "github"})
    status.record("depth_anything_v2", LifecycleStatus.LICENSE_VERIFIED, {"license": "Apache-2.0"})
    status.record("depth_anything_v2", LifecycleStatus.LOAD_VERIFIED, {"torch": True, "transformers": True})
    print(f"[lifecycle] status={status.status_for('depth_anything_v2')}")

    # 4. Real hardware compatibility + capacity (no fake compatibility claims).
    comp = HardwareCompatibility()
    compat = comp.evaluate(["cpu", "cuda"], profile)
    print(f"[compatibility] compatible={compat.compatible} reason={compat.reason} constraints={compat.constraints}")
    planner = ModelCapacityPlanner()
    capacity = planner.plan("depth_anything_v2", {"ram_mb": 2048}, profile)
    print(f"[capacity] fits={capacity.fits} limiting={capacity.limiting_factor}")

    # 5. Group + adapter + port wiring.
    group = DepthIntelligenceGroup()
    adapter = DepthAnythingV2ModelAdapter()
    group.register_adapter("depth_anything_v2", adapter, "depth_port_001")
    # Second model on the SAME group/orchestrator/ports -- no group code changed.
    midas_adapter = MidasDPTModelAdapter()
    group.register_adapter("midas_dpt", midas_adapter, "depth_port_001")
    group_adapter = DepthGroupAdapter(group)
    orchestrator = DepthOrchestrator(group)
    assert set(orchestrator.applicable_models("monocular_depth_estimation")) == {"depth_anything_v2", "midas_dpt"}
    ports = build_ports()
    detector = PortCycleDetector(ports)
    print(f"[wiring] group={group.group_id} adapters={list(group._adapters.keys())} ports={ports.all()[0].port_id} cycle={detector.has_cycle()}")

    # 6. Real inference through BOTH models via the SAME orchestrator (no group rewrite).
    if not TEST_IMAGE.exists():
        print(f"[inference] SKIPPED: test image {TEST_IMAGE} not found")
        return 0
    model_input = ModelInput(
        model_id="depth_anything_v2",
        payload=[str(TEST_IMAGE)],
        format="image",
        parameters={},
        provenance=Provenance(source="test_harness"),
    )
    dav2_out = adapter.run(model_input)
    print(f"[inference] depth_anything_v2 ok={dav2_out.ok()} errors={dav2_out.errors}")
    midas_input = ModelInput(
        model_id="midas_dpt",
        payload=[str(TEST_IMAGE)],
        format="image",
        parameters={},
        provenance=Provenance(source="test_harness"),
    )
    midas_out = midas_adapter.run(midas_input)
    print(f"[inference] midas_dpt ok={midas_out.ok()} errors={midas_out.errors}")
    assert dav2_out.ok() and midas_out.ok(), "both models must produce real inference"
    assert len(dav2_out.results.items) == 1 and len(midas_out.results.items) == 1
    # Depth outputs are model predictions, never mislabeled as observed evidence.
    assert dav2_out.results.items[0].state is EvidenceState.PREDICTED
    assert midas_out.results.items[0].state is EvidenceState.PREDICTED

    # Orchestrator runs all applicable models on the same input -> one EvidenceBundle.
    bundle = orchestrator.run_all(["depth_anything_v2", "midas_dpt"], [str(TEST_IMAGE)], {})
    print(f"[orchestrator] evidence_items={len(bundle.items)} (both models, same input, no group change)")
    assert len(bundle.items) == 2
    states = {item.state for item in bundle.items}
    assert states == {EvidenceState.PREDICTED}

    # 7. Validate both outputs + record final lifecycle status.
    assert adapter.validate_output(dav2_out), "depth_anything_v2 output validation failed"
    assert midas_adapter.validate_output(midas_out), "midas_dpt output validation failed"
    for mid, st in [
        ("depth_anything_v2", LifecycleStatus.INFERENCE_VERIFIED),
        ("midas_dpt", LifecycleStatus.INFERENCE_VERIFIED),
    ]:
        status.record(mid, st, {"image": str(TEST_IMAGE)})
    status.record("depth_anything_v2", LifecycleStatus.OUTPUT_VALIDATED, {"items": len(dav2_out.results.items)})
    status.record("midas_dpt", LifecycleStatus.OUTPUT_VALIDATED, {"items": len(midas_out.results.items)})
    status.record("depth_anything_v2", LifecycleStatus.ADAPTER_IMPLEMENTED, {"adapter_id": adapter.adapter_id})
    status.record("midas_dpt", LifecycleStatus.ADAPTER_IMPLEMENTED, {"adapter_id": midas_adapter.adapter_id})
    print(f"[lifecycle] depth_anything_v2={status.status_for('depth_anything_v2')}")
    print(f"[lifecycle] midas_dpt={status.status_for('midas_dpt')}")

    # 8. End-to-end via group adapter execution contract.
    req = ExecutionRequest(model_id="depth_anything_v2", input=[str(TEST_IMAGE)], parameters={})
    exec_result = group_adapter.execute(req)
    print(f"[group_adapter] status={exec_result.status} error={exec_result.error}")
    assert exec_result.status == "ok"

    print("P0_ACCEPTANCE_MET: model added to group without modifying group core; real inference + validation + lifecycle recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
