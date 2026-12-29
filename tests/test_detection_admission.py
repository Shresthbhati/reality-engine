"""B1-S4: provider admission records for detection/segmentation models.

Pure metadata tests: no model loading, no downloads, no GPU inference.
"""

from perception.detection.provider_admission import (
    VRAM_CEILING_MB,
    admission_completeness,
    all_provider_admission_records,
    providers_over_vram_ceiling,
    providers_within_vram_ceiling,
    vram_ceiling_report,
)

EXPECTED_IDS = {
    "grounding_dino_tiny",
    "florence2_base",
    "owlv2_base",
    "sam_vit_b",
    "sam2_1_hiera_small",
}

VALID_STAGES = {
    "DISCOVERED",
    "SOURCE VERIFIED",
    "LICENCE VERIFIED",
    "CHECKPOINT VERIFIED",
    "INSTALLED",
    "LOAD VERIFIED",
    "INFERENCE VERIFIED",
    "OUTPUT VALIDATED",
    "ADAPTER INTEGRATED",
    "BENCHMARKED",
    "PRODUCTION APPROVED",
    "BLOCKED",
    "REJECTED",
}

VALID_INTEGRATION = {"registry-only", "adapter", "wired"}


def _records():
    return all_provider_admission_records()


def test_all_expected_providers_present():
    ids = {r.id for r in _records()}
    assert EXPECTED_IDS <= ids


def test_record_fields_match_spec():
    for r in _records():
        assert r.id
        assert r.name
        assert r.task in ("detection", "segmentation")
        assert r.architecture
        assert r.weight_licence
        assert r.weight_licence_commercial_ok is not None
        assert r.code_licence
        assert r.input_resolution
        assert r.output_convention
        assert r.admission_stage in VALID_STAGES
        assert r.integration_status in VALID_INTEGRATION


def test_metadata_is_complete():
    comp = admission_completeness()
    assert comp["total"] == len(EXPECTED_IDS)
    assert comp["complete"] == comp["total"]
    assert comp["incomplete"] == 0
    assert comp["completeness_ratio"] == 1.0


def test_commercial_ok_matches_established_licences():
    for r in _records():
        assert r.weight_licence_commercial_ok is True
        assert r.weight_licence in ("Apache-2.0", "MIT")


def test_no_provider_is_production_approved_gpu_locked():
    for r in _records():
        assert r.admission_stage != "PRODUCTION APPROVED"


def test_all_providers_have_a_blocker():
    for r in _records():
        assert r.blocker, f"{r.id} must record why it cannot advance"


def test_all_providers_fit_vram_ceiling():
    over = providers_over_vram_ceiling()
    assert over == []
    within = providers_within_vram_ceiling()
    assert len(within) == len(EXPECTED_IDS)


def test_vram_headroom_non_negative():
    report = vram_ceiling_report()
    assert report["vram_ceiling_mb"] == VRAM_CEILING_MB
    for r in _records():
        entry = report["per_provider"][r.id]
        assert entry["fits_ceiling"] is True
        assert entry["headroom_mb"] is not None
        assert entry["headroom_mb"] >= 0


def test_records_json_serialisable():
    import json

    for r in _records():
        payload = r.to_dict()
        assert payload["fits_vram_ceiling"] is True
        assert payload["vram_ceiling_mb"] == VRAM_CEILING_MB
        json.dumps(payload)


def test_admission_stage_counts_sum_to_total():
    from perception.detection.provider_admission import admission_stage_counts

    counts = admission_stage_counts()
    assert sum(counts.values()) == len(_records())
