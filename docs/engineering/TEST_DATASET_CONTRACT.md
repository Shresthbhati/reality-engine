# Test Dataset Prerequisite Contract

This document is the single source of truth for which tests need which
on-disk datasets. It is enforced by `tests/test_dataset_contract.py` and
read by the CI registry (`scripts/ci_test_registry.py`) which classifies
every file that references `datasets/<name>` as `physical-data`.

## Rule (TEST_ENVIRONMENT_CONTRACT section 4)

> Physical-data tests never substitute synthetic data: no dataset means
> **skip** (default CI) or **fail** (`RE_STRICT_REQUIREMENTS=1`), never
> a fake pass. A test that reads `datasets/<name>` must declare
> `@pytest.mark.requires("dataset:<name>")`.

## Datasets in this checkout

| dataset | contents | kind | tests that read it |
|---|---|---|---|
| `datasets/south_building` | 32 real photographs of a building facade + sparse COLMAP reconstruction + per-run JSONs | real photos | test_release_gate.py, test_progressive_product_journey.py, test_golden_workflow_south_building.py, test_real_session_adoption_journey.py, test_acceptance_p018.py, test_real_photo_acceptance.py (notes synthetic), test_system_runtime_proof.py, test_bad_evidence_real.py, test_camera_degeneracy.py, test_detail_subdivision.py, test_dimension_gates.py, test_interior_invariants.py, test_lightglue_superglue_inference.py, test_lightglue_disk.py, test_multiengine_evidence_flow.py, test_production_job_real_files.py, test_registration_diagnostics.py, test_a5_segmentation_and_mask_geometry.py, test_a5_pipeline_world_and_experiments.py, test_a4_datasets_and_ground_truth.py, test_golden_world_suite.py |
| `datasets/real_room_capture` | synthetic room renders (flat shapes; NOT photographs) | synthetic renders | test_real_photo_acceptance.py, test_real_image_integration.py, test_real_perception_benchmark.py, test_golden_e2e_workflow.py, test_golden_stage_contribution.py, test_system_runtime_proof.py |
| `datasets/room_capture` | pipeline output (worldir.json, planes/entities) | processed output | test_cli_compile.py, test_frontend_no_fake_state.py |
| `datasets/city_osm` | south_building_campus.osm (real OSM extract) + MANIFEST.json | real map data | test_city_import.py |
| `datasets/gt_perception_benchmark` | annotations.json (ground-truth boxes/relations) | perception GT | test_gt_benchmark.py, test_perception_expanded_eval.py |
| `datasets/scene_disjoint_evaluation` | evaluation fixtures | evaluation | (referenced, audit needed) |
| `datasets/gt_perception_benchmark` | see above | see above | see above |

## Categorisation used by the CI registry

`scripts/ci_test_registry.py` flags any file whose source text contains
`datasets/<name>` as `physical-data: yes`. Under
`RE_STRICT_REQUIREMENTS=1` such a file fails when the dataset is absent;
under default CI it skips with the missing capability named.

## How to add a dataset dependency

1. Place the data under `datasets/<name>/` and record it in
   `datasets/<name>/MANIFEST.json` (sha256 + file list).
2. Add `@pytest.mark.requires("dataset:<name>")` to the test module
   (or per-test marker).
3. Add a row to the table above and update
   `tests/test_dataset_contract.py` if the mapping changes.
4. Regenerate the registry: `python scripts/ci_test_registry.py` then
   `--check`.

## What is NOT a dataset

* `tests/fixtures/*` — generated in-test, synthetic stand-ins
  (`tests/fixtures/deterministic.py`, `tests/benchmark_dataset_fixtures.py`).
  These prove parser/layout behaviour only, never physical accuracy.
* `datasets/south_building/runs/*` — per-run measurement outputs, not
  inputs; they are recorded evidence, not a prerequisite.

## Open item

Six measured rooms are configured under `benchmarks/measured_rooms/` but
none has verified physical photos
(`dataset_verification_report.json`: `total_verified: 0`). No
dimensional-accuracy test may read them as ground truth until a human
capture + laser measure verifies them (RELEASE.md "Should pass" box).
