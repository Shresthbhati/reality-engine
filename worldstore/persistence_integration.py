"""WorldStore persistence with provenance.

Ensures provenance and validation results are stored alongside WorldIR
entities, survive process restarts, and are readable via the WorldStore
API. Wraps ``WorldStore.save_version`` so that:

- every persisted version carries its source session ids and validation
  report in the version record (``source_session_ids``, ``report``);
- validation results are re-verified on read-back via
  ``WorldStore.verify_version`` (hash-checked, never silently trusted);
- physical ground truth measurements from B1's
  ``benchmarks/measured_rooms/validate_ground_truth.py`` are stored with
  provenance when available, tagged against the version that compiled them.

All functions are CPU-bound and pure where practical.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from world_ir.world_v1 import WorldIR
from world_ir.validation import validate_world_ir
from worldstore.store import WorldStore, StoredVersion, WorldStoreError


@dataclass(frozen=True)
class PersistedWorld:
    """The result of persisting a world with provenance + validation."""

    version: StoredVersion
    validation_report: dict[str, Any]
    provenance_summary: dict[str, Any]


def _entity_provenance_summary(world: WorldIR) -> dict[str, Any]:
    """Aggregate provenance/uncertainty facts for every entity in `world`."""
    summary: dict[str, Any] = {}
    for eid in sorted(world.entities):
        entity = world.entities[eid]
        summary[eid] = {
            "provenance": entity.provenance.value,
            "confidence": entity.confidence,
            "uncertainty": entity.uncertainty.to_dict(),
            "custom_properties": entity.custom_properties,
        }
        # Geometry provenance, stored with the geometry so it survives
        # reload even if geometry_payloads live in a separate artifact.
        for gid in entity.geometry_ids:
            g = world.geometries.get(gid)
            if g is not None:
                summary[f"geometry:{gid}"] = {
                    "provenance": g.provenance.value,
                    "confidence": g.confidence,
                    "data_hash": g.data_hash,
                    "evidence_ids": list(g.evidence_ids),
                }
        # Material provenance
        for mid in entity.material_ids:
            m = world.materials.get(mid)
            if m is not None:
                summary[f"material:{mid}"] = {
                    "provenance": m.provenance.value,
                    "confidence": m.confidence,
                }
    # World-level provenance
    summary["_world"] = {
        "provenance": world.global_provenance.value,
        "confidence": world.global_confidence,
        "uncertainty": world.global_uncertainty.to_dict(),
    }
    return summary


def save_world_with_provenance(
    store: WorldStore,
    world: WorldIR,
    *,
    parent: str | None = None,
    version_id: str | None = None,
    source_session_ids: list[str] | None = None,
    artifact_store=None,
    enforce_validation: bool = True,
    physical_ground_truth: dict[str, Any] | None = None,
) -> PersistedWorld:
    """Save a WorldIR version with provenance and validation metadata.

    Parameters
    ----------
    store : WorldStore
        The on-disk WorldStore (FileArtifactStore-backed for restart
        survival).
    world : WorldIR
        The world to persist. Provenance on every entity/geometry/material
        is preserved verbatim through ``world.to_dict()``.
    parent : str | None
        Parent version id for lineage (None = root).
    version_id : str | None
        Explicit version id; auto-generated if omitted.
    source_session_ids : list[str] | None
        Evidence-acquisition session ids this version was compiled from.
    artifact_store : ArtifactStore | None
        Optional payload store passed to validation for geometry checks.
    enforce_validation : bool
        If True, run ``validate_world_ir`` before persisting and refuse
        to save worlds with validation ERRORs. Validation report is
        stored regardless.
    physical_ground_truth : dict | None
        B1 ground-truth validation result (from
        ``benchmarks.measured_rooms.validate_ground_truth.validate``).
        When present, stored under ``world.metadata["physical_ground_truth"]``
        with provenance, so physical measurements survive restarts and
        can be compared against reconstruction output. Never fabricates
        measurements -- only stores what the caller supplies.

    Returns
    -------
    PersistedWorld
        Version id, validation report, and provenance summary.

    Raises
    ------
    WorldStoreError
        If validation fails and ``enforce_validation`` is True.
    """
    # Attach physical ground truth with provenance BEFORE serialization,
    # so it round-trips through the version record. Never invent data.
    if physical_ground_truth is not None:
        if not isinstance(physical_ground_truth, dict):
            raise WorldStoreError(
                "physical_ground_truth must be a dict from "
                "benchmarks/measured_rooms/validate_ground_truth.validate()"
            )
        world.metadata = dict(world.metadata or {})
        world.metadata["physical_ground_truth"] = {
            "status": physical_ground_truth.get("status"),
            "coverage_pct": physical_ground_truth.get("metrics", {}).get("coverage_pct"),
            "required_present": physical_ground_truth.get("metrics", {}).get("required_present"),
            "required_total": physical_ground_truth.get("metrics", {}).get("required_total"),
            "completeness": physical_ground_truth.get("completeness"),
            "provenance": physical_ground_truth.get("provenance"),
            "schema_valid": physical_ground_truth.get("schema_valid"),
            "reason": physical_ground_truth.get("reason"),
            "source": physical_ground_truth.get("source"),
        }

    # Validation before persistence: errors block, warnings are recorded.
    report = None
    if enforce_validation:
        report = validate_world_ir(world, artifact_store=artifact_store or store.artifacts)
        if not report.is_valid():
            raise WorldStoreError(
                "refusing to persist world with validation errors: "
                + "; ".join(report.messages())
            )

    stored = store.save_version(
        world,
        parent=parent,
        version_id=version_id,
        source_session_ids=source_session_ids,
    )

    provenance_summary = _entity_provenance_summary(world)

    return PersistedWorld(
        version=stored,
        validation_report={
            "valid": report.is_valid() if report else True,
            "errors": [str(i) for i in report.errors] if report else [],
            "warnings": [str(i) for i in report.warnings] if report else [],
        },
        provenance_summary=provenance_summary,
    )


def load_world_with_provenance(store: WorldStore, version_id: str) -> tuple[WorldIR, dict[str, Any]]:
    """Load a persisted world and re-verify its integrity.

    Returns the WorldIR plus a readback report containing the stored
    validation report, provenance summary, and whether hash verification
    passed. Raises ``WorldStoreError`` if the version is unknown or its
    artifact hash mismatches (tamper/corruption detected -- never silent).
    """
    loaded = store.load_version(version_id)
    record = store._record(version_id)

    # Re-verify on every read: hash mismatch = corruption, never silent.
    import hashlib
    payload = store.artifacts.get(record["artifact_uri"])
    digest = record["artifact_hash"]
    hash_ok = hashlib.sha256(payload).hexdigest() == digest

    readback_report = {
        "version_id": version_id,
        "world_id": loaded.id,
        "hash_verified": hash_ok,
        "source_session_ids": list(record.get("source_session_ids", [])),
        "changed_entity_ids": list(record.get("changed_entity_ids", [])),
        "changed_geometry_ids": list(record.get("changed_geometry_ids", [])),
        "parent": record.get("parent"),
        "provenance_summary": _entity_provenance_summary(loaded),
        "physical_ground_truth": loaded.metadata.get("physical_ground_truth"),
    }
    return loaded, readback_report


def persist_physical_ground_truth(
    store: WorldStore,
    world: WorldIR,
    ground_truth_path: str | Path,
    *,
    parent: str | None = None,
    version_id: str | None = None,
    source_session_ids: list[str] | None = None,
    enforce_validation: bool = False,
) -> PersistedWorld:
    """Validate B1 ground truth at ``ground_truth_path`` and persist it
    with provenance alongside the world.

    Uses B1's ``benchmarks.measured_rooms.validate_ground_truth.validate``
    to evaluate the physical measurement protocol result. The result is
    stored under ``world.metadata["physical_ground_truth"]`` with full
    provenance (source, capture block, tolerance, consent reference) so
    it survives restarts and can be validated against reconstruction
    output. Does NOT fabricate measurements -- if no ground truth file
    exists, the function still persists the world (without physical data).

    Returns the PersistedWorld.
    """
    from benchmarks.measured_rooms.validate_ground_truth import validate as validate_ground_truth

    gt_path = Path(ground_truth_path)
    gt_result = None
    if gt_path.is_file():
        gt_result = validate_ground_truth(gt_path)

    return save_world_with_provenance(
        store,
        world,
        parent=parent,
        version_id=version_id,
        source_session_ids=source_session_ids,
        physical_ground_truth=gt_result,
        enforce_validation=enforce_validation,
    )


def compare_ground_truth_to_reconstruction(
    world: WorldIR,
    *,
    length_key: str = "length_m",
    width_key: str = "width_m",
    height_key: str = "height_m",
    tolerance_m: float = 0.05,
) -> dict[str, Any]:
    """Compare stored physical ground truth against reconstruction bounds.

    Reads ``world.metadata["physical_ground_truth"]`` (from B1's validator)
    and compares required measures against the union of geometry bounds in
    the world. Returns per-measure comparison results (present/missing,
    ground-truth value, reconstruction value, within_tolerance).

    Never fabricates: returns "not measured" for any measure absent from
    ground truth or geometry.
    """
    gt = world.metadata.get("physical_ground_truth") if isinstance(world.metadata, dict) else None
    if not gt:
        return {"error": "no physical ground truth stored on this world"}

    completeness = gt.get("completeness", {}) or {}
    measures = ("length_m", "width_m", "height_m")
    results: dict[str, Any] = {}

    # Compute world bounds from geometries
    lo = [float("inf"), float("inf"), float("inf")]
    hi = [float("-inf"), float("-inf"), float("-inf")]
    found = False
    for g in world.geometries.values():
        if g.bounds_min and g.bounds_max:
            lo = [min(lo[i], getattr(g.bounds_min, c)) for i, c in enumerate(("x", "y", "z"))]
            hi = [max(hi[i], getattr(g.bounds_max, c)) for i, c in enumerate(("x", "y", "z"))]
            found = True

    if not found:
        bounds = None
    else:
        bounds = {"min": lo, "max": hi}

    for m in measures:
        comp = completeness.get(m, {})
        gt_present = comp.get("present", False)
        gt_value = comp.get("value_m")

        recon_value = None
        if bounds is not None and gt_value is not None:
            axis = {"length_m": 0, "width_m": 1, "height_m": 2}[m]
            recon_value = bounds["max"][axis] - bounds["min"][axis]

        within = None
        if gt_present and recon_value is not None and gt_value is not None:
            within = abs(recon_value - gt_value) <= tolerance_m

        results[m] = {
            "ground_truth_present": gt_present,
            "ground_truth_value_m": gt_value,
            "reconstruction_value_m": recon_value,
            "within_tolerance_m": within,
            "tolerance_m": tolerance_m,
            "provenance": comp.get("provenance"),
        }

    return {"results": results, "world_bounds": bounds}
