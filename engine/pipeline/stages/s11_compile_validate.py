"""P106 coarse stage `compile_validate`: compiles a validated WorldIR into a compiled
runtime package and persists it to the content-addressed artifact store.

Reads ``ctx.state["world_ir"]`` (or ``ctx.state["layout"].world``) and
``ctx.state["artifact_store"]``, calls :func:`engine.capability.compiled_package.compile_world`,
serializes the resulting :class:`world_ir.compiled_package.CompiledWorldPackage` to JSON,
and stores those bytes in the content-addressed artifact store.

Sets ``ctx.state["compiled_package"]`` to the resulting package and
``ctx.state["compiled_package_artifact_uri"]`` to its content-addressed URI, so downstream
stages (Studio, exporters, WorldStore persistence) can load it.

Skipped with an explicit reason when the capability is disabled or the WorldIR
is missing; never silently substitutes another provider or fabricates geometry.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from engine.capability.pipeline_integration import StageCapability
from engine.capability.toggle import UnknownCapability
from engine.multiengine.output_validator import validate_reconstruction_output
from engine.multiengine.provenance_validator import validate_provenance
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.toggle_wrapper import gate_stage

_CAPABILITY = StageCapability("CAP-OBJ-03", domain="semantics", depends_on=("CAP-OBJ-01",))
_OUTPUT_CAPABILITY = StageCapability("CAP-OUT-01", domain="output")


class CompileValidate:
    """Compile a validated WorldIR into a compiled runtime package.

    The compiled package is a *derived, regenerable* representation -- WorldIR remains
    the canonical source of truth. This stage never fabricates geometry: if the WorldIR
    is missing or invalid, the stage is skipped (never succeeds with placeholder data).
    """

    spec = StageSpec(
        name="compile_validate",
        version="2",
        resource_class="cpu",
        required=True,
        requires_outputs=("world_ir",),
    )

    def run(self, ctx: StageContext) -> StageResult:
        skipped = gate_stage(_CAPABILITY, ctx, self.spec)
        if skipped is not None:
            return skipped

        started = datetime.now(timezone.utc)

        # Resolve WorldIR from context: prefer the explicit key, fall back to
        # ctx.state["layout"].world used by the perception/layout stages.
        world = ctx.state.get("world_ir")
        if world is None:
            layout = ctx.state.get("layout")
            if layout is not None:
                world = getattr(layout, "world", None)
        if world is None:
            return StageResult(
                name=self.spec.name,
                status="skipped",
                inputs_hash="",
                outputs={},
                metrics={},
                warnings=["no WorldIR available for compilation"],
                error=None,
                started_at=started,
                ended_at=datetime.now(timezone.utc),
                peak_rss_mb=None,
            )

        artifact_store = ctx.state.get("artifact_store")

        try:
            from engine.capability.compiled_package import compile_world
        except Exception as exc:  # noqa: BLE001 -- compiler import failure is a hard error
            return StageResult(
                name=self.spec.name,
                status="failed",
                inputs_hash="",
                outputs={},
                metrics={},
                warnings=[f"compiler import failed: {type(exc).__name__}: {exc}"],
                error=str(exc),
                started_at=started,
                ended_at=datetime.now(timezone.utc),
                peak_rss_mb=None,
            )

        try:
            package = compile_world(world, artifact_store=artifact_store)
        except Exception as exc:  # noqa: BLE001 -- compilation failure is reported, never silently dropped
            return StageResult(
                name=self.spec.name,
                status="failed",
                inputs_hash="",
                outputs={},
                metrics={},
                warnings=[f"compilation failed: {type(exc).__name__}: {exc}"],
                error=str(exc),
                started_at=started,
                ended_at=datetime.now(timezone.utc),
                peak_rss_mb=None,
            )

        # Serialize the compiled package to JSON and store it in the content-addressed
        # artifact store so it survives process restarts and can be reloaded by Studio.
        package_json = json.dumps(
            {
                "package_id": package.package_id,
                "source_world_id": package.source_world_id,
                "source_world_version": package.source_world_version,
                "tile_size": package.tile_size,
                "cells": [
                    {
                        "key": list(c.key),
                        "entity_ids": c.entity_ids,
                        "lod0_vertices": c.lod0_vertices,
                        "lod0_faces": c.lod0_faces,
                        "lod1": c.lod1,
                        "bounds_min": c.bounds_min,
                        "bounds_max": c.bounds_max,
                    }
                    for c in package.cells
                ],
                "traceability": package.traceability,
                "unlocalized_entity_ids": package.unlocalized_entity_ids,
                "stages": [
                    {
                        "name": s.name,
                        "ok": s.ok,
                        "detail": s.detail,
                        "dropped": s.dropped,
                    }
                    for s in package.stages
                ],
                "total_entities": package.total_entities,
                "total_vertices": package.total_vertices,
                "total_faces": package.total_faces,
            },
            sort_keys=True,
        ).encode("utf-8")

        artifact_uri, artifact_digest = artifact_store.put(package_json)

        ctx.state["compiled_package"] = package
        ctx.state["compiled_package_artifact_uri"] = artifact_uri
        ctx.state["compiled_package_artifact_hash"] = artifact_digest

        # --- provenance validation (gated by toggle, never silently failing) ---
        prov_warnings: list[str] = []
        toggle = ctx.state.get("capability_toggle")
        prov_enabled = False
        if toggle is not None:
            try:
                prov_enabled = toggle.is_enabled("CAP-PROV-01")
            except UnknownCapability:
                prov_enabled = False
        if prov_enabled:
            try:
                prov_report = validate_provenance(world)
                if not prov_report.valid:
                    if prov_report.entities_without_provenance:
                        prov_warnings.append(
                            f"provenance: {len(prov_report.entities_without_provenance)} "
                            f"entity(ies) without provenance: "
                            f"{prov_report.entities_without_provenance[:5]}"
                        )
                    if prov_report.entities_with_fake_confidence:
                        prov_warnings.append(
                            f"provenance: {len(prov_report.entities_with_fake_confidence)} "
                            f"entity(ies) with fabricated confidence: "
                            f"{prov_report.entities_with_fake_confidence[:5]}"
                        )
                if prov_report.entities_without_confidence:
                    prov_warnings.append(
                        f"provenance: {len(prov_report.entities_without_confidence)} "
                        f"entity(ies) with unmeasured confidence"
                    )
            except Exception as exc:  # noqa: BLE001 -- provenance validation must never silently fail
                prov_warnings.append(
                    f"provenance validation error: {type(exc).__name__}: {exc}"
                )
        else:
            prov_warnings.append(
                "provenance validation skipped: capability CAP-PROV-01 toggled off"
            )

        # Output validation (A9): validate reconstruction output completeness and consistency
        out_enabled = False
        if toggle is not None:
            try:
                out_enabled = toggle.is_enabled("CAP-OUT-01")
            except UnknownCapability:
                out_enabled = False
        if out_enabled:
            try:
                out_report = validate_reconstruction_output(world)
                if not out_report.valid:
                    if out_report.missing_entities:
                        prov_warnings.append(
                            f"output validation: {len(out_report.missing_entities)} entity(ies) "
                            f"missing references: "
                            f"{out_report.missing_entities[:5]}"
                        )
                    if out_report.invalid_geometries:
                        prov_warnings.append(
                            f"output validation: {len(out_report.invalid_geometries)} "
                            f"invalid geometry(ies): "
                            f"{out_report.invalid_geometries[:5]}"
                        )
                    if out_report.inconsistent_coordinates:
                        prov_warnings.append(
                            f"output validation: {len(out_report.inconsistent_coordinates)} "
                            f"entity(ies) with inconsistent coordinates: "
                            f"{out_report.inconsistent_coordinates[:5]}"
                        )
            except Exception as exc:  # noqa: BLE001 -- output validation must never silently fail
                prov_warnings.append(
                    f"output validation error: {type(exc).__name__}: {exc}"
                )
        else:
            prov_warnings.append(
                "output validation skipped: capability CAP-OUT-01 toggled off"
            )

        return StageResult(
            name=self.spec.name,
            status="succeeded",
            inputs_hash="",
            outputs={
                "compiled_package_id": package.package_id,
                "compiled_package_artifact_uri": artifact_uri,
                "compiled_package_artifact_hash": artifact_digest,
                "total_entities": float(package.total_entities),
                "total_vertices": float(package.total_vertices),
                "total_faces": float(package.total_faces),
                "cells": float(len(package.cells)),
            },
            metrics={},
            warnings=prov_warnings,
            error=None,
            started_at=started,
            ended_at=datetime.now(timezone.utc),
            peak_rss_mb=None,
        )
