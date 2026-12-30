"""P106 coarse stage `compile_validate`: compiles a validated WorldIR into a compiled
runtime package and persists it to the content-addressed artifact store.

Two entry paths are supported, and both may run in one attempt:

1. The host-supplied segment (``ctx.state["segments"]["compile_validate"]``, production
   jobs): it owns validation, architectural constraints, room-geometry coherence and the
   stored ``world_ir`` artifact. Its warnings, metrics and outputs are passed through;
   an exception it raises is recorded in ``ctx.state["stage_exc"]`` and re-raised
   unchanged (same contract as :class:`engine.pipeline.stages.registry.SegmentStage`).
2. An explicit WorldIR in ``ctx.state["world_ir"]`` (or ``ctx.state["layout"].world``):
   it is serialized and stored as the ``world_ir`` output, compiled with
   :func:`world_ir.compiled_package.compile_world`, and the package is serialized to
   JSON in the content-addressed artifact store.

Sets ``ctx.state["compiled_package"]`` to the resulting package and
``ctx.state["compiled_package_artifact_uri"]`` to its content-addressed URI when a
WorldIR was compiled.

Skipped with an explicit reason when the capability is disabled or no WorldIR is
available; never silently substitutes another provider or fabricates geometry.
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


def _result(spec: StageSpec, status: str, started: datetime, *, outputs: dict | None = None,
            metrics: dict | None = None, warnings: list[str] | None = None,
            error: str | None = None) -> StageResult:
    return StageResult(
        name=spec.name,
        status=status,  # type: ignore[arg-type]
        inputs_hash="",
        outputs=dict(outputs or {}),
        metrics=dict(metrics or {}),
        warnings=list(warnings or []),
        error=error,
        started_at=started,
        ended_at=datetime.now(timezone.utc),
        peak_rss_mb=None,
    )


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

        # 1. Host-supplied segment (production job path).
        outputs: dict[str, str] = {}
        metrics: dict[str, float] = {}
        warnings: list[str] = []
        segment = (ctx.state.get("segments") or {}).get(self.spec.name)
        if segment is not None:
            ctx.check_cancel()  # an abandoned attempt must not start the host segment
            try:
                report = segment(ctx)
            except Exception as exc:
                ctx.state["stage_exc"] = exc  # runner re-raises the ORIGINAL exception
                raise
            ctx.check_cancel()  # abandoned while the segment ran: never publish its report
            outputs.update(report.outputs)
            metrics.update(report.metrics)
            warnings.extend(report.warnings)

        # 2. Resolve WorldIR from context: prefer the explicit key, fall back to
        # ctx.state["layout"].world used by the perception/layout stages.
        world = ctx.state.get("world_ir")
        if world is None:
            layout = ctx.state.get("layout")
            if layout is not None:
                world = getattr(layout, "world", None)

        if segment is None and world is None:
            return _result(self.spec, "skipped", started,
                           warnings=["no WorldIR available for compilation"])

        if world is not None:
            artifact_store = ctx.state.get("artifact_store")

            # Publish the canonical world bytes so ``world_ir`` output always resolves.
            if "world_ir" not in outputs:
                try:
                    from engine.pipeline.stages.content_store import store_bytes

                    world_bytes = json.dumps(world.to_dict(), sort_keys=True, default=str).encode("utf-8")
                    world_sha, _ = store_bytes(world_bytes)
                    outputs["world_ir"] = world_sha
                except Exception as exc:  # noqa: BLE001 -- report, never fake an output
                    return _result(self.spec, "failed", started,
                                   warnings=[f"world artifact store failed: {type(exc).__name__}: {exc}"],
                                   error=str(exc))

            try:
                from world_ir.compiled_package import compile_world
            except Exception as exc:  # noqa: BLE001 -- compiler import failure is a hard error
                return _result(self.spec, "failed", started,
                               warnings=[f"compiler import failed: {type(exc).__name__}: {exc}"],
                               error=str(exc))

            try:
                package = compile_world(world, artifact_store=artifact_store)
            except Exception as exc:  # noqa: BLE001 -- compilation failure is reported, never silently dropped
                return _result(self.spec, "failed", started,
                               warnings=[f"compilation failed: {type(exc).__name__}: {exc}"],
                               error=str(exc))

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
                        {"name": s.name, "ok": s.ok, "detail": s.detail, "dropped": s.dropped}
                        for s in package.stages
                    ],
                    "total_entities": package.total_entities,
                    "total_vertices": package.total_vertices,
                    "total_faces": package.total_faces,
                },
                sort_keys=True,
            ).encode("utf-8")

            if artifact_store is not None:
                artifact_uri, artifact_digest = artifact_store.put(package_json)
            else:
                try:
                    from engine.pipeline.stages.content_store import store_bytes

                    artifact_digest, _ = store_bytes(package_json)
                    artifact_uri = f"sha256://{artifact_digest}"
                except Exception as exc:  # noqa: BLE001
                    return _result(self.spec, "failed", started,
                                   warnings=[f"compiled package store failed: {type(exc).__name__}: {exc}"],
                                   error=str(exc))

            ctx.state["compiled_package"] = package
            ctx.state["compiled_package_artifact_uri"] = artifact_uri
            ctx.state["compiled_package_artifact_hash"] = artifact_digest

            outputs.update({
                "compiled_package_id": package.package_id,
                "compiled_package_artifact_uri": artifact_uri,
                "compiled_package_artifact_hash": artifact_digest,
            })
            metrics.update({
                "total_entities": float(package.total_entities),
                "total_vertices": float(package.total_vertices),
                "total_faces": float(package.total_faces),
                "cells": float(len(package.cells)),
            })

            # --- provenance validation (gated by toggle, never silently failing) ---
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
                            warnings.append(
                                f"provenance: {len(prov_report.entities_without_provenance)} "
                                f"entity(ies) without provenance: "
                                f"{prov_report.entities_without_provenance[:5]}"
                            )
                        if prov_report.entities_with_fake_confidence:
                            warnings.append(
                                f"provenance: {len(prov_report.entities_with_fake_confidence)} "
                                f"entity(ies) with fabricated confidence: "
                                f"{prov_report.entities_with_fake_confidence[:5]}"
                            )
                    if prov_report.entities_without_confidence:
                        warnings.append(
                            f"provenance: {len(prov_report.entities_without_confidence)} "
                            f"entity(ies) with unmeasured confidence"
                        )
                except Exception as exc:  # noqa: BLE001 -- provenance validation must never silently fail
                    warnings.append(f"provenance validation error: {type(exc).__name__}: {exc}")
            else:
                warnings.append("provenance validation skipped: capability CAP-PROV-01 toggled off")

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
                            warnings.append(
                                f"output validation: {len(out_report.missing_entities)} entity(ies) "
                                f"missing references: {out_report.missing_entities[:5]}"
                            )
                        if out_report.invalid_geometries:
                            warnings.append(
                                f"output validation: {len(out_report.invalid_geometries)} "
                                f"invalid geometry(ies): {out_report.invalid_geometries[:5]}"
                            )
                        if out_report.inconsistent_coordinates:
                            warnings.append(
                                f"output validation: {len(out_report.inconsistent_coordinates)} "
                                f"entity(ies) with inconsistent coordinates: "
                                f"{out_report.inconsistent_coordinates[:5]}"
                            )
                except Exception as exc:  # noqa: BLE001 -- output validation must never silently fail
                    warnings.append(f"output validation error: {type(exc).__name__}: {exc}")
            else:
                warnings.append("output validation skipped: capability CAP-OUT-01 toggled off")

        return _result(self.spec, "degraded" if warnings else "succeeded", started,
                       outputs=outputs, metrics=metrics, warnings=warnings)
