"""P106 coarse stage `compile_validate`: build and validate the world, then compile it.

One path: the host segment (``ctx.state["segments"]["compile_validate"]``) builds, validates and stores the WorldIR and
leaves it in ``ctx.state["world_ir"]``; this stage then compiles the runtime package from that same world
(:func:`world_ir.compiled_package.compile_world`), stores it content-addressed and publishes
``ctx.state["compiled_package_artifact_uri"]`` (``sha256://``). A missing segment or a failure in either step fails the
stage; it is never reported as succeeded without a world.
"""

from __future__ import annotations

import json

from engine.capability.pipeline_integration import StageCapability
from engine.capability.toggle import UnknownCapability
from engine.multiengine.output_validator import validate_reconstruction_output
from engine.multiengine.provenance_validator import validate_provenance
from engine.pipeline.stages.base import StageContext, StageResult, StageSpec
from engine.pipeline.stages.content_store import store_bytes
from engine.pipeline.stages.registry import SegmentStage
from engine.pipeline.stages.toggle_wrapper import gate_stage

_CAPABILITY = StageCapability("CAP-OBJ-03", domain="semantics", depends_on=("CAP-OBJ-01",))
_OUTPUT_CAPABILITY = StageCapability("CAP-OUT-01", domain="output")


class CompileValidate(SegmentStage):
    """Build + validate the WorldIR (host segment), then compile the derived, regenerable runtime package from it."""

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

        result = super().run(ctx)
        world = ctx.state.get("world_ir")
        if world is None:
            raise RuntimeError("compile_validate: the host segment published no WorldIR")

        from world_ir.compiled_package import compile_world, package_to_dict

        package = compile_world(world, artifact_store=ctx.state.get("artifact_store"))
        artifact_digest, _ = store_bytes(json.dumps(package_to_dict(package), sort_keys=True).encode("utf-8"))
        artifact_uri = f"sha256://{artifact_digest}"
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

        result.outputs.update(
            compiled_package_id=package.package_id,
            compiled_package_artifact_uri=artifact_uri,
            compiled_package_artifact_hash=artifact_digest,
        )
        result.metrics.update(
            total_entities=float(package.total_entities),
            total_vertices=float(package.total_vertices),
            total_faces=float(package.total_faces),
            cells=float(len(package.cells)),
        )
        result.warnings.extend(prov_warnings)
        return result
