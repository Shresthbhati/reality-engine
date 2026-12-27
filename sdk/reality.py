"""Reality Engine public SDK (platformization campaign, Phases 1/2/80).

Before this module, every capability that exists (world compilation,
validation, diffing, physics compilation, export) was reachable only by
importing internal modules directly (`evidence.promote_planes`,
`engine.compiler.world_compiler`, `exporters.gltf.exporter`, ...). There
was no single stable surface an external application could depend on
without reaching into implementation details that are free to change.

This module is that surface: a thin, deliberately small set of
functions that call the real engine underneath -- no separate fake
runtime, no reimplementation. Every function here is a direct pass-
through to the module that actually does the work; this file adds
nothing except a stable name and a stable import path.

Scope (Phase 1 "smallest stable public core" -- grows only when a real
external need justifies it, not speculatively):
  - compile_world_from_reconstruction: evidence -> WorldIR
  - validate: WorldIR -> structured validation report
  - diff: WorldIR x WorldIR -> structured WorldDiff
  - export: WorldIR -> (content, ExportReport) for gltf/usd/blender

What this SDK explicitly does NOT do (named so it isn't mistaken for an
oversight): it does not add authentication, job queuing, a service
layer, or a plugin system -- those are separate, much larger platform
campaign phases (24, 11-13) this module makes no attempt to cover.

Physics compilation is provided by the child project
(reality-engine-child.physics), not the core SDK.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Optional, Tuple, cast

from engine.compiler.world_compiler import (
    CompileDiagnostics,
    CompileInputError,
    CompileOptions,
    WorldValidationGateError,
    compile_reconstruction_to_world,
)
from engine.orchestrator.universal_pipeline import (
    PipelineMode,
    UniversalPipeline,
    UniversalPipelineOptions,
    UniversalPipelineResult,
)
from engine.scene_graph.graph import SceneGraph
from engine.scene_graph.spatial_index import SpatialIndex
from exporters.blender.exporter import export_to_blender_script_with_report
from exporters.citygml.exporter import export_to_citygml_with_report
from exporters.cityjson.exporter import export_to_cityjson_with_report
from exporters.floorplan import (
    export_to_floorplan_dxf_with_report,
    export_to_floorplan_svg_with_report,
    export_to_multisheet_floorplan_pdf_with_report,
    export_to_room_report_pdf_with_report,
    export_to_room_schedule_csv_with_report,
)
from exporters.gis.exporter import export_to_geojson_with_report
from exporters.mesh import export_to_dae_with_report, export_to_obj_with_report, export_to_ply_with_report, export_to_stl_with_report
from exporters.gltf.exporter import export_to_gltf_with_report
from exporters.godot.exporter import export_to_tscn_with_report
from exporters.habitat.exporter import export_to_habitat_with_report
from exporters.boxes import with_explicit_placement
from exporters.profiles import PROFILES, UnknownProfileError, export_profile as _export_profile
from exporters.report import ExportReport, content_hash, describe_fidelity
from exporters.ros.exporter import export_to_sdf_with_report
from exporters.sumo.exporter import export_to_sumo_with_report
from exporters.unreal.exporter import export_to_unreal_script_with_report
from exporters.usd.exporter import export_to_usda_with_report
from world_ir.artifact_store import ArtifactStore, MemoryArtifactStore
from world_ir.diff import WorldDiff, diff_worlds
from world_ir.validation import WorldValidationReport, validate_world_ir
from world_ir.world_v1 import WorldIR

__all__ = [
    "ArtifactStore",
    "CompileInputError",
    "CompileOptions",
    "MemoryArtifactStore",
    "PipelineMode",
    "UniversalPipeline",
    "UniversalPipelineOptions",
    "UniversalPipelineResult",
    "UnsupportedExportFormatError",
    "WorldValidationGateError",
    "compile_world_from_reconstruction",
    "diff",
    "export",
    "reconstruct",
    "scene_graph",
    "spatial_index",
    "validate",
]


def _export_cityjson(world, artifact_store=None):
    """CityJSON has no artifact payloads (it serializes real-bounds
    BOX/PLANE boxes only); `artifact_store` is accepted for the uniform
    SDK signature and ignored."""
    return export_to_cityjson_with_report(world)


def _export_citygml(world, artifact_store=None):
    """CityGML has no artifact payloads (it serializes real-bounds
    BOX/PLANE boxes only); `artifact_store` is accepted for the uniform
    SDK signature and ignored."""
    return export_to_citygml_with_report(world)


def _export_glb(world, artifact_store=None):
    from dataclasses import replace

    from exporters.gltf.exporter import export_to_glb

    # the gltf report, so an unreadable mesh payload is named as skipped here too
    # ponytail: builds the glTF twice; pass the dict into export_to_glb if export time matters
    _, report = export_to_gltf_with_report(world, artifact_store)
    data = export_to_glb(world, artifact_store)
    return data, replace(report, format="glb", content_hash=content_hash(data))


def _export_usdc(world, artifact_store=None):
    """Binary OpenUSD (.usdc crate) through the real ``pxr`` library: the USDA text is opened as a stage (so it must be valid
    USD, not just plausible text) and exported. ``ImportError`` (usd-core missing) propagates with the install hint; entities
    exported/skipped are exactly the USDA exporter's."""
    import tempfile
    from pathlib import Path

    try:
        from pxr import Usd
    except ImportError as exc:
        raise ImportError("usdc export needs OpenUSD (pip install usd-core); the usda export works without it") from exc
    text, usda_report = export_to_usda_with_report(world, artifact_store)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "world.usda", Path(tmp) / "world.usdc"
        src.write_text(text, encoding="utf-8")
        stage = Usd.Stage.Open(str(src))
        if stage is None or not stage.Export(str(dst)):
            raise ValueError("OpenUSD could not open or export the generated stage")
        data = dst.read_bytes()
    return data, ExportReport(
        format="usdc", world_id=world.id, world_version=world.version, entities_exported=usda_report.entities_exported,
        entities_skipped=usda_report.entities_skipped, skip_reasons=usda_report.skip_reasons, content_hash=content_hash(data))


def _export_ifc(world, artifact_store=None):
    """IFC4 through the IfcOpenShell bridge. The bridge writes a FILE, so this adapter writes to a temporary one and
    returns its bytes. ``ImportError`` (IfcOpenShell missing) and ``IFCBridgeError`` (nothing exportable) propagate:
    an empty or absent IFC is never presented as an export. ``artifact_store`` is ignored (bounds-only, like IFC's
    extruded boxes)."""
    import tempfile
    from pathlib import Path

    from exporters.ifc_bridge import export_world_to_ifc

    with tempfile.TemporaryDirectory(prefix="re_ifc_") as tmp:
        path = Path(tmp) / "world.ifc"
        report = export_world_to_ifc(world, path)
        data = path.read_bytes()
    skipped = report.get("skipped", {})
    return data, ExportReport(
        format="ifc", world_id=world.id, world_version=world.version,
        entities_exported=tuple(report.get("written", ())), entities_skipped=tuple(skipped),
        skip_reasons=tuple(skipped.values()), content_hash=content_hash(data))


#: format name -> the exporter's _with_report function. Every entry here is a real, tested exporter -- adding an
#: entry means the format is actually implemented, never a placeholder. IFC is the one adapter: the IfcOpenShell
#: bridge writes a file, so ``_export_ifc`` round-trips it through a temporary one.
_EXPORTERS = {
    "gltf": export_to_gltf_with_report,
    "glb": _export_glb,
    "usda": export_to_usda_with_report,
    "usdc": _export_usdc,   # binary OpenUSD via pxr; needs usd-core (ImportError with the install hint if absent)
    "blender": export_to_blender_script_with_report,
    "cityjson": _export_cityjson,
    "citygml": _export_citygml,
    "ifc": _export_ifc,   # needs IfcOpenShell: ImportError if absent, IFCBridgeError if nothing is exportable
    # box-based world compilers (exporters/boxes.py). Structure-validated by tests; none has been loaded into its
    # target runtime on the build machine (see each module docstring).
    "geojson": export_to_geojson_with_report,   # GIS footprints, local metres unless an origin is supplied
    "sdf": export_to_sdf_with_report,           # ROS / Gazebo world
    "tscn": export_to_tscn_with_report,         # Godot 4 scene
    "unreal": export_to_unreal_script_with_report,  # Unreal Editor Python script
    "sumo": export_to_sumo_with_report,         # JSON {filename: text}: netconvert node + edge files
    "habitat": export_to_habitat_with_report,   # JSON {filename: text}: stage bundle
    # F8: 2D plan and report, read from the same canonical WorldIR. Dimensions carry their D1 state.
    "floorplan_svg": export_to_floorplan_svg_with_report,
    "floorplan_dxf": export_to_floorplan_dxf_with_report,
    "room_report_pdf": export_to_room_report_pdf_with_report,
    "room_schedule_csv": export_to_room_schedule_csv_with_report,  # T-2.3: one row per room, numbers equal the report
    "multisheet_floorplan_pdf": export_to_multisheet_floorplan_pdf_with_report,
    "floorplan_pdf": export_to_multisheet_floorplan_pdf_with_report,
    # Standard 3D mesh formats (Task 9.3 & T-2.4)
    "dae": export_to_dae_with_report,
    "obj": export_to_obj_with_report,
    "ply": export_to_ply_with_report,
    "stl": export_to_stl_with_report,
}

#: formats whose content is a JSON object {filename: text} that must be written as FILES, not as one document
BUNDLE_FORMATS = frozenset({"sumo", "habitat"})


class UnsupportedExportFormatError(ValueError):
    """Raised by export() for any format name not in _EXPORTERS -- an
    explicit, typed failure (platformization campaign rule: "no generic
    success objects containing error strings"), never a silent no-op."""


def compile_world_from_reconstruction(
    reconstruction_result, options: Optional[CompileOptions] = None,
) -> Tuple[WorldIR, CompileDiagnostics]:
    """Evidence -> WorldIR. Direct pass-through to
    engine.compiler.world_compiler.compile_reconstruction_to_world();
    see that function's docstring for the full pipeline and error modes
    (CompileInputError, WorldValidationGateError)."""
    return compile_reconstruction_to_world(reconstruction_result, options)


def validate(world: WorldIR) -> WorldValidationReport:
    """WorldIR -> structured validation report. Direct pass-through to
    world_ir.validation.validate_world_ir()."""
    return validate_world_ir(world)


def diff(before: WorldIR, after: WorldIR) -> WorldDiff:
    """Deterministic structural diff between two WorldIR snapshots.
    Direct pass-through to world_ir.diff.diff_worlds()."""
    return diff_worlds(before, after)


def spatial_index(world: WorldIR) -> SpatialIndex:
    """WorldIR -> SpatialIndex (nearest/within_radius/within_region queries).
    Direct pass-through to engine.scene_graph.spatial_index.SpatialIndex.
    A snapshot of `world` at call time; rebuild after edits."""
    return SpatialIndex(world)


def scene_graph(world: WorldIR) -> SceneGraph:
    """WorldIR -> SceneGraph (relationship queries: contents_of,
    container_of, edges_from/to). Direct pass-through to
    engine.scene_graph.graph.SceneGraph."""
    return SceneGraph(world)


def export(world: WorldIR, format: str, artifact_store: Optional[ArtifactStore] = None, *, gate: bool = False):
    """WorldIR -> (content, ExportReport) for `format` in {"gltf", "usda",
    "blender", "cityjson", "citygml", "ifc", "geojson", "sdf", "tscn", "unreal", "sumo", "habitat"}. Raises
    UnsupportedExportFormatError for anything else -- the SDK never
    silently no-ops on an unknown format.

    `artifact_store`, when given, lets the gltf/usda/blender exporters
    emit real per-entity geometry (world_ir/geometry_data.py's
    PointCloudData / MeshData) instead of the placeholder cube for any
    entity whose Geometry resolves through it -- see
    exporters/gltf/exporter.py, exporters/usd/exporter.py,
    exporters/blender/exporter.py. The cityjson/citygml exporters are
    bounds-only and ignore it. All accept the same parameter shape, so
    it is threaded through uniformly."""
    exporter_fn = _EXPORTERS.get(format)
    if exporter_fn is None:
        raise UnsupportedExportFormatError(
            f"unsupported export format {format!r}; supported: {sorted(_EXPORTERS)}"
        )
    if gate:
        # An export is read as a claim: refuse it (PolicyBlockedError, .issues says why) rather than emit a world
        # with an impossible relationship, non-finite coordinates or a unit/scale contradiction. Opt-in so existing
        # callers keep their behaviour; payload checks run when the artifact store is supplied.
        from world_ir.validation import validate_world_ir as _validate
        from world_ir.validation_policy import require as _require

        _require(_validate(world, artifact_store=artifact_store), "export")
    content, report = exporter_fn(with_explicit_placement(world), artifact_store)
    return content, describe_fidelity(report, world)


#: single-document export format names accepted by `export()`
EXPORT_FORMATS = frozenset(_EXPORTERS)

#: game-ready profile names (multi-file bundles, content is ``{filename: bytes}``); see exporters/profiles.py
EXPORT_PROFILES = frozenset(PROFILES)


def reconstruct(
    media: Any,
    options: Optional[UniversalPipelineOptions] = None,
    **kwargs,
) -> UniversalPipelineResult:
    """Photos, video files, EvidencePackages or evidence items -> WorldIR, through the production ladder
    (``engine.pipeline.progressive.run_progressive``, the same entry the job runner calls).

    A field the ladder does not produce is None: ``spatial_inference`` and ``reconstruction_result`` always,
    ``compile_diagnostics`` when no multi-view model was built. Options the ladder has no input for are listed in
    ``telemetry["ignored_options"]``. An injected ``backends[0]`` runs like the job runner's test backend: no depth,
    perception, mesh or detail models, no indoor/outdoor scene gate, and pixels are not inspected."""
    from engine.core.device import select_device
    from engine.pipeline import progressive
    from engine.pipeline.open_vocab_furniture import item_path
    from engine.pipeline.vertical_slice import VerticalSliceOptions
    from evidence.image_check import ImageFacts, inspect_image

    opts = options or UniversalPipelineOptions(**kwargs)
    started = time.perf_counter()
    package, items = UniversalPipeline._ingest_media(media, opts, cast("Any", None))
    inputs = [
        progressive.EvidenceInput(item=i, name=item_path(i).name, path=item_path(i),
                                  facts=ImageFacts(ok=True, evidence_class="photograph_unverified",
                                                   class_basis="injected backend: pixels not inspected")
                                  if opts.backends else inspect_image(item_path(i)))
        for i in items
    ]
    baselines: tuple = ()
    if opts.scale_reference:
        ref = opts.scale_reference  # its ids may be file names or paths
        ids = {str(i.source_uri): i.id for i in items} | {item_path(i).name: i.id for i in items}
        baselines = (dataclasses.replace(ref, evidence_id_a=ids.get(ref.evidence_id_a, ref.evidence_id_a),
                                         evidence_id_b=ids.get(ref.evidence_id_b, ref.evidence_id_b)),)
    injected: dict[str, Any] = {}
    if opts.backends:
        injected = dict(reconstruction_backend=opts.backends[0], depth_model=None, perception_model=None,
                        mesh_enabled=False, detail_enabled=False, scene_gate=False)
    vs_options = VerticalSliceOptions(seed=opts.seed, measured_baselines=baselines, **injected)
    prog = progressive.run_progressive(inputs, vs_options=vs_options, depth_model=vs_options.depth_model or "DPT_Hybrid")

    default = UniversalPipelineOptions()
    ignored = [n for n in ("mode", "work_dir", "enable_spatial_reasoning", "enable_materials",
                           "enable_fine_grained_perception", "enable_validation_gate", "compile_options")
               if getattr(opts, n) != getattr(default, n)]
    if opts.backends and len(opts.backends) > 1:
        ignored.append("backends[1:]")
    return UniversalPipelineResult(
        world=cast("WorldIR", prog.world),
        validation_report=validate_world_ir(cast("WorldIR", prog.world)),
        compile_diagnostics=cast("Any", prog.vs_result).compile if prog.vs_result is not None else None,
        evidence_package=package,
        scale_state=cast("Any", prog.scale_state),
        telemetry={
            "stages": dict(prog.stage_facts), "attempts": prog.attempts, "level": prog.level,
            "degraded": prog.degraded, "excluded": prog.excluded, "ignored_options": ignored,
            "device": select_device().device, "total_runtime_s": round(time.perf_counter() - started, 3),
        },
    )


def export_profile(world: WorldIR, name: str, artifact_store: Optional[ArtifactStore] = None):
    """WorldIR -> ({filename: bytes}, ExportReport) for a game-ready profile (currently "godot": world.glb +
    manifest.json + scene.tscn). Raises UnknownProfileError (a ValueError) for any other name."""
    files, report = _export_profile(with_explicit_placement(world), name, artifact_store)
    return files, describe_fidelity(report, world)
