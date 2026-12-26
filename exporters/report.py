"""Structured export report shared by every WorldIR exporter (studio
campaign Phase 7: "Generate an export report ... entities exported,
entities skipped, warnings, deterministic export hash").

Before this module, `exporters/gltf/exporter.py`, `exporters/usd/exporter.py`,
and `exporters/blender/exporter.py` each silently skipped entities with
no transform or no exportable geometry -- correct behavior (documented
in their own docstrings), but invisible to a caller: nothing told you
*which* entities were skipped or *why*, and there was no way to verify
two export runs produced byte-identical output without diffing the raw
file yourself.

`ExportReport` makes that explicit and machine-checkable. Each exporter
gains an `export_..._with_report()` function alongside its existing
(unchanged, still-tested) `export_...()`/`write_..._file()` API -- this
is purely additive, nothing existing changes behavior.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Tuple


def content_hash(content) -> str:
    """Deterministic sha256 hex digest of exported content (str or bytes).
    Same content -> same hash, always -- the "deterministic export hash"
    Phase 7 asks for, used to verify two export runs agree byte-for-byte."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ExportReport:
    format: str  # "gltf" | "usda" | "blender-script"
    world_id: str
    world_version: int
    entities_exported: Tuple[str, ...]
    entities_skipped: Tuple[str, ...]
    #: one entry per skipped entity, same order as entities_skipped --
    #: e.g. "no transform", "no BOX/PLANE geometry with real bounds".
    #: Never silently discarded (Phase 7: "never silently discard major
    #: information").
    skip_reasons: Tuple[str, ...]
    content_hash: str
    #: what the file itself states vs. what only this report knows (see describe_fidelity); empty until added
    fidelity: dict = field(default_factory=dict, kw_only=True)

    def __post_init__(self):
        if len(self.entities_skipped) != len(self.skip_reasons):
            raise ValueError(
                f"entities_skipped ({len(self.entities_skipped)}) and skip_reasons "
                f"({len(self.skip_reasons)}) must have matching length"
            )

    def to_dict(self) -> dict:
        return {
            "format": self.format,
            "world_id": self.world_id,
            "world_version": self.world_version,
            "entities_exported": list(self.entities_exported),
            "entities_skipped": list(self.entities_skipped),
            "skip_reasons": list(self.skip_reasons),
            "content_hash": self.content_hash,
            "fidelity": dict(self.fidelity),
        }


#: format -> (units the file states, file states its frame, evidence the file carries, up axis the format/writer
#: assumes). Each row describes what is IN THE FILE today; tests/test_export_fidelity.py reads the files back.
#: units: "world_scale" = says what the world's scale really is; None = says nothing about its length unit.
#: evidence: per-entity provenance, per-dimension evidence states, or nothing.
_PROV, _DIM = "entity_provenance", "dimension_state"
FORMAT_FIDELITY = {
    "3dtiles": ("world_scale", True, _PROV, "Z"),
    "blender-script": (None, False, _PROV, "Z"),   # the report's format name for "blender"
    "citygml": (None, False, _PROV, "Z"),
    "cityjson": (None, False, _PROV, "Z"),
    "dae": ("world_scale", True, None, "Z"),
    "floorplan_dxf": ("world_scale", False, _DIM, None),
    "floorplan_pdf": ("world_scale", False, _DIM, None),
    "floorplan_svg": ("world_scale", False, _DIM, None),
    "geojson": ("world_scale", True, _PROV, "Z"),
    "glb": ("world_scale", False, None, "Y"),
    "gltf": ("world_scale", False, None, "Y"),
    "godot": ("world_scale", True, _PROV, "Y"),
    "habitat": ("world_scale", True, None, "Z"),
    "ifc": ("world_scale", False, _PROV, "Z"),
    "multisheet_floorplan_pdf": ("world_scale", False, _DIM, None),
    "obj": (None, False, None, None),
    "ply": (None, False, None, None),
    "room_report_pdf": ("world_scale", False, _DIM, None),
    "room_schedule_csv": ("world_scale", False, _DIM, None),
    "sdf": (None, False, _PROV, "Z"),
    "stl": (None, False, None, None),
    "sumo": (None, False, None, "Z"),
    "tscn": (None, False, _PROV, "Z"),
    "unreal": (None, True, None, "Z"),
    "usda": ("world_scale", False, None, "Y"),
    "usdc": ("world_scale", False, None, "Y"),
}


#: formats whose schema can only mean metres: they also carry scale_statement(), but an importer still reads metres
_METRE_SCHEMA = frozenset({"3dtiles", "dae", "geojson", "usda", "usdc"})


def scale_statement(world) -> str:
    """One line for inside an exported file: what its lengths really are."""
    from engine.multiengine.world_scale import scale_block

    s = scale_block(world)
    return f"units={s['units']}; scale_kind={s['scale_kind']}; physically_measured={s['physically_measured']}"


def _declared_up(world):
    """"X"/"Y"/"Z" when the world declares an axis-aligned +up, "tilted" for any other vector, None when it says nothing."""
    cf = (world.metadata or {}).get("compiled_from")
    up = cf.get("up") if isinstance(cf, dict) else None
    if not isinstance(up, (list, tuple)) or len(up) != 3:
        return None
    for i, axis in enumerate("XYZ"):
        if up[i] > 0.999 and all(abs(up[j]) < 1e-3 for j in range(3) if j != i):
            return axis
    return "tilted"


def describe_fidelity(report: ExportReport, world) -> ExportReport:
    """``report`` plus units / frame / evidence class, and every entity the file has no entry for listed as skipped."""
    from engine.multiengine.world_scale import scale_block

    units_in_file, frame_in_file, evidence, assumed_up = FORMAT_FIDELITY[report.format]
    scale, up = scale_block(world), _declared_up(world)
    warnings = []
    if scale["units"] != "m":
        warnings.append(f"lengths are model units, not measured metres (scale_kind={scale['scale_kind']})"
                        + ("; an importing application will read them as metres" if report.format in _METRE_SCHEMA else ""))
    if units_in_file is None:
        warnings.append(f"the {report.format} file does not state its length unit")
    if not frame_in_file:
        warnings.append(f"the {report.format} file does not state its frame / up axis")
    if assumed_up and up and up != assumed_up:
        warnings.append(f"world up is {up} but {report.format} takes {assumed_up}-up: the file is not re-oriented")
    if evidence is None:
        warnings.append(f"the {report.format} file carries no evidence class")

    known = set(report.entities_exported) | set(report.entities_skipped)
    unlisted = tuple(sorted(e for e in world.entities if e not in known))
    return replace(
        report,
        entities_skipped=tuple(report.entities_skipped) + unlisted,
        skip_reasons=tuple(report.skip_reasons)
        + (f"the {report.format} export has no entry of its own for this entity",) * len(unlisted),
        fidelity={"units": scale["units"], "scale_kind": scale["scale_kind"], "world_up": up,
                  "units_in_file": units_in_file, "frame_in_file": frame_in_file, "evidence_in_file": evidence,
                  "warnings": warnings},
    )
