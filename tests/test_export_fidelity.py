"""VS24: every export says its units, frame and evidence class, and what it dropped -- checked by reading the file back.

The world is the SYNTHETIC fidelity room. These prove what each file and report state, not that the target
applications load the files.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import zlib
from dataclasses import replace

import pytest

from exporters.report import FORMAT_FIDELITY
from provenance import Provenance
from sdk import reality
from tests.test_floorplan_export import _world

ALL = sorted(reality.EXPORT_FORMATS | reality.EXPORT_PROFILES)
NEEDS = {"ifc": "ifcopenshell", "usdc": "pxr"}

#: what "the file states it" looks like. A format whose row says it states nothing must match none of these.
UNITS = r'metersPerUnit|<unit name="meter"|local[- ]metres|"units": ?"model_units"|units=model_units|units: m\b|' \
        r'units\\": \\"model_units|scale_to_metres|\bunits\b|\((?:m|model units)\\?\)|_m[,2]'
FRAME = r'upAxis|<up_axis>|Z-up|"up": ?"\+Y"|\\"up\\"'
DIM = r"RECONSTRUCTED|ESTIMATED|VERIFIED|MEASURED"


@pytest.fixture(scope="module")
def world():
    w = copy.deepcopy(_world())
    # one unambiguous provenance on every entity (GENERATED exports without a transform in every format)
    w.entities = {k: replace(e, provenance=Provenance.GENERATED) for k, e in w.entities.items()}
    return w


def _export(world, fmt):
    if fmt in NEEDS and importlib.util.find_spec(NEEDS[fmt]) is None:
        pytest.skip(f"{fmt}: optional dependency {NEEDS[fmt]} is not installed")
    if fmt in reality.EXPORT_PROFILES:
        files, report = reality.export_profile(world, fmt)
        parts = list(files.values())
    else:
        content, report = reality.export(world, fmt)
        parts = [json.dumps(content) if isinstance(content, dict) else content]
    text = "\n".join(p.decode("latin-1") if isinstance(p, bytes) else p for p in parts)
    for stream in re.findall(r"stream\r?\n(.*?)\r?\nendstream", text, re.S):   # compressed PDF pages
        try:
            text += zlib.decompress(stream.encode("latin-1")).decode("latin-1")
        except zlib.error:
            pass
    return text, report


def test_every_registered_format_has_a_fidelity_row():
    assert set(ALL) - {"blender"} <= set(FORMAT_FIDELITY)


@pytest.mark.parametrize("fmt", ALL)
def test_round_trip_report_matches_the_file_and_accounts_for_every_entity(world, fmt):
    text, report = _export(world, fmt)
    got = report.to_dict()["fidelity"]
    units_in_file, frame_in_file, evidence, _ = FORMAT_FIDELITY[report.format]

    # what it dropped: every entity is exported or skipped with a reason
    assert set(world.entities) <= set(report.entities_exported) | set(report.entities_skipped)
    assert len(report.entities_skipped) == len(report.skip_reasons) and all(report.skip_reasons)

    assert got["units"] == "model_units" and got["world_up"] == "Z"   # this room: no calibration record, Z-up
    assert any("model units" in w for w in got["warnings"])
    if units_in_file:
        assert re.search(UNITS, text), f"{fmt} claims its file states units"
    if frame_in_file:
        assert re.search(FRAME, text), f"{fmt} claims its file states its frame"
    else:
        assert any("frame" in w for w in got["warnings"])

    if evidence == "entity_provenance":
        assert "GENERATED" in text
    else:
        assert "GENERATED" not in text, f"{fmt} carries provenance its row does not claim"
    if evidence == "dimension_state":
        assert re.search(DIM, text)
    if evidence is None:
        assert any("evidence" in w for w in got["warnings"])


@pytest.mark.parametrize("fmt", ["obj", "ply", "stl", "dae", "glb", "gltf"])
def test_an_unreadable_mesh_is_reported_dropped_not_exported(fmt):
    from world_ir.schema_v1 import Entity, Geometry, GeometryType
    from world_ir.world_v1 import WorldIR

    w = WorldIR(id="w-unreadable")
    w.geometries["g"] = Geometry(id="g", type=GeometryType.MESH, data_uri="artifact://" + "0" * 64)
    w.entities["e"] = Entity(id="e", name="e", geometry_ids=["g"], transform={"position": {"x": 0, "y": 0, "z": 0}})
    from sdk.reality import MemoryArtifactStore

    _, report = reality.export(w, fmt, artifact_store=MemoryArtifactStore())   # holds no payload for that uri
    assert "e" not in report.entities_exported and "e" in report.entities_skipped


def test_a_file_that_says_metres_for_an_unscaled_world_is_flagged(world):
    _, report = reality.export(world, "dae")
    assert any("read them as metres" in w for w in report.fidelity["warnings"])


@pytest.mark.parametrize("fmt", ["3dtiles", "dae", "geojson", "usda"])
def test_a_metre_only_format_still_states_in_the_file_that_an_unscaled_world_is_not_metres(world, fmt):
    unscaled = copy.deepcopy(world)
    unscaled.metadata = {k: v for k, v in unscaled.metadata.items() if k not in ("scale", "scale_state")}
    text, report = _export(unscaled, fmt)
    assert "units=model_units" in text
    assert any("read them as metres" in w for w in report.fidelity["warnings"])
