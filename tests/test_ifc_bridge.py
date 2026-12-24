"""Tests for exporters/ifc_bridge.py (P8-03: WorldIR -> IFC via
IfcOpenShell -- the ledger's "do not rebuild BIM from scratch" row).

Contract:

  - Uses the real ifcopenshell API to write a valid IFC4 file; the
    output OPENS again with ifcopenshell (the roundtrip proof).
  - WorldIR walls/floors/ceilings/columns map to real IFC classes
    (IfcWall, IfcSlab, IfcColumn); the entity's real AABB bounds
    become an IfcExtrudedAreaSolid -- geometry from evidence, not
    placeholder placement.
  - Entity identity travels: WorldIR entity id + name are recorded in
    the IFC element's GlobalId-adjacent Name/Description so the
    reverse path (later) can trace elements back.
  - Entities without real bounds are skipped with a recorded reason
    (the same honesty as every other exporter), not invented.
  - ifcopenshell unavailability is an ENVIRONMENT failure reported by
    an explicit error -- never silently degraded to fake output.
"""

from __future__ import annotations

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.world_v1 import WorldIR
from ifcopenshell.util.element import get_psets
from ifcopenshell.util.unit import calculate_unit_scale, convert_file_length_units
from exporters.ifc_bridge import export_world_to_ifc, import_ifc_to_world, IFCBridgeError


def _world() -> WorldIR:
    world = WorldIR()
    wall_geom = Geometry(
        id="geom-wall",
        type=GeometryType.PLANE,
        bounds_min=Vector3(0.0, 0.0, 0.0),
        bounds_max=Vector3(4.0, 0.2, 2.5),
        provenance=Provenance.OBSERVED,
    )
    world.geometries["geom-wall"] = wall_geom
    world.entities["wall-1"] = Entity(
        id="wall-1", name="North Wall", type=EntityType.WALL,
        geometry_ids=["geom-wall"], provenance=Provenance.OBSERVED)
    floor_geom = Geometry(
        id="geom-floor",
        type=GeometryType.PLANE,
        bounds_min=Vector3(0.0, 0.0, -0.1),
        bounds_max=Vector3(4.0, 4.0, 0.0),
    )
    world.geometries["geom-floor"] = floor_geom
    world.entities["floor-1"] = Entity(
        id="floor-1", name="Ground Floor", type=EntityType.FLOOR,
        geometry_ids=["geom-floor"])
    col_geom = Geometry(
        id="geom-col",
        type=GeometryType.BOX,
        bounds_min=Vector3(0.5, 0.5, 0.0),
        bounds_max=Vector3(0.7, 0.7, 2.5),
    )
    world.geometries["geom-col"] = col_geom
    world.entities["col-1"] = Entity(
        id="col-1", name="Column A", type=EntityType.COLUMN,
        geometry_ids=["geom-col"])
    # No-bounds geometry: skipped with a reason.
    world.geometries["geom-empty"] = Geometry(
        id="geom-empty", type=GeometryType.BOX)
    world.entities["mystery"] = Entity(
        id="mystery", name="Mystery Box", type=EntityType.DEBRIS,
        geometry_ids=["geom-empty"])
    return world


class TestIfcExport:
    def test_writes_openable_ifc(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        assert out.exists()
        f = ifcopenshell.open(str(out))
        assert f.schema == "IFC4"
        products = f.by_type("IfcProduct")
        assert products  # real elements written

    def test_maps_semantic_classes(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        f = ifcopenshell.open(str(out))
        assert f.by_type("IfcWall")
        assert f.by_type("IfcSlab")
        assert f.by_type("IfcColumn")

    def test_geometry_is_extruded_solid(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        f = ifcopenshell.open(str(out))
        solids = f.by_type("IfcExtrudedAreaSolid")
        assert len(solids) == 3  # wall + floor + column

    def test_identity_recorded(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        f = ifcopenshell.open(str(out))
        wall = f.by_type("IfcWall")[0]
        # The WorldIR id survives in the element name (traceability).
        assert "wall-1" in (wall.Name or "")
        assert "North Wall" in (wall.Name or "")

    def test_skip_reasons_returned(self, tmp_path):
        out = tmp_path / "world.ifc"
        report = export_world_to_ifc(_world(), out)
        assert "mystery" in report["skipped"]
        assert "bounds" in report["skipped"]["mystery"].lower()

    def test_rejects_no_geometry_world(self, tmp_path):
        world = WorldIR()
        world.entities["empty"] = Entity(id="empty", type=EntityType.ROOM)
        with pytest.raises(IFCBridgeError):
            export_world_to_ifc(world, tmp_path / "empty.ifc")

    def test_deterministic_bytes(self, tmp_path):
        """Same world -> byte-identical IFC (the determinism contract
        the other exporters honor). This guards against regressions to
        ifcopenshell's defaults: random uuid4 GlobalIds, a wall-clock
        header time_stamp, and hash-set unit ordering."""
        world = _world()
        out1 = tmp_path / "a" / "world.ifc"
        out2 = tmp_path / "b" / "world.ifc"
        export_world_to_ifc(world, out1)
        export_world_to_ifc(world, out2)
        assert out1.read_bytes() == out2.read_bytes()

    def test_global_ids_are_stable_and_valid(self, tmp_path):
        """GlobalIds are derived from the world id + entity id: stable
        across runs, distinct per element, and valid 22-char IFC GUIDs
        that expand back to real uuids."""
        import ifcopenshell.guid

        world = _world()
        out1 = tmp_path / "a" / "world.ifc"
        out2 = tmp_path / "b" / "world.ifc"
        export_world_to_ifc(world, out1)
        export_world_to_ifc(world, out2)
        ids1 = {e.Name: e.GlobalId for e in ifcopenshell.open(str(out1)).by_type("IfcElement")}
        ids2 = {e.Name: e.GlobalId for e in ifcopenshell.open(str(out2)).by_type("IfcElement")}
        assert ids1 == ids2
        assert len(set(ids1.values())) == len(ids1)  # no collisions
        for gid in ids1.values():
            assert len(gid) == 22
            ifcopenshell.guid.expand(gid)  # raises if malformed

    def test_exports_room_as_ifc_space(self, tmp_path):
        world = WorldIR()
        room_geom = Geometry(
            id="geom-room",
            type=GeometryType.BOX,
            bounds_min=Vector3(0.0, 0.0, 0.0),
            bounds_max=Vector3(5.0, 4.0, 2.8),
        )
        world.geometries["geom-room"] = room_geom
        world.entities["room-1"] = Entity(
            id="room-1", name="Master Bedroom", type=EntityType.ROOM,
            geometry_ids=["geom-room"],
        )
        out = tmp_path / "room.ifc"
        report = export_world_to_ifc(world, out)
        assert "room-1" in report["written"]
        f = ifcopenshell.open(str(out))
        spaces = f.by_type("IfcSpace")
        assert len(spaces) == 1
        assert spaces[0].Name == "room-1 Master Bedroom"
        assert len(f.by_type("IfcExtrudedAreaSolid")) == 1

    def test_exports_mesh_geometry(self, tmp_path):
        world = WorldIR()
        mesh_geom = Geometry(
            id="geom-table",
            type=GeometryType.MESH,
            bounds_min=Vector3(1.0, 1.0, 0.0),
            bounds_max=Vector3(2.5, 1.8, 0.75),
        )
        world.geometries["geom-table"] = mesh_geom
        world.entities["table-1"] = Entity(
            id="table-1", name="Dining Table", type=EntityType.STRUCTURE,
            geometry_ids=["geom-table"],
        )
        out = tmp_path / "mesh.ifc"
        report = export_world_to_ifc(world, out)
        assert "table-1" in report["written"]
        f = ifcopenshell.open(str(out))
        proxies = f.by_type("IfcBuildingElementProxy")
        assert len(proxies) == 1
        assert "Dining Table" in (proxies[0].Name or "")

    def test_pset_wall_common_enrichment(self, tmp_path):
        world = WorldIR()
        geom = Geometry(
            id="g-w",
            type=GeometryType.BOX,
            bounds_min=Vector3(0.0, 0.0, 0.0),
            bounds_max=Vector3(5.0, 0.2, 2.8),
            provenance=Provenance.OBSERVED,
        )
        world.geometries["g-w"] = geom
        world.entities["w-1"] = Entity(
            id="w-1",
            name="Exterior Wall",
            type=EntityType.WALL,
            geometry_ids=["g-w"],
            confidence=0.95,
            provenance=Provenance.OBSERVED,
            custom_properties={"is_external": True, "load_bearing": True, "fire_rating": "FR-60"},
        )
        out = tmp_path / "wall_pset.ifc"
        export_world_to_ifc(world, out)
        f = ifcopenshell.open(str(out))
        wall = f.by_type("IfcWall")[0]

        psets = {rel.RelatingPropertyDefinition.Name: rel.RelatingPropertyDefinition
                 for rel in getattr(wall, "IsDefinedBy", []) if rel.is_a("IfcRelDefinesByProperties")}
        assert "Pset_WallCommon" in psets
        p_wall = psets["Pset_WallCommon"]
        props = {p.Name: p.NominalValue.wrappedValue for p in p_wall.HasProperties}
        assert props["Reference"] == "Exterior Wall"
        assert props["IsExternal"] is True
        assert props["LoadBearing"] is True
        assert props["FireRating"] == "FR-60"
        assert props["NominalThickness"] == 0.2
        assert props["GrossSideArea"] == 14.0  # 5.0 * 2.8

    def test_pset_space_common_enrichment(self, tmp_path):
        world = WorldIR()
        geom = Geometry(
            id="g-s",
            type=GeometryType.BOX,
            bounds_min=Vector3(0.0, 0.0, 0.0),
            bounds_max=Vector3(4.0, 5.0, 2.7),
            provenance=Provenance.RECONSTRUCTED,
        )
        world.geometries["g-s"] = geom
        world.entities["r-1"] = Entity(
            id="r-1",
            name="Living Room",
            type=EntityType.ROOM,
            geometry_ids=["g-s"],
            confidence=0.91,
            provenance=Provenance.RECONSTRUCTED,
        )
        out = tmp_path / "space_pset.ifc"
        export_world_to_ifc(world, out)
        f = ifcopenshell.open(str(out))
        space = f.by_type("IfcSpace")[0]

        psets = {rel.RelatingPropertyDefinition.Name: rel.RelatingPropertyDefinition
                 for rel in getattr(space, "IsDefinedBy", []) if rel.is_a("IfcRelDefinesByProperties")}
        assert "Pset_SpaceCommon" in psets
        p_space = psets["Pset_SpaceCommon"]
        props = {p.Name: p.NominalValue.wrappedValue for p in p_space.HasProperties}
        assert props["Reference"] == "Living Room"
        assert props["GrossFloorArea"] == 20.0  # 4 * 5
        assert props["GrossVolume"] == 54.0     # 4 * 5 * 2.7
        assert props["Height"] == 2.7

    def test_mep_and_fixture_property_sets(self, tmp_path):
        world = WorldIR()
        # 1. Outlet
        g1 = Geometry(id="g-sock", type=GeometryType.BOX, bounds_min=Vector3(1, 0, 1), bounds_max=Vector3(1.1, 0.1, 1.1))
        world.geometries["g-sock"] = g1
        world.entities["sock-1"] = Entity(
            id="sock-1", name="Duplex Socket", type=EntityType.STRUCTURE,
            geometry_ids=["g-sock"], confidence=0.89,
            custom_properties={"entity_class": "electrical.socket", "gangs": 2, "voltage": 230.0},
        )
        # 2. Sink
        g2 = Geometry(id="g-sink", type=GeometryType.BOX, bounds_min=Vector3(2, 0, 1), bounds_max=Vector3(2.8, 0.6, 1.8))
        world.geometries["g-sink"] = g2
        world.entities["sink-1"] = Entity(
            id="sink-1", name="Kitchen Sink", type=EntityType.STRUCTURE,
            geometry_ids=["g-sink"], confidence=0.94,
            custom_properties={"entity_class": "plumbing.sink"},
        )
        out = tmp_path / "mep_pset.ifc"
        export_world_to_ifc(world, out)
        f = ifcopenshell.open(str(out))

        # Check IfcOutlet
        outlets = f.by_type("IfcOutlet")
        assert len(outlets) == 1
        psets_sock = {rel.RelatingPropertyDefinition.Name: rel.RelatingPropertyDefinition
                      for rel in getattr(outlets[0], "IsDefinedBy", []) if rel.is_a("IfcRelDefinesByProperties")}
        assert "Pset_OutletCommon" in psets_sock
        props_sock = {p.Name: p.NominalValue.wrappedValue for p in psets_sock["Pset_OutletCommon"].HasProperties}
        assert props_sock["NumberOfGangs"] == 2
        assert props_sock["NominalVoltage"] == 230.0

        # Check IfcSanitaryTerminal
        sinks = f.by_type("IfcSanitaryTerminal")
        assert len(sinks) == 1
        psets_sink = {rel.RelatingPropertyDefinition.Name: rel.RelatingPropertyDefinition
                      for rel in getattr(sinks[0], "IsDefinedBy", []) if rel.is_a("IfcRelDefinesByProperties")}
        assert "Pset_SanitaryTerminalTypeCommon" in psets_sink
        props_sink = {p.Name: p.NominalValue.wrappedValue for p in psets_sink["Pset_SanitaryTerminalTypeCommon"].HasProperties}
        assert props_sink["SanitaryTerminalType"] == "SINK"

    def test_property_sets_byte_determinism(self, tmp_path):
        world = _world()
        p1 = tmp_path / "run1.ifc"
        p2 = tmp_path / "run2.ifc"
        export_world_to_ifc(world, p1)
        export_world_to_ifc(world, p2)
        assert p1.read_bytes() == p2.read_bytes()


    def test_roundtrip_architectural_classes_and_counts(self, tmp_path):
        """T-2.1: Verify IfcWall, IfcSlab, IfcDoor, IfcWindow, IfcSpace,
        IfcFurnishingElement, and openings as IfcOpeningElement all round-trip
        with exact classes and expected element counts."""
        world = WorldIR()

        # 1. Wall (host)
        world.geometries["g-wall"] = Geometry(
            id="g-wall", type=GeometryType.BOX,
            bounds_min=Vector3(0.0, 0.0, 0.0),
            bounds_max=Vector3(5.0, 0.2, 2.8),
            provenance=Provenance.OBSERVED,
        )
        world.entities["wall-1"] = Entity(
            id="wall-1", name="Living Room Wall", type=EntityType.WALL,
            geometry_ids=["g-wall"],
        )

        # 2. Slabs: Floor & Ceiling
        world.geometries["g-floor"] = Geometry(
            id="g-floor", type=GeometryType.PLANE,
            bounds_min=Vector3(0.0, 0.0, -0.1),
            bounds_max=Vector3(5.0, 5.0, 0.0),
        )
        world.entities["floor-1"] = Entity(
            id="floor-1", name="Ground Slab", type=EntityType.FLOOR,
            geometry_ids=["g-floor"],
        )
        world.geometries["g-ceil"] = Geometry(
            id="g-ceil", type=GeometryType.PLANE,
            bounds_min=Vector3(0.0, 0.0, 2.8),
            bounds_max=Vector3(5.0, 5.0, 2.9),
        )
        world.entities["ceil-1"] = Entity(
            id="ceil-1", name="Ceiling Slab", type=EntityType.CEILING,
            geometry_ids=["g-ceil"],
        )

        # 3. Door (hosted on wall-1)
        world.geometries["g-door"] = Geometry(
            id="g-door", type=GeometryType.BOX,
            bounds_min=Vector3(0.8, 0.0, 0.0),
            bounds_max=Vector3(1.7, 0.2, 2.1),
        )
        world.entities["door-1"] = Entity(
            id="door-1", name="Entry Door", type=EntityType.DOOR,
            geometry_ids=["g-door"],
            custom_properties={"in_wall": {"wall_id": "wall-1"}},
        )

        # 4. Window (hosted on wall-1)
        world.geometries["g-win"] = Geometry(
            id="g-win", type=GeometryType.BOX,
            bounds_min=Vector3(2.5, 0.0, 0.9),
            bounds_max=Vector3(3.8, 0.2, 2.1),
        )
        world.entities["win-1"] = Entity(
            id="win-1", name="Main Window", type=EntityType.WINDOW,
            geometry_ids=["g-win"],
            custom_properties={"in_wall": {"wall_id": "wall-1"}},
        )

        # 5. Room (IfcSpace)
        world.geometries["g-room"] = Geometry(
            id="g-room", type=GeometryType.BOX,
            bounds_min=Vector3(0.0, 0.0, 0.0),
            bounds_max=Vector3(5.0, 5.0, 2.8),
        )
        world.entities["room-1"] = Entity(
            id="room-1", name="Main Lounge", type=EntityType.ROOM,
            geometry_ids=["g-room"],
        )

        # 6. Furniture (IfcFurnishingElement)
        world.geometries["g-sofa"] = Geometry(
            id="g-sofa", type=GeometryType.BOX,
            bounds_min=Vector3(1.0, 2.0, 0.0),
            bounds_max=Vector3(3.2, 3.0, 0.85),
        )
        world.entities["sofa-1"] = Entity(
            id="sofa-1", name="Three-Seater Sofa", type=EntityType.FURNITURE,
            geometry_ids=["g-sofa"],
        )

        # 7. Opening (standalone passage opening hosted on wall)
        world.geometries["g-op"] = Geometry(
            id="g-op", type=GeometryType.BOX,
            bounds_min=Vector3(4.0, 0.0, 0.0),
            bounds_max=Vector3(4.9, 0.2, 2.2),
        )
        world.entities["op-1"] = Entity(
            id="op-1", name="Passage Arch", type=EntityType.OPENING,
            geometry_ids=["g-op"],
            custom_properties={"in_wall": {"wall_id": "wall-1"}},
        )

        out = tmp_path / "t2_1_architectural.ifc"
        report = export_world_to_ifc(world, out)
        assert out.exists()
        assert not report["skipped"]

        # Roundtrip inspection via ifcopenshell
        f = ifcopenshell.open(str(out))
        assert f.schema == "IFC4"

        walls = f.by_type("IfcWall")
        assert len(walls) == 1
        assert "wall-1" in walls[0].Name

        slabs = f.by_type("IfcSlab")
        assert len(slabs) == 2  # floor + ceiling

        doors = f.by_type("IfcDoor")
        assert len(doors) == 1
        assert "door-1" in doors[0].Name

        windows = f.by_type("IfcWindow")
        assert len(windows) == 1
        assert "win-1" in windows[0].Name

        spaces = f.by_type("IfcSpace")
        assert len(spaces) == 1
        assert "room-1" in spaces[0].Name

        furnishings = f.by_type("IfcFurnishingElement")
        assert len(furnishings) == 1
        assert "sofa-1" in furnishings[0].Name

        # Openings: opening-door-1, opening-win-1, and standalone op-1
        openings = f.by_type("IfcOpeningElement")
        assert len(openings) >= 3

        # RelVoidsElement connects wall to openings
        void_rels = f.by_type("IfcRelVoidsElement")
        assert len(void_rels) >= 3
        relating_walls = {rel.RelatingBuildingElement.GlobalId for rel in void_rels}
        assert walls[0].GlobalId in relating_walls

        # RelFillsElement connects opening to door and window
        fill_rels = f.by_type("IfcRelFillsElement")
        assert len(fill_rels) >= 2
        filled_openings = {rel.RelatingOpeningElement.GlobalId for rel in fill_rels}
        filled_elements = {rel.RelatedBuildingElement.GlobalId for rel in fill_rels}
        assert doors[0].GlobalId in filled_elements
        assert windows[0].GlobalId in filled_elements


def _extent_m(f, ifc_class):
    """Size in metres of the first `ifc_class` extrusion, read through the file's declared length unit."""
    scale = calculate_unit_scale(f)
    solid = f.by_type(ifc_class)[0].Representation.Representations[0].Items[0]
    points = solid.SweptArea.OuterCurve.Points  # IfcPolyline points in IFC2X3, one coordinate list in IFC4
    xs, ys = zip(*(points.CoordList if hasattr(points, "CoordList") else [p.Coordinates for p in points]))
    return tuple(round(v * scale, 6) for v in (max(xs) - min(xs), max(ys) - min(ys), solid.Depth))


def _imported_extent(path, entity_id):
    world = import_ifc_to_world(path)
    g = world.geometries[world.entities[entity_id].geometry_ids[0]]
    return tuple(round(v, 6) for v in (g.bounds_max.x - g.bounds_min.x, g.bounds_max.y - g.bounds_min.y,
                                       g.bounds_max.z - g.bounds_min.z))


class TestIfcUnits:
    @pytest.mark.parametrize("schema", ["IFC4", "IFC2X3"])
    def test_wall_is_its_true_size_in_the_declared_unit(self, tmp_path, schema):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out, schema=schema)
        f = ifcopenshell.open(str(out))
        assert _extent_m(f, "IfcWall") == (4.0, 0.2, 2.5)
        assert calculate_unit_scale(f, "AREAUNIT") == 1.0
        assert calculate_unit_scale(f, "VOLUMEUNIT") == 1.0
        pset = get_psets(f.by_type("IfcWall")[0])["Pset_WallCommon"]
        assert pset["GrossSideArea"] == 10.0
        assert pset["NominalThickness"] == 0.2
        assert _imported_extent(out, "wall-1") == (4.0, 0.2, 2.5)

    def test_import_honours_millimetres_from_another_tool(self, tmp_path):
        import ifcopenshell.api as api

        f = api.run("project.create_file", version="IFC4")
        api.run("root.create_entity", f, ifc_class="IfcProject", name="Other Tool")
        mm = api.run("unit.add_si_unit", f, unit_type="LENGTHUNIT", prefix="MILLI")
        api.run("unit.assign_unit", f, units=[mm])
        storey = api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="storey-1 First")
        storey.Elevation = 3000.0
        ctx = api.run("context.add_context", f, context_type="Model")

        def element(ifc_class, name, item):
            e = api.run("root.create_entity", f, ifc_class=ifc_class, name=name)
            rep = f.createIfcShapeRepresentation(ctx, "Body", "Model", [item])
            e.Representation = f.createIfcProductDefinitionShape(None, None, [rep])

        def extrusion(profile):
            origin = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 3000.0)))
            return f.createIfcExtrudedAreaSolid(profile, origin, f.createIfcDirection((0.0, 0.0, 1.0)), 2500.0)

        corners = [(0.0, 0.0), (4000.0, 0.0), (4000.0, 200.0), (0.0, 200.0), (0.0, 0.0)]
        element("IfcWall", "w1 Wall", extrusion(f.createIfcArbitraryClosedProfileDef(
            "AREA", None, f.createIfcPolyline([f.createIfcCartesianPoint(p) for p in corners]))))
        centre = f.createIfcAxis2Placement2D(f.createIfcCartesianPoint((500.0, 500.0)))
        element("IfcColumn", "c1 Column", extrusion(f.createIfcRectangleProfileDef("AREA", None, centre, 300.0, 300.0)))
        points = f.createIfcCartesianPointList3D([(0.0, 0.0, 0.0), (1000.0, 0.0, 0.0), (0.0, 800.0, 750.0)])
        element("IfcBuildingElementProxy", "m1 Mesh", f.createIfcTriangulatedFaceSet(points, None, None, [(1, 2, 3)]))
        out = tmp_path / "other.ifc"
        f.write(str(out))

        assert _imported_extent(out, "w1") == (4.0, 0.2, 2.5)
        assert _imported_extent(out, "c1") == (0.3, 0.3, 2.5)
        assert _imported_extent(out, "m1") == (1.0, 0.8, 0.75)
        world = import_ifc_to_world(out)
        assert world.entities["storey-1"].custom_properties["elevation_m"] == 3.0
        assert world.geometries["geom-w1"].bounds_min.z == 3.0
        assert max(x for x, _ in world.entities["w1"].custom_properties["boundary_polygon_2d"]) == 4.0
        assert max(v[0] for v in world.entities["m1"].custom_properties["vertices"]) == 1.0

    def test_import_reads_earlier_exports_that_declared_mm_but_held_metres(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        f = ifcopenshell.open(str(out))
        (length,) = [u for u in f.by_type("IfcSIUnit") if u.UnitType == "LENGTHUNIT"]
        length.Prefix = "MILLI"
        f.by_type("IfcProject")[0].Description = "scale_kind=metric; units=metres"  # what those files carried
        f.write(str(out))
        assert _imported_extent(out, "wall-1") == (4.0, 0.2, 2.5)

    def test_import_honours_mm_when_a_current_export_is_converted(self, tmp_path):
        out = tmp_path / "world.ifc"
        export_world_to_ifc(_world(), out)
        converted = convert_file_length_units(ifcopenshell.open(str(out)), "MILLIMETER")
        converted.write(str(out))
        assert calculate_unit_scale(ifcopenshell.open(str(out))) == 0.001
        assert _imported_extent(out, "wall-1") == (4.0, 0.2, 2.5)


class TestIfcSlabOpenings:
    @pytest.mark.parametrize(
        "direction, wall_max, expected",
        [
            ([1, 0, 0], (4.0, 0.2, 2.5), ((1.0, -0.02, 0.9), (2.2, 0.22, 1.9))),
            ([0, 1, 0], (0.2, 4.0, 2.5), ((-0.02, 1.0, 0.9), (0.22, 2.2, 1.9))),
        ],
        ids=["wall-along-x", "wall-along-y"],
    )
    def test_slab_opening_is_cut_where_the_slab_says(self, tmp_path, direction, wall_max, expected):
        world = WorldIR()
        world.geometries["geom-wall"] = Geometry(
            id="geom-wall", type=GeometryType.PLANE, bounds_min=Vector3(0.0, 0.0, 0.0), bounds_max=Vector3(*wall_max))
        slab = {"start_xyz_m": [0, 0, 0], "direction": direction, "up": [0, 0, 1],
                "openings": [{"offset_m": 1.0, "width_m": 1.2, "sill_m": 0.9, "height_m": 1.0}]}
        world.entities["wall-1"] = Entity(
            id="wall-1", name="Wall", type=EntityType.WALL, geometry_ids=["geom-wall"],
            custom_properties={"wall_slab": slab})
        out = tmp_path / "world.ifc"
        export_world_to_ifc(world, out)

        (opening,) = ifcopenshell.open(str(out)).by_type("IfcOpeningElement")
        solid = opening.Representation.Representations[0].Items[0]
        xs, ys = zip(*solid.SweptArea.OuterCurve.Points.CoordList)
        z = solid.Position.Location.Coordinates[2]
        got = ((min(xs), min(ys), z), (max(xs), max(ys), z + solid.Depth))
        assert got[0] == pytest.approx(expected[0])
        assert got[1] == pytest.approx(expected[1])
