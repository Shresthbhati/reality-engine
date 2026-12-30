# Reality Engine — Spatial Asset Format Capability Matrix

Consolidated view of every spatial-asset format Reality Engine can **export** and/or
**import**, what each file preserves, and what it explicitly does NOT preserve.
The honest rule applied throughout: **unsupported features are detected and
reported (skip reasons / warnings), never silently discarded.** See
`exporters/report.py` (`FORMAT_FIDELITY`, `describe_fidelity`) and each exporter
module docstring for the per-format source of truth.

## Legend

- **Exporter** / **Importer**: `yes` = implemented in an owned file, `-` = none.
- **Units**: `declared` = the file states its length unit; `none` = the file says
  nothing about its length unit (WorldIR metres are written as bare numbers).
- **Frame**: `declared` = the file states its coordinate frame / up axis;
  `none` = no frame is stated (WorldIR is Z-up, right-handed; writers place
  world coordinates as-is without re-orienting unless noted).
- **Topology**: `mesh` = real triangle topology (indices/faces) preserved;
  `bounds` = only AABB bounds (box/proxy) preserved; `-` = no geometry.
- **Metadata / semantics**: `materials` = material ids/names + PBR colour;
  `property_sets` = per-entity property sets (Pset_RealityEngine, etc.);
  `hierarchy` = parent/child + containment links.
- **Textures / materials**: whether surface textures/photos and material
  definitions survive export.
- **Explicit detection**: skipped entities are named with a reason; unresolved
  payloads are reported, never replaced with invented geometry.
- **Large assets**: whether the format/code path is exercised against big
  meshes (uint32 indices, streaming cells, etc.).
- **Reproducibility**: same world -> byte-identical export (deterministic).

## Per-format matrix

| Format | Exporter file | Importer file | Units | Frame | Topology | Metadata/semantics | Textures & materials | Explicit detection | Large assets | Reproducible |
|--------|---------------|---------------|-------|-------|----------|--------------------|----------------------|--------------------|--------------|--------------|
| glTF 2.0 / GLB | `exporters/gltf/exporter.py` | - | declared (`asset.extras.scale`) | none (assumes Y-up) | mesh | materials (`extras`) | PBR + photo atlases + alpha mask/blend | yes (`_unresolved`, `_warnings`, report) | yes (uint16/uint32 index switch, 240k-vertex mesh proven) | yes |
| USD ASCII (.usda) | `exporters/usd/exporter.py` | - | declared (`metersPerUnit=1`) | none (assumes Y-up) | mesh (normals, UVs, GeomSubsets) | UsdShade bindings + physics rigid-body | UsdPreviewSurface + colour | yes (skip reasons report) | yes | yes |
| IFC4 / IFC2X3 | `exporters/ifc_bridge.py` | `exporters/ifc_bridge.py` (`import_ifc_to_world`) | declared (SI metres) | declared (Z-up; tilted up re-oriented) | mesh (extruded solids / triangulated face sets) | property sets (Pset_RealityEngine, RealityEngine_Metadata) + spatial hierarchy | colour via property sets | yes (skip dict, IFCBridgeError if nothing written) | yes | yes (deterministic uuid5 GUIDs, pinned header timestamp) |
| Wavefront OBJ + MTL | `exporters/mesh/obj.py` | `exporters/mesh/obj.py` (`import_obj_to_world`) | none | none | mesh | material ids/names + object/group names | MTL PBR colour (Kd) | yes (skip reasons report) | - | yes |
| PLY (binary/ASCII) | `exporters/mesh/ply.py` | `exporters/mesh/ply.py` (`import_ply_to_world`) | none | none | mesh | vertex colour (uniform -> one material) | per-vertex colour | yes (skip reasons report; rejects geometry-less files) | - | yes |
| COLLADA (.dae) | `exporters/mesh/dae.py` | - | declared (`world_scale`) | none (assumes Z-up) | mesh | - | - | yes | - | yes |
| STL | `exporters/mesh/stl.py` | - | none | none | mesh (triangles only) | - | - | yes | - | yes |
| CityGML | `exporters/citygml/exporter.py` | - | none | none (Z-up) | bounds/footprint | semantic city objects | - | yes | - | yes |
| CityJSON | `exporters/cityjson/exporter.py` | - | none | none (Z-up) | bounds/geometry | semantic city objects | - | yes | - | yes |
| CityDB | `exporters/citydb/exporter.py` | - | - | none (Z-up) | - | - | - | yes | - | yes |
| GIS / GeoJSON | `exporters/gis/` | - | declared (`world_scale`) | declared (Z-up) | footprint polygons | - | - | yes | - | yes |
| ROS / Gazebo SDF | `exporters/ros/` | - | none | none (Z-up) | world nodes | - | - | yes | - | yes |
| Godot (.tscn) | `exporters/godot/` | - | declared (`world_scale`) | none (Y-up) | - | - | - | yes | - | yes |
| Unreal (editor Python) | `exporters/unreal/` | - | none | declared (Z-up) | - | - | - | yes | - | yes |
| SUMO (netconvert) | `exporters/sumo/` | - | none | none (Z-up) | nodes + edges | - | - | yes | - | yes |
| Habitat (stage bundle) | `exporters/habitat/` | - | declared (`world_scale`) | none (Z-up) | - | - | - | yes | - | yes |
| Blender (exporter script) | `exporters/blender/exporter.py` | - | none | declared (Z-up) | - | - | - | yes | - | yes |
| 3D Tiles | `exporters/tiles3d/exporter.py` | - | declared (`world_scale`) | none (Z-up) | - | - | - | yes | - | yes |

## Notes by capability

### Units & coordinate frames (tasks 5)
- glTF: unitless format; the file states the world's scale via
  `asset.extras.scale` (`scale_statement()`), but does NOT declare a length unit
  or up axis in the file. WorldIR is Z-up; glTF conventionally takes Y-up, and
  the writer places world coordinates as-is without re-orienting (frame
  mismatch is reported by `describe_fidelity`).
- USD: declares `metersPerUnit = 1`; no up-axis statement in the file (assumes
  Y-up). Frame mismatch reported by `describe_fidelity`.
- IFC: declares SI metres (LENGTHUNIT/AREAUNIT/VOLUMEUNIT) and Z-up; worlds
  declaring a different up axis are re-oriented via a deterministic placement
  transform so solids open standing.
- OBJ / PLY / STL: state neither unit nor frame; WorldIR metres are written as
  bare numbers. Documented gap (see FORMAT_FIDELITY rows "obj"/"ply"/"stl").

### Geometry topology (task 6)
- glTF: real triangle topology via accessor indices; uint16 up to 65k vertices,
  uint32 beyond (proven on a 240k-vertex indoor mesh). Real reconstructed
  meshes/points are emitted from the artifact store; unresolved payloads fall
  back to a documented AABB proxy (never an invented size) and are reported.
- USD: `UsdGeomMesh` with `faceVertexCounts`/`faceVertexIndices`, per-vertex
  normals, `primvars:st` UVs, and `GeomSubsets` per material. Real meshes from
  the artifact store; bounds proxy otherwise.
- IFC: `IfcExtrudedAreaSolid` (walls/slabs from real bounds), non-convex 2D
  polygon extrusions, and `IfcTriangulatedFaceSet` for real meshes. Zero
  geometric drift (< 1 mm) on round-trip.
- OBJ / PLY: real triangle topology (`f` / `face vertex_indices`) for MESH
  payloads; AABB box proxy for BOX/PLANE with real bounds; floor to a minimum
  dimension on degenerate axes.

### Metadata & semantic references (task 7)
- glTF: entity `extras` (attributes with `value`/`basis`/`confidence`,
  `color_state`, furniture appearance), per-node material binding, surface-type
  defaults named `floor`/`wall`/`ceiling`/etc. so downstream tools get
  semantic materials, not one anonymous grey.
- USD: `UsdShade` material bindings (`rel material:binding`), `UsdPreviewSurface`
  shaders, material scope, physics rigid-body/mass/collision APIs, camera prims.
- IFC: full property sets — `Pset_WallCommon`, `Pset_SpaceCommon`,
  `Pset_DoorCommon`, `Pset_WindowCommon`, `Pset_SlabCommon`, `Pset_OutletCommon`,
  `Pset_SwitchingDevice`, `Pset_SanitaryTerminalTypeCommon`, plus
  `RealityEngine_Metadata` (entity id, type, provenance, confidence) and
  `Pset_RealityEngine` (entity id/type, basis, confidence, attributes with
  basis + confidence, unknown properties listed). Spatial hierarchy
  (project > site > building > storey > element) and containment/aggregation
  links. Openings void host walls (`IfcRelVoidsElement`) and fillings
  (`IfcRelFillsElement`) so doors/windows never clash with hosts.
- OBJ: object/group names, `usemtl` material binding, MTL material names +
  Kd colour.
- PLY: uniform vertex colour collapses to a single material; non-uniform
  per-vertex colour is recorded as a loss (`vertex_colour_uniform: false`).

### Textures & materials (task 11)
- glTF: authored WorldIR materials (PBR metallic/roughness, baseColorFactor,
  texture from `texture_bytes`/`texture_base64`/`texture_uri` via artifact
  store), photo atlases mapped per surface with UVs (`alphaMode MASK` for
  unphotographed texels), `KHR_lights_punctual` lighting extension, measured
  vs. unmeasured colour distinguished (`color_state: not_measured` exported in
  `extras`, never fabricated).
- USD: UsdPreviewSurface with diffuseColor/metallic/roughness, texture binding.
- IFC: colour via property sets; no embedded texture images (documented).
- OBJ: MTL `newmtl` + `Kd` diffuse colour; no texture image embedding
  (documented).
- PLY: per-vertex `red`/`green`/`blue`; uniform colour -> one material.

### Explicit unsupported-feature detection (task 8)
Every exporter classifies entities into exported / skipped with a reason and
returns a structured `ExportReport` (format, world id/version, exported ids,
skipped ids, skip reasons, deterministic content hash). Skipped categories
include: no transform position, no exportable geometry, geometry without real
bounds, and (glTF) unresolvable artifact-store payloads. Nothing is silently
dropped or replaced with an invented size. IFC raises `IFCBridgeError` when
nothing is exportable (an empty BIM file is not reported as success).

### Large asset handling (task 10)
- glTF switches index width to uint32 beyond 65k vertices (proven on a
  240k-vertex reconstructed mesh) and embeds all buffers as base64 in one file.
- `world_ir/compiled_package.py` partitions large worlds into spatial tiles
  with per-cell LOD + bounds for streaming fetch prioritisation, and records
  unlocalized entities explicitly rather than dropping them.

### Reproducibility (task 12)
All writers are deterministic (seeded, canonical ordering, no clocks/RNG).
- glTF/USD/OBJ/PLY: byte-identical for the same world + store
  (fixed-precision number formatting).
- IFC: byte-identical via deterministic uuid5 GlobalIds and a pinned header
  timestamp (`1970-01-01T00:00:00`).
- Compiled packages (`world_ir/compiled_package.py`) are a deterministic
  function of the input WorldIR (same world -> same `package_id`).

## Gaps / unresolved dependencies (read-only, not owned by this swarm)

- **glTF / USD / OBJ / PLY importers** exist only for OBJ and PLY (added in
  this swarm). glTF and USD have exporters but no importers in the owned
  files, so a true glTF/USD -> WorldIR round-trip is not yet available;
  export-side validity and determinism are tested instead.
- **OBJ / PLY do not declare units or frame** in the file; consumers must
  treat WorldIR coordinates as metres and re-orient from Z-up as needed.
- The pre-existing collection error in read-only
  `world_ir/provenance_graph.py:600` (unmatched `)`) breaks collection of
  `tests/test_explain_and_export.py`; it is unrelated to this swarm and was
  excluded from test runs.

## Verification

Run:

```
python -m pytest tests/test_*gltf* tests/test_*usd* tests/test_*ifc* \
  tests/test_*obj* tests/test_*ply* tests/test_*export* tests/test_*import* \
  tests/test_*interop* -v --tb=short
```

plus the new round-trip files:

```
python -m pytest tests/test_obj_roundtrip.py tests/test_ply_roundtrip.py -v --tb=short
```
