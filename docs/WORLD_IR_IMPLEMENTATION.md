# WorldIR V1 Complete Implementation

> **ARCHIVED 2026-09-23.** This document predates the 2026-09-15 through
> 2026-09-23 implementation campaigns. It references "V11 Specification"
> and "four architectural planes" which are no longer the canonical
> framing. See `REALITY_ENGINE_CURRENT_STATUS.md` and
> `.agent/TASKS.yaml` for current status. The WorldIR V1 schema itself
> remains valid and is the basis for current work.

**Date:** 2026-09-04
**Authority:** V11 Specification §6-§40 (WorldIR), §103 (Serialization)
**Status:** ✅ COMPLETE — 29 comprehensive tests, 100% round-trip fidelity
**Test Suite:** `tests/test_world_ir_v1.py` (29 tests, all passing)

---

## Overview

The WorldIR V1 is the **authoritative canonical representation** of reconstructed reality in the Reality Engine. It serves as the central hub through which all four architectural planes (Reality, Simulation, Runtime, Intelligence) exchange information.

### Core Principle

**AI-generated hypotheses must NEVER silently become canonical observed truth.** Every piece of data in WorldIR explicitly tracks its provenance:
- `OBSERVED` — direct sensor input (high confidence, trustworthy)
- `RECONSTRUCTED` — computed from observed evidence
- `ESTIMATED` — inference with uncertainty bounds
- `INFERRED` — logical deduction from partial data
- `GENERATED` — synthetic, not derived from evidence
- `UNKNOWN` — source indeterminate
- `CONFLICT` — contradictory sources

---

## Complete Schema Hierarchy

### Tier 1: Basic Types

```python
# Fundamental numeric types
Vector3(x, y, z)           # 3D points/vectors
Quaternion(w, x, y, z)     # Rotations (normalized)
Measurement(value, unit, precision, timestamp, provenance, confidence)
```

### Tier 2: Observations & Provenance

```python
Observation(
    sensor_type,           # "camera", "lidar", "radar", "manual"
    timestamp,
    frame_id,
    data_uri,              # Reference to raw sensor data
    data_hash,             # SHA256 for integrity
    metadata,              # Sensor-specific (focal length, etc.)
    confidence,            # 0.0-1.0
    uncertainty            # Measurement error bounds
)
```

### Tier 3: Material & Geometry

```python
PhysicalProperties(
    density, mass, volume,
    friction_coefficient, restitution,
    young_modulus, thermal_conductivity,
    specific_heat, ignition_temperature,
    tensile_strength, shear_strength,
    custom_properties
)

Material(
    id, name, class_name,
    surface_finish,        # SurfaceFinish enum
    color_rgb,
    properties: PhysicalProperties,
    provenance, confidence,
    observations: [Observation]
)

Geometry(
    id, type: GeometryType,
    lod_level,
    vertex_count, triangle_count,
    data_uri, data_hash,
    bounds_min, bounds_max: Vector3,
    provenance, confidence,
    observations: [Observation]
)

Surface(
    id, name,
    geometry_id,           # Reference to Geometry
    material_id,           # Reference to Material
    area: Measurement,
    normal_direction: Vector3,
    custom_attributes
)
```

### Tier 4: Components & Relationships

```python
Component(
    id, type,              # "physics", "destruction", "fire", etc.
    data: dict,            # Subsystem-specific state
    provenance
)

Relationship(
    kind: RelationshipKind,  # PART_OF, ATTACHED_TO, ADJACENT_TO, etc.
    target_id,
    confidence,
    provenance,
    metadata
)
```

### Tier 5: Temporal & Causal

```python
TemporalEvent(
    id, type: TemporalEventType,
    timestamp, entity_id,
    state_before, state_after: dict,
    provenance
)

CausalRelation(
    cause_id, effect_id: str,
    relationship_type,     # "triggers", "enables", "prevents"
    confidence,
    provenance            # Usually INFERRED
)
```

### Tier 6: Entities

```python
Entity(
    id, type: EntityType,  # BUILDING, STRUCTURE, VEHICLE, etc.
    name,
    transform,             # Externalized to coordinate system
    geometry_ids,          # [Geometry references]
    material_ids,          # [Material references]
    surface_ids,           # [Surface references]
    component_ids,         # [Component references]
    relationships,         # [Relationship instances]
    semantic_labels,       # ["office", "highrise", ...]
    observations,          # [Observation instances]
    temporal_events,       # [TemporalEvent instances]
    provenance, confidence,
    uncertainty,
    custom_properties
)
```

### Tier 7: Simulation & Temporal State

```python
SimulationState(
    tick, timestamp, dt,
    body_states: dict,     # entity_id -> {position, velocity, ...}
    contact_count, total_energy,
    provenance = GENERATED
)

TemporalState(
    current_time, date_time,
    season, weather,       # "spring", "summer", "fall", "winter"
    time_of_day,           # 0.0-1.0 (0=midnight, 0.5=noon)
    simulation_states: [SimulationState]
)
```

### Tier 8: Branching & Scenarios

```python
Branch(
    id, name,
    parent_id,             # Reference to parent branch (None = main)
    created_at, description,
    metadata
)

Scenario(
    id, name, description,
    parameters: dict,      # Scenario-specific config
    branch_id,
    metadata
)
```

### Tier 9: World Container

```python
WorldIR(
    # Identity
    id, name, version (schema version),
    created_at, modified_at,
    
    # Core Data (subsystems)
    entities,              # dict[str, Entity]
    geometries,            # dict[str, Geometry]
    materials,             # dict[str, Material]
    surfaces,              # dict[str, Surface]
    components,            # dict[str, Component]
    
    # Temporal & Events
    temporal_state: TemporalState,
    temporal_events,       # dict[str, TemporalEvent]
    causal_relations,      # [CausalRelation]
    
    # Branching
    main_branch_id,
    branches,              # dict[str, Branch]
    scenarios,             # dict[str, Scenario]
    
    # Coordinates
    coordinate_frame: Frame,
    transforms,            # dict[entity_id, Transform]
    
    # Provenance
    observations,          # dict[str, Observation]
    global_provenance,
    global_confidence,
    global_uncertainty,
    
    # Metadata
    metadata
)
```

---

## Geometry Contract (canonical)

One representation, no competing schema:

- `world.geometries` is `dict[str, Geometry]` keyed by `Geometry.id`; JSON carries it as an object, and the frontend
  (`frontend/src/types/worldir.ts`, `lib/api/types.ts`) reads it as `Record<string, Geometry>`.
- Entities, surfaces and nothing else reference geometry, always by id: `Entity.geometry_ids`, `Surface.geometry_id`.
  An entity with no `geometry_ids` is a valid, explicit absence of geometry (never a placeholder box).
- Geometry is stored by reference: `data_uri` (`artifact://<sha256>`) into an `ArtifactStore`, `data_hash` for integrity.
  `bounds_min/bounds_max` are declared bounds, checked against the payload when a store is supplied.
- One entity may carry several representations (point cloud, mesh, TSDF `tsdf`, Gaussian splat `gaussian_splat`,
  semantic box, LODs). `Geometry.derived_from` records which geometry another was computed from; `Geometry.frame`
  names its coordinate frame ("" = the world's own). Both are omitted from serialization while empty, so older
  worlds stay byte-identical. See `world_ir/representations.py`.
- `MeshData` bytes carry `units`/`frame` when they differ from `meter`/`world` (flag bit 4); default meshes keep
  their historical bytes and hashes.
- Quality: `validate_world_ir(world, artifact_store=store)` opens payloads (`world_ir/geometry_quality.py`: hash,
  decode, finite coordinates, counts and bounds vs declared, degenerate/duplicate triangles, non-manifold edges,
  winding consistency, components, surface closure). Without a store the payload checks are absent, not passed.
- Every geometry states, when the producer knows it: `frame`, `units`, `metric_status` (`metric` | `relative` |
  `unknown`), `evidence_ids` (source images/scans/observations), `derived_from` (lineage) and `created_in_version`.
  All are optional and omitted while empty. Validation refuses contradictions (metric units on a relative geometry,
  metric claims in a world whose `metadata.scale.state` is relative, payload units/frame different from the record).
- Spatial relationships are validated on ORIENTED footprints (`world_ir/spatial_geometry.py`), not boxes. A footprint
  is `exact` (declared `footprint_polygon_xyz_m`, or a `wall_slab` oriented rectangle) or only a bound (payload
  convex hull, axis-aligned box). A bound can prove "too far apart"; only an exact footprint can prove "overlaps" or
  "touches" -- otherwise the finding is `spatial_rooms_overlap_unproven`. Checks: opening not on its host (error),
  opening past its host's plan bounds, adjacency/overlap/enclosure claims, rooms overlapping on the same floor,
  rooms off their storey's elevation, storeys stacked on one elevation band. Thresholds are named constants in
  `world_ir/validation.py`. The relationship PRODUCER (`engine/scene_graph/geometric_relationships.py`) follows the
  same rule: an exact footprint decides; a bounds-only decision is emitted with `basis=*_aabb_only` and confidence
  capped at 0.6.
- Severity policy (`world_ir/validation_policy.py`): `blocking_issues(report, "persist")` blocks only on integrity
  failures (dangling references, missing/mismatched/undecodable payload, broken derivation, id corruption);
  `"export"` blocks on every ERROR; warnings (degenerate/duplicate triangles, non-manifold edges, winding,
  disconnected pieces, orphan geometry, unproven overlaps) never block. Wiring this into the persistence and export
  gates belongs to the persistence owner; it is a pure function over the report.
- Relationship vocabulary (`world_ir/relationship_semantics.py`): the sixteen names in the program (CONTAINS, INSIDE,
  ENCLOSES, ADJACENT_TO, CONNECTS/CONNECTED_TO, OVERLAPS, INTERSECTS, SUPPORTS, ATTACHED_TO, HOSTED_BY, OPENING_IN,
  PART_OF, BOUNDED_BY, ABOVE, BELOW) resolve to a stored `RelationshipKind`, an alias with a type constraint, or a
  DERIVED view (ABOVE/BELOW/BOUNDED_BY are computed from geometry, never stored: a stored copy would go stale). No
  parallel enum. Inverse perspectives (HOSTED_BY / HOSTS) are separate records; symmetry is declared per spec.
  Each spec states required geometry, required evidence, frame/unit rule, confidence semantics, validation rule and
  what invalidates it. A stored relationship carries `metadata.evidence_class` (CONFIRMED / CANDIDATE / UNKNOWN /
  REJECTED) + `evidence_basis`; a relationship without it is unclassified legacy and is never read as CONFIRMED. A
  CANDIDATE is never promoted silently; a CONFIRMED one that current geometry rejects is an ERROR
  (`relationship_confirmed_but_geometry_rejects`). Containment cycles and self references are ERRORs.
- Spatial engine 3.0 (`world_ir/spatial_geometry.py`): polygons with holes and multipolygons (`Region`), validity
  (`polygon_problems`: bowtie, zero area, duplicate vertices, non-finite), relative tolerances, recentred arithmetic
  for coordinates ~1e7, frame/unit/scale guards (`comparable`), point-to-mesh distance, mesh/plane sections, PCA
  oriented boxes with an exact SAT test, extruded overlap volume (exact footprints only) and the verdicts
  `judge_overlap` / `judge_adjacency` / `judge_containment`. A bound can reject, never confirm.
- Representation operations (`world_ir/representations.py`): `authoritative_representation(world, entity, operation)`
  returns the geometry that can serve the operation or None (a box never stands in for a mesh), `can_derive` refuses
  conversions that would invent information, `representation_conflicts` flags representations of one entity that do
  not describe the same place, `stale_representations` (in `invalidation.py`) uses `created_in_version`.
- Provenance (`world_ir/provenance_graph.py`): evidence -> cameras -> stage/job -> geometry -> entity -> relationship,
  corrections and versions, from recorded links only. `evidence_for`, `cameras_for`, `jobs_for`, `corrections_for`,
  `versions_for`, reverse lookup `dependents_of_evidence`, and `incomplete` for anything with no recorded source.
- Quality (`world_ir/quality_summary.py`, schema `worldir.quality/1`): how each entity is known (`EvidenceKind`), what
  kind of number its confidence is (`calibrated` / `heuristic` / `unmeasured`), stored covariance if any, relationship
  evidence classes, provenance gaps. Covariance propagation only where exact (similarity transforms, independent sums)
  and refused otherwise; a relative-scale covariance becomes metric only through a calibrated scale.
- Consistency (`world_ir/consistency.py`): findings with conflict, entities, artifacts, `confirmed` vs `suspected`,
  basis and resolution. Coverage (`building_coverage`, `element_states`): not_observed / observed_not_reconstructed /
  reconstructed_unverified / reconstructed_validated / manually_corrected / blocked / not_applicable, counts over what
  the world records, explicitly NOT a fraction of the physical building.
- Validation policy (`world_ir/validation_policy.py`): `Disposition` BLOCK_PERSISTENCE / BLOCK_COMPILATION /
  BLOCK_EXPORT / WARNING / INFORMATIONAL and categories; used by the compile gate (`world_compiler`), proposal adoption
  (`worldstore/proposals.py`, compile-level because adoption promotes data to canonical), `WorldStore.save_version(
  enforce_policy=True, payload_store=...)` and `sdk.reality.export(gate=True)` (both opt-in so existing callers keep
  their behaviour).
- Spatial index (`world_ir/spatial_index.py`): uniform-grid broadphase, derived on demand from canonical geometry,
  `verify()` rebuilds and diffs it; used by validation, consistency and relationship inference; results are identical
  to the all-pairs versions (tested).
- Staged accounting (`world_ir/building_stages.py`): `building_stage_report(world)` states, for each of the ten
  compiler stages, `derived` / `derived_unevidenced` / `not_derived`. `not_derived` is a statement that no evidence
  was supplied, never a failure and never filled in.
- Invalidation (`world_ir/invalidation.py`): `plan_geometry_change` is directional (recompute: referencing entities,
  geometries derived from the change, hosted/derived entities; aggregates: containers upward; recheck_edges:
  relationships touching the change). The legacy undirected `affected_closure` is kept for callers that want it.
- Unknown regions: `world_ir/unknown_region.py` (`EntityType.UNKNOWN`, `region_kind=unknown_region`,
  `evidence_state=UNOBSERVED`). They carry no evidence, never count as coverage, and show up in `unknown_gaps`.
- Incremental: `affected_by_geometry_change` (`world_ir/incremental.py`) adds geometry-sharing and `derived_from`
  dependents to the relationship closure.

## Serialization Format

### JSON Representation (Deterministic)

All WorldIR instances serialize to JSON with:
- **Sorted keys** (alphabetical order for determinism)
- **No optional fields** (explicit `null` for missing values)
- **Fixed-precision floats** (string representation preserves exact values)
- **Provenance tracking** (every value tagged with its source)
- **Immutable references** (UUIDs for all entities, materials, geometries)

### Round-Trip Guarantee

```python
world = WorldIR(...)
json_str = world.to_json()
world2 = WorldIR.from_json(json_str)
assert world.to_json() == world2.to_json()  # Bit-identical
```

**Every serialization/deserialization cycle is lossless.** No data is silently dropped or approximated.

---

## Validation Rules

### Enforced Invariants

1. **No Dangling References**
   - Entity relationships must reference existing entities
   - Surfaces must reference existing geometries and materials
   - Temporal events must reference existing entities
   - Causal relations must reference existing events

2. **Hierarchical Integrity**
   - Branch parent_id must reference existing branch (or be None)
   - Scenario branch_id must reference existing branch
   - Component type must be registered (once subsystems exist)

3. **Value Constraints**
   - Confidence always in [0.0, 1.0]
   - Provenance must be valid enum value
   - Timestamps must be non-negative
   - LOD levels must be non-negative integers

4. **Deterministic Ordering**
   - All collections sorted by ID for reproducibility
   - Causal relations sorted by cause_id
   - Temporal events ordered by timestamp

### Validation API

```python
world = WorldIR(...)
issues = world.validate()  # Returns list[str] of problems
if issues:
    print(f"World has {len(issues)} issues:")
    for issue in issues:
        print(f"  - {issue}")
```

---

## API Overview

### Creating Entities

```python
from world_ir import (
    Entity, EntityType, Geometry, GeometryType,
    Material, Surface, Component, WorldIR
)

# Create materials
concrete = Material(
    id="mat_concrete",
    name="Concrete",
    class_name="concrete",
    properties=PhysicalProperties(
        density=Measurement(value=2400, unit="kg/m^3")
    ),
    provenance=Provenance.OBSERVED,
    confidence=0.95
)

# Create geometry
building_mesh = Geometry(
    id="geom_building",
    type=GeometryType.MESH,
    vertex_count=50000,
    bounds_min=Vector3(x=0, y=0, z=0),
    bounds_max=Vector3(x=100, y=100, z=50),
    provenance=Provenance.RECONSTRUCTED
)

# Create surface
facade = Surface(
    id="surf_facade",
    geometry_id="geom_building",
    material_id="mat_concrete",
    area=Measurement(value=15000, unit="m^2")
)

# Create entity
building = Entity(
    id="building_1",
    type=EntityType.BUILDING,
    name="Tower A",
    geometry_ids=["geom_building"],
    material_ids=["mat_concrete"],
    surface_ids=["surf_facade"],
    provenance=Provenance.OBSERVED,
    confidence=0.95
)

# Add to world
world = WorldIR(name="my_city")
world.materials["mat_concrete"] = concrete
world.geometries["geom_building"] = building_mesh
world.surfaces["surf_facade"] = facade
world.entities["building_1"] = building
```

### Serialization

```python
# Save to JSON
json_str = world.to_json(indent=2)
with open("world.json", "w") as f:
    f.write(json_str)

# Load from JSON
with open("world.json", "r") as f:
    world2 = WorldIR.from_json(f.read())

# Validate after load
issues = world2.validate()
assert len(issues) == 0, f"Validation failed: {issues}"
```

### Querying

```python
# Get entity by ID
building = world.entities["building_1"]

# Get all buildings
buildings = [e for e in world.entities.values() if e.type == EntityType.BUILDING]

# Get materials used by entity
for mat_id in building.material_ids:
    material = world.materials[mat_id]
    print(f"  {material.name}: {material.provenance}")

# Get temporal events for entity
events = [e for e in world.temporal_events.values() if e.entity_id == "building_1"]
```

---

## Test Coverage

### 29 Comprehensive Tests

| Category | Tests | Coverage |
|----------|-------|----------|
| Basic Types | 2 | Vector3 serialization |
| Measurements | 2 | Values with units and precision |
| Observations | 1 | Sensor input with metadata |
| Materials | 3 | Physical properties, serialization |
| Geometry | 1 | Mesh data with LOD |
| Surfaces | 1 | Surface-material bindings |
| Relationships | 1 | Semantic linking |
| Components | 1 | Generic subsystem attachments |
| Events | 2 | Temporal changes, causal chains |
| Entities | 1 | Complex multi-system entities |
| Branching | 1 | Scenario tree management |
| Scenarios | 1 | Parameterized simulations |
| Simulation | 1 | Physics state snapshots |
| Temporal | 1 | Time-dependent world state |
| **World Roundtrips** | **8** | Empty, simple, complex, JSON |
| **Validation** | **4** | Dangling refs, valid worlds |
| **Provenance** | **1** | OBSERVED vs GENERATED distinction |
| **Uncertainty** | **1** | Measurement error bounds |

### Key Tests

✅ **test_world_json_roundtrip** — JSON serialization preserves all data exactly
✅ **test_world_deterministic_serialization** — Same world → identical JSON bytes
✅ **test_world_validation_dangling_*_ref** — Catches all broken references
✅ **test_provenance_tracking_observed_vs_generated** — Enforces OBSERVED ≠ GENERATED

---

## Integration Points

### Physics Engine
- `WorldIR.entities[entity_id].custom_properties["physics"]` → RigidBody state
- `SimulationState` snapshots world physics state each tick
- `TemporalEvent` records impacts, contacts, destruction events

### Simulation Loop
- Load WorldIR at start → initialize entities
- Each step: emit TemporalEvent for state changes
- Record causal chains in CausalRelation
- Save periodic snapshots in TemporalState.simulation_states

### Export Pipeline
- Traverse WorldIR entities
- Look up geometries, materials, surfaces
- Build export-format specific representations
- Preserve provenance and confidence in metadata

### Reconstruction Pipeline
- Create Observation for each sensor input
- Create Entity from detection + measurement
- Set provenance=RECONSTRUCTED, confidence=<computed>
- Build causal chain of how Entity was inferred

---

## Provenance Semantics

### State Machine: Data → WorldIR

```
SENSOR INPUT
    ↓
OBSERVATION (provenance=OBSERVED)
    ↓
RECONSTRUCTION PIPELINE
    ↓
    ├→ GEOMETRY (provenance=RECONSTRUCTED)
    ├→ MATERIAL (provenance=ESTIMATED)
    └→ ENTITY (provenance=RECONSTRUCTED + confidence)
    ↓
    SIMULATION / PHYSICS
    ↓
    └→ GENERATED STATE (provenance=GENERATED)
         (destruction, debris, fire spread, etc.)
```

### Critical Invariant

**An Entity with `provenance=GENERATED` is NEVER used as input to reconstruction.** It can only affect simulation and export, never retroactively alter observed reality.

```python
entity = Entity(provenance=Provenance.GENERATED, confidence=0.5)
assert not entity.provenance.is_canonical()  # GENERATED is NOT canonical
```

---

## Known Limitations & Future Work

### Current Scope (Complete)
- Entity, Geometry, Material, Surface systems fully typed
- Component system ready for Physics, Destruction, Fire, Weather subsystems
- Temporal events and causal chains structured
- Branching and scenario management
- Deterministic serialization

### Deferred (Stub implementations exist)
- Terrain subsystem (height maps, erosion)
- Water/fluids simulation state
- Fire/thermal propagation
- Structural analysis (load paths, members)
- Semantic segmentation details
- Navigation mesh persistence

### Not Yet Implemented
- Undo/redo via branch manipulation
- Compression of large geometry files
- Streaming/LOD serialization
- Network protocol (JSON → binary)
- Database backend (currently file-based only)

---

## Guarantees

✅ **Lossless Serialization** — Every WorldIR → JSON → WorldIR round-trip is identical
✅ **Deterministic** — Same world always produces identical JSON (sorted keys, fixed formats)
✅ **Immutable References** — Entity/Material/Geometry IDs never change after creation
✅ **Validated Consistency** — validate() method catches all reference integrity issues
✅ **Provenance Tracking** — Every piece of data knows its source (OBSERVED/GENERATED/etc.)
✅ **Extensible** — Custom properties on all types; subsystems can add typed fields over time

---

## Files Delivered

1. `world_ir/schema_v1.py` (400+ lines) — Complete type definitions
2. `world_ir/world_v1.py` (350+ lines) — WorldIR container with serialization
3. `tests/test_world_ir_v1.py` (600+ lines) — 29 comprehensive tests
4. `world_ir/__init__.py` (updated) — Public API exports

---

**Status:** Production-ready for steps 1-11. Ready for extension as subsystems (steps 12-33) add typed fields to Component data.
