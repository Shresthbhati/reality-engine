"""
WorldIR V1 Schema: Complete canonical data model (V11 spec §6-§40, §103).

This module defines the authoritative schema for the Reality Engine's world
representation. Every type includes:
- Stable identity and versioning
- Serialization representation (JSON-compatible)
- Validation rules
- Provenance tracking (OBSERVED/RECONSTRUCTED/ESTIMATED/INFERRED/GENERATED/UNKNOWN/CONFLICT)
- Uncertainty representation
- Deterministic serialization (sorted keys, fixed-point floats where applicable)

CRITICAL INVARIANT: AI-generated hypotheses must NEVER silently become canonical
observed truth. Every field tracks its source via provenance enum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

from provenance import Provenance, Uncertainty
from uncertainty import Uncertain as UncertainScalar

from .statement_state import StatementState

# ===== Basic Types & Enums =====

class GeometryType(str, Enum):
    """Supported geometry representations."""
    MESH = "mesh"  # Triangle mesh (vertices, faces, optional UVs, normals)
    POINTCLOUD = "pointcloud"  # Unorganized 3D points
    PLANE = "plane"  # Infinite/semi-bounded plane (normal+d), bounds in bounds_min/max (added 2026-09-12 for geometric-reasoning output; additive, like the EntityType extension)
    BOX = "box"  # Axis-aligned bounding box
    SPHERE = "sphere"  # Sphere (center, radius)
    CYLINDER = "cylinder"  # Cylinder (center, radius, height)
    CAPSULE = "capsule"  # Capsule (endpoints, radius)
    TERRAIN = "terrain"  # Height map or terrain mesh
    VOXEL = "voxel"  # Voxel grid
    IMPLICIT = "implicit"  # Implicit surface (SDF)
    # Additive representations (one physical entity may carry several; see world_ir/representations.py):
    TSDF = "tsdf"  # Truncated signed-distance volume (data_uri holds the voxel payload)
    GAUSSIAN_SPLAT = "gaussian_splat"  # 3D Gaussian splat set (appearance representation, not a surface)
    UNKNOWN = "unknown"  # Geometry present but type not determined


class SurfaceFinish(str, Enum):
    """Material surface characteristics."""
    SMOOTH = "smooth"  # Polished, specular
    ROUGH = "rough"  # Matte, diffuse
    WEATHERED = "weathered"  # Oxidized, worn
    FRACTURED = "fractured"  # Broken, faceted
    UNKNOWN = "unknown"


class EntityType(str, Enum):
    """High-level entity classifications."""
    BUILDING = "building"
    STRUCTURE = "structure"
    VEHICLE = "vehicle"
    TERRAIN = "terrain"
    VEGETATION = "vegetation"
    WATER = "water"
    NATURAL_HAZARD = "natural_hazard"
    DEBRIS = "debris"
    SENSOR = "sensor"
    ROOM = "room"  # Enclosed interior space
    WALL = "wall"  # Vertical partition/boundary element
    FLOOR = "floor"  # Horizontal walking surface within a level
    CEILING = "ceiling"  # Upper interior boundary of a room
    ROOF = "roof"  # Exterior top covering of a building
    COLUMN = "column"  # Vertical load-bearing member
    BEAM = "beam"  # Horizontal load-bearing member
    DOOR = "door"  # Openable wall opening for passage
    WINDOW = "window"  # Wall opening for light/view
    STAIRS = "stairs"  # Vertical circulation element
    # Building-topology coherence (auto-recon sprint; additive -- same
    # backward-compatible pattern as the P7-03 expansion above):
    STOREY = "storey"  # One building level; CONTAINS the rooms at its measured floor height
    CORRIDOR = "corridor"  # Elongated circulation space connecting rooms on its sides
    OPENING = "opening"  # Measured wall void not classifiable as door or window (generic opening)
    SUPPORT_SURFACE = "support_surface"  # Horizontal support surface: tabletop, shelf, stair tread (B09)
    # Architectural perception expansion (P7-03; additive -- v1 worlds
    # without these values are unaffected, and enum serialization is
    # by value so old data loads unchanged):
    DOME = "dome"  # Hemispherical/ellipsoidal roof structure
    ARCH = "arch"  # Curved spanning structure over an opening
    ROAD = "road"  # Vehicular travel surface
    CURB = "curb"  # Raised edge between road and sidewalk
    SIDEWALK = "sidewalk"  # Pedestrian walking surface adjacent to a road
    INFRASTRUCTURE = "infrastructure"  # General built infrastructure not otherwise classified
    # City-scale hierarchy (Agent 3 world-construction; additive -- same
    # backward-compatible pattern as the P7-03 expansion above). These are
    # containment-level classifications, not new geometry kinds: a City
    # entity has no geometry of its own, only PART_OF/CONTAINS relationship
    # edges to the Districts/Blocks/Buildings/Rooms beneath it (see
    # engine/scene_graph/graph.py SceneGraph.contents_of/container_of).
    STREET = "street"  # Named public way; distinct from a ROAD's physical travel surface
    PLOT = "plot"  # Single parcel of land (may hold one or more Buildings)
    BLOCK = "block"  # Group of adjacent Plots bounded by Streets
    MULTI_BLOCK = "multi_block"  # Aggregation of adjacent Blocks
    LOCALITY = "locality"  # Named neighborhood/area
    WARD = "ward"  # Administrative subdivision of a District
    DISTRICT = "district"  # Administrative subdivision of a City
    CITY = "city"  # Top-level city-scale containment root
    # Interior architectural hierarchy (additive, backward-compatible):
    LEVEL = "level"  # Building vertical level / storey
    FURNITURE = "furniture"  # Movable floor-standing object (sofa, bed, table...); additive, v1 worlds unaffected
    UNKNOWN = "unknown"


class RelationshipKind(str, Enum):
    """Semantic relationships between entities."""
    PART_OF = "part_of"  # Structural containment (window part_of building)
    ATTACHED_TO = "attached_to"  # Mechanical attachment
    ADJACENT_TO = "adjacent_to"  # Spatial proximity
    ADJOINS = "adjoins"  # Topology adjacency seam (v2)
    COLLIDES_WITH = "collides_with"  # Contact (physics)
    CONTAINS = "contains"  # Conceptual containment
    OVERLAPS = "overlaps"  # Spatial overlap
    SUPPORTS = "supports"  # Load-bearing
    SUPPORTED_BY = "supported_by"  # Gravity/load supported by another entity (inverse of supports)
    CROSSES = "crosses"  # Spatial intersection (without support)
    RESTS_ON = "rests_on"  # Gravity support
    MOUNTED_ON = "mounted_on"  # Wall or vertical surface mounted (e.g. TV, switch, mirror)
    INSIDE = "inside"  # Geometrically enclosed within a room, space, or container
    EMBEDDED_IN = "embedded_in"  # Embedded within wall/floor (e.g. conduit, junction box)
    OCCLUDES = "occludes"  # Line-of-sight occlusion between entities
    CONNECTS = "connects"  # Functional connection (doorway connects spaces, stair connects levels)
    UNKNOWN = "unknown"


class TemporalEventType(str, Enum):
    """Types of temporal changes."""
    CREATION = "creation"  # Entity first appeared
    OBSERVATION = "observation"  # Observed at this time
    MODIFICATION = "modification"  # State changed
    DESTRUCTION = "destruction"  # Entity ceased to exist
    MEASUREMENT = "measurement"  # Measurement taken
    SIMULATION_STATE = "simulation_state"  # Physics state snapshot


# ===== Core Data Structures =====

@dataclass
class Vector3:
    """3D point or vector."""
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        self.x = float(self.x)
        self.y = float(self.y)
        self.z = float(self.z)

    def to_dict(self) -> dict:
        return {"x": float(self.x), "y": float(self.y), "z": float(self.z)}

    @staticmethod
    def from_dict(data: dict) -> Vector3:
        return Vector3(x=data["x"], y=data["y"], z=data["z"])


@dataclass
class Quaternion:
    """Rotation as quaternion (w, x, y, z)."""
    w: float
    x: float
    y: float
    z: float

    def to_dict(self) -> dict:
        return {"w": self.w, "x": self.x, "y": self.y, "z": self.z}

    @staticmethod
    def from_dict(data: dict) -> Quaternion:
        return Quaternion(w=data["w"], x=data["x"], y=data["y"], z=data["z"])


@dataclass
class Measurement:
    """A measured value with unit and precision.

    `precision_note` is an optional, non-semantic annotation naming HOW
    the precision was obtained (e.g. "measured spread of 3 views",
    "documented confidence heuristic"). It never changes equality or
    serialization of the measured quantity itself -- it exists so a
    downstream consumer can distinguish measured from heuristic
    uncertainty instead of trusting a number blindly.

    `uncertain` is an optional Uncertain scalar (value + sigma + basis)
    from the uncertainty propagation engine (P10-02). When present, it
    supersedes the legacy `precision`/`confidence` fields for formal
    uncertainty propagation. Additive: old v1 worlds without this field
    load unchanged.
    """
    value: float
    unit: str  # SI units only (meter, kg, second, etc.)
    precision: float | None = None  # Standard deviation or margin of error (legacy); None = not measured
    timestamp: float | None = None
    provenance: Provenance = Provenance.UNKNOWN
    confidence: float | None = None
    precision_note: str | None = None
    # P10-02: formal uncertainty propagation (value + sigma + basis)
    uncertain: UncertainScalar | None = None

    def to_dict(self) -> dict:
        d = {
            "value": self.value,
            "unit": self.unit,
            "precision": self.precision,
            "timestamp": self.timestamp,
            "provenance": self.provenance.value,
            "confidence": self.confidence,
        }
        if self.precision_note is not None:
            d["precision_note"] = self.precision_note
        if self.uncertain is not None:
            d["uncertain"] = self.uncertain.to_dict()
        return d

    @staticmethod
    def from_dict(data: dict) -> Measurement:
        uncertain_data = data.get("uncertain")
        return Measurement(
            value=data["value"],
            unit=data["unit"],
            precision=data.get("precision"),  # absent/null stays unknown: never a substituted 0.01
            timestamp=data.get("timestamp"),
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            precision_note=data.get("precision_note"),
            uncertain=UncertainScalar.from_dict(uncertain_data) if uncertain_data else None,
        )


@dataclass
class Observation:
    """Recorded sensory input (image, LiDAR, etc.)."""
    id: str = field(default_factory=lambda: f"obs-{uuid4()}")
    sensor_type: str = ""  # "camera", "lidar", "radar", "manual"
    timestamp: float = 0.0
    frame_id: str = ""  # Sensor frame in coordinate system
    data_uri: str = ""  # Reference to raw data (file:// or remote URL)
    data_hash: str = ""  # SHA256 of data for integrity
    metadata: dict = field(default_factory=dict)  # Sensor-specific (focal length, etc.)
    confidence: float | None = None  # None = "not measured", or calibrated float [0.0, 1.0]
    uncertainty: Uncertainty = field(default_factory=Uncertainty)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sensor_type": self.sensor_type,
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "data_uri": self.data_uri,
            "data_hash": self.data_hash,
            "metadata": self.metadata,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty.to_dict(),
        }

    @staticmethod
    def from_dict(data: dict) -> Observation:
        return Observation(
            id=data.get("id", f"obs-{uuid4()}"),
            sensor_type=data.get("sensor_type", ""),
            timestamp=data.get("timestamp", 0.0),
            frame_id=data.get("frame_id", ""),
            data_uri=data.get("data_uri", ""),
            data_hash=data.get("data_hash", ""),
            metadata=data.get("metadata", {}),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            uncertainty=Uncertainty.from_dict(data.get("uncertainty", {})),
        )


@dataclass
class PhysicalProperties:
    """Material and mechanical properties."""
    density: Measurement | None = None  # kg/m^3
    mass: Measurement | None = None  # kg
    volume: Measurement | None = None  # m^3
    friction_coefficient: float | None = None  # Unitless
    restitution: float | None = None  # Unitless (0-1)
    young_modulus: Measurement | None = None  # Pa (elasticity)
    thermal_conductivity: Measurement | None = None  # W/(m*K)
    specific_heat: Measurement | None = None  # J/(kg*K)
    ignition_temperature: Measurement | None = None  # Kelvin
    tensile_strength: Measurement | None = None  # Pa
    shear_strength: Measurement | None = None  # Pa
    custom_properties: dict = field(default_factory=dict)  # Domain-specific

    def to_dict(self) -> dict:
        return {
            "density": self.density.to_dict() if self.density else None,
            "mass": self.mass.to_dict() if self.mass else None,
            "volume": self.volume.to_dict() if self.volume else None,
            "friction_coefficient": self.friction_coefficient,
            "restitution": self.restitution,
            "young_modulus": self.young_modulus.to_dict() if self.young_modulus else None,
            "thermal_conductivity": self.thermal_conductivity.to_dict() if self.thermal_conductivity else None,
            "specific_heat": self.specific_heat.to_dict() if self.specific_heat else None,
            "ignition_temperature": self.ignition_temperature.to_dict() if self.ignition_temperature else None,
            "tensile_strength": self.tensile_strength.to_dict() if self.tensile_strength else None,
            "shear_strength": self.shear_strength.to_dict() if self.shear_strength else None,
            "custom_properties": self.custom_properties,
        }

    @staticmethod
    def from_dict(data: dict) -> PhysicalProperties:
        return PhysicalProperties(
            density=Measurement.from_dict(data["density"]) if data.get("density") else None,
            mass=Measurement.from_dict(data["mass"]) if data.get("mass") else None,
            volume=Measurement.from_dict(data["volume"]) if data.get("volume") else None,
            friction_coefficient=data.get("friction_coefficient"),
            restitution=data.get("restitution"),
            young_modulus=Measurement.from_dict(data["young_modulus"]) if data.get("young_modulus") else None,
            thermal_conductivity=Measurement.from_dict(data["thermal_conductivity"]) if data.get("thermal_conductivity") else None,
            specific_heat=Measurement.from_dict(data["specific_heat"]) if data.get("specific_heat") else None,
            ignition_temperature=Measurement.from_dict(data["ignition_temperature"]) if data.get("ignition_temperature") else None,
            tensile_strength=Measurement.from_dict(data["tensile_strength"]) if data.get("tensile_strength") else None,
            shear_strength=Measurement.from_dict(data["shear_strength"]) if data.get("shear_strength") else None,
            custom_properties=data.get("custom_properties", {}),
        )


@dataclass
class Material:
    """Material definition with provenance."""
    id: str = field(default_factory=lambda: f"mat-{uuid4()}")
    name: str = ""
    class_name: str = "generic"  # wood, concrete, steel, glass, etc.
    surface_finish: SurfaceFinish = SurfaceFinish.UNKNOWN
    color_rgb: tuple[float, float, float] = (0.5, 0.5, 0.5)  # sRGB, 0-1
    properties: PhysicalProperties = field(default_factory=PhysicalProperties)
    provenance: Provenance = Provenance.UNKNOWN
    confidence: float | None = None
    observations: list[Observation] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "class_name": self.class_name,
            "surface_finish": self.surface_finish.value,
            "color_rgb": list(self.color_rgb),
            "properties": self.properties.to_dict(),
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "observations": [o.to_dict() for o in self.observations],
        }

    @staticmethod
    def from_dict(data: dict) -> Material:
        return Material(
            id=data.get("id", f"mat-{uuid4()}"),
            name=data.get("name", ""),
            class_name=data.get("class_name", "generic"),
            surface_finish=SurfaceFinish(data.get("surface_finish", SurfaceFinish.UNKNOWN.value)),
            color_rgb=tuple(data.get("color_rgb", [0.5, 0.5, 0.5])),
            properties=PhysicalProperties.from_dict(data.get("properties", {})),
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            observations=[Observation.from_dict(o) for o in data.get("observations", [])],
        )


@dataclass
class Geometry:
    """3D geometry representation.

    bounds_min / bounds_max, and the vertices and points behind data_uri, are in WORLD coordinates. Entity.transform
    position is where the producer says the thing is (usually its centre); it is never added to them.
    """
    id: str = field(default_factory=lambda: f"geom-{uuid4()}")
    type: GeometryType = GeometryType.UNKNOWN
    lod_level: int = 0  # Level of detail (0=coarse, higher=detail)
    vertex_count: int | None = None
    triangle_count: int | None = None
    data_uri: str = ""  # Reference to geometry file (OBJ, GLB, PLY, etc.)
    data_hash: str = ""  # SHA256 for integrity
    bounds_min: Vector3 | None = None  # Bounding box
    bounds_max: Vector3 | None = None
    provenance: Provenance = Provenance.UNKNOWN
    confidence: float | None = None
    observations: list[Observation] = field(default_factory=list)
    # Quality measurements recorded at production time (e.g. a mesh
    # quality report's to_dict()), or None when none were measured.
    # Additive like Entity.statement_state: old v1 dicts load fine
    # without the key, and measurements are recorded facts, never
    # fabricated to make a geometry look validated.
    quality_metrics: dict | None = None
    # Multi-representation contract (additive; omitted from dicts while empty so v1 worlds stay byte-identical).
    # frame: coordinate frame the bounds/payload are expressed in ("" = the world's own coordinate_frame).
    # derived_from: id of the Geometry this one was computed from (mesh from TSDF, LOD from mesh, ...), so
    # provenance of a representation is traceable and an edit to the source can invalidate its derivatives.
    frame: str = ""
    derived_from: str = ""
    # units: unit of the coordinates ("meter", "model_unit", ...; "" = not recorded).
    # metric_status: "metric" (physically scaled), "relative" (arbitrary/SfM scale), "unknown" ("" = not recorded).
    #   Never inferred: a producer states it, and validation refuses metric units on a non-metric status.
    # evidence_ids: source evidence (image/scan/observation ids) the geometry was computed from.
    # created_in_version: WorldIR.version stamp when this representation was written ("" semantic: None = unset).
    units: str = ""
    metric_status: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    created_in_version: int | None = None

    def to_dict(self) -> dict:
        d: dict = {
            "id": self.id,
            "type": self.type.value,
            "lod_level": self.lod_level,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "data_uri": self.data_uri,
            "data_hash": self.data_hash,
            "bounds_min": self.bounds_min.to_dict() if self.bounds_min else None,
            "bounds_max": self.bounds_max.to_dict() if self.bounds_max else None,
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "observations": [o.to_dict() for o in self.observations],
            "quality_metrics": self.quality_metrics,
        }
        if self.frame:
            d["frame"] = self.frame
        if self.derived_from:
            d["derived_from"] = self.derived_from
        if self.units:
            d["units"] = self.units
        if self.metric_status:
            d["metric_status"] = self.metric_status
        if self.evidence_ids:
            d["evidence_ids"] = list(self.evidence_ids)
        if self.created_in_version is not None:
            d["created_in_version"] = self.created_in_version
        return d

    @staticmethod
    def from_dict(data: dict) -> Geometry:
        return Geometry(
            id=data.get("id", f"geom-{uuid4()}"),
            type=GeometryType(data.get("type", GeometryType.UNKNOWN.value)),
            lod_level=data.get("lod_level", 0),
            vertex_count=data.get("vertex_count"),
            triangle_count=data.get("triangle_count"),
            data_uri=data.get("data_uri", ""),
            data_hash=data.get("data_hash", ""),
            bounds_min=Vector3.from_dict(data["bounds_min"]) if data.get("bounds_min") else None,
            bounds_max=Vector3.from_dict(data["bounds_max"]) if data.get("bounds_max") else None,
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            observations=[Observation.from_dict(o) for o in data.get("observations", [])],
            quality_metrics=data.get("quality_metrics"),
            frame=data.get("frame", "") or "",
            derived_from=data.get("derived_from", "") or "",
            units=data.get("units", "") or "",
            metric_status=data.get("metric_status", "") or "",
            evidence_ids=list(data.get("evidence_ids", []) or []),
            created_in_version=data.get("created_in_version"),
        )


@dataclass
class Surface:
    """Surface definition with material assignment."""
    id: str = field(default_factory=lambda: f"surf-{uuid4()}")
    name: str = ""
    geometry_id: str = ""  # Reference to Geometry
    material_id: str = ""  # Reference to Material
    area: Measurement | None = None
    normal_direction: Vector3 | None = None
    custom_attributes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "geometry_id": self.geometry_id,
            "material_id": self.material_id,
            "area": self.area.to_dict() if self.area else None,
            "normal_direction": self.normal_direction.to_dict() if self.normal_direction else None,
            "custom_attributes": self.custom_attributes,
        }

    @staticmethod
    def from_dict(data: dict) -> Surface:
        return Surface(
            id=data.get("id", f"surf-{uuid4()}"),
            name=data.get("name", ""),
            geometry_id=data.get("geometry_id", ""),
            material_id=data.get("material_id", ""),
            area=Measurement.from_dict(data["area"]) if data.get("area") else None,
            normal_direction=Vector3.from_dict(data["normal_direction"]) if data.get("normal_direction") else None,
            custom_attributes=data.get("custom_attributes", {}),
        )


@dataclass
class Relationship:
    """Entity relationship with provenance."""
    kind: RelationshipKind
    target_id: str
    # An unstated confidence/provenance must never read as "observed with certainty": the defaults say
    # "not measured, unknown origin". Producers pass the measured confidence and the true provenance.
    confidence: float | None = None
    provenance: Provenance = Provenance.UNKNOWN
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind.value if hasattr(self.kind, "value") else self.kind,
            "target_id": self.target_id,
            "confidence": self.confidence,
            "provenance": self.provenance.value,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: dict) -> Relationship:
        return Relationship(
            kind=RelationshipKind(data.get("kind", RelationshipKind.UNKNOWN.value)),
            target_id=data["target_id"],
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Component:
    """Generic component attached to entity (used by future subsystems)."""
    id: str = field(default_factory=lambda: f"comp-{uuid4()}")
    type: str = ""  # e.g., "physics", "destruction", "fire"
    data: dict = field(default_factory=dict)
    provenance: Provenance = Provenance.UNKNOWN

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "data": self.data,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(data: dict) -> Component:
        return Component(
            id=data.get("id", f"comp-{uuid4()}"),
            type=data.get("type", ""),
            data=data.get("data", {}),
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
        )


@dataclass
class TemporalEvent:
    """Change in entity state over time."""
    id: str = field(default_factory=lambda: f"evt-{uuid4()}")
    type: TemporalEventType = TemporalEventType.OBSERVATION
    timestamp: float = 0.0
    entity_id: str = ""
    state_before: dict = field(default_factory=dict)
    state_after: dict = field(default_factory=dict)
    provenance: Provenance = Provenance.UNKNOWN

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type.value,
            "timestamp": self.timestamp,
            "entity_id": self.entity_id,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(data: dict) -> TemporalEvent:
        return TemporalEvent(
            id=data.get("id", f"evt-{uuid4()}"),
            type=TemporalEventType(data.get("type", TemporalEventType.OBSERVATION.value)),
            timestamp=data.get("timestamp", 0.0),
            entity_id=data.get("entity_id", ""),
            state_before=data.get("state_before", {}),
            state_after=data.get("state_after", {}),
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
        )


@dataclass
class CausalRelation:
    """Causal dependency between events."""
    cause_id: str = ""
    effect_id: str = ""
    relationship_type: str = ""  # e.g., "triggers", "enables", "prevents"
    confidence: float | None = None
    provenance: Provenance = Provenance.INFERRED

    def to_dict(self) -> dict:
        return {
            "cause_id": self.cause_id,
            "effect_id": self.effect_id,
            "relationship_type": self.relationship_type,
            "confidence": self.confidence,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(data: dict) -> CausalRelation:
        return CausalRelation(
            cause_id=data.get("cause_id", ""),
            effect_id=data.get("effect_id", ""),
            relationship_type=data.get("relationship_type", ""),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            provenance=Provenance(data.get("provenance", Provenance.INFERRED.value)),
        )


@dataclass
class ConfidenceVector:
    """Multi-dimensional confidence vector (Blueprint 11, Task 7.1).

    Each dimension is a float in [0.0, 1.0] representing measured confidence,
    or None when that dimension was not measured. None represents 'not measured'
    -- never fabricated or defaulted to 0.5.
    """
    classification: float | None = None
    identity: float | None = None
    position: float | None = None
    orientation: float | None = None
    dimensions: float | None = None
    geometry: float | None = None
    completeness: float | None = None
    material: float | None = None
    colour: float | None = None
    topology: float | None = None
    cross_view: float | None = None

    def to_dict(self) -> dict:
        return {
            "classification": self.classification,
            "identity": self.identity,
            "position": self.position,
            "orientation": self.orientation,
            "dimensions": self.dimensions,
            "geometry": self.geometry,
            "completeness": self.completeness,
            "material": self.material,
            "colour": self.colour,
            "topology": self.topology,
            "cross_view": self.cross_view,
        }

    @staticmethod
    def from_dict(data: dict | None) -> ConfidenceVector:
        if not data or not isinstance(data, dict):
            return ConfidenceVector()
        return ConfidenceVector(
            classification=data.get("classification"),
            identity=data.get("identity"),
            position=data.get("position"),
            orientation=data.get("orientation"),
            dimensions=data.get("dimensions"),
            geometry=data.get("geometry"),
            completeness=data.get("completeness"),
            material=data.get("material"),
            colour=data.get("colour"),
            topology=data.get("topology"),
            cross_view=data.get("cross_view"),
        )


# ===== Entity =====

def _load_external_references(raw) -> tuple:
    # lazy: v2_extensions imports this module
    from .v2_extensions import ExternalReference

    return tuple(ExternalReference.from_dict(r) for r in raw)


@dataclass
class Entity:
    """A world entity with full provenance tracking."""
    id: str = field(default_factory=lambda: f"ent-{uuid4()}")
    type: EntityType = EntityType.UNKNOWN
    name: str = ""
    transform: dict | None = None  # Externalized transform (from coordinates system)
    geometry_ids: list[str] = field(default_factory=list)
    material_ids: list[str] = field(default_factory=list)
    surface_ids: list[str] = field(default_factory=list)
    component_ids: list[str] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    semantic_labels: list[str] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    temporal_events: list[TemporalEvent] = field(default_factory=list)
    provenance: Provenance = Provenance.UNKNOWN
    # Optional measured confidence [0.0, 1.0]. None means "not measured", never a fabricated 0.5
    confidence: float | None = None
    confidence_basis: str | None = None
    confidence_vector: ConfidenceVector = field(default_factory=ConfidenceVector)
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    custom_properties: dict = field(default_factory=dict)
    # WorldIR 2.0 (P9-01): additive, optional statement-state classification
    # (constitution sec 4 OBSERVED/INFERRED/DERIVED/PREDICTED/SIMULATED/
    # PROCEDURAL distinction). None means "not classified" -- v1 worlds
    # serialized without this field must load with this as None, never a
    # fabricated guess. See world_ir/statement_state.py.
    statement_state: StatementState | None = None
    # WorldIR 2.0 (P9-01, additive): typed links to resources the world does not own (images, COLMAP models,
    # reports). Empty = v1 behavior; serialized only when non-empty so v1 dicts stay byte-identical.
    external_references: tuple = ()

    @property
    def extra_fields(self) -> dict:
        return self.custom_properties

    @extra_fields.setter
    def extra_fields(self, val: dict) -> None:
        self.custom_properties = val or {}

    @property
    def material(self) -> str | None:
        """Material classification attribute (Blueprint 11 & Task 10.2)."""
        attrs = self.custom_properties.get("attributes")
        if isinstance(attrs, dict) and attrs.get("material"):
            return str(attrs["material"])
        return self.custom_properties.get("material") or self.custom_properties.get("material_label")

    @property
    def material_confidence(self) -> float | None:
        """Material classification confidence [0..1] (Blueprint 11 & Task 10.2)."""
        attrs = self.custom_properties.get("attributes")
        if isinstance(attrs, dict) and attrs.get("material_confidence") is not None:
            return float(attrs["material_confidence"])
        conf = self.custom_properties.get("material_confidence")
        return float(conf) if conf is not None else None

    def to_dict(self) -> dict:
        # Coerce type to EntityType enum if a raw string was passed at construction.
        entity_type = self.type if isinstance(self.type, EntityType) else EntityType(self.type)
        # Serialize Transform objects; pass None or plain dicts through as-is.
        from world_ir.coordinates import Transform as _Transform
        transform_out = (
            self.transform.to_dict()
            if isinstance(self.transform, _Transform)
            else self.transform
        )
        d = {
            "id": self.id,
            "type": entity_type.value,
            "name": self.name,
            "transform": transform_out,
            "geometry_ids": list(self.geometry_ids),
            "material_ids": list(self.material_ids),
            "surface_ids": list(self.surface_ids),
            "component_ids": list(self.component_ids),
            "relationships": [r.to_dict() for r in self.relationships],
            "semantic_labels": list(self.semantic_labels),
            "observations": [o.to_dict() for o in self.observations],
            "temporal_events": [e.to_dict() for e in self.temporal_events],
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty.to_dict(),
            "custom_properties": self.custom_properties,
            "statement_state": self.statement_state.value if self.statement_state else None,
        }
        if self.confidence_basis is not None:
            d["confidence_basis"] = self.confidence_basis
        # Additive field: an entirely unmeasured vector is omitted so pre-7.1 worlds round-trip unchanged.
        cv = self.confidence_vector.to_dict() if self.confidence_vector else None
        if cv and any(v is not None for v in cv.values()):
            d["confidence_vector"] = cv
        if self.external_references:
            d["external_references"] = [ref.to_dict() for ref in self.external_references]
        return d

    @staticmethod
    def from_dict(data: dict) -> Entity:
        raw_state = data.get("statement_state")
        return Entity(
            id=data.get("id", f"ent-{uuid4()}"),
            type=EntityType(data.get("type", EntityType.UNKNOWN.value)),
            name=data.get("name", ""),
            transform=data.get("transform"),
            geometry_ids=list(data.get("geometry_ids", [])),
            material_ids=list(data.get("material_ids", [])),
            surface_ids=list(data.get("surface_ids", [])),
            component_ids=list(data.get("component_ids", [])),
            relationships=[Relationship.from_dict(r) for r in data.get("relationships", [])],
            semantic_labels=list(data.get("semantic_labels", [])),
            observations=[Observation.from_dict(o) for o in data.get("observations", [])],
            temporal_events=[TemporalEvent.from_dict(e) for e in data.get("temporal_events", [])],
            provenance=Provenance(data.get("provenance", Provenance.UNKNOWN.value)),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            confidence_basis=data.get("confidence_basis"),
            confidence_vector=ConfidenceVector.from_dict(data.get("confidence_vector")),
            uncertainty=Uncertainty.from_dict(data.get("uncertainty", {})),
            custom_properties=data.get("custom_properties", {}),
            statement_state=StatementState(raw_state) if raw_state else None,
            external_references=_load_external_references(data.get("external_references", [])),
        )
