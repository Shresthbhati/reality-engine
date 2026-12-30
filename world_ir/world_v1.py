"""
WorldIR V1 Complete Implementation (V11 spec §6-§40, §103).

The World is the authoritative container for all reconstructed reality:
- Entities and relationships
- Geometry and materials
- Temporal state and events
- Causal chains
- Provenance and uncertainty tracking
- Multiple coordinate frames and branches

INVARIANT: Every serialization must be bit-identical after deserialization.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional, Any
from uuid import uuid4

from provenance import Provenance, Uncertainty
from .schema_v1 import (
    Entity, Geometry, Material, Surface, Component, Relationship,
    TemporalEvent, CausalRelation, Observation
)
from .coordinates import Frame, Transform
from .v2_extensions import Hierarchy, TemporalHistory, TopologyGraph
from .geo import GeoAnchor


@dataclass
class Branch:
    """Alternative simulation timeline (branching scenarios)."""
    id: str = field(default_factory=lambda: f"branch-{uuid4()}")
    name: str = ""
    parent_id: Optional[str] = None  # Reference to parent branch (None = main)
    created_at: float = 0.0
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.parent_id,
            "created_at": self.created_at,
            "description": self.description,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: dict) -> "Branch":
        return Branch(
            id=data.get("id", f"branch-{uuid4()}"),
            name=data.get("name", ""),
            parent_id=data.get("parent_id"),
            created_at=data.get("created_at", 0.0),
            description=data.get("description", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Scenario:
    """Simulation scenario definition."""
    id: str = field(default_factory=lambda: f"scenario-{uuid4()}")
    name: str = ""
    description: str = ""
    parameters: dict = field(default_factory=dict)  # Scenario-specific parameters
    branch_id: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "branch_id": self.branch_id,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: dict) -> "Scenario":
        return Scenario(
            id=data.get("id", f"scenario-{uuid4()}"),
            name=data.get("name", ""),
            description=data.get("description", ""),
            parameters=data.get("parameters", {}),
            branch_id=data.get("branch_id", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class SimulationState:
    """Physics simulation state snapshot."""
    tick: int = 0
    timestamp: float = 0.0
    dt: float = 0.01
    body_states: dict = field(default_factory=dict)  # entity_id -> {position, velocity, rotation, angular_velocity}
    contact_count: int = 0
    total_energy: float = 0.0
    provenance: Provenance = Provenance.GENERATED

    def to_dict(self) -> dict:
        return {
            "tick": self.tick,
            "timestamp": self.timestamp,
            "dt": self.dt,
            "body_states": self.body_states,
            "contact_count": self.contact_count,
            "total_energy": self.total_energy,
            "provenance": self.provenance.value,
        }

    @staticmethod
    def from_dict(data: dict) -> "SimulationState":
        return SimulationState(
            tick=data.get("tick", 0),
            timestamp=data.get("timestamp", 0.0),
            dt=data.get("dt", 0.01),
            body_states=data.get("body_states", {}),
            contact_count=data.get("contact_count", 0),
            total_energy=data.get("total_energy", 0.0),
            provenance=Provenance(data.get("provenance", Provenance.GENERATED.value)),
        )


@dataclass
class TemporalState:
    """Time-dependent world state (seasons, day/night, etc.)."""
    current_time: float = 0.0  # Seconds since epoch or scenario start
    date_time: Optional[str] = None  # ISO 8601 format
    season: str = "unknown"  # spring, summer, fall, winter
    weather: str = "clear"  # clear, cloudy, rain, snow, storm
    time_of_day: float = 0.5  # 0.0-1.0 (0=midnight, 0.5=noon)
    simulation_states: list[SimulationState] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "current_time": self.current_time,
            "date_time": self.date_time,
            "season": self.season,
            "weather": self.weather,
            "time_of_day": self.time_of_day,
            "simulation_states": [s.to_dict() for s in self.simulation_states],
        }

    @staticmethod
    def from_dict(data: dict) -> "TemporalState":
        return TemporalState(
            current_time=data.get("current_time", 0.0),
            date_time=data.get("date_time"),
            season=data.get("season", "unknown"),
            weather=data.get("weather", "clear"),
            time_of_day=data.get("time_of_day", 0.5),
            simulation_states=[
                SimulationState.from_dict(s) for s in data.get("simulation_states", [])
            ],
        )


@dataclass
class WorldIR:
    """Complete canonical world representation."""

    # Identity and Versioning
    id: str = field(default_factory=lambda: f"world-{uuid4()}")
    name: str = ""
    version: int = 1  # Schema version
    # created_at/modified_at are wall-clock bookkeeping metadata, not
    # simulation state -- but the same object flows through deterministic
    # paths (hashing, golden-file comparison, replay) where an unrequested
    # datetime.now() default would silently make two otherwise-identical
    # worlds compare unequal depending on when they were constructed.
    # Default to 0.0 ("unset"), matching Branch.created_at's convention
    # (see Branch dataclass above) -- callers that want a real wall-clock
    # timestamp (e.g. actually persisting a newly-authored world) must
    # stamp it explicitly via `WorldIR(..., created_at=time.time())` or
    # equivalent, rather than relying on an implicit default.
    created_at: float = 0.0
    modified_at: float = 0.0

    # Core Data
    entities: dict[str, Entity] = field(default_factory=dict)
    geometries: dict[str, Geometry] = field(default_factory=dict)
    materials: dict[str, Material] = field(default_factory=dict)
    surfaces: dict[str, Surface] = field(default_factory=dict)
    components: dict[str, Component] = field(default_factory=dict)

    # Temporal and Events
    temporal_state: TemporalState = field(default_factory=TemporalState)
    temporal_events: dict[str, TemporalEvent] = field(default_factory=dict)
    causal_relations: list[CausalRelation] = field(default_factory=list)

    # Branching and Scenarios
    # Empty = derived from the world's own id in __post_init__. A fresh uuid4 per instance made two worlds built from
    # the same inputs differ in a field no input controls, so every deterministic producer had to pin it by hand.
    main_branch_id: str = ""
    branches: dict[str, Branch] = field(default_factory=dict)
    scenarios: dict[str, Scenario] = field(default_factory=dict)

    # Coordinate System and Transforms
    coordinate_frame: Frame = Frame.WORLD
    transforms: dict[str, Transform] = field(default_factory=dict)  # entity_id -> Transform

    # Observations and Provenance
    observations: dict[str, Observation] = field(default_factory=dict)
    global_provenance: Provenance = Provenance.UNKNOWN
    # None = not measured. A world with no measured confidence must not read as 0.5 confident.
    global_confidence: float | None = None
    global_uncertainty: Uncertainty = field(default_factory=Uncertainty)

    # Metadata
    metadata: dict = field(default_factory=dict)
    capability_toggles: dict = field(default_factory=dict)  # {capability_id: {enabled, source, version, reason, set_by}}

    # Opaque pass-through sections (preserved verbatim across roundtrips;
    # content is owned by external subsystems and must never be interpreted
    # or mutated by WorldIR code).
    environment: dict = field(default_factory=dict)   # e.g. weather, lighting
    physics: dict = field(default_factory=dict)        # e.g. gravity, material props
    # WorldIR 2.0 (P9-01, additive): the world's ordered event log. v1 worlds
    # serialize without this key (empty history is omitted) and load with an
    # empty history -- never a fabricated one.
    temporal_history: TemporalHistory = field(default_factory=TemporalHistory)

    # Contract hierarchy (blueprint 11 sec 1, task 5.1, additive): typed Building/Floor/Space/Surface/Opening links over
    # the existing entities. Empty = not recorded; omitted from serialization so older worlds stay byte-identical.
    hierarchy: Hierarchy = field(default_factory=Hierarchy)
    # Geo anchor (Blueprint 11 & 16, Task 9.3, additive): anchors local metric frame to WGS84
    geo_anchor: Optional[GeoAnchor] = None

    def __post_init__(self) -> None:
        if not self.main_branch_id:
            self.main_branch_id = f"branch-main-{self.id}"

    def topology(self) -> TopologyGraph:
        """Containment + connectivity DERIVED from the current entity relationships on demand -- never stored, so
        never stale. Dangling relationship targets are visible on the graph (reported_dangling), not healed."""
        return TopologyGraph.from_registry(list(self.entities.values()))

    def to_dict(self) -> dict:
        """Serialize to deterministically-ordered JSON-compatible dict."""
        d = self._to_dict_v1()
        if self.temporal_history.events:
            d["temporal_history"] = self.temporal_history.to_dict()
        if self.hierarchy:
            d["hierarchy"] = self.hierarchy.to_dict()
        if self.geo_anchor is not None:
            d["geo_anchor"] = self.geo_anchor.to_dict()
        return d

    def _to_dict_v1(self) -> dict:
        d = {
            "schema_version": 1,
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "entities": {
                k: v.to_dict() for k, v in sorted(self.entities.items())
            },
            "geometries": {
                k: v.to_dict() for k, v in sorted(self.geometries.items())
            },
            "materials": {
                k: v.to_dict() for k, v in sorted(self.materials.items())
            },
            "surfaces": {
                k: v.to_dict() for k, v in sorted(self.surfaces.items())
            },
            "components": {
                k: v.to_dict() for k, v in sorted(self.components.items())
            },
            "temporal_state": self.temporal_state.to_dict(),
            "temporal_events": {
                k: v.to_dict() for k, v in sorted(self.temporal_events.items())
            },
            "causal_relations": [c.to_dict() for c in sorted(self.causal_relations, key=lambda x: x.cause_id)],
            "main_branch_id": self.main_branch_id,
            "branches": {
                k: v.to_dict() for k, v in sorted(self.branches.items())
            },
            "scenarios": {
                k: v.to_dict() for k, v in sorted(self.scenarios.items())
            },
            "coordinate_frame": self.coordinate_frame.value,
            "transforms": {
                k: v.to_dict() for k, v in sorted(self.transforms.items())
            },
            "observations": {
                k: v.to_dict() for k, v in sorted(self.observations.items())
            },
            "global_provenance": self.global_provenance.value,
            "global_confidence": self.global_confidence,
            "global_uncertainty": self.global_uncertainty.to_dict(),
            "metadata": self.metadata,
            "capability_toggles": self.capability_toggles,
            "environment": self.environment,
            "physics": self.physics,
        }
        if self.temporal_history.events:
            d["temporal_history"] = self.temporal_history.to_dict()
        if self.geo_anchor is not None:
            d["geo_anchor"] = self.geo_anchor.to_dict()
        return d

    @staticmethod
    def from_dict(data: dict) -> "WorldIR":
        """Deserialize from JSON-compatible dict."""
        # Validate schema version
        schema_version = data.get("schema_version", 1)
        if schema_version != 1:
            raise ValueError(f"Unsupported WorldIR schema version: {schema_version}")

        return WorldIR(
            id=data.get("id", f"world-{uuid4()}"),
            name=data.get("name", ""),
            version=data.get("version", 1),
            created_at=data.get("created_at", 0.0),
            modified_at=data.get("modified_at", 0.0),
            entities={
                k: Entity.from_dict(v) for k, v in data.get("entities", {}).items()
            },
            geometries={
                k: Geometry.from_dict(v) for k, v in data.get("geometries", {}).items()
            },
            materials={
                k: Material.from_dict(v) for k, v in data.get("materials", {}).items()
            },
            surfaces={
                k: Surface.from_dict(v) for k, v in data.get("surfaces", {}).items()
            },
            components={
                k: Component.from_dict(v) for k, v in data.get("components", {}).items()
            },
            temporal_state=TemporalState.from_dict(data.get("temporal_state", {})),
            temporal_events={
                k: TemporalEvent.from_dict(v) for k, v in data.get("temporal_events", {}).items()
            },
            causal_relations=[
                CausalRelation.from_dict(c) for c in data.get("causal_relations", [])
            ],
            main_branch_id=data.get("main_branch_id", ""),
            branches={
                k: Branch.from_dict(v) for k, v in data.get("branches", {}).items()
            },
            scenarios={
                k: Scenario.from_dict(v) for k, v in data.get("scenarios", {}).items()
            },
            coordinate_frame=Frame(data.get("coordinate_frame", Frame.WORLD.value)),
            transforms={
                k: Transform.from_dict(v) for k, v in data.get("transforms", {}).items()
            },
            observations={
                k: Observation.from_dict(v) for k, v in data.get("observations", {}).items()
            },
            global_provenance=Provenance(data.get("global_provenance", Provenance.UNKNOWN.value)),
            # Legacy contract: files written before the field was optional carry no key and
            # keep loading as 0.5. An explicit null (a new world, nothing measured) stays None.
            global_confidence=data.get("global_confidence", 0.5),
            global_uncertainty=Uncertainty.from_dict(data.get("global_uncertainty", {})),
            metadata=data.get("metadata", {}),
            capability_toggles=data.get("capability_toggles", {}),
            environment=data.get("environment", {}),
            physics=data.get("physics", {}),
            temporal_history=TemporalHistory.from_dict(data.get("temporal_history", [])),
            hierarchy=Hierarchy.from_dict(data.get("hierarchy")),
            geo_anchor=GeoAnchor.from_dict(data["geo_anchor"]) if data.get("geo_anchor") else None,
        )

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string with deterministic ordering."""
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            separators=(',', ': '),
        )

    @staticmethod
    def from_json(json_str: str) -> "WorldIR":
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        return WorldIR.from_dict(data)

    @property
    def coordinate_system(self) -> Frame:
        """Backward-compatible alias for coordinate_frame (old world.py name)."""
        return self.coordinate_frame


    def compute_bounds(self) -> tuple[Optional[tuple[float, float, float]], Optional[tuple[float, float, float]]]:
        """Compute axis-aligned bounding box enclosing all valid geometries."""
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = float("-inf")
        found = False
        for g in self.geometries.values():
            if g.bounds_min and g.bounds_max:
                lo = (g.bounds_min.x, g.bounds_min.y, g.bounds_min.z)
                hi = (g.bounds_max.x, g.bounds_max.y, g.bounds_max.z)
                # A geometry with non-finite or inverted bounds is invalid (validate_world_ir reports it); letting
                # it contribute half its corners would put a number in the world bounds that nothing measured.
                if not all(math.isfinite(v) for v in lo + hi) or any(h < l for h, l in zip(hi, lo)):
                    continue
                found = True
                min_x = min(min_x, g.bounds_min.x)
                min_y = min(min_y, g.bounds_min.y)
                min_z = min(min_z, g.bounds_min.z)
                max_x = max(max_x, g.bounds_max.x)
                max_y = max(max_y, g.bounds_max.y)
                max_z = max(max_z, g.bounds_max.z)
        if not found:
            return None, None
        return (min_x, min_y, min_z), (max_x, max_y, max_z)

    def geographic_bounds_geojson(self) -> Optional[dict[str, Any]]:
        """Compute the world's bounding box as a GeoJSON Polygon Feature in WGS84."""
        if self.geo_anchor is None:
            return None
        b_min, b_max = self.compute_bounds()
        if b_min is None or b_max is None:
            b_min = (-5.0, -5.0, 0.0)
            b_max = (5.0, 5.0, 3.0)
        return self.geo_anchor.bounding_box_to_geojson_polygon(b_min, b_max)

    def validate(self) -> list[str]:
        """Validate world consistency and return list of issues."""
        issues = []

        # Check entity relationships reference existing entities
        for entity_id, entity in self.entities.items():
            for rel in entity.relationships:
                if rel.target_id not in self.entities and rel.target_id != entity_id:
                    issues.append(
                        f"Entity {entity_id} has dangling relationship to {rel.target_id}"
                    )

            # Check geometry references
            for geom_id in entity.geometry_ids:
                if geom_id not in self.geometries:
                    issues.append(
                        f"Entity {entity_id} references unknown geometry {geom_id}"
                    )

            # Check material references
            for mat_id in entity.material_ids:
                if mat_id not in self.materials:
                    issues.append(
                        f"Entity {entity_id} references unknown material {mat_id}"
                    )

            # Check surface references
            for surf_id in entity.surface_ids:
                if surf_id not in self.surfaces:
                    issues.append(
                        f"Entity {entity_id} references unknown surface {surf_id}"
                    )

            # Check component references
            for comp_id in entity.component_ids:
                if comp_id not in self.components:
                    issues.append(
                        f"Entity {entity_id} references unknown component {comp_id}"
                    )

        # Check surface references valid geometries and materials
        for surface_id, surface in self.surfaces.items():
            if surface.geometry_id and surface.geometry_id not in self.geometries:
                issues.append(f"Surface {surface_id} references unknown geometry {surface.geometry_id}")
            if surface.material_id and surface.material_id not in self.materials:
                issues.append(f"Surface {surface_id} references unknown material {surface.material_id}")

        # Check temporal events reference existing entities
        for event_id, event in self.temporal_events.items():
            if event.entity_id and event.entity_id not in self.entities:
                issues.append(f"Temporal event {event_id} references unknown entity {event.entity_id}")

        # Check causal relations reference existing events
        for causal in self.causal_relations:
            if causal.cause_id and causal.cause_id not in self.temporal_events:
                issues.append(f"Causal relation references unknown cause event {causal.cause_id}")
            if causal.effect_id and causal.effect_id not in self.temporal_events:
                issues.append(f"Causal relation references unknown effect event {causal.effect_id}")

        # Check branch hierarchy
        for branch_id, branch in self.branches.items():
            if branch.parent_id and branch.parent_id not in self.branches and branch.parent_id != self.main_branch_id:
                issues.append(f"Branch {branch_id} has unknown parent {branch.parent_id}")

        # Check scenario branch references
        for scenario_id, scenario in self.scenarios.items():
            if scenario.branch_id and scenario.branch_id not in self.branches:
                issues.append(f"Scenario {scenario_id} references unknown branch {scenario.branch_id}")

        issues.extend(f"Hierarchy {p}" for p in self.hierarchy.problems(self.entities))

        # capability_toggles validation: each entry must have enabled (bool) and source (valid level)
        _VALID_TOGGLE_SOURCES = {"global", "project", "world", "job", "entity"}
        for cap_id, toggle in self.capability_toggles.items():
            if not isinstance(toggle, dict):
                issues.append(f"capability_toggles[{cap_id!r}] must be a dict, got {type(toggle).__name__}")
                continue
            if "enabled" not in toggle:
                issues.append(f"capability_toggles[{cap_id!r}] missing required key 'enabled'")
            elif not isinstance(toggle["enabled"], bool):
                issues.append(f"capability_toggles[{cap_id!r}]['enabled'] must be bool, got {type(toggle['enabled']).__name__}")
            src = toggle.get("source")
            if src is not None and src not in _VALID_TOGGLE_SOURCES:
                issues.append(f"capability_toggles[{cap_id!r}]['source']={src!r} not in {sorted(_VALID_TOGGLE_SOURCES)}")

        return issues
