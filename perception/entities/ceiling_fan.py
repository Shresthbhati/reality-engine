"""A ceiling fan is rod, motor, hub and blades around one rotation axis -- never one box.

Only the parts that were passed in exist: an observed part needs evidence, nothing is filled in from a typical fan
(no default blade count, no default size). A part with an unknown dimension is recorded but gets no shape.
``source="user"`` builds a user-placed fan, labelled user-specified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from perception.entities.parts import attach_box, dim, label_user
from provenance import Provenance
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    Observation,
    Relationship,
    RelationshipKind,
)

Vec = tuple[float, float, float]


@dataclass(frozen=True)
class RodPart:
    length_m: float | None = None
    radius_m: float | None = None
    evidence_ids: tuple[str, ...] = ()
    confidence: float = 0.5


@dataclass(frozen=True)
class CylinderPart:                                  # motor, hub
    radius_m: float | None = None
    height_m: float | None = None
    evidence_ids: tuple[str, ...] = ()
    confidence: float = 0.5


@dataclass(frozen=True)
class BladeObservation:
    azimuth_rad: float
    length_m: float | None = None
    width_m: float | None = None
    root_radius_m: float | None = None            # None: drawn from the hub radius, else from the axis
    evidence_ids: tuple[str, ...] = ()
    confidence: float = 0.5


@dataclass
class FanBuild:
    entities: list[Entity]
    rejected: list[dict] = field(default_factory=list)
    geometries: list[Geometry] = field(default_factory=list)

    def add_to(self, world):
        world.entities.update({e.id: e for e in self.entities})
        world.geometries.update({g.id: g for g in self.geometries})
        return world


def build_ceiling_fan(entity_id: str, *, axis_point: Vec, axis: Vec = (0.0, -1.0, 0.0), rod: RodPart | None = None,
                      motor: CylinderPart | None = None, hub: CylinderPart | None = None,
                      blades: Sequence[BladeObservation] = (), metric: bool = False, source: str = "observed",
                      host_ceiling_id: str | None = None) -> FanBuild:
    """``axis_point`` is where the rod meets the ceiling; ``axis`` points from there down the rod."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    x = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(a, x)
    top = np.asarray(axis_point, dtype=float)
    spin = {"origin": [float(v) for v in top], "direction": [float(v) + 0.0 for v in a]}
    out = FanBuild(entities=[])

    def part(name, pid, obs, dims) -> Entity | None:
        if source != "user" and not obs.evidence_ids:
            out.rejected.append({"part": name, "reason": "no observation: a part that was not seen is not created"})
            return None
        e = Entity(
            id=pid, type=EntityType.INFRASTRUCTURE, name=f"Ceiling fan {name}", semantic_labels=["electrical.fan", name],
            provenance=Provenance.RECONSTRUCTED, confidence=float(obs.confidence),
            observations=[Observation(id=f"obs-{v}", sensor_type="camera", frame_id=v, confidence=float(obs.confidence))
                          for v in obs.evidence_ids],
            relationships=[Relationship(RelationshipKind.PART_OF, entity_id, confidence=obs.confidence,
                                        provenance=Provenance.INFERRED)],
            custom_properties={"part": name, "assembly_id": entity_id, "rotation_axis": spin,
                               "rotates": name in ("hub", "blade"),
                               "dimensions": {k: dim(v, metric) for k, v in dims.items()}})
        out.entities.append(e)
        return e

    depth = 0.0                                      # distance down the axis where the next part starts
    for name, p in (("rod", rod), ("motor", motor), ("hub", hub)):
        if p is None:
            continue
        length = getattr(p, "length_m" if name == "rod" else "height_m")
        e = part(name, f"{entity_id}_{name}", p, {("length" if name == "rod" else "height"): length, "radius": p.radius_m})
        if e is None:
            continue
        if length is not None and p.radius_m is not None:
            # ponytail: square prism for a round part (the exporter draws boxes); use a lathed mesh if it matters
            attach_box(out, e, top + a * depth, x, y, a, 2 * p.radius_m, 2 * p.radius_m, length)
        depth += length or 0.0
    hub_radius = hub.radius_m if hub is not None else None
    count = 0
    for i, b in enumerate(blades):
        e = part("blade", f"{entity_id}_blade{i + 1}", b, {"length": b.length_m, "width": b.width_m})
        if e is None:
            continue
        count += 1
        if b.length_m is not None and b.width_m is not None:
            radial = x * np.cos(b.azimuth_rad) + y * np.sin(b.azimuth_rad)
            root = b.root_radius_m if b.root_radius_m is not None else (hub_radius or 0.0)
            attach_box(out, e, top + a * depth + radial * (root + b.length_m / 2.0), radial, np.cross(a, radial), a,
                       b.length_m, b.width_m, None)
    if not out.entities:
        return out
    seen = [o for e in out.entities for o in e.observations]
    relations = [] if host_ceiling_id is None else [Relationship(
        RelationshipKind.ATTACHED_TO, host_ceiling_id, provenance=Provenance.INFERRED, confidence=None)]
    out.entities.insert(0, Entity(
        id=entity_id, type=EntityType.INFRASTRUCTURE, name="Ceiling fan", semantic_labels=["electrical.fan"],
        component_ids=[e.id for e in out.entities], transform={"position": dict(zip("xyz", spin["origin"]))},
        provenance=Provenance.RECONSTRUCTED,
        confidence=min(e.confidence or 0.0 for e in out.entities),
        observations=list({o.id: o for o in seen}.values()), relationships=relations,
        custom_properties={"entity_class": "electrical.fan", "rotation_axis": spin, "blade_count": count,
                           "blade_count_state": "lower_bound" if count else "unknown"}))
    if source == "user":
        label_user(out)
    return out
