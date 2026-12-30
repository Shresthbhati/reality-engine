"""World hierarchy registration: FrameChain → WorldIR parent-child links.

Registers a B1 FrameChain as a WorldIR hierarchy: each ChainLink becomes a
PART_OF relationship between WorldIR entities (object → room → building →
property → block → neighbourhood → locality → ward → city → region → state
→ country → continent). Records cumulative scale/rotation/translation
uncertainty at each level and flags scale drift between adjacent levels.

Honesty: scale drift is only detectable where a link is scale-anchored
(metric). An all-relative SfM-gauge chain reports scale as-is with
uncertainty None where unmeasured -- it never claims physical scale
consistency or georeferencing accuracy without surveyed ground control
points. SfM-gauge data is never labelled as metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from world_ir.schema_v1 import Relationship, RelationshipKind
from world_ir.world_v1 import WorldIR

#: Default tolerance for scale drift on a scale-anchored link: ``abs(scale - 1.0) > DEFAULT_DRIFT_TOLERANCE`` means the
#: two reconstructions disagree on physical scale.
DEFAULT_DRIFT_TOLERANCE = 0.05

#: World containment levels from finest to coarsest.
HIERARCHY_LEVELS = (
    "object",
    "room",
    "building",
    "property",
    "block",
    "neighbourhood",
    "locality",
    "ward",
    "city",
    "region",
    "state",
    "country",
    "continent",
)

#: Metadata key under which a HierarchyRegistration is stored on WorldIR.
METADATA_KEY = "multiscale_hierarchy"


@dataclass(frozen=True)
class HierarchyLink:
    """One parent-child link derived from a ChainLink."""

    child_entity_id: str
    parent_entity_id: str
    child_level: str
    parent_level: str
    scale: float
    rotation_deg: float
    translation: tuple[float, float, float]
    scale_uncertainty: float | None
    rot_uncertainty_deg: float | None
    trans_uncertainty: float | None
    scale_anchored: bool
    drift_detected: bool
    drift_detail: str | None
    source: str
    cumulative_scale: float | None = None
    cumulative_scale_uncertainty: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_entity_id": self.child_entity_id,
            "parent_entity_id": self.parent_entity_id,
            "child_level": self.child_level,
            "parent_level": self.parent_level,
            "scale": self.scale,
            "rotation_deg": self.rotation_deg,
            "translation": list(self.translation),
            "scale_uncertainty": self.scale_uncertainty,
            "rot_uncertainty_deg": self.rot_uncertainty_deg,
            "trans_uncertainty": self.trans_uncertainty,
            "scale_anchored": self.scale_anchored,
            "drift_detected": self.drift_detected,
            "drift_detail": self.drift_detail,
            "source": self.source,
            "cumulative_scale": self.cumulative_scale,
            "cumulative_scale_uncertainty": self.cumulative_scale_uncertainty,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "HierarchyLink":
        return HierarchyLink(
            child_entity_id=data["child_entity_id"],
            parent_entity_id=data["parent_entity_id"],
            child_level=data["child_level"],
            parent_level=data["parent_level"],
            scale=float(data["scale"]),
            rotation_deg=float(data["rotation_deg"]),
            translation=tuple(float(v) for v in data["translation"]),
            scale_uncertainty=data.get("scale_uncertainty"),
            rot_uncertainty_deg=data.get("rot_uncertainty_deg"),
            trans_uncertainty=data.get("trans_uncertainty"),
            scale_anchored=bool(data.get("scale_anchored", False)),
            drift_detected=bool(data.get("drift_detected", False)),
            drift_detail=data.get("drift_detail"),
            source=data.get("source", ""),
            cumulative_scale=data.get("cumulative_scale"),
            cumulative_scale_uncertainty=data.get("cumulative_scale_uncertainty"),
        )


@dataclass(frozen=True)
class HierarchyRegistration:
    """Result of registering a FrameChain as a WorldIR hierarchy."""

    world_id: str
    root_frame: str
    leaf_frame: str
    links: tuple[HierarchyLink, ...]
    level_reports: tuple[dict[str, Any], ...]
    drift_detected: bool
    scale_consistent: bool
    drift_tolerance: float
    all_sfm_gauge: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "root_frame": self.root_frame,
            "leaf_frame": self.leaf_frame,
            "links": [l.to_dict() for l in self.links],
            "level_reports": list(self.level_reports),
            "drift_detected": self.drift_detected,
            "scale_consistent": self.scale_consistent,
            "drift_tolerance": self.drift_tolerance,
            "all_sfm_gauge": self.all_sfm_gauge,
            "units": "sfm_gauge" if self.all_sfm_gauge else "mixed",
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "HierarchyRegistration":
        return HierarchyRegistration(
            world_id=data["world_id"],
            root_frame=data["root_frame"],
            leaf_frame=data["leaf_frame"],
            links=tuple(HierarchyLink.from_dict(l) for l in data.get("links", [])),
            level_reports=tuple(data.get("level_reports", ())),
            drift_detected=bool(data.get("drift_detected", False)),
            scale_consistent=bool(data.get("scale_consistent", True)),
            drift_tolerance=float(data.get("drift_tolerance", DEFAULT_DRIFT_TOLERANCE)),
            all_sfm_gauge=bool(data.get("all_sfm_gauge", True)),
        )


def _level_for_frame(
    frame_id: str,
    frame_to_level: dict[str, str] | None,
    fallback: str,
) -> str:
    if frame_to_level and frame_id in frame_to_level:
        return frame_to_level[frame_id]
    return fallback


def register_frame_chain(
    world: WorldIR,
    chain: Any,
    leaf_frame: str,
    *,
    frame_to_entity: dict[str, str],
    frame_to_level: dict[str, str] | None = None,
    drift_tolerance: float | None = None,
) -> HierarchyRegistration:
    """Register a FrameChain as a WorldIR hierarchy.

    Each ChainLink becomes a PART_OF relationship from the child entity to
    the parent entity. Cumulative uncertainty is propagated per level via
    FrameChain.compose_to_root. Scale drift is flagged on scale-anchored
    links.

    Does NOT convert SfM-gauge data to metric. If no link is
    scale-anchored, all scales are reported as-is with uncertainty None
    where unmeasured.

    Parameters
    ----------
    world:
        The WorldIR to annotate with parent-child relationships.
    chain:
        The B1 FrameChain whose links define the hierarchy.
    leaf_frame:
        The leaf frame to compose from (finest-grained entity).
    frame_to_entity:
        Maps each chain frame id to the WorldIR entity id it represents.
    frame_to_level:
        Optional map of frame id → hierarchy level name. When absent, levels
        are derived from HIERARCHY_LEVELS by frame order in the chain path.
    drift_tolerance:
        Override for the chain's drift tolerance.

    Returns
    -------
    HierarchyRegistration
        JSON-serialisable registration result.
    """
    tol = float(drift_tolerance) if drift_tolerance is not None else chain.drift_tolerance

    # Compose transforms from leaf to root, getting per-level reports.
    reports = chain.compose_to_root(leaf_frame)
    path = chain._path_to_root(leaf_frame)

    root_frame = reports[-1].frame_id
    all_sfm_gauge = not any(link.scale_anchored for link in path)

    # Build entity-level links from each ChainLink.
    links: list[HierarchyLink] = []
    for i, link in enumerate(path):
        child_frame = link.child_frame
        parent_frame = link.parent_frame

        child_entity = frame_to_entity.get(child_frame)
        parent_entity = frame_to_entity.get(parent_frame)
        if child_entity is None or parent_entity is None:
            # Cannot form a WorldIR relationship without both entities.
            continue

        child_level = _level_for_frame(child_frame, frame_to_level, child_frame)
        parent_level = _level_for_frame(parent_frame, frame_to_level, parent_frame)

        tr = link.transform
        cos_theta = float(
            __import__("numpy").clip(
                (__import__("numpy").trace(tr.R) - 1.0) / 2.0, -1.0, 1.0
            )
        )
        rot_deg = float(__import__("numpy").degrees(__import__("numpy").arccos(cos_theta)))

        report = reports[i + 1]

        hierarchy_link = HierarchyLink(
            child_entity_id=child_entity,
            parent_entity_id=parent_entity,
            child_level=child_level,
            parent_level=parent_level,
            scale=float(tr.scale),
            rotation_deg=rot_deg,
            translation=(float(tr.t[0]), float(tr.t[1]), float(tr.t[2])),
            scale_uncertainty=link.scale_uncertainty,
            rot_uncertainty_deg=link.rot_uncertainty_deg,
            trans_uncertainty=link.trans_uncertainty,
            scale_anchored=bool(link.scale_anchored),
            drift_detected=bool(report.drift_detected),
            drift_detail=report.drift_detail,
            source=link.source,
            cumulative_scale=report.cumulative_scale,
            cumulative_scale_uncertainty=report.scale_uncertainty,
        )
        links.append(hierarchy_link)

        # Add the PART_OF relationship to the child entity.
        child_ent = world.entities.get(child_entity)
        if child_ent is not None:
            existing = any(
                r.kind == RelationshipKind.PART_OF and r.target_id == parent_entity
                for r in child_ent.relationships
            )
            if not existing:
                child_ent.relationships.append(
                    Relationship(
                        kind=RelationshipKind.PART_OF,
                        target_id=parent_entity,
                        confidence=link.scale_uncertainty,
                        provenance=None,
                        metadata={
                            "source": link.source,
                            "child_level": child_level,
                            "parent_level": parent_level,
                            "scale_anchored": link.scale_anchored,
                            "drift_detected": report.drift_detected,
                        },
                    )
                )

    registration = HierarchyRegistration(
        world_id=world.id,
        root_frame=root_frame,
        leaf_frame=leaf_frame,
        links=tuple(links),
        level_reports=tuple(r.to_dict() for r in reports),
        drift_detected=bool(reports[-1].drift_detected),
        scale_consistent=bool(reports[-1].scale_consistent),
        drift_tolerance=tol,
        all_sfm_gauge=all_sfm_gauge,
    )

    # Persist on WorldIR metadata so the API can retrieve it.
    if world.metadata is None:
        world.metadata = {}
    world.metadata[METADATA_KEY] = registration.to_dict()

    return registration


def load_registration(world: WorldIR) -> HierarchyRegistration | None:
    """Load a previously stored hierarchy registration from WorldIR metadata.

    Returns None when no registration has been stored.
    """
    data = (world.metadata or {}).get(METADATA_KEY)
    if data is None:
        return None
    return HierarchyRegistration.from_dict(data)
