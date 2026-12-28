"""Common Engine Capability & Evidence Contract.

Answers six questions for every engine, so registry growth becomes a coordinated evidence system
rather than a pile of model names:

1. What evidence does it consume (kind, coordinate frame, units, timestamp, quality, hash)?
2. What information does it produce (physical properties, not just task labels)?
3. Which physical properties can it actually estimate, and at what scale?
4. What uncertainty does it report, and is that uncertainty calibrated?
5. Which *independent* engines or geometric checks can validate it?
6. What evidence must be present before its result can be trusted?

Nothing here invents a confidence, a calibration, or an independent validator. An engine that shares
a feature-extractor family with another engine is NOT an independent validator of it. Status labels
must match recorded evidence: VERIFIED, IMPLEMENTED_UNVERIFIED, EXPERIMENTAL, BLOCKED, NOT_STARTED.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

VALID_STATUSES = frozenset({
    "VERIFIED", "IMPLEMENTED_UNVERIFIED", "EXPERIMENTAL", "BLOCKED", "NOT_STARTED"
})


class ContractError(ValueError):
    """A declaration or evidence record violates the contract."""


class EvidenceKind(str, Enum):
    RGB_PHOTO = "rgb_photo"
    VIDEO_FRAME = "video_frame"
    STEREO_PAIR = "stereo_pair"
    RGBD_FRAME = "rgbd_frame"
    LIDAR_POINT_CLOUD = "lidar_point_cloud"
    IMU_STREAM = "imu_stream"
    GNSS_FIX = "gnss_fix"
    MEASURED_DIMENSION = "measured_dimension"
    SURVEY_CONTROL_POINT = "survey_control_point"
    EXISTING_MESH = "existing_mesh"
    CAD_BIM_REFERENCE = "cad_bim_reference"
    TERRAIN_ELEVATION = "terrain_elevation"
    CAMERA_POSE = "camera_pose"
    DEPTH_MAP = "depth_map"
    POINT_CLOUD = "point_cloud"
    SEMANTIC_MASK = "semantic_mask"


class PhysicalProperty(str, Enum):
    KEYPOINTS = "keypoints"
    CORRESPONDENCES = "correspondences"
    OPTICAL_FLOW = "optical_flow"
    CAMERA_POSE = "camera_pose"
    RELATIVE_DEPTH = "relative_depth"
    METRIC_DEPTH = "metric_depth"
    SURFACE_NORMAL = "surface_normal"
    POINT_CLOUD = "point_cloud"
    MESH_SURFACE = "mesh_surface"
    DETECTION_BOX = "detection_box"
    INSTANCE_MASK = "instance_mask"
    SEMANTIC_LABEL = "semantic_label"
    EMBEDDING = "embedding"
    CAPTION = "caption"
    MATERIAL_CLASS = "material_class"
    ILLUMINATION = "illumination"
    WATER_MASK = "water_mask"
    WATER_LEVEL = "water_level"
    DIMENSION_METERS = "dimension_meters"
    GEOREFERENCE = "georeference"
    CHANGE_MASK = "change_mask"


PROPERTY_GROUP: Mapping[PhysicalProperty, str] = {
    PhysicalProperty.KEYPOINTS: "geometry",
    PhysicalProperty.CORRESPONDENCES: "geometry",
    PhysicalProperty.OPTICAL_FLOW: "geometry",
    PhysicalProperty.CAMERA_POSE: "geometry",
    PhysicalProperty.RELATIVE_DEPTH: "depth",
    PhysicalProperty.METRIC_DEPTH: "depth",
    PhysicalProperty.SURFACE_NORMAL: "surface",
    PhysicalProperty.POINT_CLOUD: "surface",
    PhysicalProperty.MESH_SURFACE: "surface",
    PhysicalProperty.DETECTION_BOX: "semantics",
    PhysicalProperty.INSTANCE_MASK: "semantics",
    PhysicalProperty.SEMANTIC_LABEL: "semantics",
    PhysicalProperty.EMBEDDING: "semantics",
    PhysicalProperty.CAPTION: "semantics",
    PhysicalProperty.MATERIAL_CLASS: "appearance",
    PhysicalProperty.ILLUMINATION: "appearance",
    PhysicalProperty.WATER_MASK: "water",
    PhysicalProperty.WATER_LEVEL: "water",
    PhysicalProperty.DIMENSION_METERS: "scale",
    PhysicalProperty.GEOREFERENCE: "geo",
    PhysicalProperty.CHANGE_MASK: "change",
}


class UncertaintyState(str, Enum):
    REPORTED_UNCALIBRATED = "reported_uncalibrated"
    CALIBRATED = "calibrated"
    UNMEASURED = "unmeasured"


class TrustVerdict(str, Enum):
    TRUSTED = "trusted"
    PROVISIONAL = "provisional"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNTRUSTED = "untrusted"


# Evidence whose physical meaning is defined by its units and frame; missing units is never guessed.
UNIT_REQUIRED = frozenset({
    EvidenceKind.MEASURED_DIMENSION, EvidenceKind.SURVEY_CONTROL_POINT,
    EvidenceKind.LIDAR_POINT_CLOUD, EvidenceKind.RGBD_FRAME, EvidenceKind.IMU_STREAM,
    EvidenceKind.GNSS_FIX, EvidenceKind.TERRAIN_ELEVATION, EvidenceKind.CAD_BIM_REFERENCE,
})


@dataclass(frozen=True)
class EvidenceSource:
    """One input to an engine, with the metadata required to keep multiple evidence types coherent."""

    source_id: str
    kind: EvidenceKind
    coordinate_frame: str  # never empty; "unknown:<reason>" is explicit, not silent
    units: str = ""  # SI preferred; "" when dimensionless; required for UNIT_REQUIRED kinds
    timestamp_utc: str | None = None
    sha256: str | None = None
    quality: Mapping[str, object] = field(default_factory=dict)
    origin: str = ""

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ContractError("an evidence source needs a source_id")
        if not self.coordinate_frame:
            raise ContractError(f"{self.source_id}: coordinate_frame must be stated (use 'unknown:<reason>')")
        if self.kind in UNIT_REQUIRED and not self.units:
            raise ContractError(f"{self.source_id}: {self.kind.value} requires units; do not guess them")

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id, "kind": self.kind.value,
            "coordinate_frame": self.coordinate_frame, "units": self.units,
            "timestamp_utc": self.timestamp_utc, "sha256": self.sha256,
            "quality": dict(self.quality), "origin": self.origin,
        }


@dataclass(frozen=True)
class UncertaintySpec:
    state: UncertaintyState
    source: str  # e.g. "model_logits", "held-out COLMAP residuals", or "none"
    calibration_evidence: str | None = None  # path to a calibration record when CALIBRATED

    def __post_init__(self) -> None:
        if self.state is UncertaintyState.CALIBRATED and not self.calibration_evidence:
            raise ContractError("CALIBRATED uncertainty requires a calibration record path")
        if self.state is UncertaintyState.CALIBRATED and not self.source:
            raise ContractError("CALIBRATED uncertainty requires its source")


@dataclass(frozen=True)
class CapabilityDeclaration:
    """Capability-first description of ONE engine instance (model + pinned checkpoint family)."""

    engine_id: str
    version: str
    family: str
    licence: str
    commercial_ok: bool | None
    consumes: tuple[EvidenceKind, ...]
    produces: tuple[PhysicalProperty, ...]
    estimates: Mapping[PhysicalProperty, str]  # property -> physical meaning, scale and units
    uncertainty: UncertaintySpec
    independent_validators: tuple[str, ...]  # engine ids or named geometric checks
    trust_preconditions: tuple[str, ...]
    status: str
    evidence_path: str = ""
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ContractError(f"{self.engine_id}: unknown status {self.status!r}")
        if self.status == "VERIFIED" and not self.evidence_path:
            raise ContractError(f"{self.engine_id}: VERIFIED requires an evidence record path")
        if not self.consumes or not self.produces:
            raise ContractError(f"{self.engine_id}: consumes and produces must be stated")
        if set(self.estimates) != set(self.produces):
            raise ContractError(f"{self.engine_id}: estimates must cover exactly the produced properties")
        if not self.trust_preconditions:
            raise ContractError(f"{self.engine_id}: at least one trust precondition is required")
        if self.engine_id in self.independent_validators or f"engine:{self.engine_id}" in self.independent_validators:
            raise ContractError(f"{self.engine_id}: an engine cannot validate itself")
        for meaning in self.estimates.values():
            if not meaning.strip():
                raise ContractError(f"{self.engine_id}: every estimate needs a physical meaning")

    def to_dict(self) -> dict:
        return {
            "engine_id": self.engine_id, "version": self.version, "family": self.family,
            "licence": self.licence, "commercial_ok": self.commercial_ok,
            "consumes": [k.value for k in self.consumes],
            "produces": [p.value for p in self.produces],
            "estimates": {p.value: m for p, m in self.estimates.items()},
            "uncertainty": {"state": self.uncertainty.state.value, "source": self.uncertainty.source,
                            "calibration_evidence": self.uncertainty.calibration_evidence},
            "independent_validators": list(self.independent_validators),
            "trust_preconditions": list(self.trust_preconditions),
            "status": self.status, "evidence_path": self.evidence_path,
            "limitations": list(self.limitations),
        }


class CapabilityRegistry:
    """Registry of capability declarations with family-aware independence and trust checks."""

    def __init__(self, declarations: tuple[CapabilityDeclaration, ...] = ()) -> None:
        self._by_id: dict[str, CapabilityDeclaration] = {}
        for d in declarations:
            self.register(d)

    def register(self, d: CapabilityDeclaration) -> None:
        if d.engine_id in self._by_id:
            raise ContractError(f"duplicate capability declaration for {d.engine_id}")
        self._by_id[d.engine_id] = d
        for other in self._by_id.values():
            if other.engine_id == d.engine_id:
                continue
            for validator in (d.independent_validators + other.independent_validators):
                if validator.startswith("engine:") and validator[7:] in (d.engine_id, other.engine_id):
                    if d.family == other.family:
                        raise ContractError(
                            f"{d.engine_id} and {other.engine_id} share family {d.family!r}; "
                            "they cannot be independent validators of each other"
                        )

    def get(self, engine_id: str) -> CapabilityDeclaration:
        return self._by_id[engine_id]

    def all(self) -> tuple[CapabilityDeclaration, ...]:
        return tuple(self._by_id.values())

    def validators_for(self, property_: PhysicalProperty, engine_id: str) -> tuple[str, ...]:
        """Declared validators for ``property_`` that are genuinely independent of ``engine_id``.

        Two engines in the same physical-property group (e.g. two depth estimators) may validate each
        other provided they do not share a model/feature family and neither is a fallback of the other.
        """
        own = self._by_id[engine_id]
        group = PROPERTY_GROUP.get(property_)
        out = []
        for v in own.independent_validators:
            if v.startswith("check:"):
                out.append(v)
                continue
            if not v.startswith("engine:"):
                raise ContractError(f"{engine_id}: validator {v!r} must start with 'engine:' or 'check:'")
            name = v[7:]
            other = self._by_id.get(name)
            if other is None or name == engine_id or other.family == own.family:
                continue
            if group is not None and any(PROPERTY_GROUP.get(p) == group for p in other.produces):
                out.append(v)
        return tuple(out)

    def trust(self, engine_id: str, available: frozenset[EvidenceKind],
              satisfied_preconditions: frozenset[str], *,
              require_independent_validator: bool = True) -> tuple[TrustVerdict, tuple[str, ...]]:
        """Decide whether an engine's result is trusted, with explicit reasons. Never a numeric score."""
        d = self._by_id[engine_id]
        reasons: list[str] = []
        if d.status == "UNTRUSTED" or d.status == "BLOCKED":
            return TrustVerdict.UNTRUSTED, (f"status={d.status}",)
        missing_evidence = tuple(k.value for k in d.consumes if k not in available)
        if missing_evidence:
            reasons.append("missing evidence kinds: " + ", ".join(missing_evidence))
        missing_pre = tuple(p for p in d.trust_preconditions if p not in satisfied_preconditions)
        if missing_pre:
            reasons.append("unmet preconditions: " + "; ".join(missing_pre))
        independent = self.validators_for(d.produces[0], engine_id) if d.produces else ()
        if require_independent_validator and not independent:
            reasons.append("no independent validator declared for " + d.produces[0].value)
        if d.uncertainty.state is UncertaintyState.UNMEASURED:
            reasons.append("uncertainty is unmeasured")
        if reasons:
            return TrustVerdict.INSUFFICIENT_EVIDENCE, tuple(reasons)
        if d.status != "VERIFIED" or d.uncertainty.state is UncertaintyState.REPORTED_UNCALIBRATED:
            return TrustVerdict.PROVISIONAL, (
                f"status={d.status}; uncertainty={d.uncertainty.state.value}; no calibrated error bound",
            )
        return TrustVerdict.TRUSTED, ()

    def to_dict(self) -> list[dict]:
        return [d.to_dict() for d in self.all()]


# Evidence inputs Reality Engine does not yet ingest as first-class sources, with the metadata
# required so that no source's frame, units, timestamp or quality are silently invented.
EVIDENCE_EXPANSION_PLAN: tuple[Mapping[str, object], ...] = (
    {"kind": EvidenceKind.VIDEO_FRAME.value, "frame": "image:<capture_id>#<frame_idx>",
     "units": "pixel", "required_metadata": ("timestamp_utc", "capture_id", "frame_index", "sha256"),
     "unlocks": ("tracking", "video_depth_anything", "temporal consistency")},
    {"kind": EvidenceKind.STEREO_PAIR.value, "frame": "rig:<rig_id>/left,right",
     "units": "pixel+baseline_meters", "required_metadata": ("baseline_m", "intrinsics", "timestamp_utc"),
     "unlocks": ("metric stereo depth", "independent scale check")},
    {"kind": EvidenceKind.RGBD_FRAME.value, "frame": "sensor:<sensor_id>",
     "units": "meters", "required_metadata": ("intrinsics", "depth_scale", "timestamp_utc"),
     "unlocks": ("metric depth truth for calibration", "RGB-D SLAM", "TSDF")},
    {"kind": EvidenceKind.LIDAR_POINT_CLOUD.value, "frame": "sensor:<lidar_id>",
     "units": "meters", "required_metadata": ("extrinsics", "timestamp_utc", "quality"),
     "unlocks": ("metric scale", "surface deviation ground truth", "ICP registration")},
    {"kind": EvidenceKind.IMU_STREAM.value, "frame": "body:<rig_id>",
     "units": "m/s^2,rad/s", "required_metadata": ("timestamp_utc", "bias_estimate", "extrinsics"),
     "unlocks": ("visual-inertial SLAM", "gravity-aligned up")},
    {"kind": EvidenceKind.GNSS_FIX.value, "frame": "earth:ECEF/WGS84",
     "units": "meters", "required_metadata": ("timestamp_utc", "horizontal_accuracy_m", "datum"),
     "unlocks": ("georeferencing", "outdoor scale anchor", "sun direction")},
    {"kind": EvidenceKind.MEASURED_DIMENSION.value, "frame": "world:<site>",
     "units": "meters", "required_metadata": ("instrument", "uncertainty_m", "endpoints"),
     "unlocks": ("absolute scale anchor", "depth calibration")},
    {"kind": EvidenceKind.SURVEY_CONTROL_POINT.value, "frame": "earth:<crs>",
     "units": "meters", "required_metadata": ("crs", "accuracy_m", "timestamp_utc"),
     "unlocks": ("independent geodetic validation of COLMAP/poses")},
    {"kind": EvidenceKind.EXISTING_MESH.value, "frame": "world:<site>",
     "units": "meters", "required_metadata": ("provenance", "units", "accuracy"),
     "unlocks": ("deviation comparison", "incremental update")},
    {"kind": EvidenceKind.CAD_BIM_REFERENCE.value, "frame": "building:<ifc_site>",
     "units": "meters", "required_metadata": ("coordinate_frame", "revision", "units"),
     "unlocks": ("as-designed vs as-built comparison")},
    {"kind": EvidenceKind.TERRAIN_ELEVATION.value, "frame": "earth:<crs>+vertical_datum",
     "units": "meters", "required_metadata": ("crs", "vertical_datum", "resolution_m", "source"),
     "unlocks": ("outdoor terrain grounding", "DEM/DSM comparison")},
)

_NO_CALIBRATION = UncertaintySpec(UncertaintyState.UNMEASURED, "none")
_MATCH_PRE = (
    "two overlapping photos from the same scene",
    "epipolar or homography verification before pose estimation",
)
_MATCH_PROPS = {PhysicalProperty.CORRESPONDENCES: "2D pixel correspondences; no camera pose or metric scale"}


def declarations() -> CapabilityRegistry:
    """Capability-first map of engines with real recorded inference on this machine."""
    return CapabilityRegistry((
        CapabilityDeclaration(
            engine_id="lightglue_disk", version="2df49cd2b07e", family="lightglue-disk",
            licence="apache-2.0", commercial_ok=True,
            consumes=(EvidenceKind.RGB_PHOTO, EvidenceKind.RGB_PHOTO),
            produces=(PhysicalProperty.CORRESPONDENCES,), estimates=_MATCH_PROPS,
            uncertainty=_NO_CALIBRATION,
            independent_validators=("engine:efficientloftr", "check:colmap_epipolar_residual"),
            trust_preconditions=_MATCH_PRE, status="VERIFIED",
            evidence_path="benchmarks/ensemble/matching/south_building.json",
            limitations=("Pairwise sparse matching; uncalibrated match scores; 24 pairs of one building only.",),
        ),
        CapabilityDeclaration(
            engine_id="efficientloftr", version="face1a79050f", family="efficientloftr",
            licence="apache-2.0", commercial_ok=True,
            consumes=(EvidenceKind.RGB_PHOTO, EvidenceKind.RGB_PHOTO),
            produces=(PhysicalProperty.CORRESPONDENCES,), estimates=_MATCH_PROPS,
            uncertainty=_NO_CALIBRATION,
            independent_validators=("engine:lightglue_disk", "check:colmap_epipolar_residual"),
            trust_preconditions=_MATCH_PRE, status="VERIFIED",
            evidence_path="benchmarks/ensemble/matching/south_building.json",
            limitations=("Pairwise sparse matching; uncalibrated match scores; patched transformers 5.23.0 source.",),
        ),
        CapabilityDeclaration(
            engine_id="superglue", version="413dc1d8a2b0", family="superglue",
            licence="other", commercial_ok=False,
            consumes=(EvidenceKind.RGB_PHOTO, EvidenceKind.RGB_PHOTO),
            produces=(PhysicalProperty.CORRESPONDENCES,), estimates=_MATCH_PROPS,
            uncertainty=_NO_CALIBRATION,
            independent_validators=("engine:lightglue_disk", "check:colmap_epipolar_residual"),
            trust_preconditions=_MATCH_PRE + ("REALITY_DEV_MODE=1 for non-commercial weights",),
            status="VERIFIED", evidence_path="benchmarks/ensemble/matching/south_building.json",
            limitations=("Magic Leap non-commercial weights; indoor weights used on an outdoor scene.",),
        ),
        CapabilityDeclaration(
            engine_id="lightglue_superpoint", version="5f5f626efee9", family="lightglue-superpoint",
            licence="other", commercial_ok=False,
            consumes=(EvidenceKind.RGB_PHOTO, EvidenceKind.RGB_PHOTO),
            produces=(PhysicalProperty.CORRESPONDENCES,), estimates=_MATCH_PROPS,
            uncertainty=_NO_CALIBRATION,
            independent_validators=("engine:efficientloftr", "check:colmap_epipolar_residual"),
            trust_preconditions=_MATCH_PRE + ("REALITY_DEV_MODE=1 for non-commercial weights",),
            status="VERIFIED", evidence_path="benchmarks/ensemble/matching/south_building.json",
            limitations=("Shares SuperPoint features with superglue: their agreement is NOT independent.",),
        ),
        CapabilityDeclaration(
            engine_id="depth_anything_v2", version="small-hf", family="depth-anything-v2",
            licence="apache-2.0", commercial_ok=True,
            consumes=(EvidenceKind.RGB_PHOTO,),
            produces=(PhysicalProperty.RELATIVE_DEPTH,),
            estimates={PhysicalProperty.RELATIVE_DEPTH: "relative inverse/affine depth; NOT metric until anchored"},
            uncertainty=_NO_CALIBRATION,
            independent_validators=("check:held-out-colmap-points", "engine:depth_pro"),
            trust_preconditions=("anchor to a measured scale or survey control before using absolute distances",),
            status="VERIFIED", evidence_path="benchmarks/ensemble/south_building_depth.json",
            limitations=("Relative depth; absolute error depends on scale anchoring.",),
        ),
        CapabilityDeclaration(
            engine_id="depth_pro", version="de816c8ce716", family="depth-pro",
            licence="apple-amlr", commercial_ok=False,
            consumes=(EvidenceKind.RGB_PHOTO,),
            produces=(PhysicalProperty.METRIC_DEPTH,),
            estimates={PhysicalProperty.METRIC_DEPTH: "metric depth in meters from monocular cues; unverified absolute accuracy"},
            uncertainty=_NO_CALIBRATION,
            independent_validators=("check:held-out-colmap-points", "engine:depth_anything_v2_metric_indoor"),
            trust_preconditions=("REALITY_DEV_MODE=1", "independent scale check before trusting absolute meters"),
            status="IMPLEMENTED_UNVERIFIED", evidence_path="benchmarks/hub_models/evidence.json",
            limitations=("Apple AMLR non-commercial weights; smoke run only, no held-out accuracy measurement.",),
        ),
        CapabilityDeclaration(
            engine_id="colmap", version="4.2.0", family="sift-sfm",
            licence="bsd-3-clause", commercial_ok=True,
            consumes=(EvidenceKind.RGB_PHOTO, EvidenceKind.RGB_PHOTO),
            produces=(PhysicalProperty.CAMERA_POSE, PhysicalProperty.POINT_CLOUD),
            estimates={
                PhysicalProperty.CAMERA_POSE: "relative camera rotation and translation up to Sim(3)/scale",
                PhysicalProperty.POINT_CLOUD: "sparse 3D points in an arbitrary reconstruction scale",
            },
            uncertainty=_NO_CALIBRATION,
            independent_validators=("check:survey-control-points", "engine:lightglue_disk"),
            trust_preconditions=(">=2 overlapping photographs", "scale anchoring for metric use"),
            status="VERIFIED", evidence_path="benchmarks/ensemble/matching/south_building.json",
            limitations=("Reference poses come from SIFT; not surveyed ground truth; arbitrary scale.",),
        ),
        CapabilityDeclaration(
            engine_id="open3d_tsdf", version="0.20.0", family="open3d",
            licence="mit", commercial_ok=True,
            consumes=(EvidenceKind.RGBD_FRAME,),
            produces=(PhysicalProperty.MESH_SURFACE,),
            estimates={PhysicalProperty.MESH_SURFACE: "fused surface in the RGB-D sensor's metric frame"},
            uncertainty=_NO_CALIBRATION,
            independent_validators=("check:lidar-surface-deviation",),
            trust_preconditions=("RGB-D frames with known intrinsics, depth scale and coordinate frame",
                                 "independent surface-deviation check"),
            status="IMPLEMENTED_UNVERIFIED", evidence_path="benchmarks/hub_models/evidence.json",
            limitations=("Smoke run on synthetic/incomplete input; no real RGB-D capture exists in the repository.",),
        ),
    ))
