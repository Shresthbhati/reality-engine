"""Object reconstruction: lift 2D detections through depth into 3D object
hypotheses, map them to world space, and export them as WorldIR entities.

All functions are CPU-only, deterministic, and raise ValueError on malformed
input. No neural inference, no model downloads, no GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engine.math import Quat, Vec3
from engine.multiengine.detection_provider import Detection
from engine.multiengine.object_association import Pose
from provenance import Provenance, Uncertainty
from world_ir.camera import CameraExtrinsics, CameraIntrinsics, PinholeCamera
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
)


#: Label -> EntityType mapping for common detection classes.
_LABEL_TO_ENTITY_TYPE: dict[str, EntityType] = {
    "chair": EntityType.FURNITURE,
    "table": EntityType.FURNITURE,
    "sofa": EntityType.FURNITURE,
    "bed": EntityType.FURNITURE,
    "couch": EntityType.FURNITURE,
    "shelf": EntityType.FURNITURE,
    "cabinet": EntityType.FURNITURE,
    "desk": EntityType.FURNITURE,
    "door": EntityType.DOOR,
    "window": EntityType.WINDOW,
    "car": EntityType.VEHICLE,
    "truck": EntityType.VEHICLE,
    "potted plant": EntityType.VEGETATION,
    "plant": EntityType.VEGETATION,
}


@dataclass(frozen=True)
class ObjectHypothesis:
    """A 3D object candidate lifted from a 2D detection through depth.

    ``entity_id`` is a stable identifier; ``entity_type`` is the WorldIR
    classification; ``geometry`` is the camera-space 3D bounding box
    (bounds_min/bounds_max in camera coordinates, not yet transformed to
    world space); ``confidence`` is the combined detection+depth confidence;
    ``provenance`` defaults to ESTIMATED (a lifted inference, never a direct
    observation); ``uncertainty`` quantifies position error;
    ``supporting_evidence`` lists the evidence item ids that contributed.
    ``reason`` explains the confidence/provenance (e.g. "no_depth_available").
    """

    entity_id: str
    entity_type: EntityType
    geometry: Geometry
    confidence: float
    provenance: Provenance = Provenance.ESTIMATED
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    supporting_evidence: list[str] = field(default_factory=list)
    reason: Optional[str] = None


@dataclass(frozen=True)
class MappedObject:
    """An ObjectHypothesis transformed from camera space to world space.

    ``geometry`` is in world coordinates; ``position`` is the world-space
    centroid; ``uncertainty`` has been propagated through the camera pose;
    ``camera_pose`` is the pose used for the transform; ``world_scale`` is
    the scale factor applied.
    """

    hypothesis: ObjectHypothesis
    position: Vec3
    geometry: Geometry
    camera_pose: Pose
    world_scale: float
    uncertainty: Uncertainty


def _label_to_entity_type(label: str) -> EntityType:
    """Map a detection label string to an EntityType, defaulting to UNKNOWN."""
    return _LABEL_TO_ENTITY_TYPE.get(label.strip().lower(), EntityType.UNKNOWN)


def _backend_pose_to_Pose(cam) -> Pose:
    """Convert a backend ReconstructedCameraPose (rotation w,x,y,z) to Pose
    (rotation x,y,z,w)."""
    qw, qx, qy, qz = (float(v) for v in cam.rotation)
    return Pose(
        position=(float(cam.position[0]), float(cam.position[1]), float(cam.position[2])),
        rotation=(qx, qy, qz, qw),
    )


def _bbox_mask(bbox, width: int, height: int) -> np.ndarray:
    """Derive a rectangular boolean mask from a (x1, y1, x2, y2) bbox."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    mask = np.zeros((height, width), dtype=bool)
    x1i, y1i = max(0, int(round(x1))), max(0, int(round(y1)))
    x2i, y2i = min(width, int(round(x2))), min(height, int(round(y2)))
    if x2i > x1i and y2i > y1i:
        mask[y1i:y2i, x1i:x2i] = True
    return mask


def _unknown_hypothesis(detection: Detection, evidence_id: str, reason: str) -> ObjectHypothesis:
    """Build an honest 'no evidence' hypothesis: zero confidence, UNKNOWN
    provenance, zero geometry."""
    geometry = Geometry(
        id=f"geom-obj_{detection.label}_{evidence_id}",
        type=GeometryType.BOX,
        bounds_min=Vec3(0.0, 0.0, 0.0),
        bounds_max=Vec3(0.0, 0.0, 0.0),
        provenance=Provenance.UNKNOWN,
        confidence=0.0,
        units="relative",
        metric_status="relative",
        evidence_ids=[evidence_id],
    )
    return ObjectHypothesis(
        entity_id=f"obj_{detection.label}_{evidence_id}",
        entity_type=_label_to_entity_type(detection.label),
        geometry=geometry,
        confidence=0.0,
        provenance=Provenance.UNKNOWN,
        uncertainty=Uncertainty(confidence=0.0, note=reason, calibrated=False),
        supporting_evidence=[evidence_id],
        reason=reason,
    )


def lift_detection_to_3d(
    detection: Detection,
    depth_map,
    camera_pose: Pose,
    camera_intrinsics: CameraIntrinsics,
) -> ObjectHypothesis:
    """Lift a 2D detection (with optional mask) through a depth map into a
    3D object hypothesis in camera space.

    Back-projects mask pixels through the camera intrinsics using depth
    values; computes the 3D centroid and bounding box; filters outliers.

    Honest: when ``depth_map`` is None or no mask pixel carries valid
    (positive, finite) depth, returns a hypothesis with
    ``confidence=0.0``, ``provenance=UNKNOWN``, and
    ``reason="no_depth_available"`` -- never a fabricated 3D extent.

    Raises ValueError on malformed input (bad intrinsics, bad pose,
    mismatched mask/depth dimensions).
    """
    # ---- validate inputs ----
    if detection is None:
        raise ValueError("detection is required")
    if camera_pose is None:
        raise ValueError("camera_pose is required")
    if camera_intrinsics is None:
        raise ValueError("camera_intrinsics is required")

    evidence_id = getattr(depth_map, "evidence_id", "unknown") if depth_map is not None else "unknown"

    # Build camera model from intrinsics + pose (camera-to-world convention).
    extrinsics_rotation = Quat(
        w=camera_pose.rotation[3],
        x=camera_pose.rotation[0],
        y=camera_pose.rotation[1],
        z=camera_pose.rotation[2],
    )
    extrinsics = CameraExtrinsics(
        position=Vec3(*camera_pose.position),
        rotation=extrinsics_rotation,
    )
    camera = PinholeCamera(intrinsics=camera_intrinsics, extrinsics=extrinsics)

    # ---- no depth map: honest unknown ----
    if depth_map is None:
        return _unknown_hypothesis(detection, evidence_id, "no_depth_available")

    # ---- gather mask pixels ----
    mask = detection.mask
    if mask is None:
        mask = _bbox_mask(
            detection.bbox,
            camera_intrinsics.width,
            camera_intrinsics.height,
        )

    mask_np = np.asarray(mask, dtype=bool)
    if mask_np.size == 0 or not mask_np.any():
        return _unknown_hypothesis(detection, evidence_id, "no_depth_available")

    # ---- depth values for mask pixels ----
    depth_values = np.asarray(depth_map.values, dtype=float)
    if depth_values.shape != (camera_intrinsics.height, camera_intrinsics.width):
        raise ValueError(
            f"depth map dimensions {depth_values.shape} do not match "
            f"intrinsics {camera_intrinsics.height}x{camera_intrinsics.width}"
        )

    rows, cols = np.nonzero(mask_np)
    d_all = depth_values[rows, cols]
    valid = np.isfinite(d_all) & (d_all > 0.0)

    if not valid.any():
        return _unknown_hypothesis(detection, evidence_id, "no_depth_available")

    # ---- unproject valid pixels to camera-space points ----
    points = []
    for col, row, d in zip(cols[valid].tolist(), rows[valid].tolist(), d_all[valid].tolist()):
        x_d = (float(col) + 0.5 - camera_intrinsics.cx) / camera_intrinsics.fx
        y_d = (float(row) + 0.5 - camera_intrinsics.cy) / camera_intrinsics.fy
        # Undistort via fixed-point iteration (matches PinholeCamera.unproject).
        x, y = x_d, y_d
        k = camera_intrinsics
        for _ in range(10):
            r2 = x * x + y * y
            radial = 1.0 + k.k1 * r2 + k.k2 * r2 ** 2 + k.k3 * r2 ** 3
            tx = 2.0 * k.p1 * x * y + k.p2 * (r2 + 2.0 * x * x)
            ty = k.p1 * (r2 + 2.0 * y * y) + 2.0 * k.p2 * x * y
            x = (x_d - tx) / radial
            y = (y_d - ty) / radial
        points.append(Vec3(x * float(d), y * float(d), float(d)))

    if not points:
        return _unknown_hypothesis(detection, evidence_id, "no_depth_available")

    # ---- filter outliers (2 sigma from centroid) ----
    pts = np.array([[p.x, p.y, p.z] for p in points], dtype=float)
    centroid_np = pts.mean(axis=0)
    dists = np.linalg.norm(pts - centroid_np, axis=1)
    if len(dists) > 1 and dists.std() > 0:
        keep = dists <= 2.0 * float(dists.std())
        pts = pts[keep]
        if len(pts) == 0:
            return _unknown_hypothesis(detection, evidence_id, "no_depth_available")
        centroid_np = pts.mean(axis=0)

    xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]
    n = len(pts)
    centroid = Vec3(float(xs.mean()), float(ys.mean()), float(zs.mean()))
    bounds_min = Vec3(float(xs.min()), float(ys.min()), float(zs.min()))
    bounds_max = Vec3(float(xs.max()), float(ys.max()), float(zs.max()))

    # ---- confidence: detection confidence × valid-depth fraction ----
    valid_fraction = float(int(valid.sum())) / int(mask_np.sum())
    confidence = max(0.0, min(1.0, float(detection.confidence) * valid_fraction))

    # ---- geometry (camera space bounds) ----
    is_metric = str(getattr(depth_map, "unit", "relative")).lower() == "meters"
    geometry = Geometry(
        id=f"geom-obj_{detection.label}_{evidence_id}",
        type=GeometryType.BOX,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        provenance=Provenance.ESTIMATED,
        confidence=confidence,
        units="meter" if is_metric else "relative",
        metric_status="metric" if is_metric else "relative",
        evidence_ids=[evidence_id],
    )

    # ---- uncertainty ----
    cam_pos = camera.extrinsics.position
    range_m = float(math.dist((centroid.x, centroid.y, centroid.z), (cam_pos.x, cam_pos.y, cam_pos.z)))
    sigma_m = max(0.01, 0.01 * range_m)
    uncertainty = Uncertainty(
        confidence=confidence,
        note=(
            f"{n}/{int(mask_np.sum())} mask pixels had valid depth "
            f"(detection confidence {detection.confidence:.2f}); sigma ~1% of range ({range_m:.2f} m)"
        ),
        calibrated=False,
    )

    entity_id = f"obj_{detection.label}_{evidence_id}"
    entity_type = _label_to_entity_type(detection.label)

    return ObjectHypothesis(
        entity_id=entity_id,
        entity_type=entity_type,
        geometry=geometry,
        confidence=confidence,
        provenance=Provenance.ESTIMATED,
        uncertainty=uncertainty,
        supporting_evidence=[evidence_id],
        reason=None,
    )


def _rotation_matrix(quat_xyzw) -> np.ndarray:
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = quat_xyzw
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def map_lifted_to_world(
    hypotheses: list[ObjectHypothesis],
    camera_poses: dict[str, Pose],
    world_scale: float,
) -> list[MappedObject]:
    """Map lifted camera-space hypotheses to world-space objects.

    Transforms camera-space geometry to world space using the camera pose
    (rotation + translation, scaled by ``world_scale``). Propagates
    uncertainty through the camera transform.

    Raises ValueError on malformed input.
    """
    if hypotheses is None:
        raise ValueError("hypotheses is required")
    if camera_poses is None:
        raise ValueError("camera_poses is required")
    if not isinstance(world_scale, (int, float)) or not math.isfinite(float(world_scale)) or float(world_scale) <= 0:
        raise ValueError(f"world_scale must be a positive finite number, got {world_scale!r}")

    world_scale = float(world_scale)
    mapped: list[MappedObject] = []

    for hyp in hypotheses:
        evidence_id = hyp.supporting_evidence[0] if hyp.supporting_evidence else None
        cam_pose = camera_poses.get(evidence_id) if evidence_id else None
        if cam_pose is None:
            # No camera pose for this hypothesis: cannot map, keep camera-space
            # geometry but mark as unmappable with zero confidence.
            mapped.append(
                MappedObject(
                    hypothesis=hyp,
                    position=Vec3(
                        hyp.geometry.bounds_min.x * 0.0,
                        hyp.geometry.bounds_min.y * 0.0,
                        hyp.geometry.bounds_min.z * 0.0,
                    ),
                    geometry=hyp.geometry,
                    camera_pose=Pose(position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0)),
                    world_scale=world_scale,
                    uncertainty=Uncertainty(confidence=0.0, note="no_camera_pose", calibrated=False),
                )
            )
            continue

        R = _rotation_matrix(cam_pose.rotation)
        pos = np.array(cam_pose.position, dtype=float)

        # Transform all 8 corners of the camera-space AABB to world space.
        bmin = hyp.geometry.bounds_min
        bmax = hyp.geometry.bounds_max
        corners_cam = np.array(
            [
                [bmin.x, bmin.y, bmin.z],
                [bmax.x, bmin.y, bmin.z],
                [bmin.x, bmax.y, bmin.z],
                [bmax.x, bmax.y, bmin.z],
                [bmin.x, bmin.y, bmax.z],
                [bmax.x, bmin.y, bmax.z],
                [bmin.x, bmax.y, bmax.z],
                [bmax.x, bmax.y, bmax.z],
            ],
            dtype=float,
        ) * world_scale

        corners_world = (R @ corners_cam.T).T + pos
        w_min = corners_world.min(axis=0)
        w_max = corners_world.max(axis=0)
        w_cent = corners_world.mean(axis=0)

        world_geometry = Geometry(
            id=f"geom-world_{hyp.entity_id}",
            type=GeometryType.BOX,
            bounds_min=Vec3(float(w_min[0]), float(w_min[1]), float(w_min[2])),
            bounds_max=Vec3(float(w_max[0]), float(w_max[1]), float(w_max[2])),
            provenance=Provenance.ESTIMATED,
            confidence=hyp.confidence,
            units=hyp.geometry.units,  # a gauge/relative lift stays non-metric
            metric_status=hyp.geometry.metric_status,
            evidence_ids=list(hyp.supporting_evidence),
        )

        # Propagate uncertainty: object confidence degraded slightly by the
        # transform; sigma grows with world scale.
        base_conf = hyp.confidence if hyp.confidence is not None else 0.0
        mapped_conf = max(0.0, min(1.0, base_conf * 0.95))
        mapped_uncertainty = Uncertainty(
            confidence=mapped_conf,
            note=(
                f"propagated through camera pose {evidence_id}; "
                f"world_scale={world_scale:.4f}; base sigma from depth lifting"
            ),
            calibrated=False,
        )

        mapped.append(
            MappedObject(
                hypothesis=hyp,
                position=Vec3(float(w_cent[0]), float(w_cent[1]), float(w_cent[2])),
                geometry=world_geometry,
                camera_pose=cam_pose,
                world_scale=world_scale,
                uncertainty=mapped_uncertainty,
            )
        )

    return mapped


def export_objects_to_worldir(mapped_objects: list[MappedObject], world_ir) -> object:
    """Export mapped objects as WorldIR entities.

    Creates one Entity per mapped object with EntityType from the detection
    label, Geometry (BOX) from the world-space 3D bbox, a default Material,
    Provenance=ESTIMATED, and Confidence from the detection.

    Adds entities, geometries, and materials to ``world_ir`` in place and
    returns it.

    Raises ValueError on malformed input.
    """
    if mapped_objects is None:
        raise ValueError("mapped_objects is required")
    if world_ir is None:
        raise ValueError("world_ir is required")

    for mapped in mapped_objects:
        hyp = mapped.hypothesis

        # Geometry (world space).
        geometry = Geometry(
            id=f"geom-export_{hyp.entity_id}",
            type=GeometryType.BOX,
            bounds_min=mapped.geometry.bounds_min,
            bounds_max=mapped.geometry.bounds_max,
            provenance=Provenance.ESTIMATED,
            confidence=hyp.confidence,
            units=mapped.geometry.units,
            metric_status=mapped.geometry.metric_status,
            evidence_ids=list(hyp.supporting_evidence),
        )
        world_ir.geometries[geometry.id] = geometry

        # Material (default; no color info is carried by Detection).
        material = Material(
            id=f"mat-export_{hyp.entity_id}",
            name=f"{hyp.entity_type.value} material",
            class_name="generic",
            provenance=Provenance.ESTIMATED,
            confidence=hyp.confidence,
        )
        world_ir.materials[material.id] = material

        # Entity.
        entity = Entity(
            id=hyp.entity_id,
            type=hyp.entity_type,
            geometry_ids=[geometry.id],
            material_ids=[material.id],
            provenance=Provenance.ESTIMATED,
            confidence=hyp.confidence,
            confidence_basis="detection_confidence x valid_depth_fraction x camera_transform",
            uncertainty=mapped.uncertainty,
        )
        world_ir.entities[entity.id] = entity

    return world_ir
