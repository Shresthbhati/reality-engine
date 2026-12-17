"""Mask topology extraction (exterior contours + interior holes) for SAM 2 segmentation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore[import-untyped,unused-ignore]
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


class MaskState(str, Enum):
    """Explicit lifecycle state of an entity's segmentation representation."""

    VISUAL_MASK = "visual_mask"
    GEOMETRIC_APPROXIMATION = "geometric_approximation"
    NO_MASK = "no_mask"


@dataclass(frozen=True)
class PolygonComponent:
    """A single connected polygon component with an exterior ring and optional interior holes."""

    exterior: list[list[float]]
    holes: list[list[list[float]]] = field(default_factory=list)
    area_px: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "exterior": self.exterior,
            "holes": self.holes,
            "area_px": round(self.area_px, 2),
            "num_holes": len(self.holes),
        }


@dataclass(frozen=True)
class MaskTopology:
    """Complete topological representation preserving holes and disconnected islands."""

    components: list[PolygonComponent]
    total_area_px: float
    num_components: int
    num_holes: int
    is_valid: bool
    coordinate_frame: str = "image_pixels_uv"

    def to_dict(self) -> dict[str, Any]:
        return {
            "components": [c.to_dict() for c in self.components],
            "total_area_px": round(self.total_area_px, 2),
            "num_components": self.num_components,
            "num_holes": self.num_holes,
            "is_valid": self.is_valid,
            "coordinate_frame": self.coordinate_frame,
        }


def extract_mask_topology(
    mask: np.ndarray | Sequence[Sequence[bool | int]],
    min_area: float = 1.0,
) -> tuple[list[list[float]], float, MaskTopology]:
    """Extract 2D boundary contours, area, and complete multi-component topology with holes."""
    if mask is None:
        empty_topo = MaskTopology(components=[], total_area_px=0.0, num_components=0, num_holes=0, is_valid=False)
        return [], 0.0, empty_topo

    if not isinstance(mask, np.ndarray):
        try:
            mask_np = np.array(mask, dtype=np.uint8)
        except Exception:
            empty_topo = MaskTopology(components=[], total_area_px=0.0, num_components=0, num_holes=0, is_valid=False)
            return [], 0.0, empty_topo
    else:
        if np.issubdtype(mask.dtype, np.floating):
            mask_np = (np.nan_to_num(mask) > 0.5).astype(np.uint8)
        else:
            mask_np = (mask > 0).astype(np.uint8)

    if mask_np.ndim != 2 or np.count_nonzero(mask_np) == 0:
        empty_topo = MaskTopology(components=[], total_area_px=0.0, num_components=0, num_holes=0, is_valid=False)
        return [], 0.0, empty_topo

    total_nonzero = float(np.count_nonzero(mask_np))

    if _HAS_CV2:
        try:
            contours, hierarchy = cv2.findContours(mask_np, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if contours and hierarchy is not None:
                h_arr = hierarchy[0]
                components: list[PolygonComponent] = []
                total_holes = 0

                for i in range(len(contours)):
                    if h_arr[i][3] == -1:
                        c = contours[i]
                        area = float(cv2.contourArea(c))
                        if area < min_area:
                            continue
                        epsilon = max(1.0, 0.005 * cv2.arcLength(c, True))
                        approx = cv2.approxPolyDP(c, epsilon, True)
                        ext_pts = [[float(p[0][0]), float(p[0][1])] for p in approx]
                        if len(ext_pts) < 3:
                            continue

                        holes: list[list[list[float]]] = []
                        hole_areas = 0.0
                        child_idx = h_arr[i][2]
                        while child_idx != -1:
                            hole_c = contours[child_idx]
                            hole_area = float(cv2.contourArea(hole_c))
                            if hole_area >= min_area:
                                hole_eps = max(1.0, 0.005 * cv2.arcLength(hole_c, True))
                                hole_approx = cv2.approxPolyDP(hole_c, hole_eps, True)
                                hole_pts = [[float(p[0][0]), float(p[0][1])] for p in hole_approx]
                                if len(hole_pts) >= 3:
                                    holes.append(hole_pts)
                                    hole_areas += hole_area
                                    total_holes += 1
                            child_idx = h_arr[child_idx][0]

                        net_area = max(0.0, area - hole_areas)
                        components.append(PolygonComponent(exterior=ext_pts, holes=holes, area_px=net_area))

                if components:
                    components.sort(key=lambda comp: -comp.area_px)
                    primary_exterior = components[0].exterior
                    total_area = sum(c.area_px for c in components)
                    topo = MaskTopology(
                        components=components,
                        total_area_px=total_area,
                        num_components=len(components),
                        num_holes=total_holes,
                        is_valid=True,
                    )
                    return primary_exterior, total_area, topo
        except Exception:
            pass

    coords = np.argwhere(mask_np > 0)
    if len(coords) == 0:
        empty_topo = MaskTopology(components=[], total_area_px=0.0, num_components=0, num_holes=0, is_valid=False)
        return [], 0.0, empty_topo

    r_min, c_min = coords.min(axis=0)
    r_max, c_max = coords.max(axis=0)
    pts = [
        [float(c_min), float(r_min)],
        [float(c_min), float(r_max)],
        [float(c_max), float(r_max)],
        [float(c_max), float(r_min)],
    ]
    comp = PolygonComponent(exterior=pts, holes=[], area_px=total_nonzero)
    topo = MaskTopology(components=[comp], total_area_px=total_nonzero, num_components=1, num_holes=0, is_valid=True)
    return pts, total_nonzero, topo
