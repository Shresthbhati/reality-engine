"""Frame-chain registration across a world hierarchy (room -> storey -> building -> plot -> ...).

Composes measured Sim(3) transforms between adjacent hierarchy levels, reports
cumulative scale/rotation/translation uncertainty at each level, and detects scale
drift between adjacent levels. CPU-only, Sim(3) math only.

Honesty: multi-scale registration is agreement between reconstructions (Sim(3)
alignment), not physical accuracy unless measured control points exist. Scale drift
is only detectable where a link is scale-anchored (metric). An all-relative SfM-gauge
chain reports scale as-is with uncertainty None -- it never claims physical scale
consistency or georeferencing accuracy without surveyed ground control points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.multiengine.alignment import FrameGraph, Sim3

#: Default tolerance for scale drift on a scale-anchored link:
#: ``abs(scale - 1.0) > DEFAULT_DRIFT_TOLERANCE`` means the two reconstructions
#: disagree on physical scale.
DEFAULT_DRIFT_TOLERANCE = 0.05


@dataclass(frozen=True)
class ChainLink:
    """One measured Sim(3) edge between adjacent hierarchy levels.

    ``transform`` maps the child frame into the parent frame::

        p_parent = scale * R @ p_child + translation
    """

    child_frame: str
    parent_frame: str
    transform: Sim3
    source: str
    scale_anchored: bool = False
    rms_residual: float | None = None
    n_correspondences: int = 0
    scale_uncertainty: float | None = None
    rot_uncertainty_deg: float | None = None
    trans_uncertainty: float | None = None

    def to_dict(self) -> dict[str, Any]:
        t = self.transform
        return {
            "child_frame": self.child_frame,
            "parent_frame": self.parent_frame,
            "transform": {
                "scale": t.scale,
                "rotation": [[float(v) for v in row] for row in t.rotation],
                "translation": [float(v) for v in t.translation],
            },
            "source": self.source,
            "scale_anchored": self.scale_anchored,
            "rms_residual": self.rms_residual,
            "n_correspondences": self.n_correspondences,
            "scale_uncertainty": self.scale_uncertainty,
            "rot_uncertainty_deg": self.rot_uncertainty_deg,
            "trans_uncertainty": self.trans_uncertainty,
        }


@dataclass(frozen=True)
class LevelReport:
    """Report for one hierarchy level: cumulative transform to root and drift."""

    level: str
    frame_id: str
    parent_frame: str | None
    cumulative_scale: float | None
    cumulative_rot_deg: float | None
    cumulative_translation: tuple[float, float, float] | None
    scale_uncertainty: float | None
    rot_uncertainty_deg: float | None
    trans_uncertainty: float | None
    drift_detected: bool
    drift_detail: str | None
    scale_consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "frame_id": self.frame_id,
            "parent_frame": self.parent_frame,
            "cumulative_scale": self.cumulative_scale,
            "cumulative_rotation_deg": self.cumulative_rot_deg,
            "cumulative_translation": (
                list(self.cumulative_translation) if self.cumulative_translation else None
            ),
            "scale_uncertainty": self.scale_uncertainty,
            "rot_uncertainty_deg": self.rot_uncertainty_deg,
            "trans_uncertainty": self.trans_uncertainty,
            "drift_detected": self.drift_detected,
            "drift_detail": self.drift_detail,
            "scale_consistent": self.scale_consistent,
        }


class FrameChain:
    """Compose Sim(3) transforms across a world hierarchy.

    Frames are registered in the supplied :class:`FrameGraph`; links are added
    with :meth:`add_link`. :meth:`compose_to_root` walks from a leaf frame up
    to the root, composing transforms and propagating uncertainty. :meth:`report`
    emits a JSON-serialisable registration report.
    """

    def __init__(
        self, graph: FrameGraph, *, drift_tolerance: float = DEFAULT_DRIFT_TOLERANCE
    ) -> None:
        self.graph = graph
        self.drift_tolerance = float(drift_tolerance)
        self._links: dict[tuple[str, str], ChainLink] = {}
        self._levels: dict[str, str] = {}

    def add_link(
        self,
        child_frame: str,
        parent_frame: str,
        transform: Sim3,
        *,
        source: str,
        scale_anchored: bool = False,
        rms_residual: float | None = None,
        n_correspondences: int = 0,
        scale_uncertainty: float | None = None,
        rot_uncertainty_deg: float | None = None,
        trans_uncertainty: float | None = None,
        child_level: str | None = None,
        parent_level: str | None = None,
    ) -> ChainLink:
        """Record a measured Sim(3) edge ``child_frame -> parent_frame``.

        ``source`` states where the transform came from (registration result,
        calibration, ...). ``scale_anchored`` True means the link preserves
        physical scale (both frames metric) -- then the transform scale should
        be ~1.0 and deviation is reported as drift.
        """
        self.graph.frame(child_frame)
        self.graph.frame(parent_frame)
        if not source:
            raise ValueError("a link must state its source")
        # A frame chain is a tree: each child has at most one parent.
        existing = [pf for (cf, pf) in self._links if cf == child_frame]
        if existing:
            raise ValueError(
                f"frame {child_frame!r} already has a parent link to {existing[0]!r}; "
                "a frame chain is a tree, not a DAG"
            )
        link = ChainLink(
            child_frame=child_frame,
            parent_frame=parent_frame,
            transform=transform,
            source=source,
            scale_anchored=scale_anchored,
            rms_residual=rms_residual,
            n_correspondences=n_correspondences,
            scale_uncertainty=scale_uncertainty,
            rot_uncertainty_deg=rot_uncertainty_deg,
            trans_uncertainty=trans_uncertainty,
        )
        self._links[(child_frame, parent_frame)] = link
        if child_level is not None:
            self._levels[child_frame] = child_level
        if parent_level is not None:
            self._levels[parent_frame] = parent_level
        return link

    def _path_to_root(self, leaf_frame: str) -> list[ChainLink]:
        """Walk from ``leaf_frame`` up through parent links to a root."""
        path: list[ChainLink] = []
        seen: set[str] = set()
        cur = leaf_frame
        while True:
            if cur in seen:
                raise ValueError(f"cycle detected in frame chain at {cur!r}")
            seen.add(cur)
            outgoing = [lk for (cf, _pf), lk in self._links.items() if cf == cur]
            if not outgoing:
                return path
            if len(outgoing) > 1:
                raise ValueError(
                    f"frame {cur!r} has multiple parent links: {[lk.parent_frame for lk in outgoing]}"
                )
            path.append(outgoing[0])
            cur = outgoing[0].parent_frame

    def compose_to_root(self, leaf_frame: str) -> list[LevelReport]:
        """Compose transforms from ``leaf_frame`` up to the root.

        Returns one :class:`LevelReport` per level visited, starting at the leaf
        and ending at the root. The root's report has ``parent_frame=None`` and
        its cumulative transform is the identity (scale 1, zero rotation, zero
        translation).
        """
        path = self._path_to_root(leaf_frame)

        # Validate the leaf frame is registered in the graph.
        self.graph.frame(leaf_frame)

        reports: list[LevelReport] = []
        cum_scale = 1.0
        cum_R = np.eye(3)
        cum_t = np.zeros(3)

        cum_scale_rel_unc: float | None = None
        cum_rot_unc_deg: float | None = None
        cum_trans_unc: float | None = None
        cum_drift_detected = False
        cum_drift_detail: str | None = None

        reports.append(
            LevelReport(
                level=self._levels.get(leaf_frame, leaf_frame),
                frame_id=leaf_frame,
                parent_frame=path[0].parent_frame if path else None,
                cumulative_scale=1.0,
                cumulative_rot_deg=0.0,
                cumulative_translation=(0.0, 0.0, 0.0),
                scale_uncertainty=None,
                rot_uncertainty_deg=None,
                trans_uncertainty=None,
                drift_detected=False,
                drift_detail=None,
                scale_consistent=True,
            )
        )

        for i, link in enumerate(path):
            tr = link.transform
            R = tr.R
            t = tr.t
            s = tr.scale

            new_scale = s * cum_scale
            new_R = R @ cum_R
            new_t = s * (R @ cum_t) + t

            link_scale_rel = link.scale_uncertainty
            if cum_scale_rel_unc is not None and link_scale_rel is not None:
                new_scale_rel = math.sqrt(cum_scale_rel_unc**2 + link_scale_rel**2)
            elif cum_scale_rel_unc is not None:
                new_scale_rel = cum_scale_rel_unc
            elif link_scale_rel is not None:
                new_scale_rel = link_scale_rel
            else:
                new_scale_rel = None

            link_rot_unc = link.rot_uncertainty_deg
            if cum_rot_unc_deg is not None and link_rot_unc is not None:
                new_rot_unc = math.sqrt(cum_rot_unc_deg**2 + link_rot_unc**2)
            elif cum_rot_unc_deg is not None:
                new_rot_unc = cum_rot_unc_deg
            elif link_rot_unc is not None:
                new_rot_unc = link_rot_unc
            else:
                new_rot_unc = None

            link_trans_unc = link.trans_uncertainty
            if cum_trans_unc is not None and link_trans_unc is not None:
                new_trans_unc = math.sqrt((s * cum_trans_unc) ** 2 + link_trans_unc**2)
            elif cum_trans_unc is not None:
                new_trans_unc = s * cum_trans_unc
            elif link_trans_unc is not None:
                new_trans_unc = link_trans_unc
            else:
                new_trans_unc = None

            cum_scale = new_scale
            cum_R = new_R
            cum_t = new_t
            cum_scale_rel_unc = new_scale_rel
            cum_rot_unc_deg = new_rot_unc
            cum_trans_unc = new_trans_unc

            cos_theta = float(np.clip((np.trace(cum_R) - 1.0) / 2.0, -1.0, 1.0))
            rot_deg = float(np.degrees(np.arccos(cos_theta)))

            child_frame = link.child_frame
            parent_frame = link.parent_frame
            drift_detected = False
            drift_detail: str | None = None
            scale_consistent = True
            if link.scale_anchored:
                scale_dev = abs(s - 1.0)
                if scale_dev > self.drift_tolerance:
                    drift_detected = True
                    scale_consistent = False
                    drift_detail = (
                        f"scale-anchored link {child_frame} -> {parent_frame} has scale "
                        f"{s:.6f}, deviating from 1.0 by {scale_dev:.6f} "
                        f"(tolerance {self.drift_tolerance:g})"
                    )
            cum_drift_detected = cum_drift_detected or drift_detected
            cum_drift_detail = cum_drift_detail or drift_detail
            if not cum_drift_detected and link.scale_anchored:
                cum_scale_dev = abs(cum_scale - 1.0)
                if cum_scale_dev > self.drift_tolerance:
                    cum_drift_detected = True
                    cum_drift_detail = (
                        f"cumulative scale {leaf_frame} -> {parent_frame} is {cum_scale:.6f}, "
                        f"deviating from 1.0 by {cum_scale_dev:.6f} "
                        f"(tolerance {self.drift_tolerance:g})"
                    )

            reports.append(
                LevelReport(
                    level=self._levels.get(parent_frame, parent_frame),
                    frame_id=parent_frame,
                    parent_frame=path[i + 1].parent_frame if i + 1 < len(path) else None,
                    cumulative_scale=cum_scale,
                    cumulative_rot_deg=rot_deg,
                    cumulative_translation=(float(cum_t[0]), float(cum_t[1]), float(cum_t[2])),
                    scale_uncertainty=cum_scale_rel_unc,
                    rot_uncertainty_deg=cum_rot_unc_deg,
                    trans_uncertainty=cum_trans_unc,
                    drift_detected=cum_drift_detected,
                    drift_detail=cum_drift_detail,
                    scale_consistent=scale_consistent and not cum_drift_detected,
                )
            )

        return reports

    def report(self, leaf_frame: str) -> dict[str, Any]:
        """JSON-serialisable full registration report for ``leaf_frame``."""
        levels = self.compose_to_root(leaf_frame)
        path = self._path_to_root(leaf_frame)

        link_drift: list[dict[str, Any]] = []
        for link in path:
            s = link.transform.scale
            dev = abs(s - 1.0) if link.scale_anchored else None
            link_drift.append(
                {
                    "child_frame": link.child_frame,
                    "parent_frame": link.parent_frame,
                    "scale": s,
                    "scale_anchored": link.scale_anchored,
                    "scale_deviation_from_unity": dev,
                    "drift_detected": dev is not None and dev > self.drift_tolerance,
                    "source": link.source,
                    "n_correspondences": link.n_correspondences,
                    "rms_residual": link.rms_residual,
                    "scale_uncertainty": link.scale_uncertainty,
                    "rot_uncertainty_deg": link.rot_uncertainty_deg,
                    "trans_uncertainty": link.trans_uncertainty,
                }
            )

        root = levels[-1]
        return {
            "leaf_frame": leaf_frame,
            "root_frame": levels[-1].frame_id,
            "drift_tolerance": self.drift_tolerance,
            "levels": [lv.to_dict() for lv in levels],
            "n_levels": len(levels),
            "links": link_drift,
            "cumulative_scale": root.cumulative_scale,
            "cumulative_rotation_deg": root.cumulative_rot_deg,
            "cumulative_translation": (
                list(root.cumulative_translation) if root.cumulative_translation else None
            ),
            "scale_consistent": root.scale_consistent,
            "drift_detected": root.drift_detected,
            "drift_detail": root.drift_detail,
        }
