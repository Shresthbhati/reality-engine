"""Camera rotation helpers shared across layers (engine.core).

Canonical home for ``cycle_residuals``: both ``perception`` and
``reconstruction`` may import engine.core, whereas sibling imports between
perception/reconstruction are forbidden. Moved verbatim from
``perception.camera_pose_graph``, which still re-exports it.
``rotation_angle_deg`` lives in ``engine.core.rotations`` and is imported here
so this module is self-contained. No algorithm change.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from engine.core.rotations import rotation_angle_deg


def cycle_residuals(nodes: Sequence[str],
                    edges: Iterable[tuple[str, str, Any]]) -> list[dict[str, Any]]:
    """Rotation closure residual for every triangle with three measured edges.

    ``edges`` yields ``(a, b, R_ab)`` with ``x_b ~ R_ab @ x_a``. The residual is
    ``angle(R_bc @ R_ab @ R_ac.T)``: composing a->b then b->c must equal a->c.
    Returns one row per triangle, sorted by residual, each with the three names
    so a caller can inspect which triangle disagreed.
    """
    R: dict[tuple[str, str], np.ndarray] = {}
    for a, b, Rab in edges:
        if a == b or Rab is None:
            continue
        R[(a, b)] = np.asarray(Rab, dtype=np.float64)

    def _get(a: str, b: str) -> np.ndarray | None:
        if (a, b) in R:
            return R[(a, b)]
        if (b, a) in R:
            return R[(b, a)].T
        return None

    rows: list[dict[str, Any]] = []
    order = list(dict.fromkeys(nodes))
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            for k in range(j + 1, len(order)):
                a, b, c = order[i], order[j], order[k]
                Rab, Rbc, Rac = _get(a, b), _get(b, c), _get(a, c)
                if Rab is None or Rbc is None or Rac is None:
                    continue
                rows.append({"a": a, "b": b, "c": c,
                             "residual_deg": round(rotation_angle_deg(Rbc @ Rab @ Rac.T), 4)})
    rows.sort(key=lambda r: r["residual_deg"], reverse=True)
    return rows
