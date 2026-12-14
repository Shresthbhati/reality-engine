"""Per-pixel depth map type (world_ir type).

Canonical home for ``DepthMap``: both ``perception`` (producers) and
``reconstruction`` (consumers) import world_ir types, so the shared type
lives here instead of in perception's backend interface. Moved verbatim
from ``perception.depth.interface``, which still re-exports it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from provenance import Uncertainty


@dataclass(frozen=True)
class DepthMap:
    """Per-pixel depth for one evidence item (photo or video frame).

    `values` is row-major and may be represented as nested lists or a 2-D
    float32 array. The array representation avoids the memory overhead of
    nested Python floats; consumers read either representation the same way.
    """
    evidence_id: str
    width: int
    height: int
    #: values[row][col]. A list of lists OR a 2-D float32 numpy array: producers pass arrays (about 8x smaller than nested
    #: Python floats, RE-PERF-000010) and consumers read both the same way (len, indexing, ``np.asarray``). float32, not
    #: float16: a float16 scalar times a Python float stays float16 and would silently coarsen un-projection.
    values: Any
    unit: str = "relative"  # "relative" (unscaled, e.g. monocular) or "meters" (metric/scaled)
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    #: What the numbers ARE, because "relative" alone does not say which way is far. "depth":
    #: larger = farther. "inverse_depth": larger = nearer (disparity-like, the Depth Anything V2
    #: relative output). A consumer that inverts the wrong one produces an inverted room, so this
    #: is explicit and `reconstruction.depth_to_points.metricize_relative_depth` refuses the wrong
    #: one instead of guessing from the value range.
    quantity: str = "depth"
    #: Per-pixel measurement mask (row-major, same shape as ``values``; True = measured). Pixels the
    #: producer could not measure are NaN in ``values`` and False here: the producer never invents a
    #: depth for a hole, and this keeps the hole visible to a consumer that averages or unprojects.
    valid_mask: Any = None

    def __post_init__(self):
        if self.quantity not in ("depth", "inverse_depth"):
            raise ValueError(f"quantity must be 'depth' or 'inverse_depth', got {self.quantity!r}")
        flags = getattr(self.values, "flags", None)     # an array is shared between stages: freeze it (no numpy import here)
        if flags is not None:
            flags.writeable = False
        if len(self.values) != self.height:
            raise ValueError(f"values has {len(self.values)} rows, expected height={self.height}")
        if len(self.values) > 0 and len(self.values[0]) != self.width:
            raise ValueError(f"values row length {len(self.values[0])}, expected width={self.width}")
        if self.valid_mask is not None:
            mask_flags = getattr(self.valid_mask, "flags", None)
            if mask_flags is not None:
                mask_flags.writeable = False
            if len(self.valid_mask) != self.height or (self.height and len(self.valid_mask[0]) != self.width):
                raise ValueError("valid_mask must have the same shape as values")

    @property
    def invalid_pixels(self) -> int | None:
        """How many pixels are holes, or None when the producer supplied no mask."""
        if self.valid_mask is None:
            return None
        return int(sum(1 for row in self.valid_mask for cell in row if not cell))
