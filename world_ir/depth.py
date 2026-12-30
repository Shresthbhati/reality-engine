"""Depth data contract shared across perception and reconstruction.

`DepthMap` is the per-pixel depth type produced by perception depth backends and
consumed by reconstruction stages. It lives here (in the ``world_ir`` contract
layer) so that both ``perception`` and ``reconstruction`` can reference it without
importing each other's internals (see the layer table in
docs/blueprint/10_SYSTEM_ARCHITECTURE.md). ``perception.depth.interface`` re-exports
it for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from provenance import Uncertainty


@dataclass(frozen=True)
class DepthMap:
    """Per-pixel depth for one evidence item (photo or video frame).

    `values` is row-major and may be represented as nested lists or a 2-D
    float32 array. The array representation avoids the memory overhead of
    nested Python floats; consumers read either representation the same way
    (len, indexing, ``np.asarray``). float32, not float16: a float16 scalar
    times a Python float stays float16 and would silently coarsen
    un-projection.
    """
    evidence_id: str
    width: int
    height: int
    #: values[row][col]. A list of lists OR a 2-D float32 numpy array.
    values: Any
    unit: str = "relative"  # "relative" (monocular), "meters" (metric), "sfm_gauge" (aligned to SfM units, not metres)
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    #: What the numbers ARE: "depth" (larger = farther) or "inverse_depth"
    #: (larger = nearer, disparity-like).
    quantity: str = "depth"
    #: Per-pixel measurement mask (row-major, same shape as ``values``;
    #: True = measured).
    valid_mask: Any = None

    def __post_init__(self):
        if self.quantity not in ("depth", "inverse_depth"):
            raise ValueError(f"quantity must be 'depth' or 'inverse_depth', got {self.quantity!r}")
        flags = getattr(self.values, "flags", None)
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
