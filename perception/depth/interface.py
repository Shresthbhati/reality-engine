"""Depth estimation backend abstraction (spec sec 8 PERCEPTION ENGINE,
sec 11 STANDARDIZED ADAPTERS, sec 15 CAMERA UNDERSTANDING.

Mirrors reconstruction/backend/interface.py's pattern: any WorldIR-facing
code depends on IDepthBackend, never on a specific depth model (Depth
Anything, MiDaS, ZoeDepth, or otherwise). Concrete backends live beside it
(``depth_anything_backend``, ``midAS_backend``); each states its own
calibration status rather than letting a consumer infer it from the values.

`DepthMap` itself lives in ``world_ir.depth`` so both perception and
reconstruction can reference it without importing each other's internals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from evidence.session import EvidenceItem
from world_ir.depth import DepthMap


class IDepthBackend(ABC):
    @abstractmethod
    def estimate_depth(self, evidence: list[EvidenceItem]) -> list[DepthMap]:
        """Produce one DepthMap per PHOTO/VIDEO-frame evidence item the
        backend could actually process.

        Must skip an item it cannot produce real depth for -- returning
        fewer maps than inputs is the honest failure mode; a dummy
        all-zero or all-same-value map would be exactly the fabricated
        output the project conventions forbid.
        """
        ...
