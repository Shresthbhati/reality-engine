"""Capture-layer evidence primitives shared across layers.

`EvidenceItem` and `EvidenceKind` are the foundational capture-layer types that the
reconstruction pipeline traces back to. They live here (in the ``world_ir`` contract
layer) so that both ``perception`` and ``reconstruction`` can reference them without
importing each other's internals (see the layer table in docs/blueprint/10_SYSTEM_ARCHITECTURE.md).
``evidence.session`` re-exports them for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from provenance import Provenance, Uncertainty


class EvidenceKind(str, Enum):
    """spec: capture layer evidence types (photo, video, point cloud, ...)."""
    PHOTO = "photo"
    IMAGE = "photo"  # alias: some perception call sites use IMAGE; canonical value stays "photo"
    VIDEO = "video"
    POINT_CLOUD = "point_cloud"
    DEPTH = "depth"
    LIDAR = "lidar"
    GPS_TRACK = "gps_track"
    IMU = "imu"
    MANUAL_MEASUREMENT = "manual_measurement"
    OTHER = "other"


@dataclass(frozen=True)
class EvidenceItem:
    """One immutable piece of captured evidence. Never mutated after creation."""
    id: str
    kind: EvidenceKind
    source_uri: str  # where the raw evidence lives (file://, s3://, etc.) -- never copied/rewritten here
    captured_at: Optional[float] = None  # explicit; None means "not recorded", not "now"
    sha256: Optional[str] = None  # content hash, when available, to detect tampering/duplication
    metadata: Dict[str, Any] = field(default_factory=dict)
    provenance: Provenance = Provenance.OBSERVED
    uncertainty: Uncertainty = field(default_factory=Uncertainty)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "source_uri": self.source_uri,
            "captured_at": self.captured_at,
            "sha256": self.sha256,
            "metadata": self.metadata,
            "provenance": self.provenance.value,
            "uncertainty": self.uncertainty.to_dict(),
        }

    @staticmethod
    def from_dict(data: dict) -> "EvidenceItem":
        return EvidenceItem(
            id=data["id"],
            kind=EvidenceKind(data["kind"]),
            source_uri=data["source_uri"],
            captured_at=data.get("captured_at"),
            sha256=data.get("sha256"),
            metadata=data.get("metadata", {}),
            provenance=Provenance(data.get("provenance", Provenance.OBSERVED.value)),
            uncertainty=Uncertainty.from_dict(data.get("uncertainty", {})),
        )
