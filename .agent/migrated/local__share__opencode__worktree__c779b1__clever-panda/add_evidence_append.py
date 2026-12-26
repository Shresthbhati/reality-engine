with open('world_ir/observations.py', 'a', encoding='utf-8') as f:
    f.write('''


# ---------------------------------------------------------------------------
# EvidenceItem and EvidenceKind (moved from evidence.session to break the
# perception -> evidence import cycle; both perception and evidence layers
# import from world_ir.observations, which is allowed for both).
# ---------------------------------------------------------------------------

class EvidenceKind(str, Enum):
    """Evidence kind (photo, video, point_cloud, depth, ...)."""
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
''')