"""Provider admission records for detection and segmentation models.

Pure metadata: no model loading, no downloads, no network, no GPU inference.
Records each provider's id, task, architecture, weight licence, code licence,
VRAM requirement, input resolution, output convention, admission stage (per
docs/engineering/B1_MODEL_ADMISSION_GATE.md) and integration status.

VRAM ceiling: 5.2 GB (5324 MB) usable on the 6 GB RTX 4050 Laptop GPU
(B1_MODEL_ADMISSION_GATE.md Stage 5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final

VRAM_CEILING_MB: Final[int] = 5324  # 5.2 GB usable on the 6 GB RTX 4050 Laptop GPU

VALID_ADMISSION_STAGES: tuple[str, ...] = (
    "DISCOVERED",
    "SOURCE VERIFIED",
    "LICENCE VERIFIED",
    "CHECKPOINT VERIFIED",
    "INSTALLED",
    "LOAD VERIFIED",
    "INFERENCE VERIFIED",
    "OUTPUT VALIDATED",
    "ADAPTER INTEGRATED",
    "BENCHMARKED",
    "PRODUCTION APPROVED",
    "BLOCKED",
    "REJECTED",
)

VALID_INTEGRATION_STATUSES: tuple[str, ...] = ("registry-only", "adapter", "wired")

_LICENCE_READ_NOTE = (
    "weight licence read from perception/model_registry.py and "
    "docs/engineering/OPEN_SOURCE_TECHNOLOGY_REGISTRY.md; VRAM from "
    "model_registry _NEEDS (planning estimate) or measured_vram_mb (measured)"
)


@dataclass(frozen=True)
class ProviderAdmissionRecord:
    """One detection/segmentation provider's admission metadata."""

    id: str
    name: str
    task: str  # "detection" | "segmentation"
    architecture: str
    weight_licence: str
    weight_licence_commercial_ok: bool
    code_licence: str
    vram_requirement_mb: int | None  # None = not measured (never an estimate dressed up)
    vram_source: str  # "measured" | "planning estimate" | "not measured"
    input_resolution: str
    output_convention: str
    admission_stage: str  # one of VALID_ADMISSION_STAGES
    integration_status: str  # one of VALID_INTEGRATION_STATUSES
    blocker: str = ""  # why it cannot advance; "" when unblocked at this stage
    source_of_facts: str = ""

    def __post_init__(self) -> None:
        if self.admission_stage not in VALID_ADMISSION_STAGES:
            raise ValueError(f"unknown admission stage {self.admission_stage!r}")
        if self.integration_status not in VALID_INTEGRATION_STATUSES:
            raise ValueError(f"unknown integration status {self.integration_status!r}")
        if self.weight_licence_commercial_ok is None:
            raise ValueError("weight_licence_commercial_ok must be established (True/False)")
        if not (self.id and self.name and self.task and self.architecture):
            raise ValueError("id, name, task and architecture are required")

    @property
    def fits_vram_ceiling(self) -> bool:
        return self.vram_requirement_mb is not None and self.vram_requirement_mb <= VRAM_CEILING_MB

    @property
    def vram_headroom_mb(self) -> int | None:
        if self.vram_requirement_mb is None:
            return None
        return VRAM_CEILING_MB - self.vram_requirement_mb

    @property
    def is_complete(self) -> bool:
        return bool(
            self.id
            and self.name
            and self.task
            and self.architecture
            and self.weight_licence
            and self.code_licence
            and self.input_resolution
            and self.output_convention
            and self.weight_licence_commercial_ok is not None
            and self.vram_requirement_mb is not None
            and self.admission_stage in VALID_ADMISSION_STAGES
            and self.integration_status in VALID_INTEGRATION_STATUSES
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fits_vram_ceiling"] = self.fits_vram_ceiling
        d["vram_ceiling_mb"] = VRAM_CEILING_MB
        d["vram_headroom_mb"] = self.vram_headroom_mb
        d["is_complete"] = self.is_complete
        return d


def _grounding_dino_tiny() -> ProviderAdmissionRecord:
    return ProviderAdmissionRecord(
        id="grounding_dino_tiny",
        name="Grounding DINO (tiny)",
        task="detection",
        architecture="Grounding DINO transformer, zero-shot text-prompted object detector",
        weight_licence="Apache-2.0",
        weight_licence_commercial_ok=True,
        code_licence="Apache-2.0",
        vram_requirement_mb=2500,
        vram_source="planning estimate",
        input_resolution="native (processor letterboxes; long side typically 800-1333 px)",
        output_convention="boxes (x_min, y_min, x_max, y_max) px + phrase labels + confidence scores",
        admission_stage="LICENCE VERIFIED",
        integration_status="adapter",
        blocker=(
            "weights not on disk; GPU locked -- cannot reach CHECKPOINT VERIFIED, "
            "INFERENCE VERIFIED or OUTPUT VALIDATED"
        ),
        source_of_facts=_LICENCE_READ_NOTE,
    )


def _florence2_base() -> ProviderAdmissionRecord:
    return ProviderAdmissionRecord(
        id="florence2_base",
        name="Florence-2 (base)",
        task="detection",
        architecture="Florence-2 vision-language foundation model (transformer encoder-decoder)",
        weight_licence="MIT",
        weight_licence_commercial_ok=True,
        code_licence="Apache-2.0 (transformers)",
        vram_requirement_mb=631,
        vram_source="measured",
        input_resolution="native (transformers processor)",
        output_convention="labelled boxes (<OD> task; no confidence scores)",
        admission_stage="LICENCE VERIFIED",
        integration_status="adapter",
        blocker=(
            "weights not on disk; GPU locked -- cannot reach CHECKPOINT VERIFIED, "
            "INFERENCE VERIFIED or OUTPUT VALIDATED"
        ),
        source_of_facts=_LICENCE_READ_NOTE,
    )


def _owlv2_base() -> ProviderAdmissionRecord:
    return ProviderAdmissionRecord(
        id="owlv2_base",
        name="OWLv2 (base patch16 ensemble)",
        task="detection",
        architecture="OWLv2 open-vocabulary transformer detector",
        weight_licence="Apache-2.0",
        weight_licence_commercial_ok=True,
        code_licence="Apache-2.0",
        vram_requirement_mb=3000,
        vram_source="planning estimate",
        input_resolution="native (processor resizes to model input; 384-1024 px typical)",
        output_convention="boxes + per-query scores",
        admission_stage="LICENCE VERIFIED",
        integration_status="registry-only",
        blocker=(
            "weights not on disk; GPU locked; not wired into the production detection adapter"
        ),
        source_of_facts=_LICENCE_READ_NOTE,
    )


def _sam_vit_b() -> ProviderAdmissionRecord:
    return ProviderAdmissionRecord(
        id="sam_vit_b",
        name="SAM (ViT-B)",
        task="segmentation",
        architecture="SAM ViT-B promptable segmentation transformer",
        weight_licence="Apache-2.0",
        weight_licence_commercial_ok=True,
        code_licence="Apache-2.0 (segment-anything)",
        vram_requirement_mb=950,
        vram_source="measured",
        input_resolution="1024x1024 (SAM encoder input)",
        output_convention="binary instance masks (N, H, W) + mask scores, box-prompted",
        admission_stage="LICENCE VERIFIED",
        integration_status="adapter",
        blocker=(
            "weights not on disk; GPU locked -- cannot reach CHECKPOINT VERIFIED, "
            "INFERENCE VERIFIED or OUTPUT VALIDATED"
        ),
        source_of_facts=_LICENCE_READ_NOTE,
    )


def _sam2_1_hiera_small() -> ProviderAdmissionRecord:
    return ProviderAdmissionRecord(
        id="sam2_1_hiera_small",
        name="SAM 2 (1-hiera-small)",
        task="segmentation",
        architecture="SAM 2 Hiera-small promptable image/video segmentation transformer",
        weight_licence="Apache-2.0",
        weight_licence_commercial_ok=True,
        code_licence="Apache-2.0",
        vram_requirement_mb=1670,
        vram_source="measured",
        input_resolution="native (1024x1024 image encoder input typical)",
        output_convention="one binary instance mask per box (H, W); multi-view propagation supported",
        admission_stage="LICENCE VERIFIED",
        integration_status="wired",
        blocker=(
            "weights not on disk; GPU locked -- cannot reach CHECKPOINT VERIFIED, "
            "INFERENCE VERIFIED, OUTPUT VALIDATED or BENCHMARKED"
        ),
        source_of_facts=_LICENCE_READ_NOTE,
    )


def all_provider_admission_records() -> tuple[ProviderAdmissionRecord, ...]:
    """All detection/segmentation provider admission records (pure metadata)."""
    return (
        _grounding_dino_tiny(),
        _florence2_base(),
        _owlv2_base(),
        _sam_vit_b(),
        _sam2_1_hiera_small(),
    )


def records_by_id() -> dict[str, ProviderAdmissionRecord]:
    return {r.id: r for r in all_provider_admission_records()}


def admission_completeness() -> dict:
    records = all_provider_admission_records()
    complete = sum(1 for r in records if r.is_complete)
    return {
        "total": len(records),
        "complete": complete,
        "incomplete": len(records) - complete,
        "completeness_ratio": (complete / len(records)) if records else 0.0,
    }


def providers_within_vram_ceiling() -> list[str]:
    return [r.id for r in all_provider_admission_records() if r.fits_vram_ceiling]


def providers_over_vram_ceiling() -> list[str]:
    return [r.id for r in all_provider_admission_records() if not r.fits_vram_ceiling]


def vram_ceiling_report() -> dict:
    per_provider = {
        r.id: {
            "vram_requirement_mb": r.vram_requirement_mb,
            "vram_source": r.vram_source,
            "fits_ceiling": r.fits_vram_ceiling,
            "headroom_mb": r.vram_headroom_mb,
        }
        for r in all_provider_admission_records()
    }
    return {
        "vram_ceiling_mb": VRAM_CEILING_MB,
        "per_provider": per_provider,
        "within": providers_within_vram_ceiling(),
        "over": providers_over_vram_ceiling(),
    }


def admission_stage_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in all_provider_admission_records():
        counts[r.admission_stage] = counts.get(r.admission_stage, 0) + 1
    return counts


def all_records_to_dict() -> list[dict]:
    return [r.to_dict() for r in all_provider_admission_records()]
