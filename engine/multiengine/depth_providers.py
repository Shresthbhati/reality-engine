"""Depth model provider registry skeleton (CPU-only metadata, no inference).

Maps depth model ids to their licence, commercial_ok flag, VRAM requirement,
output unit convention (relative vs metric), and scale-anchor requirements.
No model loading, no weight downloads. Pure metadata plus admission criteria
per BUILD_SPEC 28.2.1 (CAP-GEO-06 / CAP-GEO-07) and B1_MODEL_ADMISSION_GATE.md.

VRAM requirements are documented estimates pending GPU verification; none are
claimed as measured. The hard usable ceiling on the RTX 4050 is 5.2 GB (5200 MB).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

#: Hard usable VRAM ceiling on the 6 GB RTX 4050 Laptop GPU (BUILD_SPEC Stage 5).
VRAM_CEILING_MB = 5200


@dataclass(frozen=True)
class ProviderMetadata:
    """Admission metadata for one depth estimation provider."""

    model_id: str               # stable engine/provider id (e.g. "depth_anything_v2_small")
    name: str                   # human-readable model name
    family: str                 # model family for correlation gating (ensemble independence)
    licence: str                # weight licence (MIT, Apache-2.0, CC-BY-NC-4.0, "unverified", ...)
    commercial_ok: bool         # cleared for commercial production path (admission gate Stage 3)
    vram_requirement_mb: int    # documented/estimated peak VRAM in MB (None = unknown)
    output_unit_convention: str  # "relative" | "metric" | "unknown"
    scale_anchor_required: bool  # True if the model needs a measured baseline to yield metres
    admission_state: str        # "registered" | "benchmark_relative_only" | "blocked" | ...
    admission_blocker: Optional[str]  # reason the model is not production-admitted, if any
    notes: List[str] = field(default_factory=list)

    def fits_vram_ceiling(self) -> bool:
        """True when the documented VRAM requirement is at or below the 5.2 GB ceiling."""
        if self.vram_requirement_mb is None:
            return False
        return self.vram_requirement_mb <= VRAM_CEILING_MB

    def admission_summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "family": self.family,
            "licence": self.licence,
            "commercial_ok": self.commercial_ok,
            "vram_requirement_mb": self.vram_requirement_mb,
            "vram_ceiling_mb": VRAM_CEILING_MB,
            "fits_vram_ceiling": self.fits_vram_ceiling(),
            "output_unit_convention": self.output_unit_convention,
            "scale_anchor_required": self.scale_anchor_required,
            "admission_state": self.admission_state,
            "admission_blocker": self.admission_blocker,
            "notes": list(self.notes),
        }


#: Provider registry. Entries are metadata only -- no weights, no imports, no inference.
#: VRAM figures are estimates pending GPU verification (CPU-only preparation).
DEPTH_PROVIDERS: Dict[str, ProviderMetadata] = {
    "depth_anything_v2_small": ProviderMetadata(
        model_id="depth_anything_v2_small",
        name="Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf)",
        family="depth_anything",
        licence="unverified",                    # licence not yet read (BUILD_SPEC 28.4)
        commercial_ok=False,
        vram_requirement_mb=1500,
        output_unit_convention="relative",
        scale_anchor_required=True,
        admission_state="benchmark_relative_only",
        admission_blocker="relative scale only; metric depth needs a measured scale anchor (CAP-GEO-07, status C/G)",
        notes=[
            "Benchmark: 15/25 views aligned on South Building, relative scale 0.147-3.959",
            "metric_scale_fidelity = none_relabelled_relative (no metric claim)",
            "Real HF inference adapter exists: engine/multiengine/adapters/depth_adapters.py",
        ],
    ),
    "midas_dpt_hybrid": ProviderMetadata(
        model_id="midas_dpt_hybrid",
        name="MiDaS DPT_Hybrid",
        family="midas_dpt",
        licence="unverified",                    # weights present, licence not read (BUILD_SPEC 28.4)
        commercial_ok=False,
        vram_requirement_mb=2000,
        output_unit_convention="relative",
        scale_anchor_required=True,
        admission_state="benchmark_relative_only",
        admission_blocker="relative scale only, drifts ~2x; licence_unverified",
        notes=[
            "Benchmark: depth_range [0.217, 0.448], heuristic_prior mean 3.425",
            "metric_scale_fidelity = none_relabelled_relative",
            "Adapter: engine/multiengine/adapters/depth_adapters.py (MidasEngineAdapter)",
            "Weights not cached locally; a job never downloads them",
        ],
    ),
    "depth_pro": ProviderMetadata(
        model_id="depth_pro",
        name="Depth Pro v1 (apple/DepthPro-hf)",
        family="depth_pro",
        licence="MIT",
        commercial_ok=True,
        vram_requirement_mb=2000,
        output_unit_convention="metric",
        scale_anchor_required=False,
        admission_state="registered",
        admission_blocker="licence_unverified (weight licence not yet read; B1 admission gate Stage 3)",
        notes=[
            "Adapter: engine/multiengine/adapters/depth_pro.py (DepthProEngineAdapter)",
            "Metric depth in meters; absolute scale depends on scene content and focal length",
            "probe_depth_pro() checks transformers + torch + cached weights",
        ],
    ),
    "zoedepth": ProviderMetadata(
        model_id="zoedepth",
        name="ZoeDepth v1",
        family="zoedepth",
        licence="MIT",
        commercial_ok=True,
        vram_requirement_mb=1000,
        output_unit_convention="metric",
        scale_anchor_required=False,
        admission_state="registered",
        admission_blocker="weights not on disk (checkpoints/zoedepth.pt missing)",
        notes=[
            "Adapter: engine/multiengine/adapters/zoedepth.py (placeholder, no real inference yet)",
            "Real inference not implemented; reports honest availability only",
        ],
    ),
    "unidepth_v2": ProviderMetadata(
        model_id="unidepth_v2",
        name="UniDepth V2",
        family="unidepth",
        licence="Apache-2.0",
        commercial_ok=True,
        vram_requirement_mb=2000,
        output_unit_convention="metric",
        scale_anchor_required=False,
        admission_state="registered",
        admission_blocker="weights not on disk (checkpoints/unidepth_v2.pt missing)",
        notes=[
            "Adapter: engine/multiengine/adapters/unidepth_v2.py (placeholder, no real inference yet)",
        ],
    ),
    "depth_anything_v3_small": ProviderMetadata(
        model_id="depth_anything_v3_small",
        name="Depth Anything V3 Small (depth-anything/Depth-Anything-V3-Small-hf)",
        family="depth_anything",
        licence="unverified",
        commercial_ok=False,
        vram_requirement_mb=2000,
        output_unit_convention="relative",
        scale_anchor_required=True,
        admission_state="registered",
        admission_blocker="weights not cached; licence not read",
        notes=[
            "Adapter: engine/multiengine/adapters/depth_adapters.py (DepthAnythingV3EngineAdapter)",
            "Probe checks transformers + torch + HF cache",
        ],
    ),
}


def get_provider_metadata(model_id: str) -> Optional[ProviderMetadata]:
    """Return the ProviderMetadata for a model id, or None if not registered."""
    return DEPTH_PROVIDERS.get(model_id)


def list_providers() -> List[ProviderMetadata]:
    """Return all registered depth providers."""
    return list(DEPTH_PROVIDERS.values())


def check_provider_admission(
    model_id: str,
    *,
    vram_ceiling_mb: int = VRAM_CEILING_MB,
    require_commercial_ok: bool = True,
) -> dict[str, Any]:
    """Admission check for one depth provider (admission gate stages 3 & 5).

    Returns a dict with:
      admitted: bool
      reasons: list of human-readable reasons for non-admission
      metadata: the ProviderMetadata admission summary
    """
    meta = get_provider_metadata(model_id)
    if meta is None:
        return {
            "admitted": False,
            "reasons": [f"model {model_id!r} is not registered in the depth provider registry"],
            "metadata": None,
        }

    reasons: List[str] = []

    # Stage 3: licence & commercial use.
    if meta.licence in ("unverified", None) or not meta.licence:
        reasons.append(f"licence not verified ({meta.licence!r}): admission gate Stage 3")
    if require_commercial_ok and not meta.commercial_ok:
        reasons.append(
            f"not commercial-cleared (commercial_ok={meta.commercial_ok}): "
            "excluded from default production path"
        )

    # Stage 5: hardware feasibility.
    if not meta.fits_vram_ceiling():
        reasons.append(
            f"VRAM requirement {meta.vram_requirement_mb} MB exceeds ceiling "
            f"{vram_ceiling_mb} MB"
        )

    # CAP-GEO-07: metric depth needs scale anchor unless the provider itself outputs metric.
    if meta.output_unit_convention == "relative" and meta.scale_anchor_required:
        reasons.append(
            "relative output unit: metric depth requires a measured scale anchor "
            "(CAP-GEO-07; scale not established from photos alone)"
        )

    return {
        "admitted": len(reasons) == 0,
        "reasons": reasons,
        "metadata": meta.admission_summary(),
    }


def provider_unit_conventions() -> Dict[str, str]:
    """model_id -> output unit convention ("relative" | "metric" | "unknown")."""
    return {mid: p.output_unit_convention for mid, p in DEPTH_PROVIDERS.items()}


def providers_needing_scale_anchor() -> List[str]:
    """Model ids whose output is relative and require a measured baseline for metres."""
    return [
        mid for mid, p in DEPTH_PROVIDERS.items()
        if p.output_unit_convention == "relative" and p.scale_anchor_required
    ]


def providers_over_vram_ceiling() -> List[str]:
    """Model ids whose documented VRAM requirement exceeds the 5.2 GB ceiling."""
    return [
        mid for mid, p in DEPTH_PROVIDERS.items()
        if p.vram_requirement_mb is not None and p.vram_requirement_mb > VRAM_CEILING_MB
    ]


def providers_with_unknown_vram() -> List[str]:
    """Model ids with no documented VRAM requirement (needs GPU verification)."""
    return [
        mid for mid, p in DEPTH_PROVIDERS.items()
        if p.vram_requirement_mb is None
    ]


__all__ = [
    "ProviderMetadata",
    "DEPTH_PROVIDERS",
    "VRAM_CEILING_MB",
    "get_provider_metadata",
    "list_providers",
    "check_provider_admission",
    "provider_unit_conventions",
    "providers_needing_scale_anchor",
    "providers_over_vram_ceiling",
    "providers_with_unknown_vram",
]
