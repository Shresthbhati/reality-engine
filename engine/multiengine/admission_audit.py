"""Registry admission audit: classifies each engine by its honest implementation state.

Reads master_registry.py statuses and cross-references B1's provider admission metadata
(depth_providers.py, provider_admission.py). Produces a JSON-serialisable report.

States:
  implemented  - an adapter exists (integration is "adapter" or "wired")
  executable   - registry status is at least "loads" (probe can initialize)
  integrated   - wired into the pipeline (integration == "wired")
  validated    - has benchmark evidence (benchmarks non-empty)

A registry entry or a passing import is never counted as a working engine.
"""

from __future__ import annotations

from engine.multiengine.depth_providers import DEPTH_PROVIDERS
from engine.multiengine.master_registry import ORDER, _key, registry as _master_registry, statuses as _statuses
from engine.multiengine.registry import default_registry
from perception.detection.provider_admission import all_records_to_dict as _detection_records


def _provider_meta_for(engine_id: str) -> dict | None:
    """Match an engine id to B1 provider metadata (depth or detection/segmentation)."""
    for mid, meta in DEPTH_PROVIDERS.items():
        if mid == engine_id or engine_id.lower() in mid.lower() or mid.lower() in engine_id.lower():
            return {"source": "depth_providers", **meta.admission_summary()}
    for rec in _detection_records():
        if rec["id"] == engine_id:
            return {"source": "provider_admission", **rec}
    return None


def admission_report() -> dict:
    """Build the full admission audit report.

    Returns a JSON-serialisable dict classifying every registered engine by its
    implemented / executable / integrated / validated state, cross-referenced with
    B1's provider admission metadata.
    """
    reg = default_registry()
    specs = reg.all()
    master = _statuses()
    records = _master_registry()

    engines: list[dict] = []
    for spec in specs:
        key = _key(spec.name)
        status = master.get(key, "listed")
        status_rank = ORDER.index(status) if status in ORDER else 0

        implemented = spec.integration != "registry-only"
        executable = status_rank >= ORDER.index("loads")
        integrated = spec.integration == "wired"
        validated = bool(spec.benchmarks)

        master_record = None
        for group in records:
            for eng in group["engines"]:
                if eng["name"] == spec.name:
                    master_record = eng
                    break
            if master_record:
                break

        provider = _provider_meta_for(spec.engine_id)
        provider_admitted = None
        provider_reasons = None
        if provider is not None:
            if "admitted" in provider:
                provider_admitted = provider["admitted"]
            else:
                from engine.multiengine.depth_providers import check_provider_admission
                result = check_provider_admission(spec.engine_id)
                provider_admitted = result.get("admitted")
                provider_reasons = result.get("reasons")

        engines.append({
            "engine_id": spec.engine_id,
            "name": spec.name,
            "version": spec.version,
            "status": status,
            "implemented": implemented,
            "executable": executable,
            "integrated": integrated,
            "validated": validated,
            "licence": spec.licence,
            "commercial_ok": spec.commercial_ok,
            "integration": spec.integration,
            "benchmarks": list(spec.benchmarks),
            "tests": list(spec.tests),
            "master_licence": master_record["licence"] if master_record else None,
            "provider": provider,
            "provider_admitted": provider_admitted,
            "provider_reasons": provider_reasons,
        })

    return {
        "generated_by": "engine.multiengine.admission_audit",
        "total_engines": len(engines),
        "engines": engines,
        "summary": {
            "implemented": sum(1 for e in engines if e["implemented"]),
            "executable": sum(1 for e in engines if e["executable"]),
            "integrated": sum(1 for e in engines if e["integrated"]),
            "validated": sum(1 for e in engines if e["validated"]),
        },
    }


__all__ = ["admission_report"]
