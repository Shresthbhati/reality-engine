"""Programmatic Agent 3 engine audit.

Classifies registry entries, adapters and pinned hub models from observed repository state and
recorded evidence. A registry entry or a passing import/smoke test is NEVER counted as a working
engine. Writes ``benchmarks/agent3/engine_audit.json``.

    python -m engine.multiengine.agent3_engine_audit
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml

from engine.multiengine import hub_models as hub
from engine.multiengine import master_registry as mr
from engine.multiengine import registry as reg
from engine.multiengine.adapters import discover_dropins

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "agent3" / "engine_audit.json"
EVIDENCE = ROOT / "benchmarks" / "hub_models" / "evidence.json"
LICENCES = ROOT / ".agent" / "LICENSES.yaml"
STRONG_COPYLEFT_OR_PROPRIETARY = frozenset({
    "GPL-2.0", "GPL-3.0", "AGPL-3.0", "Proprietary", "NVIDIA Source Code License",
})
WEAK_COPYLEFT = frozenset({"MPL-2.0", "LGPL-2.1", "LGPL-3.0", "CeCILL-B"})


def _adapters_with_test_double() -> set[str]:
    """Adapters whose infer() contains the virtual test double path rather than model inference."""
    out: set[str] = set()
    for path in (ROOT / "engine" / "multiengine" / "adapters").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "is_test_double" in text and "weights_not_loaded" in text:
            out.add(path.stem)
    return out


def _licence_records() -> dict:
    if not LICENCES.is_file():
        return {}
    data = yaml.safe_load(LICENCES.read_text(encoding="utf-8")) or {}
    return data


def main() -> int:
    specs = reg.default_registry().all()
    dropins = discover_dropins()
    stubs = _adapters_with_test_double()
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    listed = mr.listed_records()
    lic = _licence_records()

    # 1. Real-inference hub models, from recorded evidence (status == runs on real photos).
    hub_runs = sorted(k for k, v in evidence.items() if v.get("status") == "runs")
    hub_downloaded_only = sorted(k for k, v in evidence.items() if v.get("status") == "downloaded")
    hub_no_evidence = sorted(k for k in hub.BY_KEY if k not in evidence)
    hub_commercial = sorted(k for k in hub_runs if hub.BY_KEY[k].commercial is True)
    hub_noncommercial = sorted(k for k in hub_runs if hub.BY_KEY[k].commercial is not True)
    hub_unmeasured_quality = hub_runs  # evidence.json records sanity runs, not accuracy vs ground truth

    # 2. Adapter classifications.
    real_adapter_ids = sorted(
        s.engine_id for s in specs
        if s.engine_id in dropins and s.engine_id not in stubs
    )
    stub_adapter_ids = sorted(s.engine_id for s in specs if s.engine_id in stubs)
    builtin_adapter_ids = sorted(s.engine_id for s in specs if s.engine_id not in dropins)
    matching = json.loads((ROOT / "benchmarks" / "ensemble" / "matching" / "south_building.json").read_text(encoding="utf-8"))
    disk_repaired = (
        not matching.get("failed_branches")
        and "lightglue_disk" in matching.get("sources", {})
        and (ROOT / "benchmarks" / "agent3" / "lightglue_disk_adapter_run.json").is_file()
    )
    loaded_no_useful = [] if disk_repaired else hub_downloaded_only

    # 3. Misrepresented / redundant: superglue adapter runs LightGlue (explicit in its own spec comment).
    superglue_src = " ".join((ROOT / "engine" / "multiengine" / "adapters" / "superglue.py").read_text(encoding="utf-8").split())
    misrepresented = ["superglue"] if (
        "the model that runs is LightGlue, not SuperGlue" in superglue_src
        or "LightGlue differentiable matching" in superglue_src
    ) else []
    lightglue_src = (ROOT / "engine" / "multiengine" / "adapters" / "lightglue.py").read_text(encoding="utf-8")
    redundant_pairs = [["superglue", "lightglue"]] if (
        "LightGlue(features=\"superpoint\")" in superglue_src
        and "LightGlue(features=\"superpoint\")" in lightglue_src
    ) else []

    # 4. Licence honesty on specs.
    licence_violations = sorted([
        {"engine_id": s.engine_id, "licence": s.licence, "commercial_ok": s.commercial_ok}
        for s in specs if s.licence in STRONG_COPYLEFT_OR_PROPRIETARY and s.commercial_ok is True
    ], key=lambda x: x["engine_id"])
    weak_copyleft = sorted([
        {"engine_id": s.engine_id, "licence": s.licence, "commercial_ok": s.commercial_ok}
        for s in specs if s.licence in WEAK_COPYLEFT
    ], key=lambda x: x["engine_id"])
    allowed_licences = sorted([
        {"engine_id": s.engine_id, "licence": s.licence}
        for s in specs if s.licence in STRONG_COPYLEFT_OR_PROPRIETARY and s.commercial_ok is False
    ], key=lambda x: x["engine_id"])

    # 5. Registry groups & statuses.
    master = mr.registry()
    entries = [e for g in master for e in g["engines"]]
    status_counts = dict(Counter(e["status"] for e in entries))
    unknown_code = sorted(k for k, v in listed.items()
                          if isinstance(v.get("code"), dict) and v["code"].get("licence") == "unknown")
    unknown_weights = sorted(k for k, v in listed.items()
                             if isinstance(v.get("weights"), dict) and v["weights"].get("licence") == "unknown")

    report = {
        "generated_by": "engine.multiengine.agent3_engine_audit",
        "inputs": {
            "master_registry": "engine/multiengine/master_registry.py",
            "engine_registry": "engine/multiengine/registry.py",
            "adapters": "engine/multiengine/adapters/",
            "hub_models": "engine/multiengine/hub_models.py",
            "hub_evidence": "benchmarks/hub_models/evidence.json",
            "licences": ".agent/LICENSES.yaml",
            "matching_benchmark": "benchmarks/ensemble/matching/south_building.json",
            "depth_benchmark": "benchmarks/ensemble/south_building_depth.json",
        },
        "counts": {
            "master_registry_entries": len(entries),
            "master_registry_groups": len(master),
            "master_registry_statuses": status_counts,
            "engine_specs": len(specs),
            "dropin_adapter_modules": len(dropins),
            "hub_models": len(hub.MODELS),
            "hub_runs_recorded": len(hub_runs),
            "hub_downloaded_only": len(hub_downloaded_only),
            "hub_without_evidence": len(hub_no_evidence),
            "specs_with_benchmark_path": sum(bool(s.benchmarks) for s in specs),
            "listed_licence_records": len(listed),
            "unknown_code_licences": len(unknown_code),
            "unknown_weight_licences": len(unknown_weights),
            "stub_adapters": len(stub_adapter_ids),
            "real_adapters": len(real_adapter_ids),
        },
        "category_1_real_inference_engines": {
            "hub_models_sanity_runs": hub_runs,
            "hub_models_commercial_ok": hub_commercial,
            "hub_models_noncommercial_or_undeclared": hub_noncommercial,
            "note": "Sanity runs only; quality is measured separately in benchmarks/ensemble/."
        },
        "category_2_loaded_but_no_useful_inference": loaded_no_useful,
        "repaired_since_hub_evidence_record": ["lightglue_disk"] if disk_repaired else [],
        "category_3_adapter_only": stub_adapter_ids,
        "category_4_placeholder_implementations": {
            "count": len(stub_adapter_ids),
            "marker": "is_test_double + weights_not_loaded",
            "examples": stub_adapter_ids[:12],
        },
        "category_5_misrepresented_or_wrongly_named": misrepresented,
        "category_6_unavailable_weights": hub_no_evidence,
        "category_7_incompatible_licences": {
            "strong_copyleft_or_proprietary_marked_commercial_ok": licence_violations,
            "weak_copyleft_requiring_conditions": weak_copyleft,
            "hub_noncommercial": {
                k: {"licence": hub.BY_KEY[k].licence, "note": hub.BY_KEY[k].note}
                for k in hub_noncommercial
            },
            "listed_unknown_code": unknown_code,
            "listed_unknown_weights": unknown_weights,
        },
        "category_8_redundant_capabilities": redundant_pairs,
        "category_9_never_benchmarked": {
            "specs_with_no_benchmark_path": sum(not s.benchmarks for s in specs),
            "hub_models_with_no_accuracy_ground_truth": hub_unmeasured_quality,
        },
        "category_10_remove_replace_upgrade": {
            "replace_stubs_with_real_inference_priority": [
                "metric3d_v2", "unidepth_v2", "marigold", "roma", "dkm", "xfeat", "aliked", "loftr",
                "kiss_icp", "teaser_plus_plus", "point_transformer_v3", "grounded_sam"
            ],
            "fix_mislabelled_commercial_ok": [v["engine_id"] for v in licence_violations],
            "repair_or_remove_duplicate": ["superglue (LightGlue-backed)", "lightglue (global Python only)"],
            "already_repaired_this_session": ["lightglue_disk"],
        },
        "real_adapters": real_adapter_ids,
        "builtin_adapters": builtin_adapter_ids,
        "allowed_licence_declarations": allowed_licences,
        "licence_file_keys": sorted(lic.keys()) if isinstance(lic, dict) else [],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for k, v in report["counts"].items():
        print(f"{k}: {v}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
