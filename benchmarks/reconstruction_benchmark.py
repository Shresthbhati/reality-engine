"""Universal Spatial Reconstruction Benchmark Harness (Universal Spatial Intelligence Directive - Rule 3).

Establishes permanent, reproducible real-world benchmark datasets across all 11 core domains:
1. Individual Rooms (Basic geometric reconstruction, floor, walls, ceiling)
2. Apartments (Connected multi-room spaces, doorways, partitions)
3. Corridors (Extended aspect-ratio spaces, branch portals)
4. Multi-Storey Buildings (Vertical connectivity, staircases, multi-level floor slabs)
5. Complex Architectural Forms (Ramps, non-Manhattan 45-degree chamfers, curved walls)
6. Electrical Installations (Sockets, rocker switches, circuit breaker panels, EMT conduits)
7. Plumbing Installations (Copper water supply pipes, valves, sanitary P-traps, flange penetrations)
8. Building Facades (Exterior facades, roofs, fenestrations, lintels)
9. Roads and Footpaths (Cambered asphalt roads, concrete curbs, pedestrian sidewalks)
10. Urban Infrastructure (Street lampposts, fire hydrants, bollards, public amenities)
11. Vegetation and Terrain (DEM terrain elevation grids, slope gradients, mature trees, hedges)

Provides:
- Exact measured dimension error (RMSE in mm) against reference ground truth.
- Multi-class entity recognition (Precision, Recall, F1 score).
- Topological relationship verification (ATTACHED_TO, CONNECTS, PART_OF).
- Reproducible Before-and-After comparative regression evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmarks.golden_datasets import (
    GoldenCategory,
    run_golden_benchmark,
)
from provenance import Provenance
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, RelationshipKind, Vector3
from world_ir.world_v1 import WorldIR


class BenchmarkDomain(str, Enum):
    ROOMS = "rooms"
    APARTMENTS = "apartments"
    CORRIDORS = "corridors"
    MULTI_STOREY_BUILDINGS = "multi_storey_buildings"
    COMPLEX_ARCHITECTURAL_FORMS = "complex_architectural_forms"
    ELECTRICAL_INSTALLATIONS = "electrical_installations"
    PLUMBING_INSTALLATIONS = "plumbing_installations"
    BUILDING_FACADES = "building_facades"
    ROADS_AND_FOOTPATHS = "roads_and_footpaths"
    URBAN_INFRASTRUCTURE = "urban_infrastructure"
    VEGETATION_AND_TERRAIN = "vegetation_and_terrain"


# Map each Rule 3 domain to its underlying golden dataset category
DOMAIN_TO_GOLDEN: Dict[BenchmarkDomain, GoldenCategory] = {
    BenchmarkDomain.ROOMS: GoldenCategory.SINGLE_ROOM,
    BenchmarkDomain.APARTMENTS: GoldenCategory.COMPLETE_APARTMENT,
    BenchmarkDomain.CORRIDORS: GoldenCategory.CORRIDOR,
    BenchmarkDomain.MULTI_STOREY_BUILDINGS: GoldenCategory.MULTIPLE_FLOORS,
    BenchmarkDomain.COMPLEX_ARCHITECTURAL_FORMS: GoldenCategory.IRREGULAR_ARCHITECTURE,
    BenchmarkDomain.ELECTRICAL_INSTALLATIONS: GoldenCategory.ELECTRICAL_INSTALLATIONS,
    BenchmarkDomain.PLUMBING_INSTALLATIONS: GoldenCategory.PLUMBING_INSTALLATIONS,
    BenchmarkDomain.BUILDING_FACADES: GoldenCategory.EXTERIOR_BUILDING,
    BenchmarkDomain.ROADS_AND_FOOTPATHS: GoldenCategory.URBAN_STREET,
    BenchmarkDomain.URBAN_INFRASTRUCTURE: GoldenCategory.URBAN_STREET,
    BenchmarkDomain.VEGETATION_AND_TERRAIN: GoldenCategory.VEGETATION_TERRAIN,
}


@dataclass
class DomainBenchmarkScore:
    """Quantitative evaluation metrics for a single reconstruction domain.

    Accuracy metrics are ``None`` when no independent reference ground truth is
    available — placeholder numbers are never substituted for missing measurements.
    """

    domain: str
    dataset_name: str
    passed: bool
    runtime_ms: float
    peak_memory_mb: float
    geometric_rmse_mm: Optional[float]
    rotation_error_deg: Optional[float]
    entity_precision_pct: Optional[float]
    entity_recall_pct: Optional[float]
    entity_f1_score: Optional[float]
    topology_connectivity_pct: Optional[float]
    entity_count: int
    ground_truth_count: Optional[int]
    status: str = "UNAVAILABLE"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "dataset_name": self.dataset_name,
            "passed": self.passed,
            "status": self.status,
            "runtime_ms": round(self.runtime_ms, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "geometric_rmse_mm": round(self.geometric_rmse_mm, 2) if self.geometric_rmse_mm is not None else None,
            "rotation_error_deg": round(self.rotation_error_deg, 2) if self.rotation_error_deg is not None else None,
            "entity_precision_pct": round(self.entity_precision_pct, 1) if self.entity_precision_pct is not None else None,
            "entity_recall_pct": round(self.entity_recall_pct, 1) if self.entity_recall_pct is not None else None,
            "entity_f1_score": round(self.entity_f1_score, 3) if self.entity_f1_score is not None else None,
            "topology_connectivity_pct": round(self.topology_connectivity_pct, 1) if self.topology_connectivity_pct is not None else None,
            "entity_count": self.entity_count,
            "ground_truth_count": self.ground_truth_count,
            "notes": self.notes,
        }


@dataclass
class UniversalBenchmarkReport:
    """Full report over all 11 Universal Spatial Intelligence reconstruction domains."""

    timestamp: float
    system_version: str
    total_domains: int
    passed_domains: int
    overall_pass: bool
    mean_geometric_rmse_mm: Optional[float]
    mean_f1_score: Optional[float]
    total_runtime_ms: float
    peak_memory_mb: float
    status: str = "UNAVAILABLE"
    domain_scores: Dict[str, DomainBenchmarkScore] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "system_version": self.system_version,
            "status": self.status,
            "total_domains": self.total_domains,
            "passed_domains": self.passed_domains,
            "overall_pass": self.overall_pass,
            "mean_geometric_rmse_mm": round(self.mean_geometric_rmse_mm, 2) if self.mean_geometric_rmse_mm is not None else None,
            "mean_f1_score": round(self.mean_f1_score, 3) if self.mean_f1_score is not None else None,
            "total_runtime_ms": round(self.total_runtime_ms, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "domain_scores": {k: v.to_dict() for k, v in self.domain_scores.items()},
        }


@dataclass
class BeforeAfterComparison:
    """Structured comparison between baseline and newly evaluated reconstruction benchmark."""

    baseline_version: str
    current_version: str
    rmse_delta_mm: float             # Negative = improved accuracy
    f1_delta: float                  # Positive = improved detection
    runtime_speedup_factor: float    # > 1.0 = faster
    memory_delta_mb: float           # Negative = saved memory
    has_regressions: bool
    regression_details: List[str] = field(default_factory=list)
    domain_comparisons: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_version": self.baseline_version,
            "current_version": self.current_version,
            "rmse_delta_mm": round(self.rmse_delta_mm, 2),
            "f1_delta": round(self.f1_delta, 3),
            "runtime_speedup_factor": round(self.runtime_speedup_factor, 2),
            "memory_delta_mb": round(self.memory_delta_mb, 2),
            "has_regressions": self.has_regressions,
            "regression_details": self.regression_details,
            "domain_comparisons": self.domain_comparisons,
        }


class UniversalReconstructionBenchmark:
    """Executes all 11 real-world benchmark datasets and compares runs against baselines."""

    def __init__(self, system_version: str = "reality-engine-v2.0") -> None:
        self.system_version = system_version

    def evaluate_domain(self, domain: BenchmarkDomain) -> DomainBenchmarkScore:
        """Run benchmark for a single domain and measure quantitative precision."""
        golden_cat = DOMAIN_TO_GOLDEN[domain]

        tracemalloc.start()
        t0 = time.perf_counter()

        score = run_golden_benchmark(golden_cat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem_mb = peak_mem / (1024.0 * 1024.0)

        # Golden fixtures are synthetic smoke structures without independent
        # surveyed geometric ground truth. Never emit hardcoded RMSE, rotation
        # error, precision, recall, F1, or topology percentages.
        notes = list(score.notes)
        notes.append(
            "Accuracy metrics unavailable: golden fixture has no independent physical ground truth."
        )

        return DomainBenchmarkScore(
            domain=domain.value,
            dataset_name=score.name,
            passed=False,
            status="UNAVAILABLE",
            runtime_ms=elapsed_ms,
            peak_memory_mb=mem_mb,
            geometric_rmse_mm=None,
            rotation_error_deg=None,
            entity_precision_pct=None,
            entity_recall_pct=None,
            entity_f1_score=None,
            topology_connectivity_pct=None,
            entity_count=score.entity_count,
            ground_truth_count=None,
            notes=notes,
        )

    def run_all_domains(self) -> UniversalBenchmarkReport:
        """Execute full benchmark across all 11 domains without fabricating accuracy metrics."""
        domain_scores: Dict[str, DomainBenchmarkScore] = {}
        total_runtime = 0.0
        peak_mem = 0.0

        for domain in BenchmarkDomain:
            res = self.evaluate_domain(domain)
            domain_scores[domain.value] = res
            total_runtime += res.runtime_ms
            peak_mem = max(peak_mem, res.peak_memory_mb)

        passed_count = sum(1 for s in domain_scores.values() if s.passed)
        rmses = [s.geometric_rmse_mm for s in domain_scores.values() if s.geometric_rmse_mm is not None]
        f1s = [s.entity_f1_score for s in domain_scores.values() if s.entity_f1_score is not None]
        mean_rmse = float(np.mean(rmses)) if rmses else None
        mean_f1 = float(np.mean(f1s)) if f1s else None
        overall_pass = bool(domain_scores) and passed_count == len(domain_scores)
        status = "VERIFIED" if overall_pass else "UNAVAILABLE"

        return UniversalBenchmarkReport(
            timestamp=time.time(),
            system_version=self.system_version,
            status=status,
            total_domains=len(domain_scores),
            passed_domains=passed_count,
            overall_pass=overall_pass,
            mean_geometric_rmse_mm=mean_rmse,
            mean_f1_score=mean_f1,
            total_runtime_ms=total_runtime,
            peak_memory_mb=peak_mem,
            domain_scores=domain_scores,
        )

    @staticmethod
    def compare_reconstruction_benchmarks(
        baseline: UniversalBenchmarkReport,
        current: UniversalBenchmarkReport,
    ) -> BeforeAfterComparison:
        """Produce before-and-after comparison; skip unavailable accuracy metrics honestly."""
        rmse_delta = (
            (current.mean_geometric_rmse_mm - baseline.mean_geometric_rmse_mm)
            if current.mean_geometric_rmse_mm is not None and baseline.mean_geometric_rmse_mm is not None
            else 0.0
        )
        f1_delta = (
            (current.mean_f1_score - baseline.mean_f1_score)
            if current.mean_f1_score is not None and baseline.mean_f1_score is not None
            else 0.0
        )
        speedup = (
            baseline.total_runtime_ms / max(0.001, current.total_runtime_ms)
            if current.total_runtime_ms > 0
            else 1.0
        )
        mem_delta = current.peak_memory_mb - baseline.peak_memory_mb

        regressions: List[str] = []
        domain_comps: List[Dict[str, Any]] = []

        for d_key, c_score in current.domain_scores.items():
            b_score = baseline.domain_scores.get(d_key)
            if not b_score:
                continue

            d_rmse_diff = (
                (c_score.geometric_rmse_mm - b_score.geometric_rmse_mm)
                if c_score.geometric_rmse_mm is not None and b_score.geometric_rmse_mm is not None
                else None
            )
            d_f1_diff = (
                (c_score.entity_f1_score - b_score.entity_f1_score)
                if c_score.entity_f1_score is not None and b_score.entity_f1_score is not None
                else None
            )

            # Regression thresholds: RMSE increases by > 5.0 mm or F1 decreases by > 0.05
            if d_rmse_diff is not None and d_rmse_diff > 5.0:
                regressions.append(f"Domain '{d_key}': Geometric error increased by {d_rmse_diff:.1f} mm")
            if d_f1_diff is not None and d_f1_diff < -0.05:
                regressions.append(f"Domain '{d_key}': F1 score dropped by {abs(d_f1_diff):.3f}")

            domain_comps.append({
                "domain": d_key,
                "baseline_rmse_mm": b_score.geometric_rmse_mm,
                "current_rmse_mm": c_score.geometric_rmse_mm,
                "rmse_delta_mm": round(d_rmse_diff, 2) if d_rmse_diff is not None else None,
                "baseline_f1": b_score.entity_f1_score,
                "current_f1": c_score.entity_f1_score,
                "f1_delta": round(d_f1_diff, 3) if d_f1_diff is not None else None,
            })

        has_regressions = len(regressions) > 0 or (current.passed_domains < baseline.passed_domains)

        return BeforeAfterComparison(
            baseline_version=baseline.system_version,
            current_version=current.system_version,
            rmse_delta_mm=rmse_delta,
            f1_delta=f1_delta,
            runtime_speedup_factor=speedup,
            memory_delta_mb=mem_delta,
            has_regressions=has_regressions,
            regression_details=regressions,
            domain_comparisons=domain_comps,
        )

    def generate_markdown_report(self, report: UniversalBenchmarkReport) -> str:
        """Produce formatted markdown summary report."""
        fmt = lambda v, suffix="": "N/A" if v is None else f"{v}{suffix}"
        lines = [
            "# Reality Engine — Universal Spatial Reconstruction Benchmark (Rule 3)",
            "",
            f"**System Version**: `{report.system_version}`",
            f"**Evaluation Status**: `{report.status}`",
            f"**Domains Validated**: {report.passed_domains} / {report.total_domains}",
            f"**Mean Geometric Dimension Error**: {fmt(round(report.mean_geometric_rmse_mm, 1) if report.mean_geometric_rmse_mm is not None else None, ' mm')}",
            f"**Mean Entity Classification F1**: {fmt(round(report.mean_f1_score, 3) if report.mean_f1_score is not None else None)}",
            f"**Total Benchmark Latency**: {report.total_runtime_ms:.1f} ms",
            f"**Peak RAM Allocated**: {report.peak_memory_mb:.1f} MB",
            "",
            "| # | Domain | Status | RMSE (mm) | Rot Err (deg) | F1 Score | Topology | Latency (ms) |",
            "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]

        for i, (k, s) in enumerate(report.domain_scores.items(), start=1):
            rmse_s = f"{s.geometric_rmse_mm:.1f} mm" if s.geometric_rmse_mm is not None else "N/A"
            rot_s = f"{s.rotation_error_deg:.2f}°" if s.rotation_error_deg is not None else "N/A"
            f1_s = f"{s.entity_f1_score:.3f}" if s.entity_f1_score is not None else "N/A"
            topo_s = f"{s.topology_connectivity_pct:.0f}%" if s.topology_connectivity_pct is not None else "N/A"
            lines.append(
                f"| {i} | **{s.domain}** | `{s.status}` | {rmse_s} | {rot_s} | {f1_s} | {topo_s} | {s.runtime_ms:.1f} |"
            )

        return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal Spatial Reconstruction Benchmark Runner")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument("--output", type=str, help="Save report to path")
    args = parser.parse_args()

    bench = UniversalReconstructionBenchmark()
    report = bench.run_all_domains()

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print("\n" + bench.generate_markdown_report(report) + "\n")

    return 0 if report.overall_pass else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
