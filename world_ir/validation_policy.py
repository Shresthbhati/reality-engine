"""Which validation findings block which operation, and what category each finding belongs to.

`validate_world_ir` reports; this module decides. Dispositions are deliberately not collapsed into one:

  BLOCK_PERSISTENCE   the world cannot be STORED faithfully: a reference that resolves to nothing, a payload whose
                      bytes do not match the recorded hash or cannot be read, a broken id/derivation structure.
                      Storing it would silently lose or corrupt data. A world that is merely implausible, incomplete
                      or full of unknown regions is still worth persisting: it is the evidence a human corrects.
  BLOCK_COMPILATION   the compiler must not emit/accept it as a compiled world: every ERROR (the existing gate).
  BLOCK_EXPORT        must not leave the system as CAD/BIM/glTF/USD: every ERROR, because an exported file is read
                      as a claim (a door not in its wall, NaN coordinates, millimetre/metre disagreement, relative
                      scale labelled metric). An export never invents a missing dimension: it is refused instead.
  WARNING             reported with measured counts, blocks nothing (degenerate/duplicate triangles, non-manifold
                      edges, winding, disconnected pieces, orphan geometry, unproven overlaps, unknown frame names).
  INFORMATIONAL       findings that describe the evidence rather than a defect (`*_unproven`, duplicate stored payload).

New ERROR codes fail safe for compilation and export (blocked) and do not block persistence until classified here.
Categories group findings for reporting: schema, geometry, spatial, provenance, representation, frame, unit,
version, artifact, relationship, completeness.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List

from world_ir.validation import ValidationIssue, ValidationSeverity, WorldValidationReport


class Disposition(str, Enum):
    BLOCK_PERSISTENCE = "block_persistence"
    BLOCK_COMPILATION = "block_compilation"
    BLOCK_EXPORT = "block_export"
    WARNING = "warning"
    INFORMATIONAL = "informational"


PERSIST_BLOCKING_CODES = frozenset({
    "structural",                         # dangling entity/geometry/material/surface/component/branch references
    "geometry_derivation_dangling",
    "geometry_derivation_cycle",
    "geometry_payload_missing_artifact",  # data_uri resolves to nothing
    "geometry_payload_hash_mismatch",     # bytes differ from the recorded content hash
    "geometry_payload_undecodable",
    "geometry_payload_count_mismatch",    # record contradicts its own payload
    "invariant_5_id_mismatch",
    "invariant_5_duplicate_id",
    "invariant_5_dangling_reference",
})

INFORMATIONAL_CODES = frozenset({
    "spatial_rooms_overlap_unproven",
    "geometry_duplicate_payload",
})

STAGES = ("persist", "compile", "export")
_STAGE_DISPOSITION = {"persist": Disposition.BLOCK_PERSISTENCE, "compile": Disposition.BLOCK_COMPILATION,
                      "export": Disposition.BLOCK_EXPORT}

# first matching prefix wins
_CATEGORY_PREFIXES = (
    ("structural", "schema"), ("invariant_5", "schema"), ("confidence", "schema"), ("invalid_confidence", "schema"),
    ("geometry_payload_units", "unit"), ("geometry_payload_frame", "frame"), ("geometry_unknown_frame", "frame"),
    ("geometry_metric", "unit"), ("geometry_payload", "artifact"), ("geometry_derivation", "representation"),
    ("geometry_unknown_metric", "unit"), ("geometry_duplicate_payload", "artifact"), ("geometry_orphan", "representation"),
    ("geometry_", "geometry"), ("transform_", "frame"), ("measurement", "geometry"),
    ("spatial_", "spatial"), ("cross_entity_", "spatial"), ("topology_", "relationship"), ("entity_multiple_storey", "relationship"),
    ("invariant_6", "relationship"), ("invariant_7", "relationship"), ("invariant_1", "provenance"), ("invariant_2", "provenance"),
    ("invariant_3", "provenance"), ("invariant_4", "unit"), ("reconstruction_untraced", "provenance"),
    ("unknown_provenance", "provenance"), ("unknown_region", "provenance"), ("entity_duplicate", "relationship"),
)


def category_of(issue: ValidationIssue) -> str:
    for prefix, cat in _CATEGORY_PREFIXES:
        if issue.code.startswith(prefix):
            return cat
    return "completeness" if issue.code.startswith(("completeness", "coverage")) else "geometry"


def dispositions_of(issue: ValidationIssue) -> FrozenSet[Disposition]:
    """Every operation this finding blocks, or {WARNING}/{INFORMATIONAL}."""
    if issue.severity is ValidationSeverity.ERROR:
        out = {Disposition.BLOCK_COMPILATION, Disposition.BLOCK_EXPORT}
        if issue.code in PERSIST_BLOCKING_CODES:
            out.add(Disposition.BLOCK_PERSISTENCE)
        return frozenset(out)
    return frozenset({Disposition.INFORMATIONAL if issue.code in INFORMATIONAL_CODES else Disposition.WARNING})


@dataclass(frozen=True)
class PolicyDecision:
    persist_blockers: List[ValidationIssue]
    compile_blockers: List[ValidationIssue]
    export_blockers: List[ValidationIssue]
    warnings: List[ValidationIssue]
    informational: List[ValidationIssue]
    by_category: Dict[str, int]

    @property
    def may_persist(self) -> bool:
        return not self.persist_blockers

    @property
    def may_compile(self) -> bool:
        return not self.compile_blockers

    @property
    def may_export(self) -> bool:
        return not self.export_blockers

    def to_dict(self) -> dict:
        f = lambda xs: [str(i) for i in xs]  # noqa: E731
        return {"may_persist": self.may_persist, "may_compile": self.may_compile, "may_export": self.may_export,
                "persist_blockers": f(self.persist_blockers), "compile_blockers": f(self.compile_blockers),
                "export_blockers": f(self.export_blockers), "warnings": f(self.warnings),
                "informational": f(self.informational), "by_category": dict(sorted(self.by_category.items()))}


def evaluate(report: WorldValidationReport) -> PolicyDecision:
    by_cat: Dict[str, int] = {}
    buckets: Dict[Disposition, List[ValidationIssue]] = {d: [] for d in Disposition}
    for i in report.issues:
        by_cat[category_of(i)] = by_cat.get(category_of(i), 0) + 1
        for d in dispositions_of(i):
            buckets[d].append(i)
    return PolicyDecision(buckets[Disposition.BLOCK_PERSISTENCE], buckets[Disposition.BLOCK_COMPILATION],
                          buckets[Disposition.BLOCK_EXPORT], buckets[Disposition.WARNING],
                          buckets[Disposition.INFORMATIONAL], by_cat)


def blocking_issues(report: WorldValidationReport, stage: str) -> List[ValidationIssue]:
    """The issues that stop `stage` ("persist" | "compile" | "export"). Warnings never block."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    want = _STAGE_DISPOSITION[stage]
    return [i for i in report.issues if want in dispositions_of(i)]


def may_persist(report: WorldValidationReport) -> bool:
    return not blocking_issues(report, "persist")


def may_compile(report: WorldValidationReport) -> bool:
    return not blocking_issues(report, "compile")


def may_export(report: WorldValidationReport) -> bool:
    return not blocking_issues(report, "export")


class PolicyBlockedError(ValueError):
    """An operation was refused by the validation policy; `.issues` carries exactly what blocked it."""

    def __init__(self, stage: str, issues: List[ValidationIssue]):
        self.stage, self.issues = stage, issues
        super().__init__(f"{stage} blocked by {len(issues)} validation error(s): " + "; ".join(str(i) for i in issues[:5]))


def require(report: WorldValidationReport, stage: str) -> None:
    blockers = blocking_issues(report, stage)
    if blockers:
        raise PolicyBlockedError(stage, blockers)
