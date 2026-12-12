"""Evidence ids an entity descends from, with the provenance route's honesty rule: never a guessed session.

``trace_level`` uses the provenance route's own vocabulary ("entity_evidence" > "session" > "none"; the route's
finer "observation" level needs observation rows this layer does not see). ``none`` always carries a reason. Only the
indexes handed in are consulted: nothing is resolved by id on its own, so a caller that passes only its own
tenant's session index cannot leak another tenant's evidence.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from .lineage import GENERATED, EntityLineage, LineageGap
from .records import ProvenanceError

LEVELS = ("entity_evidence", "session", "none")


@dataclass(frozen=True)
class EvidenceTrace:
    entity_id: str
    trace_level: str
    evidence_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    reason: str | None = None  # always set when trace_level == "none"
    unresolved_evidence_ids: tuple[str, ...] = ()  # recorded by the entity but absent from the index
    gaps: tuple[LineageGap, ...] = ()  # lineage damage that exists even when a trace was still found

    def __post_init__(self) -> None:
        if self.trace_level not in LEVELS:
            raise ProvenanceError(f"trace_level {self.trace_level!r} is not one of {list(LEVELS)}")
        if self.trace_level == "none" and not self.reason:
            raise ProvenanceError("trace_level 'none' must carry a reason")


def evidence_for(lineage: EntityLineage, session_evidence_index: Mapping[str, Collection[str]]) -> EvidenceTrace:
    """``session_evidence_index``: session id -> evidence (photo) ids, already limited to what the caller may see."""
    base = dict(entity_id=lineage.entity_id, gaps=lineage.gaps)
    if not lineage.present_at_head:
        return EvidenceTrace(**base, trace_level="none", evidence_ids=(), session_ids=(),
                             reason=f"entity is not present at head version {lineage.head}")
    visible = {e for ids in session_evidence_index.values() for e in ids}
    supported = tuple(i for i in lineage.supporting_evidence_ids if i in visible)
    unresolved = tuple(i for i in lineage.supporting_evidence_ids if i not in visible)
    if supported:
        return EvidenceTrace(**base, trace_level="entity_evidence", evidence_ids=tuple(sorted(supported)),
                             session_ids=(), unresolved_evidence_ids=unresolved)
    # A GENERATED entity was never built from a capture, however many sessions its version records.
    head_sessions = () if lineage.head_provenance == GENERATED else lineage.head_session_ids
    sessions = tuple(sorted({*head_sessions, *lineage.adoption_session_ids}))
    evidence = tuple(sorted({e for s in sessions for e in session_evidence_index.get(s, ())}))
    if evidence:
        return EvidenceTrace(**base, trace_level="session", evidence_ids=evidence, session_ids=sessions,
                             unresolved_evidence_ids=unresolved)
    if sessions:
        reason = f"session(s) {list(sessions)} have no evidence in the supplied index"
    elif lineage.head_provenance == GENERATED:
        reason = "generated entity: never built from a capture session"
    else:
        reason = f"head version {lineage.head} records no source sessions and the entity carries no adoption record"
        if lineage.origin_session_ids:
            reason += f"; its origin version recorded session(s) {list(lineage.origin_session_ids)} (trace lost, not repaired)"
    if lineage.gaps:
        reason += "; lineage gaps: " + ", ".join(sorted({g.kind for g in lineage.gaps}))
    return EvidenceTrace(**base, trace_level="none", evidence_ids=(), session_ids=sessions, reason=reason,
                         unresolved_evidence_ids=unresolved)
