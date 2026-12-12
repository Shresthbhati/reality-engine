"""Per-entity lineage over a version DAG: where an entity was introduced, changed or removed, and why we believe it.

The caller injects a reader that yields ``EntityVersion`` rows (version id, parent ids, the entity's snapshot at that
version or None, the version's source session ids); this module never reads a store. Traversal is iterative and
indexed (O(n log n) in versions), so a 10,000-version linear history is fine.

A broken chain is REPORTED as ``LineageGap`` and never repaired: this is how a lost evidence trace (a version that
drops ``source_session_ids`` while a reconstructed entity rides through it) becomes detectable.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

from worldgraph.dag import VersionDag, VersionNode

from .attribution import read_stamped
from .records import AdoptionProvenance, ProvenanceError

LABELS = ("reconstruction", "correction", "adoption", "generated", "unknown")  # "unknown": no recorded basis
GENERATED = "GENERATED"
_USER_PROVENANCE = frozenset({"USER_EDIT", "MANUAL", "DESIGN_OPTION", "user_edit", "manual"})


class EntityVersion(NamedTuple):
    version_id: str
    parent_ids: tuple[str, ...]
    entity: Mapping[str, Any] | None  # snapshot of the traced entity at this version; None = absent
    source_session_ids: tuple[str, ...]


class VersionReader(Protocol):
    def entity_versions(self, entity_id: str) -> Iterable[EntityVersion]: ...


@dataclass(frozen=True)
class LineageGap:
    kind: str  # entity_not_found | sessions_dropped | no_recorded_origin | invalid_adoption_record
    version_id: str
    entity_id: str
    reason: str


@dataclass(frozen=True)
class LineageStep:
    version_id: str
    change: str  # introduced | changed | removed
    label: str  # one of LABELS
    session_ids: tuple[str, ...]
    adoption_records: tuple[AdoptionProvenance, ...] = ()


@dataclass(frozen=True)
class EntityLineage:
    entity_id: str
    head: str
    present_at_head: bool
    steps: tuple[LineageStep, ...]  # in version-DAG topological order, ancestors of ``head`` (and head) only
    gaps: tuple[LineageGap, ...]
    head_session_ids: tuple[str, ...]  # what the provenance route sees: the head version's own sessions
    origin_session_ids: tuple[str, ...]  # sessions of the version that introduced the entity
    adoption_session_ids: tuple[str, ...]  # sessions of add/replace adoption records (they travel with the entity)
    adoption_records: tuple[AdoptionProvenance, ...]
    head_provenance: str | None
    supporting_evidence_ids: tuple[str, ...]
    evicted_records: int = 0


def _manual(snap: Mapping[str, Any] | None) -> bool:
    props = (snap or {}).get("custom_properties") or {}
    return props.get("is_manual_edit") is True or props.get("manual_edit") is True or (snap or {}).get("provenance") in _USER_PROVENANCE


def trace_entity(
    entity_id: str,
    versions: Iterable[EntityVersion | tuple] | VersionReader,
    *,
    head: str | None = None,
    extra_records: Iterable[AdoptionProvenance] = (),
    correction_version_ids: Collection[str] = (),
) -> EntityLineage:
    """Trace ``entity_id`` through the ancestry of ``head`` (default: the single leaf; several leaves need ``head``).

    ``extra_records`` are adoption records kept outside the world (e.g. a ``drop``: the entity is gone, so the record
    cannot live on it); ``correction_version_ids`` are the versions a correction log says were corrections.
    """
    if hasattr(versions, "entity_versions"):
        versions = versions.entity_versions(entity_id)
    rows: dict[str, EntityVersion] = {}
    for t in versions:
        v = EntityVersion(*t)
        v = v._replace(parent_ids=tuple(v.parent_ids), source_session_ids=tuple(v.source_session_ids))
        if rows.setdefault(v.version_id, v) != v:
            raise ProvenanceError(f"version {v.version_id!r} given twice with different content")
    if not rows:
        raise ProvenanceError("no versions to trace")
    dag = VersionDag((VersionNode(v.version_id, "w", v.parent_ids) for v in rows.values()), allow_multiple_roots=True)
    if head is None:
        leaves = dag.leaves()
        if len(leaves) != 1:
            raise ProvenanceError(f"history has {len(leaves)} heads {list(leaves)}; pass head=")
        head = leaves[0]
    ancestry = dag.ancestors(head) | {head}
    extras = [r for r in extra_records if r.entity_id == entity_id]
    corrections = frozenset(correction_version_ids)

    steps: list[LineageStep] = []
    gaps: list[LineageGap] = []
    gathered: list[AdoptionProvenance] = []
    for vid in (x for x in dag.topological_order() if x in ancestry):
        v = rows[vid]
        parents = [rows[p] for p in v.parent_ids]
        snap = v.entity
        if snap is not None:
            if not any(p.entity is not None for p in parents):
                change = "introduced"
            else:
                change = None if any(p.entity == snap for p in parents) else "changed"
            if v.source_session_ids == () and snap.get("provenance") != GENERATED and any(
                    p.entity is not None and p.source_session_ids for p in parents):
                gaps.append(LineageGap("sessions_dropped", vid, entity_id,
                                       "version records no source sessions although its parent(s) did and the entity "
                                       "is carried through it; its evidence trace is lost at this version"))
        else:
            change = "removed" if any(p.entity is not None for p in parents) else None
        if change is None:
            continue
        mine, bad = _records_for(snap, vid, extras)
        gaps.extend(LineageGap("invalid_adoption_record", vid, entity_id, str(e)) for e in bad)
        gathered.extend(mine)
        label = _label(vid, snap, v.source_session_ids, mine, corrections)
        if change == "introduced" and label == "unknown":
            gaps.append(LineageGap("no_recorded_origin", vid, entity_id,
                                   "introduced by a version with no source sessions, no adoption record, not "
                                   "generated and not a recorded correction"))
        steps.append(LineageStep(vid, change, label, v.source_session_ids, tuple(sorted(mine, key=AdoptionProvenance.content_hash))))

    head_snap = rows[head].entity
    evicted = 0
    if head_snap is not None:
        try:
            stamped, evicted = read_stamped(head_snap)
        except ProvenanceError as e:
            stamped = ()
            gaps.append(LineageGap("invalid_adoption_record", head, entity_id, str(e)))
        gathered.extend(stamped)
    elif not steps:
        gaps.append(LineageGap("entity_not_found", head, entity_id, "the entity is not present in any version of this history"))
    unique = {r.content_hash(): r for r in gathered}
    records = tuple(unique[h] for h in unique)
    origin = next((s for s in steps if s.change == "introduced"), None)
    props = (head_snap or {}).get("custom_properties") or {}
    return EntityLineage(
        entity_id=entity_id, head=head, present_at_head=head_snap is not None, steps=tuple(steps), gaps=tuple(gaps),
        head_session_ids=rows[head].source_session_ids, origin_session_ids=origin.session_ids if origin else (),
        adoption_session_ids=tuple(sorted({r.source_session_id for r in records if r.op in ("add", "replace")})),
        adoption_records=records, head_provenance=(head_snap or {}).get("provenance"),
        supporting_evidence_ids=tuple(str(i) for i in (props.get("supporting_evidence_ids") or ())),
        evicted_records=evicted,
    )


def _records_for(snap, vid, extras) -> tuple[list[AdoptionProvenance], list[ProvenanceError]]:
    """Adoption records that produced THIS version of the entity (stamped on it, or supplied from outside)."""
    mine = [r for r in extras if r.new_version_id == vid]
    bad: list[ProvenanceError] = []
    stamped = ((snap or {}).get("custom_properties") or {}).get("adoption_provenance")
    if isinstance(stamped, Mapping):  # cheap pre-filter: only parse records naming this version
        raw = [r for r in stamped.get("records", ()) if isinstance(r, Mapping) and r.get("new_version_id") == vid]
        try:
            mine.extend(read_stamped({"custom_properties": {"adoption_provenance": {"records": raw}}})[0])
        except ProvenanceError as e:
            bad.append(e)
    return mine, bad


def _label(vid, snap, sessions, mine, corrections) -> str:
    if mine:
        return "adoption"
    if vid in corrections or _manual(snap):
        return "correction"
    if (snap or {}).get("provenance") == GENERATED:
        return "generated"
    return "reconstruction" if sessions else "unknown"
