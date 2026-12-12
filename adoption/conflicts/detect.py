"""Conflict detection over (ancestor | None, HEAD, candidate) using the Phase 4 candidate -> base matches.

``ancestor_mode`` is recorded on the report: ``merge_base`` when a common ancestor world was supplied (see
``resolve_ancestor``; ``VersionDag.merge_base`` finds it when both versions descend from one) and ``none`` for a
candidate from a different world. Without an ancestor, absence in the candidate is NOT a deletion (a reconstruction
covers only part of a world), so removals are only proposed in ``merge_base`` mode.

Conflict kinds (all keyed by ``entity_id``, the HEAD id for a paired entity, the candidate id otherwise):
``both_modified``, ``edit_vs_reconstruction`` (ours is a user edit, Rule 18), ``type_changed`` (type is part of the
conflict), ``delete_vs_modify`` (``side`` ``theirs_deleted`` or ``ours_deleted``), ``add_add_ambiguous`` (Phase 4
could not pair the candidate: ambiguous or contended), and ``removal_proposed`` (theirs deleted an entity ours left
unmodified; never automatic, so it is surfaced instead of applied).

Auto changes (no conflict) are returned as ``MergeOp`` with ``origin="auto"``: ``add`` for a new candidate entity and
``replace`` for a clean theirs-only change. A spatially matched pair has different ids; its ``replace`` targets the
HEAD id, so applying it never creates a second entity (see ``adoption.conflicts``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from adoption.proposals.changeset import compute_changeset, is_user_edit

from .three_way import FieldConflict, MergeOp, dumps, entities_equal, three_way_entity

_SEVERITY = {
    "edit_vs_reconstruction": "high",
    "delete_vs_modify": "high",
    "type_changed": "high",
    "both_modified": "medium",
    "add_add_ambiguous": "medium",
    "removal_proposed": "low",
}


@dataclass(frozen=True)
class EntityConflict:
    entity_id: str
    candidate_id: str | None
    kind: str
    severity: str
    side: str = ""
    fields: tuple[FieldConflict, ...] = ()
    #: non-conflicting fields taken from theirs together with a resolution that accepts the reconstruction
    clean_take: tuple[str, ...] = ()
    #: ours is a user edit (Rule 18)
    protected: bool = False


@dataclass(frozen=True)
class ConflictReport:
    ancestor_mode: str  # "merge_base" | "none"
    conflicts: tuple[EntityConflict, ...]
    auto: tuple[MergeOp, ...]

    def to_json(self) -> str:
        return dumps(self)


def resolve_ancestor(dag: Any, head_version: str, candidate_version: str, load_world: Callable[[str], Any]) -> Any | None:
    """The common-ancestor world, or None when the versions share no history (different worlds)."""
    base = dag.merge_base(head_version, candidate_version)
    return None if base is None else load_world(base)


def _conflict(entity_id, cid, kind, **kw) -> EntityConflict:
    return EntityConflict(entity_id, cid, kind, _SEVERITY[kind], **kw)


def detect_conflicts(
    ancestor_world: Any | None,
    head_world: Any,
    candidate_world: Any,
    matches: Any,
    user_edited_ids: set[str] | None = None,
) -> ConflictReport:
    anc = ancestor_world.entities if ancestor_world is not None else {}
    mode = "merge_base" if ancestor_world is not None else "none"
    head, cand = head_world.entities, candidate_world.entities
    cs = compute_changeset(head_world, candidate_world, matches, user_edited_ids)
    state = {cid: s for s in ("matched", "updated", "uncertain", "new", "conflicting") for cid in getattr(cs, s)}
    by_cand = {m.candidate_id: m for m in matches}
    conflicts: list[EntityConflict] = []
    auto: list[MergeOp] = []

    for cid in sorted(cand):
        m, theirs = by_cand[cid], cand[cid]
        bid = m.base_id
        if bid is None:
            if mode == "merge_base" and cid in anc and cid not in head:
                # ours deleted it: only a theirs modification is a conflict, an untouched theirs leaves the deletion
                if not entities_equal(anc[cid], theirs):
                    conflicts.append(_conflict(cid, cid, "delete_vs_modify", side="ours_deleted"))
            elif m.ambiguous or m.contended:
                conflicts.append(_conflict(cid, cid, "add_add_ambiguous"))
            else:
                auto.append(MergeOp("add", cid, cid))
            continue
        ours = head[bid]
        protected = is_user_edit(ours, user_edited_ids)
        a = anc.get(bid)
        trust = a is None and not protected and state[cid] in ("matched", "updated")
        r = three_way_entity(a, ours, theirs, trust_theirs=trust, protect_ours=protected)
        if r.conflicts:
            kind = (
                "edit_vs_reconstruction"
                if protected
                else "type_changed" if any(c.field == "type" for c in r.conflicts) else "both_modified"
            )
            conflicts.append(_conflict(bid, cid, kind, fields=r.conflicts, clean_take=r.take, protected=protected))
        elif r.take:
            auto.append(MergeOp("replace", bid, cid, r.take))

    if mode == "merge_base":
        theirs_has = set(cand) | {m.base_id for m in matches if m.base_id is not None}
        for aid in sorted(anc):
            if aid in theirs_has or aid not in head:
                continue
            ours = head[aid]
            protected = is_user_edit(ours, user_edited_ids)
            if protected or not entities_equal(anc[aid], ours):
                conflicts.append(_conflict(aid, None, "delete_vs_modify", side="theirs_deleted", protected=protected))
            else:
                conflicts.append(_conflict(aid, None, "removal_proposed", side="theirs_deleted"))

    ids = [c.entity_id for c in conflicts]
    if len(set(ids)) != len(ids):
        raise ValueError("two conflicts share an entity id; inputs violate the one-to-one matching contract")
    return ConflictReport(
        mode,
        tuple(sorted(conflicts, key=lambda c: (c.entity_id, c.kind))),
        tuple(sorted(auto, key=lambda o: (o.target_id, o.kind))),
    )
