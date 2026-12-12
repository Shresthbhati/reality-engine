"""Five-state change set for an adoption proposal, keyed by CANDIDATE entity id.

Same states, thresholds and Rule 18 semantics as the legacy ``_compute_change_set``, with two differences:
every id in ``matched``/``updated`` is a candidate id (the legacy code listed the base id for spatial matches,
which commit then failed to find in the candidate world, silently dropping the update), and the
candidate -> base match records travel with the result so a reviewer can see what was paired with what.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from worldgraph.contracts import ChangeSet, ConflictRecord

from .entity_matching import MATCHED_M, UPDATED_M, EntityMatch

_DETAIL = {
    "user_edit_clash": "reconstruction disagrees with a manual edit (Rule 18: the edit is kept unless the user resolves it)",
    "geometric_clash": "same entity id but the geometry moved more than the update tolerance",
    "ambiguous_proximity": "nearest same-type entity is close but outside the update tolerance",
    "ambiguous_match": "two base entities are equally near; no pairing was chosen",
    "contended": "a nearer candidate already claimed the only base entity it could match",
}


def is_user_edit(entity: Any, user_edited_ids: set[str] | None = None) -> bool:
    """True when the entity is an intentional manual edit (Rule 18); same test as the legacy route."""
    if user_edited_ids and entity.id in user_edited_ids:
        return True
    cp = entity.custom_properties or {}
    if cp.get("is_manual_edit") is True or cp.get("manual_edit") is True:
        return True
    prov = getattr(entity, "provenance", None)
    if prov is not None:
        p_val = prov.value if hasattr(prov, "value") else str(prov)
        if p_val in ("USER_EDIT", "MANUAL", "DESIGN_OPTION", "user_edit", "manual"):
            return True
    return False


def is_partial(entity: Any) -> bool:
    cp = entity.custom_properties or {}
    return (
        cp.get("coverage_state") == "PARTIALLY_OBSERVED"
        or cp.get("partially_observed") is True
        or cp.get("uncertain") is True
        or (entity.confidence is not None and entity.confidence < 0.50)
    )


@dataclass(frozen=True)
class ProposalChangeSet:
    matched: tuple[str, ...] = ()
    new: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    uncertain: tuple[str, ...] = ()
    conflicting: tuple[str, ...] = ()
    #: subset of ``conflicting`` caused by an ambiguous pairing (a view, not a sixth authority)
    ambiguous: tuple[str, ...] = ()
    matches: tuple[EntityMatch, ...] = ()
    #: (candidate id, reason) for every conflicting id
    conflict_reasons: tuple[tuple[str, str], ...] = ()
    total_candidates: int = 0

    def legacy_dict(self) -> dict[str, list[str]]:
        """The shape the current routes store and read (``ChangeSetModel``)."""
        return {k: list(getattr(self, k)) for k in ("matched", "new", "updated", "uncertain", "conflicting")}

    def to_dict(self) -> dict[str, Any]:
        """Legacy keys plus ``ambiguous``, ``conflict_reasons`` and the match records (extra keys are ignored by old readers)."""
        return {
            **self.legacy_dict(),
            "ambiguous": list(self.ambiguous),
            "conflict_reasons": dict(self.conflict_reasons),
            "matches": [asdict(m) for m in self.matches if m.base_id is not None or m.ambiguous or m.contended],
        }

    def summary(self) -> dict[str, int]:
        return {
            "total_candidate_entities": self.total_candidates,
            "matched_count": len(self.matched),
            "new_count": len(self.new),
            "updated_count": len(self.updated),
            "uncertain_count": len(self.uncertain),
            "conflicting_count": len(self.conflicting),
            "ambiguous_count": len(self.ambiguous),
        }

    def to_contract(self) -> ChangeSet:
        """``worldgraph.contracts.ChangeSet`` with typed conflict records."""
        reasons = dict(self.conflict_reasons)
        return ChangeSet(
            matched=self.matched,
            new=self.new,
            updated=self.updated,
            uncertain=self.uncertain,
            conflicting=tuple(ConflictRecord(c, reasons[c], _DETAIL[reasons[c]]) for c in self.conflicting),
        )


def _classify(m: EntityMatch, partial: bool, edited: bool) -> tuple[str, str | None]:
    if m.contended:
        return "conflicting", "contended"
    if m.ambiguous:
        return "conflicting", "ambiguous_match"
    if m.base_id is None:
        return ("uncertain" if partial else "new"), None
    d = m.distance_m or 0.0  # a missing position on either side is "no measured disagreement" (legacy behavior)
    if m.method == "id":
        if edited and d > MATCHED_M:
            return "conflicting", "user_edit_clash"
        if d > UPDATED_M:
            return "conflicting", "geometric_clash"
        if partial:
            return "uncertain", None
        return ("matched" if d <= MATCHED_M else "updated"), None
    if d <= MATCHED_M:
        if edited:
            return "conflicting", "user_edit_clash"
        return ("uncertain" if partial else "matched"), None
    if d <= UPDATED_M:
        return ("conflicting", "user_edit_clash") if edited else ("updated", None)
    return "conflicting", "ambiguous_proximity"


def compute_changeset(
    base_world: Any,
    candidate_world: Any,
    matches: tuple[EntityMatch, ...] | list[EntityMatch],
    user_edited_ids: set[str] | None = None,
) -> ProposalChangeSet:
    by_cand = {m.candidate_id: m for m in matches}
    states: dict[str, list[str]] = {k: [] for k in ("matched", "new", "updated", "uncertain", "conflicting")}
    reasons: list[tuple[str, str]] = []
    ambiguous: list[str] = []
    for cid, cand in candidate_world.entities.items():
        m = by_cand.get(cid)
        if m is None:
            raise ValueError(f"no match record for candidate entity '{cid}'")
        base = None
        if m.base_id is not None:
            base = base_world.entities.get(m.base_id)
            if base is None:
                raise ValueError(f"match for '{cid}' names unknown base entity '{m.base_id}'")
        state, reason = _classify(m, is_partial(cand), base is not None and is_user_edit(base, user_edited_ids))
        states[state].append(cid)
        if reason:
            reasons.append((cid, reason))
        if m.ambiguous:
            ambiguous.append(cid)
    return ProposalChangeSet(
        **{k: tuple(sorted(v)) for k, v in states.items()},
        ambiguous=tuple(sorted(ambiguous)),
        matches=tuple(sorted(matches, key=lambda x: x.candidate_id)),
        conflict_reasons=tuple(sorted(reasons)),
        total_candidates=len(candidate_world.entities),
    )
