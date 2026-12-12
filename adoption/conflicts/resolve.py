"""Resolutions, their validation, and the explicit merge plan.

Actions by conflict kind (anything else is a 422 ``ResolutionError``):
* both_modified / edit_vs_reconstruction / type_changed: ``keep_edit`` (keep HEAD's entity unchanged),
  ``accept_reconstruction`` (take theirs for every conflicting field, plus the clean theirs-only fields), or
  ``merge_fields`` with ``field_choices`` covering exactly the conflicting fields (``ours`` | ``theirs`` each).
  For a user-edited entity (Rule 18) taking theirs needs one of the last two: an explicit user decision.
* delete_vs_modify, theirs_deleted: ``keep_edit`` or ``drop`` (apply the deletion).
* delete_vs_modify, ours_deleted: ``drop`` (stays deleted) or ``accept`` (restore the candidate's entity).
* removal_proposed: ``keep_edit`` or ``drop`` (apply the deletion).
* add_add_ambiguous: ``accept`` (add the candidate entity as new) or ``drop`` (discard it).

A resolution given for a conflict wins over the policy; a conflict with neither is listed in ``unresolved`` and the
plan is not ``is_complete`` (``apply_plan`` refuses it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from adoption.errors import AdoptionError

from .detect import ConflictReport, EntityConflict
from .policies import DEFAULT_POLICY, POLICIES
from .three_way import MergeOp, dumps

ACTIONS = ("keep_edit", "accept_reconstruction", "drop", "accept", "merge_fields")
_FIELD_KINDS = ("both_modified", "edit_vs_reconstruction", "type_changed")


class ResolutionError(AdoptionError):
    """A resolution names an unknown conflict, an inapplicable action, or bad field choices."""

    code = "invalid_resolution"
    http_status = 422


class IncompletePlanError(AdoptionError):
    """The plan still has unresolved conflicts, so it must not be applied."""

    code = "unresolved_conflicts"
    http_status = 422

    def __init__(self, unresolved: tuple[tuple[str, str], ...]) -> None:
        self.unresolved = tuple(unresolved)
        super().__init__(f"{len(self.unresolved)} unresolved conflict(s): " + ", ".join(i for i, _ in self.unresolved[:10]))


@dataclass(frozen=True)
class Resolution:
    entity_id: str
    action: str
    field_choices: Mapping[str, str] | None = None


@dataclass(frozen=True)
class MergePlan:
    ancestor_mode: str
    policy: str
    ops: tuple[MergeOp, ...]
    unresolved: tuple[tuple[str, str], ...]  # (entity_id, kind)

    @property
    def is_complete(self) -> bool:
        return not self.unresolved

    def to_json(self) -> str:
        return dumps(self)


def applicable_actions(c: EntityConflict) -> frozenset[str]:
    if c.kind in _FIELD_KINDS:
        return frozenset({"keep_edit", "accept_reconstruction", "merge_fields"})
    if c.kind == "delete_vs_modify":
        return frozenset({"drop", "accept"} if c.side == "ours_deleted" else {"keep_edit", "drop"})
    if c.kind == "removal_proposed":
        return frozenset({"keep_edit", "drop"})
    return frozenset({"accept", "drop"})  # add_add_ambiguous


def _validate(report: ConflictReport, resolutions) -> dict[str, Resolution]:
    by_id = {c.entity_id: c for c in report.conflicts}
    out: dict[str, Resolution] = {}
    for r in resolutions:
        c = by_id.get(r.entity_id)
        if c is None:
            raise ResolutionError(f"unknown entity '{r.entity_id}': it has no conflict to resolve")
        if r.entity_id in out:
            raise ResolutionError(f"two resolutions for '{r.entity_id}'")
        if r.action not in ACTIONS:
            raise ResolutionError(f"unknown action '{r.action}'")
        if r.action not in applicable_actions(c):
            raise ResolutionError(f"action '{r.action}' is not applicable to a {c.kind} conflict on '{r.entity_id}'")
        if r.action == "merge_fields":
            names = {f.field for f in c.fields}
            choices = dict(r.field_choices or {})
            if not set(choices) <= names:
                raise ResolutionError(f"merge_fields names non-conflicting fields {sorted(set(choices) - names)} on '{r.entity_id}'")
            if set(choices) != names or any(v not in ("ours", "theirs") for v in choices.values()):
                raise ResolutionError(f"merge_fields on '{r.entity_id}' must choose ours|theirs for every conflicting field {sorted(names)}")
        elif r.field_choices:
            raise ResolutionError(f"field_choices only apply to merge_fields (got '{r.action}')")
        out[r.entity_id] = r
    return out


def _ops_for(c: EntityConflict, r: Resolution, origin: str) -> MergeOp:
    eid, cid, prot = c.entity_id, c.candidate_id, c.protected
    if r.action == "keep_edit":
        return MergeOp("keep", eid, origin=origin, protected=prot)
    if r.action == "accept_reconstruction":
        return MergeOp("replace", eid, cid, tuple(sorted({f.field for f in c.fields} | set(c.clean_take))), origin, prot)
    if r.action == "merge_fields":
        theirs = {f for f, v in dict(r.field_choices).items() if v == "theirs"}
        if not theirs:
            return MergeOp("keep", eid, origin=origin, protected=prot)
        return MergeOp("replace", eid, cid, tuple(sorted(theirs | set(c.clean_take))), origin, prot)
    if r.action == "accept":
        return MergeOp("add", eid, cid, origin=origin)
    # drop: apply theirs' deletion to the HEAD entity, or discard the candidate entity when there is no HEAD one
    return MergeOp("remove" if c.side == "theirs_deleted" else "drop", eid, origin=origin, protected=prot)


def build_merge_plan(report: ConflictReport, resolutions=(), policy: str = DEFAULT_POLICY) -> MergePlan:
    pol = POLICIES.get(policy)
    if pol is None:
        raise ResolutionError(f"unknown policy '{policy}'; known: {sorted(POLICIES)}")
    given = _validate(report, resolutions)
    ops = list(report.auto)
    unresolved: list[tuple[str, str]] = []
    for c in report.conflicts:
        r, origin = given.get(c.entity_id), "resolution"
        if r is None:
            action = pol(c)
            r, origin = (Resolution(c.entity_id, action), f"policy:{policy}") if action else (None, "")
        if r is None:
            unresolved.append((c.entity_id, c.kind))
        else:
            ops.append(_ops_for(c, r, origin))
    targets = [o.target_id for o in ops]
    if len(set(targets)) != len(targets):
        raise ValueError("a plan must have one op per entity; the report is inconsistent")
    return MergePlan(report.ancestor_mode, policy, tuple(sorted(ops, key=lambda o: (o.target_id, o.kind))), tuple(sorted(unresolved)))
