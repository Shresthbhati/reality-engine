"""Named resolution policies: pure ``EntityConflict -> action | None`` functions (None = leave unresolved).

* ``never_silent`` (DEFAULT): decides nothing. Every true conflict stays unresolved until a caller supplies a
  resolution; Rule 18 protection needs no policy because auto-merge never touches a user-edited entity.
* ``prefer_ours`` / ``prefer_theirs``: opt-in, must be passed by the caller, and the plan records which one was
  used (``MergeOp.origin == "policy:<name>"``).

Invariants for EVERY policy (tested): never decides ``both_modified`` or ``delete_vs_modify``; never removes a HEAD
entity (``removal_proposed`` is only ever kept, never dropped, by a policy); ``prefer_theirs`` never takes a
user-edited entity's side, because Rule 18 is an invariant, not a policy.
"""

from __future__ import annotations

from collections.abc import Callable

from .detect import EntityConflict

Policy = Callable[[EntityConflict], "str | None"]
DEFAULT_POLICY = "never_silent"


def never_silent(c: EntityConflict) -> str | None:
    return None


def prefer_ours(c: EntityConflict) -> str | None:
    if c.kind in ("edit_vs_reconstruction", "type_changed", "removal_proposed"):
        return "keep_edit"
    if c.kind == "add_add_ambiguous":
        return "drop"  # discard the unpaired candidate entity
    return None


def prefer_theirs(c: EntityConflict) -> str | None:
    if c.protected:
        return None
    if c.kind == "type_changed":
        return "accept_reconstruction"
    if c.kind == "add_add_ambiguous":
        return "accept"
    return None


POLICIES: dict[str, Policy] = {"never_silent": never_silent, "prefer_ours": prefer_ours, "prefer_theirs": prefer_theirs}
