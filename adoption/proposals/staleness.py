"""The one staleness rule for adoption proposals (pure; the commit route and the store reuse it)."""

from __future__ import annotations


def is_stale(proposal_parent_version_id: str | None, head_version_id: str | None) -> bool:
    """A proposal is a diff against its parent version: stale unless that is still HEAD (a missing parent is stale)."""
    return not proposal_parent_version_id or proposal_parent_version_id != head_version_id


def stale_reason(adoption_id: str, proposal_parent_version_id: str | None, head_version_id: str | None) -> str | None:
    """The message the commit route has always used, or None when the proposal is current."""
    if not is_stale(proposal_parent_version_id, head_version_id):
        return None
    return (
        f"Adoption '{adoption_id}' is stale: it was proposed against version '{proposal_parent_version_id}' but the world's "
        f"HEAD is '{head_version_id}'. Propose again against the current version."
    )
