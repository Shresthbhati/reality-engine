"""Single error taxonomy for the adoption lane.

Each error carries a stable machine ``code`` and an ``http_status`` consistent with the current API
conventions (apps/api/routes_adoptions.py: 422 refusal, 409 conflict). Routes should map any
``AdoptionError`` through ``http_status_for`` rather than choosing status codes ad hoc.
"""

from __future__ import annotations

from worldgraph.contracts import ContractError


class AdoptionError(Exception):
    code = "adoption_error"
    http_status = 500

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code)


class MissingEvidenceError(AdoptionError):
    """Registration evidence is absent or incomplete; confidence cannot be computed."""

    code = "missing_evidence"
    http_status = 422


class StaleProposalError(AdoptionError):
    """The proposal's parent version is no longer HEAD (parent moved) or the proposal is not PROPOSED."""

    code = "stale_proposal"
    http_status = 409


class MissingBaseVersionError(AdoptionError):
    """The request must name a base version (precondition required)."""

    code = "missing_base_version"
    http_status = 428


class NotFoundError(AdoptionError):
    code = "not_found"
    http_status = 404


class TenantViolationError(AdoptionError):
    """Resource belongs to another tenant; reported as 404 so existence is not leaked."""

    code = "tenant_violation"
    http_status = 404


def http_status_for(exc: BaseException) -> int:
    """HTTP status for an adoption/contract error; 500 for anything unrecognised."""
    if isinstance(exc, AdoptionError):
        return exc.http_status
    if isinstance(exc, ContractError):
        return 422
    return 500
