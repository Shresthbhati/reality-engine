"""adoption error taxonomy: stable codes and HTTP mapping."""

from __future__ import annotations

import pytest

from adoption.errors import (
    AdoptionError,
    MissingBaseVersionError,
    MissingEvidenceError,
    NotFoundError,
    StaleProposalError,
    TenantViolationError,
    http_status_for,
)
from worldgraph.contracts import ContractError

EXPECTED = [
    (MissingEvidenceError, 422, "missing_evidence"),
    (StaleProposalError, 409, "stale_proposal"),
    (MissingBaseVersionError, 428, "missing_base_version"),
    (NotFoundError, 404, "not_found"),
    (TenantViolationError, 404, "tenant_violation"),
]


@pytest.mark.parametrize("cls,status,code", EXPECTED)
def test_status_and_code(cls, status, code):
    exc = cls("boom")
    assert http_status_for(exc) == status
    assert exc.code == code and str(exc) == "boom"
    assert isinstance(exc, AdoptionError)


def test_codes_are_unique():
    codes = [c for _, _, c in EXPECTED]
    assert len(set(codes)) == len(codes)


def test_tenant_violation_does_not_leak_existence():
    assert http_status_for(TenantViolationError()) == http_status_for(NotFoundError())


def test_contract_error_is_422_and_unknown_is_500():
    assert http_status_for(ContractError("bad")) == 422
    assert http_status_for(RuntimeError("x")) == 500
    assert http_status_for(AdoptionError()) == 500


def test_default_message_is_code():
    assert str(StaleProposalError()) == "stale_proposal"
