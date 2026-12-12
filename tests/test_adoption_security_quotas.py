"""adoption.security.quotas: boundaries (at limit ok, limit+1 refused), rolling window with a fake clock."""

from __future__ import annotations

import pytest

from adoption.errors import AdoptionError, http_status_for
from adoption.security.quotas import (
    DEFAULT_POLICY,
    QuotaEnforcer,
    QuotaExceeded,
    QuotaPolicy,
    RateQuotaExceeded,
    serialized_size,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _enf(**kw):
    clock = Clock()
    return QuotaEnforcer(QuotaPolicy(**kw), clock), clock


def _admit(e, tenant="t1", open_in_world=0, entities=1, size=1):
    e.admit_proposal(tenant, open_in_world=open_in_world, candidate_entities=entities, payload_bytes=size)


def test_defaults_are_positive_and_documented_in_one_place():
    assert QuotaPolicy() == DEFAULT_POLICY
    with pytest.raises(ValueError):
        QuotaPolicy(max_candidate_entities=0)
    with pytest.raises(ValueError):
        QuotaPolicy(window_s=-1)
    with pytest.raises(ValueError):
        QuotaPolicy(max_payload_bytes=True)


def test_open_proposals_per_world_boundary():
    e, _ = _enf(max_open_proposals_per_world=3)
    _admit(e, open_in_world=2)  # the 3rd open proposal: at the limit, allowed
    with pytest.raises(RateQuotaExceeded) as ei:  # the 4th would be limit + 1
        _admit(e, open_in_world=3)
    assert (ei.value.limit_name, ei.value.limit, ei.value.observed, ei.value.http_status) == ("max_open_proposals_per_world", 3, 4, 429)


def test_candidate_entities_boundary():
    e, _ = _enf(max_candidate_entities=10)
    _admit(e, entities=10)
    with pytest.raises(QuotaExceeded) as ei:
        _admit(e, entities=11)
    assert (ei.value.http_status, ei.value.observed) == (422, 11)


def test_payload_bytes_boundary():
    e, _ = _enf(max_payload_bytes=100)
    _admit(e, size=100)
    with pytest.raises(QuotaExceeded) as ei:
        _admit(e, size=101)
    assert ei.value.limit_name == "max_payload_bytes" and ei.value.http_status == 422


def test_resolutions_per_commit_boundary():
    e, _ = _enf(max_resolutions_per_commit=5)
    e.check_resolutions(0)
    e.check_resolutions(5)
    with pytest.raises(QuotaExceeded) as ei:
        e.check_resolutions(6)
    assert ei.value.limit_name == "max_resolutions_per_commit"


def test_rolling_window_expires_with_fake_clock():
    e, clock = _enf(max_proposals_per_tenant_window=3, window_s=60)
    for _ in range(3):
        _admit(e)
        clock.t += 10  # stamps at 1000, 1010, 1020; now 1030
    with pytest.raises(RateQuotaExceeded) as ei:  # limit + 1
        _admit(e)
    assert ei.value.http_status == 429 and ei.value.retry_after_s == pytest.approx(30.0)  # oldest ages out at 1060
    clock.t = 1059.9
    with pytest.raises(RateQuotaExceeded):
        _admit(e)
    clock.t = 1060.0  # the oldest stamp has left the window: exactly one slot is free again
    _admit(e)
    with pytest.raises(RateQuotaExceeded):
        _admit(e)
    clock.t += 1000  # everything expired
    for _ in range(3):
        _admit(e)


def test_refused_requests_do_not_consume_window():
    e, _ = _enf(max_proposals_per_tenant_window=1, max_candidate_entities=1)
    for _ in range(5):
        with pytest.raises(QuotaExceeded):
            _admit(e, entities=2)
    _admit(e, entities=1)  # the refusals above never counted


def test_windows_are_per_tenant_and_messages_carry_no_foreign_ids():
    e, _ = _enf(max_proposals_per_tenant_window=1)
    _admit(e, tenant="tenant-victim-123")
    _admit(e, tenant="tenant-b")  # another tenant's usage does not affect it
    with pytest.raises(RateQuotaExceeded) as ei:
        _admit(e, tenant="tenant-b")
    msg = str(ei.value)
    assert "victim" not in msg and "tenant-b" not in msg and "max_proposals_per_tenant_window" in msg and "1" in msg
    assert isinstance(ei.value, AdoptionError) and http_status_for(ei.value) == 429


def test_serialized_size_and_unserialisable_payload():
    assert serialized_size({"a": 1}) == len(b'{"a":1}')
    assert serialized_size({"é": "é"}) == len(b'{"\\u00e9":"\\u00e9"}')  # ASCII-escaped, like the proposal files
    cyc: list = []
    cyc.append(cyc)
    with pytest.raises(QuotaExceeded):
        serialized_size(cyc)


def test_many_tenants_do_not_grow_state_without_bound():
    e, clock = _enf(max_proposals_per_tenant_window=5, window_s=10)
    for i in range(1100):
        _admit(e, tenant=f"t{i}")
    clock.t += 100
    _admit(e, tenant="fresh")
    assert len(e._stamps) < 1100
