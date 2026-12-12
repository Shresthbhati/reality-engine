"""adoption.security.audit_log: append/verify, tamper detection, torn tail, concurrency, tenant-scoped reads."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from adoption.security.audit_log import GENESIS, AuditLog, AuditLogError
from adoption.security.authz import Action, AdoptionPrincipal, Denied, Role

T1_ADMIN = AdoptionPrincipal("t1", "alice", Role.ADMIN)
T2_ADMIN = AdoptionPrincipal("t2", "bob", Role.ADMIN)
T1_EDITOR = AdoptionPrincipal("t1", "carol", Role.EDITOR)


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def _log(tmp_path, **kw) -> AuditLog:
    return AuditLog(tmp_path / "audit" / "adoption.jsonl", clock=FakeClock(), **kw)


def _fill(log: AuditLog, n: int = 6) -> None:
    for i in range(n):
        who = T1_ADMIN if i % 2 == 0 else T2_ADMIN
        log.append(who, Action.COMMIT, "succeeded", "ok", world_id=f"wld_{i}", adoption_id=f"adp_{i}", request_id=f"req-{i}")


def _lines(log):
    return log.path.read_bytes().split(b"\n")[:-1]


def _write_lines(log, lines):
    log.path.write_bytes(b"\n".join(lines) + (b"\n" if lines else b""))


def test_append_and_verify_roundtrip(tmp_path):
    log = _log(tmp_path)
    assert log.verify().ok and log.verify().entries == 0
    e = log.append(T1_ADMIN, Action.PROPOSE, "allowed", "ok", world_id="wld_1", adoption_id="adp_1", request_id="r1")
    assert e["seq"] == 1 and e["prev"] == GENESIS and e["ts"].endswith("+00:00")
    assert (e["tenant_id"], e["user_id"], e["action"], e["outcome"], e["reason"]) == ("t1", "alice", "propose", "allowed", "ok")
    _fill(log)
    r = log.verify()
    assert (r.ok, r.entries, r.issues) == (True, 7, ())
    # a fresh instance continues the same chain
    again = AuditLog(log.path, clock=FakeClock())
    assert again.append(T2_ADMIN, "reject", "denied", "role_insufficient")["seq"] == 8
    assert again.verify().ok


def test_outcome_validated_and_fields_sanitised(tmp_path):
    log = _log(tmp_path)
    with pytest.raises(ValueError):
        log.append(T1_ADMIN, Action.COMMIT, "maybe", "x")
    e = log.append(None, "weird action\n{\"x\":1}", "denied", "bad reason; DROP", world_id="../../etc", request_id="a" * 500)
    assert (e["tenant_id"], e["user_id"]) == ("-", "-")
    for k in ("action", "reason", "world_id", "request_id"):
        assert "\n" not in e[k] and " " not in e[k] and "/" not in e[k] and len(e[k]) <= 128
    assert log.verify().ok and len(_lines(log)) == 1


def test_tamper_edit_detected(tmp_path):
    log = _log(tmp_path)
    _fill(log)
    ls = _lines(log)
    ls[2] = ls[2].replace(b'"succeeded"', b'"denied"')
    _write_lines(log, ls)
    r = log.verify()
    assert not r.ok and r.issues == ("line 3: hash_mismatch",)


def test_tamper_edit_with_recomputed_hash_breaks_next_link(tmp_path):
    import hashlib

    log = _log(tmp_path)
    _fill(log)
    ls = _lines(log)
    e = json.loads(ls[2])
    e["outcome"] = "denied"
    e["hash"] = hashlib.sha256(json.dumps({k: v for k, v in e.items() if k != "hash"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ls[2] = json.dumps(e, sort_keys=True, separators=(",", ":")).encode()
    _write_lines(log, ls)
    assert log.verify().issues == ("line 4: prev_mismatch",)


def test_tamper_delete_detected(tmp_path):
    log = _log(tmp_path)
    _fill(log)
    ls = _lines(log)
    del ls[2]
    _write_lines(log, ls)
    assert log.verify().issues == ("line 3: seq_gap",)
    ls2 = _lines(_log(tmp_path))[1:]  # deleting the first entry
    _write_lines(log, ls2)
    assert log.verify().issues == ("line 1: seq_gap",)


def test_tamper_reorder_detected(tmp_path):
    log = _log(tmp_path)
    _fill(log)
    ls = _lines(log)
    ls[1], ls[2] = ls[2], ls[1]
    _write_lines(log, ls)
    r = log.verify()
    assert not r.ok and r.issues[0].endswith("seq_gap")


def test_tail_truncation_detected_by_anchor(tmp_path):
    log = _log(tmp_path)
    _fill(log)
    _write_lines(log, _lines(log)[:-2])  # whole entries removed: the chain alone is still valid
    r = log.verify()
    assert not r.ok and r.issues[0].startswith("truncated: log ends at seq 4, anchor records seq 6")
    log.path.unlink()
    assert not log.verify().ok  # whole-file deletion with the anchor left behind
    log.head_path.unlink()
    assert log.verify().ok  # ponytail limit (documented): deleting log AND anchor is indistinguishable from empty


def test_missing_or_corrupt_anchor_detected(tmp_path):
    log = _log(tmp_path)
    _fill(log)
    good = log.head_path.read_bytes()
    log.head_path.write_bytes(good[:40])
    assert log.verify().issues[0] == "head_corrupt"
    log.head_path.unlink()
    assert log.verify().issues == ("head_missing",)
    log.head_path.write_bytes(good.replace(good[21:25], b"0000"))  # same seq, wrong hash
    assert "anchor_hash_mismatch" in log.verify().issues


def test_crash_between_entry_and_anchor_is_tolerated_but_reported_when_deeper(tmp_path):
    log = _log(tmp_path)
    _fill(log, 4)
    stale = log.head_path.read_bytes()
    log.append(T1_ADMIN, Action.COMMIT, "succeeded", "ok")
    log.head_path.write_bytes(stale)  # anchor lags by one entry (crash after the entry write)
    assert log.verify().ok
    log.append(T1_ADMIN, Action.COMMIT, "succeeded", "ok")
    log.head_path.write_bytes(stale)  # lags by two: not explainable by a single crash
    assert log.verify().issues[0].startswith("unanchored")


def test_torn_tail_reported_blocks_appends_and_repairs(tmp_path):
    log = _log(tmp_path)
    _fill(log, 3)
    with open(log.path, "ab") as f:
        f.write(b'{"seq":4,"ts":"2026-')  # crash mid-line
    r = log.verify()
    assert not r.ok and r.issues == ("line 4: torn_tail",) and r.entries == 3
    fresh = AuditLog(log.path, clock=FakeClock())
    with pytest.raises(AuditLogError):
        fresh.append(T1_ADMIN, Action.COMMIT, "succeeded", "ok")
    assert fresh.repair_torn_tail() == len(b'{"seq":4,"ts":"2026-')
    assert fresh.verify().ok
    assert fresh.append(T1_ADMIN, Action.COMMIT, "succeeded", "ok")["seq"] == 4
    assert fresh.verify().ok
    assert fresh.repair_torn_tail() == 0


def test_garbage_lines_are_reported(tmp_path):
    log = _log(tmp_path)
    _fill(log, 3)
    ls = _lines(log)
    ls[1] = b"not json"
    _write_lines(log, ls)
    assert log.verify().issues == ("line 2: unparsable",)
    ls[1] = b""
    _write_lines(log, ls)
    assert not log.verify().ok


def test_concurrent_appends_8_threads_x_100(tmp_path):
    log = _log(tmp_path)
    errors: list[BaseException] = []

    def work(t: int) -> None:
        try:
            for i in range(100):
                log.append(AdoptionPrincipal(f"t{t % 2}", f"u{t}", Role.EDITOR), Action.PROPOSE, "succeeded", "ok", request_id=f"r{t}-{i}")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    ls = _lines(log)
    assert len(ls) == 800
    parsed = [json.loads(line) for line in ls]  # no interleaved/corrupt lines
    assert [e["seq"] for e in parsed] == list(range(1, 801))
    assert {e["request_id"] for e in parsed} == {f"r{t}-{i}" for t in range(8) for i in range(100)}
    r = log.verify()
    assert (r.ok, r.entries) == (True, 800)


def test_tenant_scoped_read_while_verify_spans_everything(tmp_path):
    log = _log(tmp_path)
    _fill(log, 6)  # alice/t1 on even i, bob/t2 on odd i
    mine = log.read(T1_ADMIN)
    assert [e["world_id"] for e in mine] == ["wld_0", "wld_2", "wld_4"] and {e["tenant_id"] for e in mine} == {"t1"}
    assert {e["tenant_id"] for e in log.read(T2_ADMIN)} == {"t2"}
    root = AdoptionPrincipal("root", "ops", Role.ADMIN)
    assert len(log.read(root)) == 6 and len(log.read(AdoptionPrincipal("x", "ops", Role.SYSTEM_ADMIN))) == 6
    assert [e["world_id"] for e in log.read(T1_ADMIN, world_id="wld_2")] == ["wld_2"]
    assert log.read(T1_ADMIN, world_id="wld_1") == []  # t2's world: nothing, not even a count
    assert [e["seq"] for e in log.read(T1_ADMIN, limit=2)] == [3, 5]
    assert log.read(T1_ADMIN, adoption_id="adp_4")[0]["seq"] == 5
    # tampering with another tenant's entry is still caught by whole-file verification
    ls = _lines(log)
    ls[1] = ls[1].replace(b'"adp_1"', b'"adp_9"')
    _write_lines(log, ls)
    assert not log.verify().ok


def test_read_requires_export_audit_authority(tmp_path):
    log = _log(tmp_path)
    _fill(log, 2)
    for bad in (T1_EDITOR, AdoptionPrincipal("t1", "v", Role.VIEWER), AdoptionPrincipal("", "x", Role.ADMIN), None,
                AdoptionPrincipal("t1", "s", Role.ADMIN, project_id="wld_1")):
        with pytest.raises(Denied):
            log.read(bad)


def test_log_never_contains_payload_bodies(tmp_path):
    log = _log(tmp_path)
    log.append(T1_ADMIN, Action.PROPOSE, "failed", "quota_exceeded", world_id="wld_1", request_id="r1")
    keys = set(json.loads(_lines(log)[0]))
    assert keys == {"seq", "ts", "tenant_id", "user_id", "action", "world_id", "adoption_id", "outcome", "reason", "request_id", "prev", "hash"}
