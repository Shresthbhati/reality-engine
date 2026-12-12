"""ChangeFeed: the SAME suite runs against the in-memory and the file-backed (JSONL) implementation."""

from __future__ import annotations

import dataclasses
import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from worldgraph.change_feed import (
    ADOPTION_COMMITTED,
    GENESIS,
    REF_MOVED,
    VERSION_COMMITTED,
    ChangeEvent,
    ChangeFeed,
    FeedIntegrityError,
    FileChangeFeed,
)


def ev(i, kind=VERSION_COMMITTED):
    return ChangeEvent(kind, "wld_1", f"v{i}", f"v{i - 1}" if i else None, "actor-1")


class Harness:
    def __init__(self, kind, tmp_path):
        self.kind, self.path = kind, tmp_path / "feed.jsonl"
        self._ticks = iter(range(10 ** 7))
        self.clock = lambda: datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=next(self._ticks))
        self.feed = ChangeFeed(self.clock) if kind == "memory" else FileChangeFeed(self.path, self.clock)

    def reopen(self):
        if self.kind == "file":
            self.feed = FileChangeFeed(self.path, self.clock)
        return self.feed

    def _lines(self):
        return self.path.read_bytes().splitlines(keepends=True)

    def tamper(self, idx, **changes):
        if self.kind == "memory":
            self.feed._entries[idx] = dataclasses.replace(self.feed._entries[idx], **changes)
        else:
            lines = self._lines()
            lines[idx] = json.dumps({**json.loads(lines[idx]), **changes}, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            self.path.write_bytes(b"".join(lines))
            self.reopen()

    def remove(self, idx):
        if self.kind == "memory":
            del self.feed._entries[idx]
        else:
            lines = self._lines()
            del lines[idx]
            self.path.write_bytes(b"".join(lines))
            self.reopen()


@pytest.fixture(params=["memory", "file"])
def h(request, tmp_path):
    return Harness(request.param, tmp_path)


def fill(h, n):
    return [h.feed.append(ev(i)) for i in range(1, n + 1)]


def test_append_assigns_monotonic_seq_timestamps_and_chains_hashes(h):
    es = fill(h, 5)
    assert [e.seq for e in es] == [1, 2, 3, 4, 5]
    assert es[0].prev_hash == GENESIS and all(b.prev_hash == a.hash for a, b in zip(es, es[1:]))
    assert es[0].ts == "2026-01-01T00:00:00.000000+00:00" and es[1].ts > es[0].ts
    assert h.feed.verify() == 5 and h.feed.head() == (5, es[-1].hash)
    assert ChangeFeed().head() == (0, GENESIS) and ChangeFeed().verify() == 0


def test_event_kinds_and_fields(h):
    for i, kind in enumerate((VERSION_COMMITTED, ADOPTION_COMMITTED, REF_MOVED), start=1):
        assert h.feed.append(ev(i, kind)).kind == kind
    with pytest.raises(ValueError):
        h.feed.append(ChangeEvent("", "w", "v", None, "a"))
    with pytest.raises(ValueError):
        h.feed.append(ChangeEvent(VERSION_COMMITTED, "w", "v", None, ""))
    assert h.feed.verify() == 3, "a rejected event consumed no seq"


def test_8_appending_threads_produce_gap_free_seq(h):
    errors = []

    def worker(t):
        try:
            for j in range(50):
                h.feed.append(ChangeEvent(VERSION_COMMITTED, "w", f"t{t}-{j}", None, f"a{t}"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors, errors
    seqs = [e.seq for e in h.feed.read(0, 1000)]
    assert seqs == list(range(1, 401))
    assert h.feed.verify() == 400
    assert len({e.version_id for e in h.feed.read(0, 1000)}) == 400
    assert h.reopen().verify() == 400


def test_cursor_resume_is_gap_free_and_at_least_once_after_a_crash(h):
    fill(h, 10)
    a = h.feed.read(0, 4)
    b = h.feed.read(a[-1].seq, 4)
    c = h.feed.read(b[-1].seq, 100)
    assert [e.seq for e in a + b + c] == list(range(1, 11))
    assert h.feed.read(10) == []
    # consumer handled up to seq 6 but crashed before persisting its cursor (still 3): 4..6 are delivered again
    assert [e.seq for e in h.reopen().read(3, 3)] == [4, 5, 6]
    assert h.feed.read(3, 3) == [e for e in h.feed.read(0, 100) if 3 < e.seq <= 6]
    fill_more = h.feed.append(ev(11))
    assert fill_more.seq == 11 and h.feed.read(10) == [fill_more]
    with pytest.raises(ValueError):
        h.feed.read(-1)


def test_verify_detects_a_modified_middle_entry(h):
    fill(h, 6)
    h.tamper(2, world_id="wld_other")
    with pytest.raises(FeedIntegrityError, match="seq 3"):
        h.feed.verify()


def test_verify_detects_a_rehashed_middle_entry_through_the_chain(h):
    es = fill(h, 6)
    forged = dataclasses.replace(es[2], actor="mallory")
    h.tamper(2, actor="mallory", hash=forged.computed_hash())      # the entry is internally consistent ...
    with pytest.raises(FeedIntegrityError, match="seq 4"):         # ... but the next entry no longer chains to it
        h.feed.verify()


def test_verify_detects_a_removed_middle_entry(h):
    fill(h, 6)
    h.remove(2)
    with pytest.raises(FeedIntegrityError, match="gap or reorder"):
        h.feed.verify()


def test_tail_truncation_is_visible_against_an_external_head(h):
    fill(h, 6)
    anchor = h.feed.head()
    h.remove(5)
    assert h.feed.verify() == 5, "the chain itself stays valid ..."
    assert h.feed.head() != anchor, "... but the externally kept head exposes the lost tail"


# ---------------------------------------------------------------------------------- file-only durability


def test_file_feed_survives_reopen_and_continues_the_chain(tmp_path):
    h = Harness("file", tmp_path)
    fill(h, 3)
    reopened = h.reopen()
    assert [e.seq for e in reopened.read(0)] == [1, 2, 3] and reopened.verify() == 3
    assert reopened.append(ev(4)).seq == 4 and h.reopen().verify() == 4


@pytest.mark.parametrize("torn", [b'{"seq":4,"kind":"version_comm', None])
def test_a_torn_last_line_is_ignored_and_overwritten_never_misparsed(tmp_path, torn):
    h = Harness("file", tmp_path)
    es = fill(h, 3)
    if torn is None:                                   # a complete JSON object whose newline never hit the disk
        torn = json.dumps(dataclasses.asdict(es[-1])).encode()
    with open(h.path, "ab") as f:
        f.write(torn)
    feed = h.reopen()
    assert [e.seq for e in feed.read(0)] == [1, 2, 3] and feed.verify() == 3, "the torn line is not an entry"
    assert feed.append(ev(4)).seq == 4
    lines = h.path.read_bytes().splitlines()
    assert len(lines) == 4 and all(json.loads(line) for line in lines), "the garbage was replaced, not merged"
    assert h.reopen().verify() == 4


def test_garbage_in_the_middle_is_corruption_not_a_torn_tail(tmp_path):
    h = Harness("file", tmp_path)
    fill(h, 3)
    lines = h._lines()
    lines[1] = b"not json at all\n"
    h.path.write_bytes(b"".join(lines))
    with pytest.raises(FeedIntegrityError, match="line 2"):
        h.reopen()


def test_a_failed_write_does_not_consume_a_seq_or_corrupt_the_file(tmp_path, monkeypatch):
    h = Harness("file", tmp_path)
    fill(h, 2)
    import worldgraph.change_feed as cf

    real = cf.os.fsync
    monkeypatch.setattr(cf.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        h.feed.append(ev(3))
    monkeypatch.setattr(cf.os, "fsync", real)
    assert h.feed.head()[0] == 2 and h.feed.append(ev(3)).seq == 3
    assert h.reopen().verify() == 3
