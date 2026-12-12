"""OptimisticWriter against a fake store whose commit is a correct conditional update under a lock."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter

import pytest

from worldgraph.optimistic import Conflict, OptimisticWriter, RebaseConflict
from worldgraph.retry_policy import HeadMovedError, RetryExhausted, RetryPolicy, TransientError

FAST = RetryPolicy(max_attempts=100_000, base_delay=0.0001, max_delay=0.002)
NO_SLEEP = dict(sleep=lambda d: None, rng=lambda: 0.5)


class FakeStore:
    def __init__(self, entities=None):
        self.lock = threading.Lock()
        self.versions = {"v0": {"entities": dict(entities or {})}}
        self.parents = {"v0": None}
        self.head, self.n, self.keys, self.commit_calls = "v0", 0, {}, 0

    def read_head(self):
        return self.head

    def entities(self, vid):
        return self.versions[vid]["entities"]

    def commit(self, payload, expect_parent, *, idempotency_key=None):
        with self.lock:                                   # the conditional UPDATE ... WHERE head = expect_parent
            self.commit_calls += 1
            if self.head != expect_parent:
                raise HeadMovedError(f"expected {expect_parent}, head is {self.head}")
            self.n += 1
            vid = f"v{self.n}"
            self.versions[vid], self.parents[vid], self.head = {"entities": dict(payload["entities"])}, expect_parent, vid
            if idempotency_key is not None:
                self.keys[idempotency_key] = vid
            return vid

    def find_by_key(self, key):
        return self.keys.get(key)

    def chain(self):
        out, v = [], self.head
        while v is not None:
            out.append(v)
            v = self.parents[v]
        return out[::-1]


def adder(store, eid, widen=0.0):
    """build/rebase for 'add one distinct entity': rebase merges disjoint additions, conflicts on a duplicate id."""

    def build(head):
        if widen:
            time.sleep(widen)                              # widen the read->commit window so writers really race
        return {"entities": {**store.entities(head), eid: eid}, "mine": {eid: eid}}

    def rebase(payload, old, new):
        base = store.entities(new)
        if eid in base:
            return Conflict("duplicate id", {"id": eid})
        return {"entities": {**base, **payload["mine"]}, "mine": payload["mine"]}

    return build, rebase


def writer(store, build, rebase=None, **kw):
    return OptimisticWriter(read_head=store.read_head, build=build, commit=store.commit, rebase=rebase,
                            find_by_key=store.find_by_key, policy=kw.pop("policy", FAST), **kw)


def test_16_threads_x_25_commits_are_linearizable_with_no_lost_update():
    store, errors, results = FakeStore(), [], []
    barrier = threading.Barrier(16)

    def worker(t):
        try:
            barrier.wait()
            for j in range(25):
                b, r = adder(store, f"t{t}-{j}", widen=0.0002)
                results.append(writer(store, b, r).write())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(16)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(120)
    assert not errors, errors

    expected = {f"t{t}-{j}" for t in range(16) for j in range(25)}
    chain = store.chain()
    assert chain[0] == "v0" and len(chain) == 1 + 400, "history is one parent chain, one version per successful commit"
    assert len(store.versions) == 401, "no orphan or branch versions"
    assert set(store.entities(store.head)) == expected and len(store.entities(store.head)) == 400
    assert {r.version_id for r in results} == set(chain[1:]) and len(results) == 400
    # every version added exactly its writer's one entity on top of its parent
    for v in chain[1:]:
        assert len(store.entities(v)) == len(store.entities(store.parents[v])) + 1
    dist = Counter(r.attempts for r in results)
    print("\nattempts distribution:", dict(sorted(dist.items())), "rebased:", sum(r.rebased for r in results))
    assert sum(r.attempts for r in results) > 400 and sum(r.rebased for r in results) > 0, "no contention occurred"
    assert all(r.rebased == (r.attempts > 1) and len(r.heads) == r.attempts for r in results)


def test_same_field_edit_exactly_one_wins_the_other_gets_rebase_conflict():
    store = FakeStore({"E": {"x": 0}})
    barrier, out = threading.Barrier(2), {}

    def make(name, value):
        def build(head):
            barrier.wait(5)                                 # both read v0 before either commits
            return {"entities": {**store.entities(head), "E": {"x": value}}, "mine": value}

        def rebase(payload, old, new):
            old_x, new_x = store.entities(old)["E"]["x"], store.entities(new)["E"]["x"]
            if new_x != old_x and new_x != payload["mine"]:
                return Conflict("same field edited", {"field": "E.x", "theirs": new_x, "mine": payload["mine"]})
            return {"entities": {**store.entities(new), "E": {"x": payload["mine"]}}, "mine": payload["mine"]}

        def run():
            try:
                out[name] = writer(store, build, rebase).write()
            except Exception as exc:  # noqa: BLE001
                out[name] = exc
        return run

    threads = [threading.Thread(target=make("a", 1)), threading.Thread(target=make("b", 2))]
    for th in threads:
        th.start()
    for th in threads:
        th.join(30)
    winners = [n for n, r in out.items() if not isinstance(r, Exception)]
    losers = [n for n, r in out.items() if isinstance(r, RebaseConflict)]
    assert len(winners) == 1 and len(losers) == 1, out
    exc = out[losers[0]]
    assert exc.code == "rebase_conflict" and exc.http_status == 409 and exc.conflict.reason == "same field edited"
    assert exc.old_head == "v0" and exc.new_head == "v1"
    assert store.chain() == ["v0", "v1"], "the loser committed nothing"
    assert store.entities(store.head)["E"]["x"] == {"a": 1, "b": 2}[winners[0]]


def test_default_rebase_rebuilds_from_the_new_head():
    store = FakeStore()
    moved = []

    def commit(payload, expect_parent, *, idempotency_key=None):
        if not moved:                                       # someone else commits first
            moved.append(store.commit({"entities": {"other": 1}}, store.head))
        return store.commit(payload, expect_parent)

    b, _ = adder(store, "mine")
    res = OptimisticWriter(read_head=store.read_head, build=b, commit=commit, policy=FAST).write()
    assert res.rebased and res.attempts == 2 and res.heads == ("v0", "v1") and res.parent == "v1"
    assert set(store.entities(store.head)) == {"other", "mine"}


def test_unknown_outcome_inside_the_call_returns_the_first_commit_exactly_once():
    store = FakeStore()
    b, r = adder(store, "x")
    state = {"lied": False}

    def commit(payload, expect_parent, *, idempotency_key=None):
        vid = store.commit(payload, expect_parent, idempotency_key=idempotency_key)
        if not state["lied"]:
            state["lied"] = True
            raise TransientError("connection dropped after commit")   # the commit landed; the writer is told it failed
        return vid

    res = OptimisticWriter(read_head=store.read_head, build=b, commit=commit, rebase=r,
                           find_by_key=store.find_by_key, policy=FAST).write(idempotency_key="k1")
    assert res.replayed and res.version_id == store.head == "v1"
    assert store.chain() == ["v0", "v1"], "HEAD advanced exactly once"


def test_caller_retry_after_an_unknown_outcome_detects_its_earlier_success():
    store = FakeStore()
    b, r = adder(store, "x")
    state = {"lied": False}

    def commit(payload, expect_parent, *, idempotency_key=None):
        vid = store.commit(payload, expect_parent, idempotency_key=idempotency_key)
        if not state["lied"]:
            state["lied"] = True
            raise ConnectionResetError("process told the request failed")  # fatal to the writer: surfaces to the caller
        return vid

    w = OptimisticWriter(read_head=store.read_head, build=b, commit=commit, rebase=r,
                         find_by_key=store.find_by_key, policy=FAST)
    with pytest.raises(ConnectionResetError):
        w.write(idempotency_key="k2")
    again = w.write(idempotency_key="k2")                   # the caller retries with the same key
    assert again.replayed and again.attempts == 0 and again.version_id == "v1"
    assert store.chain() == ["v0", "v1"] and store.commit_calls == 1


def test_transient_failure_without_the_idempotency_guard_is_raised_not_retried():
    store = FakeStore()
    b, r = adder(store, "x")
    calls = []

    def commit(payload, expect_parent, *, idempotency_key=None):
        calls.append(1)
        raise TransientError("unknown outcome")

    with pytest.raises(TransientError):
        OptimisticWriter(read_head=store.read_head, build=b, commit=commit, rebase=r, policy=FAST).write()
    assert len(calls) == 1


def test_fatal_errors_are_never_retried():
    store = FakeStore()
    b, r = adder(store, "x")
    calls = []

    def commit(payload, expect_parent, *, idempotency_key=None):
        calls.append(1)
        raise ValueError("validation failed")

    with pytest.raises(ValueError):
        OptimisticWriter(read_head=store.read_head, build=b, commit=commit, rebase=r, policy=FAST).write()
    assert len(calls) == 1


def test_retry_budget_and_deadline_bound_the_loop():
    store = FakeStore()
    b = lambda head: {"entities": {}}  # noqa: E731 -- the head here is a fake string, not a stored version

    def always_moved(payload, expect_parent, *, idempotency_key=None):
        raise HeadMovedError("moved")

    pol = RetryPolicy(max_attempts=3, **NO_SLEEP)
    with pytest.raises(RetryExhausted) as ei:
        OptimisticWriter(read_head=lambda: store.head + "!", build=b, commit=always_moved,
                         rebase=lambda p, o, n: p, policy=pol).write()
    assert ei.value.reason == "max_attempts" and ei.value.attempts == 3 and isinstance(ei.value.last, HeadMovedError)

    ticks = iter(range(0, 1000))
    pol = RetryPolicy(max_attempts=50, deadline=2.5, clock=lambda: float(next(ticks)), sleep=lambda d: None, rng=lambda: 0.0)
    with pytest.raises(RetryExhausted) as ei:
        OptimisticWriter(read_head=lambda: store.head + "!", build=b, commit=always_moved,
                         rebase=lambda p, o, n: p, policy=pol).write()
    assert ei.value.reason == "deadline" and ei.value.attempts < 50


def test_async_callables_and_awrite_work():
    store = FakeStore()
    b, r = adder(store, "x")

    async def a_head():
        return store.read_head()

    async def a_commit(payload, expect_parent, *, idempotency_key=None):
        await asyncio.sleep(0)
        return store.commit(payload, expect_parent)

    res = asyncio.run(OptimisticWriter(read_head=a_head, build=b, commit=a_commit, rebase=r, policy=FAST).awrite())
    assert res.version_id == "v1" and res.attempts == 1 and not res.rebased


def test_throughput_guard_single_process():
    store = FakeStore()
    n = 1000

    async def run():
        for i in range(n):
            b, r = adder(store, f"e{i}")
            await writer(store, b, r).awrite()

    t0 = time.perf_counter()
    asyncio.run(run())
    rate = n / (time.perf_counter() - t0)
    print(f"\nthroughput: {rate:.0f} commits/s (fake store, single process, uncontended)")
    assert len(store.chain()) == n + 1
    assert rate >= 100, f"{rate:.0f} commits/s (target >= 200; 100 is the contended-CI floor)"
