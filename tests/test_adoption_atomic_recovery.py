"""RecoveryRunner over fake ports, and a property test of random begin/stage/commit/crash/recover interleavings."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from adoption.atomic import (
    FenceGuard,
    IntentRecord,
    IntentStore,
    Journal,
    LeaseHeldError,
    LeaseManager,
    Owner,
    RecoveryRunner,
    Stage,
    StaleFenceError,
)
from adoption.errors import AdoptionError


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakePorts:
    """In-memory store/DB/liveness. `quarantine` can be told to fail for chosen versions."""

    def __init__(self, leases: LeaseManager):
        self.leases = leases
        self.mirrored: set[str] = set()
        self.in_store: set[str] = set()
        self.quarantined: list[str] = []
        self.heads: dict[str, str | None] = {}
        self.dead_owners: set[str] = set()
        self.fail: set[str] = set()
        self.fenced: list[str] = []
        self.on_quarantine = lambda vid: None
        self.on_fence = lambda world, token: None

    def mirror_exists(self, vid):
        return vid in self.mirrored

    def store_has(self, vid):
        return vid in self.in_store

    def quarantine(self, vid):
        if vid in self.fail:
            raise OSError("disk says no")
        self.on_quarantine(vid)
        self.in_store.discard(vid)
        self.quarantined.append(vid)

    def head_of(self, world_id):
        return self.heads.get(world_id)

    def liveness(self, owner):
        return owner.key not in self.dead_owners

    def lease_live(self, world_id, token):
        return self.leases.is_live(world_id, token)

    def fence(self, world_id, token):
        self.on_fence(world_id, token)
        self.fenced.append(world_id)
        self.leases.revoke(world_id, token)


class Env:
    def __init__(self, root: Path):
        self.clock = Clock()
        self.leases = LeaseManager(root / "leases", self.clock, fsync=False)
        self.intents = IntentStore(root / "intents", fsync=False)
        self.journal = Journal(root / "journal.jsonl", clock=self.clock, fsync=False)
        self.ports = FakePorts(self.leases)
        self.n = 0

    def runner(self, run_id="run-1", **kw):
        return RecoveryRunner(self.intents, self.journal, self.ports, run_id=run_id, clock=self.clock, **kw)

    def intent(self, *, world="wld_1", owner=True, lease_ttl=None, stage=Stage.STORED, stored=True, age=1000.0):
        """Write an intent as a (possibly dead) adopter would have left it."""
        self.n += 1
        vid = f"v-{self.n:03d}"
        o = Owner("h", self.n, "s", "i") if owner else None
        lease = self.leases.acquire(world, o.key, lease_ttl) if lease_ttl else None
        created = self.clock.t - age
        from datetime import datetime, timezone
        iso = datetime.fromtimestamp(created, timezone.utc).replace(tzinfo=None).isoformat()
        self.intents.create(IntentRecord(vid, world, None, iso, o, lease, stage))
        if stored:
            self.ports.in_store.add(vid)
        return vid, o, lease


@pytest.fixture()
def env(tmp_path):
    return Env(tmp_path)


def decisions(report):
    return [(d["version"], d["action"], d["reason"]) for d in report["decisions"]]


def test_a_dry_run_equals_the_execution_and_changes_nothing(env):
    v_orphan, o1, _ = env.intent()
    env.ports.dead_owners.add(o1.key)
    v_adopted, o2, _ = env.intent()
    env.ports.dead_owners.add(o2.key)
    env.ports.mirrored.add(v_adopted)
    v_never, o3, _ = env.intent(stored=False)
    env.ports.dead_owners.add(o3.key)
    plan = env.runner().plan()
    assert plan["dry_run"] and env.ports.quarantined == [] and env.journal.entries() == []
    assert len(env.intents.scan()[0]) == 3
    done = env.runner().execute()
    assert decisions(plan) == decisions(done) and not done["dry_run"]
    assert (done["quarantined"], done["cleared"], done["cleared_stale"]) == ([v_orphan], [v_adopted], [v_never])
    assert env.ports.quarantined == [v_orphan] and env.intents.scan() == ([], [])


def test_a_second_run_changes_nothing_and_journals_nothing(env):
    for _ in range(3):
        _, o, _ = env.intent()
        env.ports.dead_owners.add(o.key)
    env.runner().execute()
    entries = env.journal.entries()
    again = env.runner("run-2").execute()
    assert again["decisions"] == [] and not again["quarantined"] and not again["errors"]
    assert env.journal.entries() == entries and len(env.ports.quarantined) == 3


def test_one_failing_port_leaves_only_that_intent_and_the_next_run_finishes_it(env):
    vids = []
    for _ in range(3):
        v, o, _ = env.intent()
        env.ports.dead_owners.add(o.key)
        vids.append(v)
    env.ports.fail.add(vids[1])
    report = env.runner().execute()
    assert report["quarantined"] == [vids[0], vids[2]]
    assert [e["version"] for e in report["errors"]] == [vids[1]] and "OSError" in report["errors"][0]["error"]
    assert [r.version_id for r in env.intents.scan()[0]] == [vids[1]], "only the failed intent is left"
    outcomes = [(e["version_id"], e["outcome"]) for e in env.journal.entries()]
    assert (vids[1], "recovery_error") in outcomes
    env.ports.fail.clear()
    again = env.runner("run-2").execute()
    assert again["quarantined"] == [vids[1]] and env.intents.scan() == ([], [])


def test_a_live_owner_is_never_quarantined_but_a_dead_one_is(env):
    v, o, _ = env.intent()                                           # owner alive, no lease: a worker mid-adoption
    report = env.runner().execute()
    assert report["quarantined"] == [] and [w["version"] for w in report["waiting"]] == [v]
    assert env.ports.quarantined == [] and env.journal.entries() == [] and len(env.intents.scan()[0]) == 1
    env.ports.dead_owners.add(o.key)
    assert env.runner("run-2").execute()["quarantined"] == [v]


def test_a_live_lease_waits_and_an_expired_one_is_quarantined_and_fenced(env):
    v, o, lease = env.intent(lease_ttl=60)
    guard = FenceGuard(env.leases.highest_seen)
    assert env.runner().execute()["waiting"][0]["version"] == v
    env.clock.t += 61                                                # expired, though the pid is still alive (zombie)
    report = env.runner("run-2").execute()
    assert report["quarantined"] == [v] and env.ports.fenced == ["wld_1"]
    with pytest.raises(StaleFenceError):
        guard.check("wld_1", lease.token)                            # the zombie's late HEAD move is refused


def test_inconsistent_evidence_is_escalated_not_guessed(env):
    v, o, _ = env.intent()
    env.ports.dead_owners.add(o.key)
    env.ports.heads["wld_1"] = v                                     # HEAD names it, but the DB has no mirror
    report = env.runner().execute()
    assert [e["reason"] for e in report["escalated"]] == ["head_without_mirror"]
    assert env.ports.quarantined == [] and len(env.intents.scan()[0]) == 1
    assert env.journal.entries()[0]["reason"] == "escalate:head_without_mirror"


def test_a_live_adoption_past_the_ceiling_is_escalated_and_still_not_quarantined(env):
    v, _, _ = env.intent(age=7200)
    report = env.runner(ceiling_s=3600).execute()
    assert [e["reason"] for e in report["escalated"]] == ["live_over_ceiling"] and env.ports.quarantined == []
    assert report["waiting"] == []


def test_a_malformed_intent_is_reported_journalled_and_kept(env):
    (env.intents.dir).mkdir(parents=True, exist_ok=True)
    bad = env.intents.dir / "v-bad.json"
    bad.write_text("{oops")
    report = env.runner().execute()
    assert report["errors"][0]["version"] == "v-bad" and "IntentCorruptError" in report["errors"][0]["error"]
    assert bad.exists() and env.journal.entries()[0]["outcome"] == "recovery_error"


def test_oldest_first_and_the_journal_records_every_outcome_with_reason_and_actor(env):
    vids = []
    for age in (10, 5000, 300):                                       # created out of order
        v, o, _ = env.intent(age=age)
        env.ports.dead_owners.add(o.key)
        vids.append(v)
    seen: list[str] = []
    env.ports.on_quarantine = seen.append
    env.runner("run-7").execute()
    assert seen == [vids[1], vids[2], vids[0]], "oldest first"
    es = env.journal.entries()
    assert [(e["version_id"], e["outcome"], e["reason"], e["actor"]) for e in es] == [
        (v, "quarantined", "orphan_owner_dead", "run-7") for v in seen]
    assert env.journal.verify().ok


# ------------------------------------------------------------------------------------------ property test

OPS = ["begin", "begin", "advance", "advance", "advance", "commit", "commit", "finish", "crash", "crash_in_txn",
       "renew", "tick", "tick", "tick", "recover", "recover", "inconsistent"]


class Adopter:
    def __init__(self, vid, world, owner, lease):
        self.vid, self.world, self.owner, self.lease = vid, world, owner, lease
        self.stage, self.crashed, self.done = Stage.INTENT, False, False


def run_sequence(root: Path, ops):
    e = Env(root)
    guard = FenceGuard(e.leases.highest_seen)
    adopters: list[Adopter] = []
    moves: list[tuple[str, int, int]] = []
    violations: list[str] = []

    def check_not_live(a):
        if a and not a.crashed and e.leases.is_live(a.world, a.lease.token):
            violations.append(f"(c) {a.vid} parked while its owner was live")

    def quarantine(vid):
        if vid in e.ports.mirrored:
            violations.append(f"(a) {vid} quarantined while mirrored")
        check_not_live(next((x for x in adopters if x.vid == vid), None))

    e.ports.on_quarantine = quarantine
    e.ports.on_fence = lambda world, token: check_not_live(
        next((x for x in adopters if x.world == world and x.lease.token == token), None))

    def abandon(a):
        a.done = True
        e.intents.remove(a.vid)
        if a.vid in e.ports.in_store and a.vid not in e.ports.mirrored:
            e.ports.in_store.discard(a.vid)
            e.ports.quarantined.append(a.vid)
        e.leases.release(a.world, a.lease.token)
        e.journal.append(a.vid, a.world, "abandoned", "in_process_failure", a.owner.key)

    def live(i):
        a = adopters[i % len(adopters)] if adopters else None
        return a if a and not a.crashed and not a.done else None

    for op, i in ops:
        if op == "begin":
            world = f"wld_{i % 2}"
            owner = Owner("h", len(adopters), "s", "i")
            try:
                lease = e.leases.acquire(world, owner.key, 60)
            except LeaseHeldError:
                continue
            vid = f"v-{len(adopters):03d}"
            e.intents.create(IntentRecord(vid, world, None, "2026-01-01T00:00:00", owner, lease, Stage.INTENT))
            adopters.append(Adopter(vid, world, owner, lease))
        elif op == "tick":
            e.clock.t += (5, 40, 70, 70)[i % 4]
        elif op == "recover":
            report = e.runner(f"run-{len(e.journal.entries())}").execute()
            assert not report["errors"], report["errors"]
        elif op == "inconsistent":
            a = adopters[i % len(adopters)] if adopters else None
            if a and a.vid in e.ports.in_store and a.vid not in e.ports.mirrored:
                e.ports.heads[a.world] = a.vid
        elif (a := live(i)) is None:
            continue
        elif op == "crash":
            a.crashed = True
            e.ports.dead_owners.add(a.owner.key)
        elif op == "renew":
            try:
                e.leases.renew(a.world, a.lease.token, 60)
            except AdoptionError:
                pass
        else:
            try:
                if op == "advance" and a.stage in (Stage.INTENT, Stage.STORED):
                    nxt = Stage.STORED if a.stage is Stage.INTENT else Stage.VERIFIED
                    if nxt is Stage.STORED:
                        e.ports.in_store.add(a.vid)
                    e.intents.record_stage(a.vid, nxt, expect_prior_stage=a.stage)
                    a.stage = nxt
                elif op in ("commit", "crash_in_txn") and a.stage is Stage.VERIFIED:
                    if op == "crash_in_txn":                  # the DB transaction died: nothing it did persisted
                        e.intents.record_stage(a.vid, Stage.HEAD_MOVED, expect_prior_stage=Stage.VERIFIED)
                        a.stage = Stage.HEAD_MOVED
                        a.crashed = True
                        e.ports.dead_owners.add(a.owner.key)
                        continue
                    guard.check(a.world, a.lease.token)       # the fence predicate of the HEAD UPDATE
                    if a.vid not in e.ports.in_store:         # the guard is the last line: it must have refused
                        violations.append(f"(e) the fence admitted a HEAD move for parked version {a.vid}")
                    moves.append((a.vid, a.lease.token, e.leases.highest_seen(a.world)))
                    e.intents.record_stage(a.vid, Stage.HEAD_MOVED, expect_prior_stage=Stage.VERIFIED)
                    e.ports.heads[a.world] = a.vid
                    e.ports.mirrored.add(a.vid)
                    e.intents.record_stage(a.vid, Stage.MIRRORED, expect_prior_stage=Stage.HEAD_MOVED)
                    a.stage = Stage.MIRRORED
                elif op == "finish" and a.stage is Stage.MIRRORED:
                    e.intents.remove(a.vid)
                    e.leases.release(a.world, a.lease.token)
                    a.done = True
            except AdoptionError:                             # fenced out, or recovery already took the intent
                if a.vid in e.ports.mirrored:
                    a.done = True
                else:
                    abandon(a)

    # settle: every adopter dies, every lease expires, recovery runs to a fixed point
    e.ports.dead_owners.update(x.owner.key for x in adopters)
    e.clock.t += 10_000
    e.runner("settle-1").execute()
    last = e.runner("settle-2").execute()

    for vid in e.ports.quarantined:
        assert vid not in e.ports.mirrored, f"(a) {vid} is both adopted and quarantined"
    assert not violations, violations
    outcome = {}
    for entry in e.journal.entries():
        outcome.setdefault(entry["version_id"], set()).add(entry["outcome"])
    for vid, seen in outcome.items():
        assert not {"adopted", "quarantined"} <= seen, f"(b) {vid}: {seen}"
    for vid, token, highest in moves:
        assert token >= highest, f"(d) {vid} moved HEAD with token {token} < max_seen {highest}"
    for world, head in e.ports.heads.items():
        assert head not in e.ports.quarantined, f"HEAD of {world} names a quarantined version"
    assert not last["quarantined"] and not last["cleared"] and not last["errors"], "recovery did not converge"
    assert e.journal.verify().ok


def test_random_interleavings_never_violate_the_adoption_invariants():
    hypothesis = pytest.importorskip("hypothesis")
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=600, deadline=None, derandomize=True,
                         suppress_health_check=list(hypothesis.HealthCheck))
    @hypothesis.given(st.lists(st.tuples(st.sampled_from(OPS), st.integers(0, 7)), min_size=8, max_size=80))
    def prop(ops):
        with tempfile.TemporaryDirectory() as d:
            run_sequence(Path(d), ops)

    prop()


def test_a_scripted_zombie_cannot_move_head_after_recovery_took_its_version():
    with tempfile.TemporaryDirectory() as d:
        e = Env(Path(d))
        v, o, lease = e.intent(stage=Stage.VERIFIED, lease_ttl=60)
        e.clock.t += 120                                            # the adopter froze; its lease ran out
        assert e.runner().execute()["quarantined"] == [v]
        with pytest.raises(StaleFenceError):
            FenceGuard(e.leases.highest_seen).check("wld_1", lease.token)
        assert lease.token < e.leases.highest_seen("wld_1")
