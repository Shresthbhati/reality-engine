"""Bridge between the application database and the real, computational
WorldStore (worldstore/store.py).

WorldStore is the source of truth for version *content and lineage* -- it
already persists immutable, content-addressed, hash-verified WorldIR
snapshots with real structural diffs. The application database's
WorldVersion table is a queryable *mirror* of that lineage, kept in sync
by `commit_version` (the only write path) and `resync_versions` (the read
path, guarding against the CLI writing into the same store root outside
this process).

World.current_version_id is the one mutable "HEAD" pointer per world --
WorldStore itself has no such concept, only a DAG via parents/ancestors.
It only ever moves through `commit_version`.

Adoption protocol (two systems that cannot commit atomically):

    intent file -> WorldStore version -> read-back verification -> DB (HEAD + mirror row, ONE transaction)
    -> intent cleared

A version that was written but never adopted (the process died, or any step failed) is an ORPHAN. It is moved to
the store's ``quarantine/`` -- immediately on an in-process fault, or by `reconcile_adoptions` at startup after a
hard kill -- so it is never mirrored as a phantom version and a retry never duplicates it. Versions written by
anything that does not use this protocol (the CLI) have no intent and stay legitimate history.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.models import World, WorldVersion, utcnow
from apps.api.storage import store_bytes
from world_ir.world_v1 import WorldIR
from worldstore.store import WorldStore, WorldStoreError, _atomic_write_text

log = logging.getLogger(__name__)


class ConcurrentModificationError(RuntimeError):
    """HEAD moved between a writer's base read and its adopt attempt.

    Carries the orphaned (saved but never adopted) version id so callers
    can report honestly. Retrying after reloading HEAD converges: the
    retry either dedups (identical content) or chains onto the new HEAD.
    """

    def __init__(self, *, expected_parent: str | None, current_head: str | None, orphan_version_id: str):
        self.expected_parent = expected_parent
        self.current_head = current_head
        self.orphan_version_id = orphan_version_id
        super().__init__(
            f"HEAD moved during commit (expected '{expected_parent}', "
            f"now '{current_head}'); version '{orphan_version_id}' was "
            "saved but not adopted -- reload HEAD and retry"
        )


class AdoptionVerificationError(RuntimeError):
    """The version just written does not read back with clean hashes: it is never adopted."""


def _canonical_bytes(world: WorldIR) -> bytes:
    """Byte-identical to what WorldStore.save_version persists."""
    return json.dumps(world.to_dict(), sort_keys=True).encode("utf-8")

_stores: dict[str, WorldStore] = {}


def worldstore_root() -> Path:
    root = os.environ.get("WORLDSTORE_ROOT")
    return Path(root) if root else Path("./data/worldstore")


def get_store() -> WorldStore:
    """One cached WorldStore per root. A single global silently served a
    stale root after WORLDSTORE_ROOT changed (multi-tenant processes,
    tests), making reads/reconciliations hit the wrong store -- a
    cross-world data leak by misdirection. Keying by resolved root keeps
    the single-entry fast path for production while staying correct."""
    key = str(worldstore_root().resolve())
    store = _stores.get(key)
    if store is None:
        store = WorldStore(worldstore_root())
        _stores[key] = store
    return store


def load_worldir_from_store(world: World, version_id: str | None = None) -> WorldIR | None:
    """Load WorldIR from WorldStore for a World (current or specified version)."""
    vid = version_id or world.current_version_id
    if not vid:
        return None
    try:
        return get_store().load_version(vid)
    except Exception:
        return None


def _mirror_row(stored, *, report: dict | None = None,
                 points_artifact_uri: str | None = None,
                 cameras_artifact_uri: str | None = None,
                 label: str | None = None) -> WorldVersion:
    return WorldVersion(
        id=stored.version_id,
        world_id=stored.world_id,
        parent_version_id=stored.parent,
        label=label or ("as-built" if stored.parent is None else None),
        artifact_uri=stored.artifact_uri,
        artifact_hash=stored.artifact_hash,
        source_session_ids=list(stored.source_session_ids),
        changed_entity_ids=list(stored.changed_entity_ids),
        changed_geometry_ids=list(stored.changed_geometry_ids),
        report=report,
        points_artifact_uri=points_artifact_uri,
        cameras_artifact_uri=cameras_artifact_uri,
    )


def _intent_dir() -> Path:
    return worldstore_root() / "adoption-intents"


def _adoption_hook(stage: str) -> None:
    """Fault-injection seam: called at each adoption boundary ("intent", "stored", "verified", "committed").
    A no-op in production; tests replace it to kill the adoption at an exact stage."""


def begin_adoption(world_id: str, parent: str | None) -> str:
    """Allocate the version id and record the intent BEFORE anything is written to the WorldStore."""
    vid = f"v-{uuid.uuid4().hex[:12]}"
    d = _intent_dir()
    d.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(d / f"{vid}.json", json.dumps(
        {"world_id": world_id, "version_id": vid, "parent": parent, "created_at": utcnow().isoformat()}))
    _adoption_hook("intent")
    return vid


def finish_adoption(vid: str) -> None:
    (_intent_dir() / f"{vid}.json").unlink(missing_ok=True)


def abandon_adoption(vid: str) -> None:
    """The adoption failed in-process: the version (if it was written) never became history."""
    try:
        get_store().quarantine_version(vid)
    except ValueError:                      # never written (the failure came first): nothing to quarantine
        pass
    except Exception:                       # noqa: BLE001 -- the intent stays; startup recovery retries the quarantine
        log.exception("could not quarantine abandoned version %s now", vid)
        return
    finish_adoption(vid)


async def reconcile_adoptions(db: AsyncSession) -> dict:
    """Resolve every adoption intent a dead process left behind (run at startup, before the worker starts).

    * the DB mirrors the version  -> it WAS adopted; only the stale intent is cleared
    * the DB has no such version  -> it never was; the orphan is quarantined (not deleted)
    Idempotent. Per-intent failures are reported, never raised, and leave that intent for the next run."""
    out: dict = {"quarantined": [], "cleared": [], "errors": []}
    d = _intent_dir()
    if not d.is_dir():
        return out
    store = get_store()
    for path in sorted(d.glob("v-*.json")):
        vid = path.stem
        try:
            if await db.get(WorldVersion, vid) is not None:
                path.unlink(missing_ok=True)
                out["cleared"].append(vid)
                continue
            try:
                store.quarantine_version(vid)
                out["quarantined"].append(vid)
            except ValueError:               # the version was never written
                pass
            path.unlink(missing_ok=True)
        except Exception as exc:             # noqa: BLE001
            out["errors"].append({"version": vid, "error": f"{type(exc).__name__}: {exc}"})
    if out["quarantined"]:
        log.warning("quarantined %d orphaned (never adopted) version(s): %s", len(out["quarantined"]),
                    out["quarantined"])
    return out


def _pending_intents() -> set[str]:
    d = _intent_dir()
    return {p.stem for p in d.glob("v-*.json")} if d.is_dir() else set()


async def commit_version(
    db: AsyncSession,
    *,
    world_id: str,
    world: WorldIR,
    parent: str | None,
    source_session_ids: list[str] | None = None,
    points: bytes | None = None,
    cameras: bytes | None = None,
    report: dict | None = None,
    expect_parent: str | None = None,
    label: str | None = None,
    allow_branch: bool = False,
    before_commit=None,
) -> WorldVersion:
    """Save a new WorldStore version and advance this World's HEAD.

    WorldStore (filesystem) is written first -- immutable and safe to
    leave orphaned on a crash. The DB mirror row + HEAD pointer commit
    second, so a crash between the two steps never leaves a DB row
    pointing at a version that doesn't exist on disk.

    WorldStore scopes StoredVersion.world_id by the WorldIR's own `id`
    field, not the caller's application `world_id` -- these are two
    different identifier spaces unless explicitly unified. commit_version
    is the single place that enforces `world.id == world_id`, so every
    later lookup (resync_versions, the CLI's `reality store list`) can
    filter WorldStore's on-disk versions by the application world_id
    directly.

    Duplicate requests with byte-identical content return the already
    adopted parent version instead of minting a duplicate. HEAD advances
    only if it still holds the claimed base (one atomic conditional
    UPDATE, including an IS NULL claim for first versions); a concurrent
    mover wins and this call raises ConcurrentModificationError -- never
    a silent last-writer-wins overwrite. When `expect_parent` is omitted an
    explicit `parent` is claimed as the expected HEAD (a stale parent
    conflicts instead of rebasing); when `parent` is omitted too, the
    current HEAD is claimed, so concurrent first-writers converge through
    retry (dedup if identical, chain otherwise) instead of racing blind
    adopts.
    """
    world.id = world_id
    store = get_store()
    new_bytes = _canonical_bytes(world)
    if expect_parent is None:
        if parent is not None:
            # The caller's `parent` is the HEAD they based their work on. A
            # concurrent mover may have advanced HEAD since then; the predicate
            # below rejects the write unless HEAD still equals what the caller
            # expected, preventing a silent last-writer-wins overwrite (and
            # never silently rebasing onto the newer HEAD).
            expect_parent = parent
        else:
            # No base claimed by the caller: claim the current HEAD (the
            # documented contract), atomically, via the same conditional
            # UPDATE below. Two concurrent parent=None writers that both
            # read HEAD=H race on `current_version_id == H`; exactly one
            # moves HEAD, the loser raises ConcurrentModificationError
            # instead of overwriting. With no HEAD yet, expect_parent stays
            # None and the IS NULL claim below arbitrates first writers.
            head_row = await db.get(World, world_id)
            head_now = head_row.current_version_id if head_row is not None else None
            if head_now is not None:
                parent = head_now
                expect_parent = head_now
    if parent is not None:
        try:
            parent_world = store.load_version(parent)
        except Exception:
            parent_world = None
        if parent_world is not None and _canonical_bytes(parent_world) == new_bytes:
            row = await db.get(WorldVersion, parent)
            if row is not None and row.world_id == world_id:
                if label is not None and row.label != label:
                    pass
                else:
                    if before_commit is not None:
                        await before_commit(row.id)
                        await db.commit()
                    return row
            # Mirror missing or diverged: fall through and save (safe).

    vid = begin_adoption(world_id, parent)
    head_moved = False
    row: WorldVersion | None = None
    try:
        stored = store.save_version(
            world, parent=parent, version_id=vid, source_session_ids=source_session_ids
        )
        _adoption_hook("stored")
        # The DB may only ever name a version the store can reconstruct: prove it BEFORE the pointer moves.
        failures = store.verify_version(vid)
        if failures:
            raise AdoptionVerificationError(
                f"version '{vid}' failed read-back verification: " + "; ".join(f["reason"] for f in failures))
        _adoption_hook("verified")

        points_uri = None
        if points is not None:
            digest, _ = store_bytes(points)
            points_uri = f"sha256://{digest}"
        cameras_uri = None
        if cameras is not None:
            digest, _ = store_bytes(cameras)
            cameras_uri = f"sha256://{digest}"

        if allow_branch:
            head_predicate = True
        elif expect_parent is not None:
            head_predicate = World.current_version_id == expect_parent
        else:
            # No base claimed (first version racing another first version):
            # adopt only onto an empty HEAD.
            head_predicate = World.current_version_id.is_(None)
        adopted = await db.execute(
            update(World)
            .where(World.id == world_id, head_predicate)
            .values(current_version_id=stored.version_id, updated_at=utcnow())
        )
        if adopted.rowcount == 0:
            current = await db.get(World, world_id)
            if current is not None:
                # The identity map may hold this World's row from an earlier
                # read in this session (and the failed UPDATE's session sync
                # may have mutated it): refresh so current_head names the
                # winner's HEAD, not a stale or self-referential value.
                await db.refresh(current)
            raise ConcurrentModificationError(
                expected_parent=expect_parent,
                current_head=current.current_version_id if current else None,
                orphan_version_id=stored.version_id,
            )
        head_moved = True

        row = _mirror_row(
            stored, report=report,
            points_artifact_uri=points_uri, cameras_artifact_uri=cameras_uri,
            label=label,
        )
        db.add(row)
        if before_commit is not None:
            await before_commit(stored.version_id)  # the caller's own rows: same transaction as the HEAD move
        await db.commit()
    except Exception:
        # The HEAD move is still PENDING in the caller's open transaction, and the caller (the job runner) will
        # commit its own failure bookkeeping on this very session: undo the move first, or that commit would
        # persist an adoption that never completed. (No rollback: it would expire the caller's loaded objects.)
        if head_moved:
            try:
                if row is not None:
                    # still only pending in the session -> just forget it; already flushed (any statement
                    # autoflushes) -> delete it inside the same transaction
                    if row in db.new:
                        db.expunge(row)
                    else:
                        await db.execute(delete(WorldVersion).where(WorldVersion.id == vid))
                        if row in db:
                            db.expunge(row)
                await db.execute(
                    update(World).where(World.id == world_id, World.current_version_id == vid)
                    .values(current_version_id=expect_parent)
                )
            except Exception:  # noqa: BLE001 -- the transaction is already dead: nothing pending can persist
                log.warning("could not undo the pending HEAD move for %s (transaction already failed)", vid)
        abandon_adoption(vid)
        raise
    _adoption_hook("committed")
    finish_adoption(vid)
    await db.refresh(row)
    return row


async def nearest_report(db: AsyncSession, version_id: str | None, max_hops: int = 256) -> dict:
    """The reconstruction report that describes `version_id`'s content.

    A correction commit creates a version row with no report of its own (nothing was reconstructed), but its content
    still derives from the nearest ancestor that has one. Rebuild arbitration and the status read the HEAD report;
    reading only the HEAD row made every corrected world look like it had no history, so a degraded rebuild was
    accepted over it and the status lost its model. Walks parents; {} when no ancestor has a report."""
    seen: set[str] = set()
    vid = version_id
    while vid and vid not in seen and len(seen) < max_hops:
        seen.add(vid)
        row = await db.get(WorldVersion, vid)
        if row is None:
            return {}
        if row.report:
            return dict(row.report)
        vid = row.parent_version_id
    return {}


async def get_current_worldir(db: AsyncSession, world_id: str) -> WorldIR | None:
    w = await db.get(World, world_id)
    if w is None or not w.current_version_id:
        return None
    return get_store().load_version(w.current_version_id)


async def get_current_version_row(db: AsyncSession, world_id: str) -> WorldVersion | None:
    w = await db.get(World, world_id)
    if w is None or not w.current_version_id:
        return None
    row = await db.get(WorldVersion, w.current_version_id)
    # A HEAD pointer naming another world's version must never serve
    # foreign content: treat as absent (callers answer 404/409), the same
    # ownership rule the direct version routes enforce.
    if row is not None and row.world_id != world_id:
        return None
    return row


async def resync_versions(db: AsyncSession, world_id: str) -> None:
    """Reconcile the DB mirror against WorldStore's on-disk versions for
    this world. The CLI (`reality store save`, `reality compile`) can
    write directly into the same store root outside this API process, so
    the mirror must never silently drift from what's actually on disk.

    ponytail: full-store list_versions() scan on every read, O(all
    versions across all worlds) -- fine at this milestone's scale; if the
    store grows large, add a world-scoped index instead of scanning here.
    """
    store = get_store()
    stored = [v for v in store.list_versions() if v.world_id == world_id]
    if not stored:
        return
    existing_ids = set(
        (
            await db.execute(
                select(WorldVersion.id).where(WorldVersion.world_id == world_id)
            )
        ).scalars().all()
    )
    pending = _pending_intents()      # in flight, or orphaned until recovery -- never a phantom version
    missing = [v for v in stored if v.version_id not in existing_ids and v.version_id not in pending]
    if not missing:
        return
    for v in missing:
        db.add(_mirror_row(v))
    await db.commit()


async def rollback_head(db: AsyncSession, world_id: str, target_version_id: str) -> WorldVersion:
    """Move this World's HEAD back to an EARLIER, intact version.

    Rollback model (explicit): history is never rewritten. Every version stays immutable; only the single
    mutable HEAD pointer moves. Evidence is never removed -- photographs that only later versions used
    simply stop being "in the current model" and are retried by the next reconstruction, which is a
    candidate compared against the rolled-back HEAD and chains onto it (parent = target).

    The persistent COLMAP state describes the version that was current BEFORE the rollback, not the
    target, so it must not be the base of the next incremental registration: it is set aside (renamed,
    never deleted) and the next reconstruction starts a fresh session.

    Refused (ValueError) when the target is unknown, foreign, unreadable or fails hash verification;
    ConcurrentModificationError when HEAD moved while rolling back.
    """
    world = await db.get(World, world_id)
    if world is None:
        raise ValueError(f"world {world_id} not found")
    head = world.current_version_id
    if head is None:
        raise ValueError("world has no version to roll back from")
    row = await db.get(WorldVersion, target_version_id)
    if row is None or row.world_id != world_id:
        raise ValueError(f"version '{target_version_id}' does not belong to world {world_id}")
    if target_version_id == head:
        return row
    failures = get_store().verify_version(target_version_id)
    if failures:
        raise ValueError("target version failed integrity verification: "
                         + "; ".join(f["reason"] for f in failures))
    # Order matters for crash safety: set the COLMAP base aside FIRST. A crash between the two steps then
    # leaves HEAD unchanged with no base (the next run merely rebuilds fully), never HEAD=target seeded by
    # the state of the version that was rolled back from.
    _set_aside_colmap_state(world_id)
    moved = await db.execute(
        update(World).where(World.id == world_id, World.current_version_id == head)
        .values(current_version_id=target_version_id, updated_at=utcnow())
    )
    if moved.rowcount == 0:
        current = await db.get(World, world_id)
        raise ConcurrentModificationError(
            expected_parent=head, current_head=current.current_version_id if current else None,
            orphan_version_id=target_version_id)
    await db.commit()
    return row


def _set_aside_colmap_state(world_id: str) -> None:
    """Rename (never delete) the world's committed COLMAP state so it cannot seed the next run."""
    import time

    current = worldstore_root() / "colmap-sessions" / world_id / "current"
    if current.exists():
        current.rename(current.with_name(f"superseded-by-rollback-{int(time.time())}"))


# ------------------------------------------------------------------------- user-supplied scale references


def _scale_ref_path(world_id: str) -> Path:
    return worldstore_root() / "scale-references" / f"{world_id}.json"


def list_scale_references(world_id: str) -> list[dict]:
    """The operator-measured distances recorded for this world (oldest first); [] when none."""
    try:
        data = json.loads(_scale_ref_path(world_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []


def add_scale_reference(world_id: str, evidence_id_a: str, evidence_id_b: str, distance_m: float,
                        method: str = "manual_measurement", model_distance: float | None = None,
                        unit_check_sep: float | None = None) -> dict:
    """Record one scale fact. Camera baseline: the same pair replaces its earlier entry (a corrected
    measurement). Model-space (known_length / prior_accepted_by_user): the camera pair only fingerprints
    the model unit; a new prior replaces the old one, known lengths accumulate (they are median-gated
    when applied). Validation is the scale module's own -- this never invents or rounds a value."""
    from reconstruction.scale import MODEL_SPACE_METHODS, PRIOR_ACCEPTED, ScaleReference

    ScaleReference(evidence_id_a, evidence_id_b, float(distance_m), method,
                   model_distance, unit_check_sep)                                  # raises ScaleAnchoringError
    ref = {"evidence_id_a": evidence_id_a, "evidence_id_b": evidence_id_b, "distance_m": float(distance_m),
           "method": method, "recorded_at": utcnow().isoformat()}
    if method in MODEL_SPACE_METHODS:
        ref["model_distance"] = float(model_distance)
        if unit_check_sep is not None:
            ref["unit_check_sep"] = float(unit_check_sep)
        refs = [r for r in list_scale_references(world_id)
                if not (method == PRIOR_ACCEPTED and r.get("method") == PRIOR_ACCEPTED)] + [ref]
    else:
        pair = frozenset((evidence_id_a, evidence_id_b))
        refs = [r for r in list_scale_references(world_id)
                if r.get("method") in MODEL_SPACE_METHODS
                or frozenset((r.get("evidence_id_a"), r.get("evidence_id_b"))) != pair] + [ref]
    path = _scale_ref_path(world_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(refs, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return ref


# ------------------------------------------------------------------------- user-declared camera


def _camera_path(world_id: str) -> Path:
    return worldstore_root() / "camera-declarations" / f"{world_id}.json"


def get_camera_declaration(world_id: str) -> dict | None:
    """The camera the operator declared for this world ({focal_length_35mm}|{hfov_deg}|{focal_px}), or None."""
    try:
        data = json.loads(_camera_path(world_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def set_camera_declaration(world_id: str, focal_length_35mm: float | None = None, hfov_deg: float | None = None,
                           focal_px: float | None = None) -> dict:
    """Record exactly one camera fact (replaces any earlier one). ValueError when none/several or out of range."""
    given = {k: float(v) for k, v in (("focal_length_35mm", focal_length_35mm), ("hfov_deg", hfov_deg),
                                      ("focal_px", focal_px)) if v is not None}
    if len(given) != 1:
        raise ValueError("give exactly one of focal_length_35mm, hfov_deg, focal_px")
    (key, val), = given.items()
    lo, hi = {"focal_length_35mm": (8.0, 600.0), "hfov_deg": (10.0, 150.0), "focal_px": (50.0, 100000.0)}[key]
    if not lo <= val <= hi:
        raise ValueError(f"{key} must lie in {lo}-{hi}")
    path = _camera_path(world_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(given), encoding="utf-8")
    os.replace(tmp, path)
    return given


def _scale_rejected_path(world_id: str) -> Path:
    return worldstore_root() / "scale-references" / f"{world_id}.rejected.json"


def list_rejected_suggestions(world_id: str) -> list[str]:
    """Suggestion keys the user rejected for this world (a rejection changes nothing else)."""
    try:
        data = json.loads(_scale_rejected_path(world_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(k) for k in data] if isinstance(data, list) else []


def reject_scale_suggestion(world_id: str, key: str) -> None:
    keys = list_rejected_suggestions(world_id)
    if key not in keys:
        keys.append(key)
    path = _scale_rejected_path(world_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keys), encoding="utf-8")


# ------------------------------------------------------------------------- permanent delete (purge)


def purge_world_store(world_id: str) -> dict:
    """Permanently remove one world's WorldStore versions, its per-world side files, and ONLY the store blobs
    nothing else references.

    Versions are matched by the ``world_id`` inside each record (live and quarantined). A blob (the world JSON or an
    ``artifact://<sha256>`` geometry it names) is deleted only if no remaining record -- of any world, live or
    quarantined -- still names it, so a duplicated world's shared geometry survives. If a remaining record's world
    cannot be read, no blob is deleted: it may name any of them. Runs under the store's sequence lock.
    Returns ``{"versions_removed", "blobs_removed", "blobs_kept_shared", "unreadable_versions"}``."""
    import re
    import shutil

    from worldstore.store import _ARTIFACT_URI_RE, _SequenceLock, _validate_version_id

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", world_id):
        raise ValueError(f"unsafe world id: {world_id!r}")
    store = get_store()
    root = store._root

    def read(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8"))

    unreadable: set[str] = set()

    def blob_refs(rec: dict) -> set[str]:
        refs = {rec["artifact_hash"]}
        try:
            refs.update(m.decode() for m in _ARTIFACT_URI_RE.findall(store._store.get(rec["artifact_uri"])))
        except Exception:   # noqa: BLE001 -- reported; a surviving one blocks every blob deletion
            unreadable.add(rec["version_id"])
        return refs

    qdir = root / "quarantine"
    with _SequenceLock(root):
        live = {p: read(p) for p in store._versions_dir.glob("v-*.json")}
        quar = {p: read(p) for p in qdir.glob("v-*.json")} if qdir.is_dir() else {}
        doomed = {p: r for d in (live, quar) for p, r in d.items() if r.get("world_id") == world_id}
        candidates: set[str] = set()
        for rec in doomed.values():
            candidates |= blob_refs(rec)
        keep: set[str] = set()
        for d in (live, quar):
            for p, rec in d.items():
                if p not in doomed:
                    keep |= blob_refs(rec)
        removed_ids = sorted(p.stem for p in doomed)
        for p in doomed:
            _validate_version_id(p.stem)
            p.unlink(missing_ok=True)
        if removed_ids:
            seq = root / "sequence.json"
            _atomic_write_text(seq, json.dumps([v for v in store._read_sequence(seq) if v not in set(removed_ids)]))
        unreadable -= set(removed_ids)  # a doomed world that cannot be read only leaks its geometry
        blobs_removed = []
        for digest in sorted(set() if unreadable else candidates - keep):
            store._store._path_for(digest).unlink(missing_ok=True)
            blobs_removed.append(digest)
    shutil.rmtree(root / "colmap-sessions" / world_id, ignore_errors=True)
    (root / "scale-references" / f"{world_id}.json").unlink(missing_ok=True)
    (root / "scale-references" / f"{world_id}.rejected.json").unlink(missing_ok=True)
    return {"versions_removed": removed_ids, "blobs_removed": blobs_removed,
            "blobs_kept_shared": sorted(candidates & keep), "unreadable_versions": sorted(unreadable)}
