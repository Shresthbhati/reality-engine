"""WorldStore (P12): persistent, versioned world storage.

The directive's done-when: "world survives process restarts". This
store makes a compiled world durable and recoverable:

- every save serializes the WorldIR to its canonical dict form and
  persists BOTH the serialized world and the artifact bytes it
  references (via the FileArtifactStore root) under a new version id;
- versions are IMMUTABLE: re-saving a version id is refused -- observed
  reality must remain recoverable, never silently overwritten;
- lineage: each version records its parent, so the chain
  V1 -> V2 -> V3 is queryable (world history is a DAG rooted at the
  first compile);
- integrity: `verify_version` re-checks every referenced artifact's
  bytes against its recorded hash (tamper/corruption detection);
- a fresh WorldStore instance over the same root reads everything
  back -- no in-memory state is required, which is exactly the
  "survives process restart" property.

Design rule honored (directive 21): the world schema it persists is
the existing canonical WorldIR v1 dict -- no competing schema.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from world_ir.artifact_store import FileArtifactStore

if TYPE_CHECKING:
    from world_ir.world_v1 import WorldIR


class WorldStoreError(ValueError):
    """WorldStore operation refused."""


#: Every version id this class has ever generated matches this shape
#: (`f"v-{uuid.uuid4().hex[:12]}"`), and every explicit id used across the
#: test suite is plain alnum/dash/underscore. `world_ir/artifact_store.py`'s
#: `FileArtifactStore.digest_of` already validates its own path-building
#: input (a content digest) against exactly this class of pattern before
#: it reaches the filesystem, with the same rationale: `version_id` here
#: is used directly in `self._versions_dir / f"{version_id}.json"`
#: (`save_version`, `_record`, and everything reading through `_record` --
#: `load_version`/`parents`/`ancestors`/`verify_version`), and an
#: unvalidated `../../outside/secret` segment resolves outside the store
#: root exactly like an unvalidated digest would.
_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


_ARTIFACT_URI_RE = re.compile(rb"artifact://([0-9a-f]{64})")


def _validate_version_id(version_id: str) -> None:
    if not _VERSION_ID_RE.match(version_id):
        raise WorldStoreError(
            f"invalid version id {version_id!r}: must match {_VERSION_ID_RE.pattern} "
            "-- refused before touching the filesystem"
        )


class _SequenceLock:
    """Cross-process, cross-thread mutex guarding the read-modify-write
    of sequence.json.

    Without this, two concurrent save_version() calls both read the
    same sequence, both append their own version id, and the second
    write clobbers the first's entry (lost update) -- and on Windows,
    concurrent os.replace() calls onto the same destination path can
    outright raise PermissionError (WinError 5) instead of silently
    losing data, so save_version() itself becomes flaky under
    concurrency, not just eventually-inconsistent. Reproduced with 20
    concurrent threads before this fix: 15/20 raised unhandled
    PermissionError.

    os.mkdir() is the primitive: directory creation is atomic on both
    POSIX and Windows (NTFS) -- exactly one concurrent caller succeeds,
    everyone else gets FileExistsError, which is what makes this a real
    mutex rather than a "hope for the best" retry. The bounded poll
    loop is backoff between *acquisition attempts*, not a substitute
    for correctness the way a bare `time.sleep()` before a racy write
    would be -- the lock itself is what's correct; the loop just waits
    for the current holder to release it.

    Lock staleness (a holder that crashed without releasing) is never
    silently overridden -- that would risk two processes believing
    they hold the same lock. Acquisition times out after `timeout`
    seconds and raises WorldStoreError explicitly, naming the stale
    lock directory so an operator can inspect and remove it."""

    def __init__(self, root: Path, timeout: float = 30.0, poll_interval: float = 0.02):
        self._path = root / ".sequence.lock"
        self._timeout = timeout
        self._poll_interval = poll_interval

    def __enter__(self) -> "_SequenceLock":
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                self._path.mkdir()
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise WorldStoreError(
                        f"could not acquire WorldStore sequence lock at "
                        f"{self._path} within {self._timeout}s -- another "
                        "writer is either still working or crashed while "
                        "holding it; if no other process is writing to "
                        "this store, remove the stale lock directory "
                        "manually and retry"
                    )
                time.sleep(self._poll_interval)

    def __exit__(self, *exc_info) -> None:
        self._path.rmdir()


def _atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` so a crash mid-write can never leave a
    truncated/partial file at `path`: write to a sibling temp file,
    fsync it, then os.replace() onto the final name. os.replace() is
    atomic on both POSIX and Windows NTFS -- readers of `path` always
    see either the previous complete content or the new complete
    content, never a partial write. Without this, a process crash
    during write_text() left a truncated JSON file that every future
    _record()/list_versions() call on that version would fail to
    parse (a corrupted store, not a "no partially committed world
    state" failure)."""
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        # On Windows os.replace() raises a TRANSIENT PermissionError when another handle (a concurrent writer, an
        # indexer or sync client such as OneDrive/Defender) briefly holds the target. Retry a bounded number of
        # times; a persistent failure still raises -- this never swallows a real error or weakens atomicity.
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class StoredVersion:
    version_id: str
    world_id: str
    parent: str | None
    artifact_uri: str
    artifact_hash: str
    #: Ids of entities/geometries that differ from `parent`'s saved world
    #: (empty for a root version with no parent). Computed once at save
    #: time via `world_ir.diff.diff_worlds` -- not recomputed on read, so
    #: it survives even if the parent version is later deleted/corrupted.
    #: Optional/defaulted so records written before this field existed
    #: still deserialize (`StoredVersion(**record)` in list_versions/
    #: verify_version) with an explicit "unknown" empty tuple rather than
    #: an error.
    changed_entity_ids: tuple = ()
    changed_geometry_ids: tuple = ()
    #: Ids of the evidence-acquisition Sessions this version's world was
    #: (re)compiled from, when the caller supplies them -- the "which raw
    #: captures does this version trace back to" provenance link.
    source_session_ids: tuple = ()


class WorldStore:
    def __init__(self, root):
        self._root = Path(root)
        self._versions_dir = self._root / "versions"
        self._versions_dir.mkdir(parents=True, exist_ok=True)
        self._store = FileArtifactStore(self._root / "artifacts")

    @property
    def artifacts(self) -> FileArtifactStore:
        """The content-addressed artifact store versions reference (geometry data); shared by every world in this store."""
        return self._store

    # ---- write ----

    def save_version(
        self,
        world: WorldIR,
        *,
        parent: str | None,
        version_id: str | None = None,
        source_session_ids: list[str] | None = None,
        enforce_policy: bool = False,
        payload_store=None,
    ) -> StoredVersion:
        if enforce_policy:
            # Persistence blocks only on integrity failures (dangling references, payloads that are missing, corrupt
            # or undecodable, broken derivation); implausible or incomplete worlds are still stored -- see
            # world_ir/validation_policy.py. Geometry payloads are checked in `payload_store` (where the run wrote
            # them); this store's own artifact store holds only the serialized worlds, so it is the fallback.
            from world_ir.validation import validate_world_ir
            from world_ir.validation_policy import require

            require(validate_world_ir(world, artifact_store=payload_store or self._store), "persist")
        vid = version_id or f"v-{uuid.uuid4().hex[:12]}"
        _validate_version_id(vid)
        path = self._versions_dir / f"{vid}.json"
        if path.exists():
            raise WorldStoreError(
                f"version {vid} already exists -- versions are immutable; "
                "save a new version instead of overwriting observed reality"
            )
        # Compute changes from parent version
        changed_entity_ids: list[str] = []
        changed_geometry_ids: list[str] = []
        if parent:
            from world_ir.diff import diff_worlds
            parent_world = self.load_version(parent)
            world_diff = diff_worlds(parent_world, world)
            changed_entity_ids = sorted(d.entity_id for d in world_diff.entity_diffs)
            changed_geometry_ids = sorted(d.geometry_id for d in world_diff.geometry_diffs)
        payload = json.dumps(world.to_dict(), sort_keys=True).encode("utf-8")
        uri, digest = self._store.put(payload)
        record = {
            "version_id": vid,
            "world_id": world.id,
            "parent": parent,
            "artifact_uri": uri,
            "artifact_hash": digest,
            "changed_entity_ids": changed_entity_ids,
            "changed_geometry_ids": changed_geometry_ids,
            "source_session_ids": list(source_session_ids or []),
        }
        # Write the version record before the sequence index so a crash
        # between the two leaves an orphan version file (harmless --
        # list_versions() below already appends unrecorded files) rather
        # than a sequence entry pointing at a version that doesn't exist.
        # Both writes happen under the sequence lock, and the immutability
        # check is re-verified inside it: the pre-lock `path.exists()`
        # check above is only a fast path -- two concurrent savers of the
        # same explicit version_id could both pass it before either
        # writes (TOCTOU), silently overwriting the record and logging
        # the id twice in the sequence. The authoritative check below
        # makes exactly one winner; the loser gets an explicit
        # WorldStoreError and the sequence keeps a single entry.
        seq_path = self._root / "sequence.json"
        # The read-modify-write below is not safe to interleave across
        # concurrent writers (see _SequenceLock docstring): the lock
        # makes "claim id, write record, append order" a single atomic
        # step across threads and processes sharing this store root.
        with _SequenceLock(self._root):
            if path.exists():
                raise WorldStoreError(
                    f"version {vid} already exists -- versions are immutable; "
                    "save a new version instead of overwriting observed reality"
                )
            _atomic_write_text(path, json.dumps(record, indent=2))
            try:
                order: list[str] = self._read_sequence(seq_path)
                order.append(vid)
                _atomic_write_text(seq_path, json.dumps(order))
            except BaseException:
                # list_versions() appends record files missing from the sequence, so a record left behind by a failed
                # sequence update would silently become the newest version (HEAD) of a save that raised. Withdraw it.
                path.unlink(missing_ok=True)
                raise
        return StoredVersion(**record)

    @staticmethod
    def _read_sequence(seq_path: Path) -> list[str]:
        if not seq_path.exists():
            return []
        try:
            return json.loads(seq_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            # The atomic write above makes this unreachable in normal
            # operation; surfaced explicitly (never silently reset to an
            # empty sequence, which would look like lost history) for a
            # store touched by something other than this class.
            raise WorldStoreError(
                f"sequence index at {seq_path} is corrupted: {exc}"
            ) from exc

    # ---- read ----

    def _record(self, version_id: str) -> dict:
        _validate_version_id(version_id)
        path = self._versions_dir / f"{version_id}.json"
        if not path.exists():
            raise WorldStoreError(f"unknown version: {version_id}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            # Explicit, actionable failure instead of a raw parser
            # exception -- a corrupted version record is a store
            # integrity problem the caller must handle, not something
            # to guess at or silently skip.
            raise WorldStoreError(
                f"version {version_id} record is corrupted: {exc}"
            ) from exc

    def load_version(self, version_id: str) -> WorldIR:
        record = self._record(version_id)
        payload = self._store.get(record["artifact_uri"])
        digest = record["artifact_hash"]
        import hashlib

        if hashlib.sha256(payload).hexdigest() != digest:
            raise WorldStoreError(
                f"version {version_id} artifact hash mismatch -- stored "
                "world bytes are corrupted or tampered"
            )
        from world_ir.world_v1 import WorldIR
        return WorldIR.from_dict(json.loads(payload.decode("utf-8")))

    def parents(self, version_id: str) -> list[str]:
        parent = self._record(version_id)["parent"]
        return [parent] if parent else []

    def ancestors(self, version_id: str) -> list[str]:
        """Root-first lineage (V1, V2 for a V3 whose parent is V2)."""
        chain: list[str] = []
        current = self._record(version_id)["parent"]
        seen = set()
        while current and current not in seen:
            seen.add(current)
            chain.append(current)
            current = self._record(current)["parent"]
        chain.reverse()
        return chain

    def list_versions(self) -> list[StoredVersion]:
        """Save-order listing (not uuid order): the version file's
        mtime ranks creations; ties fall back to the sequence number
        implied by an index file maintained at save time.

        Raises WorldStoreError naming the specific version if any
        record on disk is corrupted -- history is never silently
        truncated or dropped to hide the corruption from the caller."""
        records = []
        seq_path = self._root / "sequence.json"
        order = self._read_sequence(seq_path)
        known = {p.stem for p in self._versions_dir.glob("v-*.json")}
        # Any version file not in the recorded order (e.g. written by an
        # older store) is appended in sorted order -- history is never
        # dropped.
        ordered = [v for v in order if v in known] + sorted(known - set(order))
        seen: set[str] = set()
        for vid in ordered:
            # A sequence written before the save_version claim-lock fix
            # could log the same id twice (concurrent duplicate saves);
            # report each stored version once rather than duplicating
            # history the caller never created.
            if vid in seen:
                continue
            seen.add(vid)
            records.append(StoredVersion(**self._record(vid)))
        return records

    # ---- quarantine ----

    def quarantine_version(self, version_id: str) -> None:
        """Take a version that was written but NEVER adopted out of the lineage.

        Nothing is deleted (the record moves to ``quarantine/``, the content-addressed artifact stays), so no
        observed reality is lost; the version simply stops being history that ``list_versions`` reports and that a
        retry could chain onto or duplicate. Idempotent for an already-quarantined id; unknown ids raise."""
        _validate_version_id(version_id)
        src = self._versions_dir / f"{version_id}.json"
        dst_dir = self._root / "quarantine"
        dst = dst_dir / f"{version_id}.json"
        with _SequenceLock(self._root):
            if not src.exists():
                if dst.exists():
                    return
                raise WorldStoreError(f"unknown version: {version_id}")
            dst_dir.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            seq_path = self._root / "sequence.json"
            order = [v for v in self._read_sequence(seq_path) if v != version_id]
            _atomic_write_text(seq_path, json.dumps(order))

    def quarantined_versions(self) -> list[str]:
        qdir = self._root / "quarantine"
        return sorted(p.stem for p in qdir.glob("v-*.json")) if qdir.is_dir() else []

    # ---- retention ----

    def prune_quarantine(
        self,
        *,
        max_age: float = 30 * 86400,
        keep_last: int = 20,
        dry_run: bool = True,
        now: float | None = None,
    ) -> dict:
        """Retention for quarantined (never-adopted) versions and the blobs nothing references any more.

        Removes a quarantined record only if it is older than ``max_age`` seconds (record mtime) AND not among the
        newest ``keep_last`` quarantined records AND not the parent of any live version AND has no pending adoption
        intent. Live versions (HEAD and its whole lineage) are never touched. Afterwards, ``artifacts/`` blobs that no
        retained record (live or quarantined) references -- by ``artifact_uri`` or by an ``artifact://<sha256>``
        geometry uri inside a retained world -- and that are also older than ``max_age`` are deleted (the age floor
        protects a blob ``put()`` just before its record is written). ``dry_run`` (the default) reports only.
        If any retained world cannot be read, what it names is unknown, so NO blob is deleted.
        Idempotent. Returns ``{"quarantine_removed", "blobs_removed", "unreadable_versions", "dry_run"}``."""
        if max_age < 0 or keep_last < 0:
            raise WorldStoreError("max_age and keep_last must be >= 0")
        now = time.time() if now is None else now
        qdir = self._root / "quarantine"
        intents = self._root / "adoption-intents"
        with _SequenceLock(self._root):
            live = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in self._versions_dir.glob("v-*.json")}
            protected = {r["parent"] for r in live.values() if r.get("parent")}
            quarantined = sorted(((p.stat().st_mtime, p) for p in qdir.glob("v-*.json")), reverse=True) \
                if qdir.is_dir() else []
            removable = []
            for rank, (mtime, p) in enumerate(quarantined):
                if (rank >= keep_last and now - mtime >= max_age and p.stem not in protected
                        and not (intents / f"{p.stem}.json").exists()):
                    removable.append(p)
            removable_ids = {p.stem for p in removable}
            records = list(live.values()) + [
                json.loads(p.read_text(encoding="utf-8")) for _, p in quarantined if p.stem not in removable_ids]
            referenced: set[str] = set()
            unreadable: list[str] = []
            for rec in records:
                referenced.add(rec["artifact_hash"])
                try:
                    referenced.update(m.decode() for m in _ARTIFACT_URI_RE.findall(self._store.get(rec["artifact_uri"])))
                except Exception:   # noqa: BLE001 -- reported; blocks every blob deletion below
                    unreadable.append(rec["version_id"])
            blobs = []
            for f in [] if unreadable else self._store.root.glob("??/*.bin"):
                if f.stem not in referenced and now - f.stat().st_mtime >= max_age:
                    blobs.append(f)
            if not dry_run:
                for p in removable:
                    p.unlink(missing_ok=True)
                for f in blobs:
                    f.unlink(missing_ok=True)
        return {"quarantine_removed": sorted(removable_ids), "blobs_removed": sorted(f.stem for f in blobs),
                "unreadable_versions": sorted(unreadable), "dry_run": dry_run}

    # ---- integrity ----

    def verify_version(self, version_id: str) -> list[dict]:
        """Re-digest the stored world bytes and every ensemble output the
        world records. Returns a list of failure records (empty when the
        version verifies)."""
        import hashlib

        record = self._record(version_id)
        failures: list[dict] = []
        try:
            payload = self._store.get(record["artifact_uri"])
        except Exception as exc:  # ArtifactNotFoundError or filesystem loss
            failures.append({
                "version": version_id,
                "reason": f"artifact missing from store: {exc}",
            })
            return failures
        if hashlib.sha256(payload).hexdigest() != record["artifact_hash"]:
            failures.append({
                "version": version_id,
                "reason": "hash mismatch: stored world bytes no longer "
                          "match the recorded digest (tampered or corrupted)",
            })
            return failures
        runs = json.loads(payload.decode("utf-8")).get("metadata", {}).get("ensemble_runs", {})
        if not isinstance(runs, dict):
            return [{"version": version_id, "reason": "malformed ensemble_runs record: not a mapping"}]
        for run_id, run in sorted(runs.items()):
            try:  # the record can come from an imported package: report a bad one, never raise
                outputs = [(m["model"], m["output_uri"], m["output_sha256"]) for m in run["members"]]
                if "fused" in run:
                    fused = run["fused"]
                    outputs.append((fused["method"], fused["output_uri"], fused["output_sha256"]))
            except (KeyError, TypeError):
                failures.append({"version": version_id, "reason": f"malformed ensemble_runs record: {run_id}"})
                continue
            for name, uri, digest in outputs:
                try:
                    data = self._store.get(uri)
                except Exception as exc:  # noqa: BLE001 -- reported, the other outputs are still checked
                    failures.append({"version": version_id, "reason": f"output of {name} in {run_id} is missing: {exc}"})
                    continue
                if hashlib.sha256(data).hexdigest() != digest:
                    failures.append({"version": version_id, "reason": f"output of {name} in {run_id}: hash mismatch"})
        return failures
