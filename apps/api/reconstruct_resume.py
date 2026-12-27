"""B01: keep what `reconstruct` handed to the later segments, so a retried job can reuse it.

The state is pickled into the content store and referenced only by the job's own `job_stage_runs` row, so the bytes
loaded are exactly the bytes this server wrote (the hash is verified first). It is reused only when the fingerprint of
everything the reconstruction was built from is unchanged and every artifact it points at still hashes to its address.
ponytail: pickle of the live objects (depth maps included); typed artifacts if it grows too big or must cross versions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

from engine.pipeline.stages.content_store import resolve_artifact, store_bytes, verify_artifact

log = logging.getLogger(__name__)

OUTPUT = "reconstruct_state"


def fingerprint(**parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _manifest_sha(session) -> str | None:
    path = Path(session.staging) / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def save(mark: str, session, state: dict) -> dict[str, str]:
    """Stage outputs for this state; empty (the next attempt reconstructs again) when it cannot be kept."""
    try:
        used_colmap = bool(state["prog"].stage_facts.get("colmap_session"))
        data = pickle.dumps({**state, "fingerprint": mark,
                             "colmap_manifest": _manifest_sha(session) if used_colmap else None})
        return {OUTPUT: store_bytes(data)[0]}
    except Exception:  # noqa: BLE001 -- resume is an optimisation; this attempt is unaffected
        log.warning("reconstruct state not kept", exc_info=True)
        return {}


def load(sha: str | None, mark: str, session, artifact_store) -> dict | None:
    """The saved state, or None when it is absent, built from other inputs, or any of its outputs no longer verifies."""
    uri = f"sha256://{sha}"
    if not sha or not verify_artifact(uri):
        return None
    try:
        state = pickle.loads(resolve_artifact(uri).read_bytes())
        if state["fingerprint"] != mark:
            return None
        # the COLMAP working copy is committed with the version: it must still be the one this solve wrote
        if state["colmap_manifest"] and (session is None or _manifest_sha(session) != state["colmap_manifest"]):
            return None
        for geometry in state["prog"].world.geometries.values():
            if (data_uri := geometry.data_uri) and data_uri.startswith(artifact_store.uri_for("")):
                if hashlib.sha256(artifact_store.get(data_uri)).hexdigest() != artifact_store.digest_of(data_uri):
                    return None
        return state
    except Exception:  # noqa: BLE001 -- anything unreadable is a miss: the stage runs again
        log.warning("saved reconstruct state unusable", exc_info=True)
        return None
