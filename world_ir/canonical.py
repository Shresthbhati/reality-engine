"""Canonical serialization, content hashing and schema upgrade for WorldIR.

Hash equality proves the bytes are the same bytes; it proves nothing about geometric accuracy, and nothing here claims
it. What this module guarantees is determinism and refusal:

* `canonical_json` is key-sorted, whitespace-free and rejects NaN/Infinity (`allow_nan=False`): a world holding a
  non-finite number has no canonical form, and saying so beats hashing a token that other parsers reject.
* volatile bookkeeping (`created_at`, `modified_at`) is excluded by default so two builds of the same content hash
  identically; pass `include_volatile=True` to cover it.
* `element_hash` gives per-entity / per-geometry hashes (the dirty-tracking keys of the incremental compiler).
* `upgrade` is the ONE place a persisted dict is brought to the current schema. Unknown or future versions are refused
  rather than reinterpreted; a missing migration step is an error, never a guess.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Dict, List

CURRENT_SCHEMA = 1
VOLATILE_KEYS = ("created_at", "modified_at")

#: from_version -> function(dict) -> dict at from_version + 1. Empty today: v1 is current. A real migration is added
#: here together with its fixture of a persisted v(N) world, never as an inline patch in a loader.
SCHEMA_MIGRATIONS: Dict[int, Callable[[dict], dict]] = {}


class SchemaError(ValueError):
    """The persisted dict cannot be brought to the current schema."""


def upgrade(data: dict) -> dict:
    """A copy of `data` at CURRENT_SCHEMA. Raises SchemaError for a missing/odd/future version or a missing step."""
    if not isinstance(data, dict):
        raise SchemaError(f"a world is a JSON object, got {type(data).__name__}")
    v = data.get("schema_version", 1)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise SchemaError(f"schema_version must be a positive integer, got {v!r}")
    if v > CURRENT_SCHEMA:
        raise SchemaError(f"schema_version {v} is newer than this build understands ({CURRENT_SCHEMA}); refusing to reinterpret it")
    out = copy.deepcopy(data)
    while v < CURRENT_SCHEMA:
        step = SCHEMA_MIGRATIONS.get(v)
        if step is None:
            raise SchemaError(f"no migration from schema {v} to {v + 1}")
        out = step(out)
        v += 1
        out["schema_version"] = v
    return out


def load_world(source):
    """WorldIR from a JSON string or dict, through `upgrade`."""
    from world_ir.world_v1 import WorldIR

    data = json.loads(source) if isinstance(source, (str, bytes)) else source
    return WorldIR.from_dict(upgrade(data))


def _strip(d: Any, include_volatile: bool) -> Any:
    if include_volatile or not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if k not in VOLATILE_KEYS}


def canonical_json(world, include_volatile: bool = False) -> str:
    return json.dumps(_strip(world.to_dict(), include_volatile), sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def canonical_hash(world, include_volatile: bool = False) -> str:
    return hashlib.sha256(canonical_json(world, include_volatile).encode("ascii")).hexdigest()


def element_hash(obj) -> str:
    """Content hash of one Entity or Geometry (anything with to_dict()), independent of the rest of the world."""
    return hashlib.sha256(json.dumps(obj.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def element_hashes(world) -> Dict[str, Dict[str, str]]:
    return {"entities": {k: element_hash(v) for k, v in sorted(world.entities.items())},
            "geometries": {k: element_hash(v) for k, v in sorted(world.geometries.items())}}


def verify_roundtrip(world) -> List[str]:
    """Problems found re-serializing the world; [] means: JSON -> world -> JSON is byte-identical (twice) and the
    canonical hash is unchanged. A non-finite number is reported as the cause, not hidden."""
    from world_ir.world_v1 import WorldIR

    try:
        h = canonical_hash(world)
    except ValueError as exc:
        return [f"no canonical form: {exc}"]
    problems: List[str] = []
    text = world.to_json()
    once = WorldIR.from_json(text)
    if once.to_json() != text:
        problems.append("to_json(from_json(x)) differs from x")
    if canonical_hash(once) != h:
        problems.append("canonical hash changed across a round trip")
    if WorldIR.from_json(once.to_json()).to_json() != text:
        problems.append("second round trip is not stable")
    return problems
