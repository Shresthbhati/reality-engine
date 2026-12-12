"""Build a VersionDag from store version records and compare two versions.

Records are read through duck typing (attributes or mapping keys), so tests use
fakes and the real ``worldstore.store.StoredVersion`` / its JSON record both fit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol

from worldgraph.dag import VersionDag, VersionNode


class StoreRecord(Protocol):
    version_id: str
    world_id: str
    parent: str | None


def _field(rec, name, default=None):
    return rec.get(name, default) if isinstance(rec, Mapping) else getattr(rec, name, default)


def from_store_records(records: Iterable[StoreRecord | Mapping], *, allow_multiple_roots: bool = False) -> VersionDag:
    """One node per record. ``parents`` (tuple) wins over the store's single ``parent``.

    Creation order is the record's ``order`` if it has one, else its position in
    ``records`` -- pass them in store sequence order (``WorldStore.list_versions()``).
    """
    nodes = []
    for i, rec in enumerate(records):
        parents = _field(rec, "parents")
        if parents is None:
            parent = _field(rec, "parent")
            parents = (parent,) if parent else ()
        order = _field(rec, "order")
        nodes.append(
            VersionNode(_field(rec, "version_id"), _field(rec, "world_id"), tuple(parents), i if order is None else order)
        )
    return VersionDag(nodes, allow_multiple_roots=allow_multiple_roots)


def lineage_report(dag: VersionDag, a: str, b: str) -> dict:
    """What "compare two versions" needs: where they diverged and what each side has alone."""
    in_a = dag.ancestors(a) | {a}
    in_b = dag.ancestors(b) | {b}
    topo = dag.topological_order()
    only_a = tuple(v for v in topo if v in in_a - in_b)
    only_b = tuple(v for v in topo if v in in_b - in_a)
    return {
        "merge_base": dag.merge_base(a, b),
        "only_in_a": only_a,
        "only_in_b": only_b,
        "ahead": len(only_a),
        "behind": len(only_b),
    }
