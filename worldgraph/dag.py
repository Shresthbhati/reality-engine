"""Immutable version DAG: pure, in-memory, stdlib only.

A node is one saved world version. ``parent_ids`` is a tuple so a merge node
(two parents) is representable even though today's store records one parent.
Every failure is a ``VersionGraphError`` subclass with a stable ``code``.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType


class VersionGraphError(ValueError):
    code = "version_graph_error"

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail


class InvalidNodeError(VersionGraphError):
    code = "invalid_node"


class SelfParentError(VersionGraphError):
    code = "self_parent"


class UnknownParentError(VersionGraphError):
    code = "unknown_parent"


class UnknownVersionError(VersionGraphError):
    code = "unknown_version"


class CrossWorldParentError(VersionGraphError):
    code = "cross_world_parent"


class DuplicateVersionError(VersionGraphError):
    code = "duplicate_version"


class CycleError(VersionGraphError):
    code = "cycle"


class MultipleRootsError(VersionGraphError):
    code = "multiple_roots"


class NoPathError(VersionGraphError):
    code = "no_path"


@dataclass(frozen=True)
class VersionNode:
    version_id: str
    world_id: str
    parent_ids: tuple[str, ...] = ()
    #: Creation order (store sequence index or timestamp). Only used as a
    #: deterministic tie-break, never to infer ancestry.
    order: int | float = 0

    def __post_init__(self):
        object.__setattr__(self, "parent_ids", tuple(self.parent_ids))
        if not self.version_id or not self.world_id:
            raise InvalidNodeError("version_id and world_id must be non-empty")
        if self.version_id in self.parent_ids:
            raise SelfParentError(f"{self.version_id} lists itself as a parent", version=self.version_id)
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise InvalidNodeError(f"{self.version_id} lists a parent twice", version=self.version_id)

    @property
    def key(self) -> tuple:
        return (self.order, self.version_id)


class VersionDag:
    """Validated, immutable DAG. Every mutator returns a new instance."""

    __slots__ = ("_nodes", "_children", "allow_multiple_roots")

    def __init__(self, nodes: Iterable[VersionNode] = (), *, allow_multiple_roots: bool = False):
        by_id: dict[str, VersionNode] = {}
        for n in nodes:
            old = by_id.get(n.version_id)
            if old is not None and old != n:
                raise DuplicateVersionError(f"{n.version_id} given twice with different content", version=n.version_id)
            by_id[n.version_id] = n
        by_id = dict(sorted(by_id.items()))  # canonical: input order never changes behavior
        kids: dict[str, list[str]] = {v: [] for v in by_id}
        for n in by_id.values():
            for p in n.parent_ids:
                parent = by_id.get(p)
                if parent is None:
                    raise UnknownParentError(f"{n.version_id} has unknown parent {p}", version=n.version_id, parent=p)
                if parent.world_id != n.world_id:
                    raise CrossWorldParentError(
                        f"{n.version_id} (world {n.world_id}) has parent {p} from world {parent.world_id}",
                        version=n.version_id, parent=p,
                    )
                kids[p].append(n.version_id)
        pending = {v: len(n.parent_ids) for v, n in by_id.items()}
        ready = [v for v, d in pending.items() if d == 0]
        seen = 0
        while ready:
            v = ready.pop()
            seen += 1
            for c in kids[v]:
                pending[c] -= 1
                if pending[c] == 0:
                    ready.append(c)
        if seen != len(by_id):
            raise CycleError("version graph contains a cycle", versions=sorted(v for v, d in pending.items() if d))
        if not allow_multiple_roots:
            roots_per_world: dict[str, list[str]] = {}
            for v, n in by_id.items():
                if not n.parent_ids:
                    roots_per_world.setdefault(n.world_id, []).append(v)
            for world, roots in roots_per_world.items():
                if len(roots) > 1:
                    raise MultipleRootsError(f"world {world} has {len(roots)} roots", world=world, roots=roots)
        self._nodes = MappingProxyType(by_id)
        self._children = MappingProxyType(
            {v: tuple(sorted(cs, key=lambda c: by_id[c].key)) for v, cs in kids.items()}
        )
        self.allow_multiple_roots = allow_multiple_roots

    # ---- container protocol ----

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, version_id: object) -> bool:
        return version_id in self._nodes

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VersionDag):
            return NotImplemented
        return dict(self._nodes) == dict(other._nodes) and self.allow_multiple_roots == other.allow_multiple_roots

    __hash__ = None  # type: ignore[assignment]

    @property
    def nodes(self) -> tuple[VersionNode, ...]:
        return tuple(self._nodes.values())

    def node(self, version_id: str) -> VersionNode:
        try:
            return self._nodes[version_id]
        except KeyError:
            raise UnknownVersionError(f"unknown version {version_id}", version=version_id) from None

    def _key(self, version_id: str) -> tuple:
        return self.node(version_id).key

    # ---- mutation (returns a new dag) ----

    def add(self, node: VersionNode) -> VersionDag:
        # ponytail: rebuilds and revalidates the whole graph (O(n) per add); fine for
        # per-world version counts, switch to an incremental check if a world holds 1e5+ versions.
        return VersionDag((*self._nodes.values(), node), allow_multiple_roots=self.allow_multiple_roots)

    # ---- neighbours / reachability ----

    def parents(self, version_id: str) -> tuple[str, ...]:
        return self.node(version_id).parent_ids

    def children(self, version_id: str) -> tuple[str, ...]:
        self.node(version_id)
        return self._children[version_id]

    def _reach(self, version_id: str, step) -> frozenset[str]:
        seen: set[str] = set()
        stack = list(step(version_id))
        while stack:  # iterative: no recursion limit on deep histories
            v = stack.pop()
            if v not in seen:
                seen.add(v)
                stack.extend(step(v))
        return frozenset(seen)

    def ancestors(self, version_id: str) -> frozenset[str]:
        """Strict ancestors (excludes the version itself)."""
        return self._reach(version_id, self.parents)

    def descendants(self, version_id: str) -> frozenset[str]:
        """Strict descendants (excludes the version itself)."""
        return self._reach(version_id, self.children)

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Reflexive, like ``git merge-base --is-ancestor``: a version is its own ancestor."""
        self.node(ancestor)
        return ancestor == descendant or ancestor in self.ancestors(descendant)

    def merge_bases(self, a: str, b: str) -> tuple[str, ...]:
        """Lowest common ancestors: common ancestors (reflexive) with no other common ancestor below them."""
        common = (self.ancestors(a) | {a}) & (self.ancestors(b) | {b})
        dominated: set[str] = set()
        for c in common:
            dominated |= self.ancestors(c)
        return tuple(sorted(common - dominated, key=self._key))

    def merge_base(self, a: str, b: str) -> str | None:
        """One merge base; ties go to the latest (order, id). None when the versions share no history."""
        bases = self.merge_bases(a, b)
        return max(bases, key=self._key) if bases else None

    # ---- shape ----

    def roots(self, world_id: str | None = None) -> tuple[str, ...]:
        return self._select(world_id, lambda n: not n.parent_ids)

    def leaves(self, world_id: str | None = None) -> tuple[str, ...]:
        return self._select(world_id, lambda n: not self._children[n.version_id])

    heads = leaves

    def _select(self, world_id, pred) -> tuple[str, ...]:
        picked = [n for n in self._nodes.values() if (world_id is None or n.world_id == world_id) and pred(n)]
        return tuple(n.version_id for n in sorted(picked, key=lambda n: n.key))

    def topological_order(self) -> tuple[str, ...]:
        """Parents before children; ties broken by (order, id), so the result is unique."""
        pending = {v: len(n.parent_ids) for v, n in self._nodes.items()}
        heap = [self._nodes[v].key for v, d in pending.items() if d == 0]
        heapq.heapify(heap)
        out: list[str] = []
        while heap:
            v = heapq.heappop(heap)[1]
            out.append(v)
            for c in self._children[v]:
                pending[c] -= 1
                if pending[c] == 0:
                    heapq.heappush(heap, self._nodes[c].key)
        return tuple(out)

    def path(self, src: str, dst: str) -> tuple[str, ...]:
        """Shortest parent->child path from ``src`` down to ``dst`` (ties: earliest child first)."""
        self.node(src)
        self.node(dst)
        prev: dict[str, str | None] = {src: None}
        queue = deque([src])
        while queue and dst not in prev:
            v = queue.popleft()
            for c in self._children[v]:
                if c not in prev:
                    prev[c] = v
                    queue.append(c)
        if dst not in prev:
            raise NoPathError(f"no path from {src} to {dst}", src=src, dst=dst)
        out = [dst]
        while prev[out[-1]] is not None:
            out.append(prev[out[-1]])
        return tuple(reversed(out))
