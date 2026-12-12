"""Named refs (branch / tag / head) with compare-and-swap moves.

``RefTable`` is immutable: every operation returns a new table and leaves the
old one untouched, so a stale writer can never half-apply a move. Persistence
(and the real atomicity of the swap) belongs to a later slice.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType

from worldgraph.dag import UnknownVersionError, VersionDag, VersionGraphError


class RefNotFoundError(VersionGraphError):
    code = "ref_not_found"


class RefExistsError(VersionGraphError):
    code = "ref_exists"


class InvalidRefNameError(VersionGraphError):
    code = "invalid_ref_name"


class RefConflictError(VersionGraphError):
    """``expected`` no longer matches: someone else moved the ref first."""

    code = "ref_conflict"


class NonFastForwardError(VersionGraphError):
    code = "non_fast_forward"


class TagImmutableError(VersionGraphError):
    code = "tag_immutable"


class RefKind(str, Enum):
    BRANCH = "branch"
    TAG = "tag"
    HEAD = "head"


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


@dataclass(frozen=True)
class Ref:
    name: str
    kind: RefKind
    target: str

    def __post_init__(self):
        object.__setattr__(self, "kind", RefKind(self.kind))
        if not _NAME_RE.match(self.name) or ".." in self.name or "//" in self.name or self.name.endswith(("/", ".")):
            raise InvalidRefNameError(f"invalid ref name {self.name!r}", name=self.name)


@dataclass(frozen=True)
class RefTable:
    refs: Mapping[str, Ref] = field(default_factory=dict)

    def __post_init__(self):
        for name, ref in self.refs.items():
            if name != ref.name:
                raise InvalidRefNameError(f"key {name!r} does not match ref {ref.name!r}", name=name)
        object.__setattr__(self, "refs", MappingProxyType(dict(sorted(self.refs.items()))))

    def __len__(self) -> int:
        return len(self.refs)

    def get(self, name: str) -> Ref:
        try:
            return self.refs[name]
        except KeyError:
            raise RefNotFoundError(f"unknown ref {name!r}", name=name) from None

    def _with(self, ref: Ref) -> RefTable:
        return RefTable({**self.refs, ref.name: ref})

    def create(self, dag: VersionDag, name: str, kind: RefKind, target: str) -> RefTable:
        ref = Ref(name, kind, target)
        if name in self.refs:
            raise RefExistsError(f"ref {name!r} already exists", name=name)
        if target not in dag:
            raise UnknownVersionError(f"unknown version {target}", version=target)
        return self._with(ref)

    def advance(
        self, dag: VersionDag, name: str, expected: str, new: str, *, allow_non_ff: bool = False
    ) -> RefTable:
        """Move ``name`` from ``expected`` to ``new``.

        Refused when the ref no longer points at ``expected`` (lost race), when
        ``new`` is not a descendant of ``expected`` (unless ``allow_non_ff``), and
        always for tags.
        """
        cur = self.get(name)
        if cur.kind is RefKind.TAG:
            raise TagImmutableError(f"tag {name!r} is immutable", name=name)
        if cur.target != expected:
            raise RefConflictError(
                f"ref {name!r} points at {cur.target}, not the expected {expected}",
                name=name, expected=expected, actual=cur.target,
            )
        if new not in dag:
            raise UnknownVersionError(f"unknown version {new}", version=new)
        if not allow_non_ff and not dag.is_ancestor(expected, new):
            raise NonFastForwardError(f"{new} does not descend from {expected}", name=name, expected=expected, new=new)
        return self._with(replace(cur, target=new))

    def delete(self, name: str, *, expected: str) -> RefTable:
        cur = self.get(name)
        if cur.kind is RefKind.TAG:
            raise TagImmutableError(f"tag {name!r} is immutable", name=name)
        if cur.target != expected:
            raise RefConflictError(
                f"ref {name!r} points at {cur.target}, not the expected {expected}",
                name=name, expected=expected, actual=cur.target,
            )
        return RefTable({n: r for n, r in self.refs.items() if n != name})
