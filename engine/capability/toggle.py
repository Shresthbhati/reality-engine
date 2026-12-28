"""Independent capability toggle system (BUILD_SPEC sec 28.6).

Every capability, domain, provider, simulation system, rendering effect and export
capability can be independently enabled or disabled. Disabled means the capability does
not execute — it must not silently run another provider. If a disabled capability is a
dependency, the consequence is exposed (recorded as ``skipped``), never hidden.

Toggle resolution order (most specific wins):
    per-entity > per-job > per-world > per-project > global

The optional ``source`` argument to resolution methods caps specificity: only levels at
or below ``source`` (global <= source <= entity) are considered. A floor of ``project``
therefore still sees the global toggle, but not world/job/entity overrides.

Configuration is persisted with version history (append-only, never overwritten) so the
toggle history is auditable.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.core.errors import RealityEngineError


class ToggleError(RealityEngineError):
    """Capability toggle subsystem failure."""


class UnknownCapability(ToggleError):
    """Referenced a capability_id or domain that is not declared."""


class CircularDependency(ToggleError):
    """A capability dependency graph contains a cycle."""


@dataclass(frozen=True)
class ToggleRecord:
    """One append-only toggle change. Never overwritten; history is the source of truth."""

    capability_id: str        # capability id or domain name
    enabled: bool
    reason: str | None        # why this toggle was set (user-provided)
    source: str               # "global" | "project" | "world" | "job" | "entity"
    version: int              # monotonic per (capability_id, source)
    set_at: str               # ISO-8601 UTC timestamp
    set_by: str               # who / what set it

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "enabled": self.enabled,
            "reason": self.reason,
            "source": self.source,
            "version": self.version,
            "set_at": self.set_at,
            "set_by": self.set_by,
        }


@dataclass(frozen=True)
class ToggleState:
    """Resolved effective state for one capability at one source level."""

    capability_id: str
    enabled: bool
    reason: str | None
    source: str
    version: int
    dependency_disabled: str | None = None   # capability_id whose disable forced this skip


_VALID_SOURCES = frozenset({"global", "project", "world", "job", "entity"})
_SOURCE_RANK = {"global": 0, "project": 1, "world": 2, "job": 3, "entity": 4}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _config_dir() -> Path:
    return Path.home() / ".reality_engine" / "config"


def _store_path() -> Path:
    return _config_dir() / "toggles.json"


class CapabilityToggleSystem:
    """Manages capability toggles across five configuration levels.

    Toggles are append-only records persisted to ``~/.reality_engine/config/toggles.json``.
    Effective state resolves from most specific (entity) to least specific (global).
    A disabled dependency forces every capability that depends on it into ``skipped``.
    """

    def __init__(self, store_path: Path | None = None) -> None:
        self._path = store_path or _store_path()
        self._lock = threading.RLock()
        self._records: list[ToggleRecord] = []
        self._dependencies: dict[str, frozenset[str]] = {}   # capability_id -> deps it requires
        self._load()

    # ------------------------------------------------------------------ declaration

    def declare_capability(self, capability_id: str, domain: str | None = None,
                           depends_on: tuple[str, ...] = ()) -> None:
        """Register a capability so it can be toggled. No-op if already declared."""
        with self._lock:
            self._dependencies[capability_id] = frozenset(depends_on)

    def declare_domain(self, domain: str, capabilities: tuple[str, ...] = ()) -> None:
        """Register a domain as a toggleable group of capabilities."""
        self.declare_capability(domain)
        for cap in capabilities:
            self.declare_capability(cap)

    # ------------------------------------------------------------------ mutation

    def set_toggle(self, capability_id: str, enabled: bool, *,
                   source: str = "global", reason: str | None = None,
                   set_by: str = "user") -> ToggleRecord:
        """Set a toggle at the given source level. Appends a record; returns it."""
        if source not in _VALID_SOURCES:
            raise ToggleError(
                f"invalid source {source!r}; must be one of {sorted(_VALID_SOURCES)}"
            )
        if capability_id not in self._dependencies:
            raise UnknownCapability(f"capability {capability_id!r} is not declared")

        with self._lock:
            version = self._next_version(capability_id, source) + 1
            record = ToggleRecord(
                capability_id=capability_id,
                enabled=enabled,
                reason=reason,
                source=source,
                version=version,
                set_at=_now_utc(),
                set_by=set_by,
            )
            self._records.append(record)
            self._persist()
            return record

    def enable(self, capability_id: str, *, source: str = "global",
               reason: str | None = None, set_by: str = "user") -> ToggleRecord:
        return self.set_toggle(capability_id, True, source=source, reason=reason,
                               set_by=set_by)

    def disable(self, capability_id: str, *, source: str = "global",
                reason: str | None = None, set_by: str = "user") -> ToggleRecord:
        return self.set_toggle(capability_id, False, source=source, reason=reason,
                               set_by=set_by)

    # ------------------------------------------------------------------ resolution

    def is_enabled(self, capability_id: str, *,
                   source: str | None = None,
                   context: dict[str, str] | None = None) -> bool:
        """Return whether the capability is effectively enabled.

        ``source`` caps specificity: only toggle records at levels at or below ``source``
        (global <= source <= entity) are considered. ``context`` is reserved for future
        per-instance scoping.
        """
        if capability_id not in self._dependencies:
            raise UnknownCapability(f"capability {capability_id!r} is not declared")
        return self._resolve(capability_id, source).enabled

    def effective_state(self, capability_id: str, *,
                        source: str | None = None,
                        context: dict[str, str] | None = None) -> ToggleState:
        """Return the full resolved ToggleState, including dependency-disabled reason."""
        if capability_id not in self._dependencies:
            raise UnknownCapability(f"capability {capability_id!r} is not declared")
        return self._resolve(capability_id, source)

    def _next_version(self, capability_id: str, source: str) -> int:
        """Current highest version for (capability_id, source); 0 if none."""
        best = 0
        for rec in self._records:
            if rec.capability_id == capability_id and rec.source == source:
                best = max(best, rec.version)
        return best

    def _most_specific_toggle(self, capability_id: str,
                              source_floor: str | None) -> ToggleRecord | None:
        """Latest toggle record for this capability at or below the source floor."""
        best: ToggleRecord | None = None
        for rec in self._records:
            if rec.capability_id != capability_id:
                continue
            if source_floor is not None and _SOURCE_RANK[rec.source] > _SOURCE_RANK[source_floor]:
                continue
            if best is None:
                best = rec
            elif _SOURCE_RANK[rec.source] > _SOURCE_RANK[best.source]:
                best = rec
            elif (_SOURCE_RANK[rec.source] == _SOURCE_RANK[best.source]
                  and rec.version > best.version):
                best = rec
        return best

    def _resolve(self, capability_id: str, source_floor: str | None,
                 visiting: frozenset[str] | None = None) -> ToggleState:
        """Recursively resolve effective state, propagating disabled dependencies."""
        if capability_id not in self._dependencies:
            raise UnknownCapability(f"capability {capability_id!r} is not declared")
        if visiting is None:
            visiting = frozenset()
        if capability_id in visiting:
            raise CircularDependency(
                f"capability dependency cycle at {capability_id!r} (visiting: {sorted(visiting)})"
            )
        visiting = visiting | {capability_id}

        # 1. Explicit toggle for this capability (most specific at/below floor).
        explicit = self._most_specific_toggle(capability_id, source_floor)

        # 2. Base state from the explicit toggle, or default-enabled.
        if explicit is not None:
            enabled = explicit.enabled
            source = explicit.source
            version = explicit.version
            reason = explicit.reason
        else:
            enabled = True
            source = "global"
            version = 0
            reason = None

        # 3. Dependency propagation: if not explicitly disabled, check each dependency.
        dep_disabled: str | None = None
        if enabled:
            for dep in sorted(self._dependencies[capability_id]):
                dep_state = self._resolve(dep, source_floor, visiting)
                if not dep_state.enabled:
                    enabled = False
                    dep_disabled = dep
                    break

        return ToggleState(
            capability_id=capability_id,
            enabled=enabled,
            reason=reason,
            source=source,
            version=version,
            dependency_disabled=dep_disabled,
        )

    # ------------------------------------------------------------------ dependency checking

    def dependency_status(self, capability_id: str, *,
                          source: str | None = None,
                          context: dict[str, str] | None = None) -> dict[str, bool]:
        """Return {dep_capability_id: enabled} for all declared dependencies."""
        if capability_id not in self._dependencies:
            raise UnknownCapability(f"capability {capability_id!r} is not declared")
        return {
            dep: self._resolve(dep, source).enabled
            for dep in self._dependencies[capability_id]
        }

    def all_disabled_dependencies(self, capability_id: str, *,
                                  source: str | None = None,
                                  context: dict[str, str] | None = None) -> frozenset[str]:
        """Return the set of dependencies that are disabled for this capability."""
        return frozenset(
            dep for dep, enabled in self.dependency_status(
                capability_id, source=source, context=context
            ).items() if not enabled
        )

    # ------------------------------------------------------------------ history / persistence

    def history(self, capability_id: str | None = None,
                source: str | None = None) -> list[ToggleRecord]:
        """Return all toggle records, optionally filtered by capability and/or source."""
        with self._lock:
            result = []
            for rec in self._records:
                if capability_id is not None and rec.capability_id != capability_id:
                    continue
                if source is not None and rec.source != source:
                    continue
                result.append(rec)
            return result

    def all_states(self) -> dict[str, ToggleState]:
        """Return the effective ToggleState for every declared capability."""
        with self._lock:
            return {
                cap_id: self._resolve(cap_id, None)
                for cap_id in self._dependencies
            }

    def _persist(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "records": [r.to_dict() for r in self._records],
        }
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        records = data.get("records", [])
        if not isinstance(records, list):
            return
        for item in records:
            try:
                rec = ToggleRecord(
                    capability_id=str(item["capability_id"]),
                    enabled=bool(item["enabled"]),
                    reason=item.get("reason"),
                    source=str(item["source"]),
                    version=int(item["version"]),
                    set_at=str(item["set_at"]),
                    set_by=str(item.get("set_by", "system")),
                )
            except (KeyError, TypeError, ValueError):
                continue
            self._records.append(rec)
