"""Stage contract (see ARCHITECTURE.md). Pure; no database."""
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from engine.core.cancel import (  # noqa: F401  (re-exported: the stage-contract API)
    StageAbandoned,
    bind_cancel,
    current_cancel,
)
from engine.pipeline.stages.lineage import LineageGraph

ResourceClass = Literal["cpu", "gpu", "highmem", "export"]
StageStatus = Literal["succeeded", "degraded", "skipped", "failed"]


@dataclass(frozen=True)
class StageSpec:
    name: str
    version: str  # bump on behaviour change; part of the cache key
    resource_class: ResourceClass
    required: bool  # required + failed -> job FAILED; optional + failed -> PARTIAL
    inputs: tuple[str, ...] | None = None  # artifact names this stage reads; None = assume all earlier ones (lineage)
    outputs: tuple[str, ...] = ()  # logical artifact names this stage produces (feeds the resume DAG)
    requires_outputs: tuple[str, ...] = ()  # artifact names a succeeded/degraded stage MUST produce; missing -> the stage is failed
    idempotent: bool = False  # safe to re-run after an exception (no external side effect that a second run would duplicate)
    retries: int = 0  # extra attempts after an exception; honoured ONLY when ``idempotent``


@dataclass
class StageResult:
    name: str
    status: StageStatus
    inputs_hash: str  # sha256 of (spec.version, sorted input artifact hashes, params json)
    outputs: dict[str, str]  # logical name -> artifact sha256
    metrics: dict[str, float]
    warnings: list[str]
    error: str | None
    started_at: datetime
    ended_at: datetime
    peak_rss_mb: float | None


@dataclass
class StageContext:
    job_id: str
    workdir: Path
    artifacts: dict[str, str]  # logical name -> sha256, grows as stages finish
    params: dict
    state: dict = field(default_factory=dict)  # in-memory objects shared within one process
    log: Callable[[str], None] = lambda msg: None
    # Set by the runner when it abandons THIS stage attempt (deadline). A stage thread cannot be killed, so a long-running stage
    # must poll ``cancelled``/``check_cancel()`` at its loop boundaries and return early; whatever it returns afterwards is discarded.
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise StageAbandoned("stage abandoned by the runner (deadline)")


class Stage(Protocol):
    spec: StageSpec

    def run(self, ctx: StageContext) -> StageResult: ...


@dataclass
class RunManifest:
    pipeline_profile: str
    pipeline_version: str
    stages: list[StageResult]
    lineage: LineageGraph = field(default_factory=LineageGraph)

    def grade(self, specs: list[StageSpec]) -> Literal["succeeded", "partial", "failed"]:
        """Any required stage failed -> failed; else any failed/degraded -> partial; else succeeded.

        Skipped never upgrades or downgrades.
        """
        required = {s.name: s.required for s in specs}
        if any(r.status == "failed" and required.get(r.name, True) for r in self.stages):
            return "failed"
        if any(r.status in ("failed", "degraded") for r in self.stages):
            return "partial"
        return "succeeded"


def compute_inputs_hash(version: str, input_hashes: Mapping[str, str], params: Mapping) -> str:
    payload = json.dumps([version, sorted(input_hashes.items()), params], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
