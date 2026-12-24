"""Sequential stage runner with checkpoint reuse and cancellation."""
from __future__ import annotations

import contextlib
import dataclasses
import heapq
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Protocol

from engine.hardware.admission import RssSampler, StageAdmission, read_available_ram_mb, read_rss_mb
from engine.pipeline.stages.base import (
    RunManifest,
    Stage,
    StageAbandoned,
    StageContext,
    StageResult,
    StageSpec,
    bind_cancel,
    compute_inputs_hash,
)


class StageCancelled(Exception):
    """Raised between stages when should_cancel() reports true."""


class StageTimeout(Exception):
    """A stage exceeded its configured deadline. The stage's thread cannot be killed, so it is ABANDONED: its result is discarded,
    the stage is recorded failed, and it is never retried (a straggler may still be running and a second run would duplicate it)."""


_POLL_S = 0.05  # how often a waiting runner looks at ``abort`` (only used when an abort event is supplied)


def _run_with_deadline(stage: Stage, ctx: StageContext, timeout_s: float | None, abort: threading.Event | None = None):
    # Each attempt gets its OWN cancel event (a shallow copy shares artifacts/params/state): a straggler from an abandoned stage keeps
    # seeing its event set, a retry or the next stage is not born cancelled.
    sctx = dataclasses.replace(ctx, cancel=threading.Event())

    def _bound_run():
        with bind_cancel(sctx.cancel):
            return stage.run(sctx)

    has_deadline = timeout_s is not None and timeout_s > 0
    if not has_deadline and abort is None:
        return _bound_run()
    import concurrent.futures as cf
    import time

    ex = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"stage-{stage.spec.name}")
    fut = ex.submit(_bound_run)
    deadline = time.monotonic() + timeout_s if timeout_s is not None and timeout_s > 0 else None
    try:
        while True:
            if abort is not None and abort.is_set():
                sctx.cancel.set()  # operator cancel / worker shutdown: same cooperative stop request as a deadline
                ctx.state["stage_abandoned"] = stage.spec.name
                raise StageCancelled(f"cancelled while stage {stage.spec.name!r} was running")
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise cf.TimeoutError()
            if abort is not None:
                wait = _POLL_S if remaining is None else min(_POLL_S, remaining)
            elif remaining is not None:
                wait = remaining
            else:
                wait = _POLL_S  # unreachable: without abort there is a deadline
            try:
                return fut.result(timeout=wait)
            except cf.TimeoutError:
                if fut.done():  # a stage that raised TimeoutError itself is a stage error, not our deadline
                    raise
                continue
    except cf.TimeoutError:
        if not fut.done():
            sctx.cancel.set()  # cooperative stop request; the result, if it ever arrives, is never read
            ctx.state["stage_abandoned"] = stage.spec.name
            ctx.state["cancellation_requested"] = True
            cleanup = getattr(stage.spec, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup(ctx)  # e.g. release GPU resources
                except Exception:
                    pass  # cleanup failures must not mask the timeout
            raise StageTimeout(f"stage {stage.spec.name!r} exceeded its {timeout_s:g}s deadline") from None
        return fut.result()  # finished exactly at the deadline: a genuinely completed result (or its own exception) stands
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _memory_exhaustion(exc: BaseException) -> bool:
    """Whether this exception is the process running out of RAM/VRAM (availability changed
    while the stage ran), not a logic error. Classified, never swallowed: the stage stays failed."""
    if isinstance(exc, MemoryError):  # also numpy's _ArrayMemoryError
        return True
    text = str(exc).lower()
    return "out of memory" in text or "bad_alloc" in text


def _cache_result_valid(hit, spec, declared, ctx, inputs_hash: str, manifest) -> bool:
    """A cached StageResult may be reused ONLY when all integrity checks pass.

    Checks (each one a hard gate, never a heuristic):
      1. Inputs hash matches the deterministic hash of declared inputs + version
         + params (model identity / coordinate frame live in params).
      2. Every declared input is currently present in ctx.artifacts.
      3. Required outputs are present in the cached result (success is never
         reported with required outputs absent).
      4. Producer/consumer lineage: if any output artifact of this stage has
         since been produced by a DIFFERENT stage in the current run, the
         cached result is stale and must be discarded (no branch mixing).
      5. Provenance: cached result carries its own inputs_hash; if it disagrees
         with the computed hash the entry is corrupt or from another branch.
    """
    if hit is None or hit.status != "succeeded":
        return False
    if getattr(hit, "inputs_hash", None) != inputs_hash:
        return False
    for name in declared:
        if name not in ctx.artifacts:
            return False
    for name in spec.requires_outputs:
        if name not in hit.outputs:
            return False
    lineage = manifest.lineage
    for artifact in hit.outputs:
        producer = lineage.producer.get(artifact)
        if producer is not None and producer != spec.name:
            # Another stage in THIS run has overwritten an artifact this cached
            # result claims to own -- stale, do not reuse.
            return False
        reads = lineage.reads.get(spec.name, ())
        consumers = lineage.consumers(artifact)
        if reads and artifact in reads and spec.name not in consumers:
            return False
    return True


class CheckpointStore(Protocol):
    def lookup(self, job_id: str, name: str, inputs_hash: str) -> StageResult | None: ...

    def record(self, job_id: str, result: StageResult) -> None: ...


class NullCheckpointStore:
    def lookup(self, job_id: str, name: str, inputs_hash: str) -> StageResult | None:
        return None

    def record(self, job_id: str, result: StageResult) -> None:
        return None


def _kahn_order(stages: Sequence[Stage]) -> list[Stage]:
    """Order stages by the inputs/outputs DAG (Kahn's algorithm).

    The ready set is a heapq keyed by the stage's original index, so stages with no
    intra-list dependencies run in their given order and ties stay deterministic.
    """
    items = list(stages)
    n = len(items)
    produced: list[set[str]] = [set(s.spec.outputs or ()) for s in items]
    producers: dict[str, list[int]] = {}
    for i, outs in enumerate(produced):
        for artifact in outs:
            producers.setdefault(artifact, []).append(i)

    deps: list[set[int]] = [set() for _ in range(n)]
    dependents: list[list[int]] = [[] for _ in range(n)]
    for i, stage in enumerate(items):
        declared = stage.spec.inputs if stage.spec.inputs is not None else ()
        for artifact in declared:
            for producer in producers.get(artifact, ()):
                if producer != i:
                    deps[i].add(producer)
                    dependents[producer].append(i)

    indegree = [len(d) for d in deps]
    ready = [i for i in range(n) if indegree[i] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for dependent in dependents[i]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)
    if len(order) != n:  # cycle: fall back to the given order for the remaining stages
        order.extend(i for i in range(n) if i not in set(order))
    return [items[i] for i in order]


def run_stages(
    stages: Sequence[Stage],
    ctx: StageContext,
    *,
    checkpoints: CheckpointStore = NullCheckpointStore(),
    should_cancel: Callable[[], bool] = lambda: False,
    on_start: Callable[[StageSpec], None] | None = None,
    on_end: Callable[[StageResult], None] | None = None,
    on_defer: Callable | None = None,
    on_admit: Callable | None = None,
    pipeline_profile: str = "",
    pipeline_version: str = "",
    stage_timeouts: Mapping[str, float] | None = None,
    admission: StageAdmission | None = None,
    abort: threading.Event | None = None,
) -> RunManifest:
    manifest = RunManifest(pipeline_profile=pipeline_profile, pipeline_version=pipeline_version, stages=[])
    stages = _kahn_order(stages)  # deterministic data-flow order over the inputs/outputs DAG
    for stage in stages:
        spec = stage.spec
        cancelled_mid_stage = False
        if abort is not None and abort.is_set():  # worker shutdown / operator cancel: same outcome as should_cancel()
            raise StageCancelled(f"cancelled before stage {spec.name!r}")
        if should_cancel():
            raise StageCancelled(f"cancelled before stage {spec.name!r}")
        # Deterministic input hashing: only DECLARED inputs contribute to the key,
        # so unrelated artifacts do not spuriously invalidate a stage.
        declared = spec.inputs if spec.inputs is not None else tuple(ctx.artifacts)
        input_hashes = {n: ctx.artifacts[n] for n in declared if n in ctx.artifacts}
        # Model identity and coordinate frame are part of ctx.params (set by the
        # host) -- including them means a model/frame change MUST invalidate cache.
        inputs_hash = compute_inputs_hash(spec.version, input_hashes, ctx.params)
        hit = checkpoints.lookup(ctx.job_id, spec.name, inputs_hash)
        if hit is not None and not _cache_result_valid(hit, spec, declared, ctx, inputs_hash, manifest):
            hit = None  # invalid cache entry: never reused, no downstream dereference
        if hit is not None and hit.status == "succeeded":  # only a succeeded stage is reusable
            result = hit
        else:
            if on_start:
                on_start(spec)
            started = datetime.now(timezone.utc)
            adm = None
            if admission is not None:  # memory-aware admission with an atomic reservation
                adm = admission.admit(
                    spec.name, should_cancel, owner=f"{ctx.job_id}:{spec.name}", on_defer=on_defer,
                )
                if adm.decision == "cancelled":
                    raise StageCancelled(adm.reason)
                ctx.state.setdefault("admission", {})[spec.name] = {"decision": adm.decision, "reason": adm.reason, "fallback": adm.fallback}
                if on_admit is not None:
                    on_admit(adm)
                if adm.decision == "cancelled":
                    raise StageCancelled(f"cancelled while waiting for memory before stage {spec.name!r}")
            try:
                attempt = 1
                rss_start = read_rss_mb() if adm is not None else None  # same source as rss_after: the growth test must compare like with like
                if adm is not None and adm.decision == "fail":  # refused, with the measured numbers: never a silent skip
                    result = StageResult(
                        name=spec.name, status="failed", inputs_hash=inputs_hash, outputs={}, metrics={**adm.metrics, "admission_refused": 1.0},
                        warnings=[], error=f"admission refused: {adm.reason}", started_at=started,
                        ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
                    )
                else:
                    attempts = 1 + (max(0, spec.retries) if spec.idempotent else 0)  # a non-idempotent stage is never re-run
                    sampler = RssSampler(admission.sampler_interval_s) if admission is not None else contextlib.nullcontext()
                    with sampler:
                        for attempt in range(1, attempts + 1):
                            try:
                                result = _run_with_deadline(stage, ctx, (stage_timeouts or {}).get(spec.name), abort)
                                result.inputs_hash = inputs_hash
                                break
                            except (Exception, StageAbandoned) as exc:  # noqa: BLE001 - recorded as a failed StageResult, never swallowed
                                result = StageResult(
                                    name=spec.name, status="failed", inputs_hash=inputs_hash, outputs={}, metrics={},
                                    warnings=[], error=repr(exc), started_at=started,
                                    ended_at=datetime.now(timezone.utc), peak_rss_mb=None,
                                )
                                if isinstance(exc, StageTimeout):
                                    result.metrics["timed_out"] = 1.0
                                    break  # an abandoned stage is never retried
                                if isinstance(exc, (StageCancelled, StageAbandoned)):
                                    result.metrics["cancelled"] = 1.0
                                    cancelled_mid_stage = True
                                    break  # a cancelled stage is never retried and never graded as anything but failed
                                if _memory_exhaustion(exc):
                                    # Another process can take memory while this stage runs.
                                    # Record that as a resource failure with the measured
                                    # numbers -- never as a generic crash, never as success.
                                    result.metrics["memory_exhausted"] = 1.0
                                    avail = read_available_ram_mb()
                                    if avail is not None:
                                        result.metrics["avail_ram_at_failure_mb"] = round(avail, 1)
                                    result.error = (
                                        f"memory exhausted during stage {spec.name!r} (available RAM "
                                        f"{'unknown' if avail is None else f'{avail:.0f} MB'}): {exc!r}"
                                    )
                                if should_cancel():
                                    break
                    if adm is not None and admission is not None:
                        rss_after = read_rss_mb()
                        admission.after_stage(spec.name, rss_start, rss_after, result.status == "failed")  # gc + cuda empty_cache when it can matter
                        rss_after = read_rss_mb()
                        result.metrics.update(adm.metrics)
                        if rss_after is not None:
                            result.metrics["rss_after_mb"] = round(rss_after, 1)
                        result.peak_rss_mb = getattr(sampler, "peak_mb", None)
                        if adm.decision == "degrade":  # a weaker path is recorded WITH its quality effect, and grades the job partial
                            result.warnings.append(f"admission degraded to {adm.fallback!r}: {adm.quality_effect} ({adm.reason})")
                            if result.status == "succeeded":
                                result.status = "degraded"
                if attempt > 1:
                    result.metrics["attempts"] = float(attempt)
            finally:
                # The claim is given back on every path: success, refusal, exception,
                # timeout, cancellation.
                if adm is not None:
                    adm.release()
            missing = [n for n in spec.requires_outputs if n not in result.outputs]
            if result.status in ("succeeded", "degraded") and missing:  # success is never reported with required outputs absent
                result.status, result.error = "failed", f"required outputs missing: {', '.join(missing)}"
            # Stage-level status is a verdict (succeeded/degraded/skipped/failed),
            # not a mutable lifecycle state; do NOT run lifecycle transitions here.
            ctx.state["last_status"] = result.status
            checkpoints.record(ctx.job_id, result)
        manifest.stages.append(result)
        manifest.lineage.add(spec.name, spec.inputs if spec.inputs is not None else tuple(ctx.artifacts), result.outputs)
        ctx.artifacts.update(result.outputs)
        if on_end:
            on_end(result)
        if cancelled_mid_stage:
            raise StageCancelled(f"cancelled during stage {spec.name!r}")  # the host maps this to its CANCELLED outcome
        if result.status == "failed" and spec.required:
            break
    return manifest
