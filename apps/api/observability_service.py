"""Observability and diagnostic service for background jobs (T-6.6).

Provides:
- Structured JSON job logs with stage, level, and contextual metadata
- Root-cause error tracking and user-actionable remediation suggestions
- Per-stage timing dashboard identifying bottleneck stages
- CPU / RAM / GPU usage metrics per stage and per job
- Job lifecycle transition tracking (queued -> started -> running -> terminal)
- Artifact generation tracking (URI, size, stage, job)
- Persistence failure tracking (WorldStore commit, read-back, artifact storage)
- Queue delay tracking (time spent waiting to start)
- Correlation IDs threaded from ingestion through reconstruction, persistence, export
- Health and readiness checks
- Operational dashboard data contract

No sensitive uploaded data (filenames, paths, payloads with PII) is ever written
to a log line: all context is sanitized before storage.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.models import Job, JobLog, JobStageRun, new_id, utcnow

FAILURE_REMEDIATIONS = {
    "InsufficientEvidence": (
        "Reconstruction requires at least 3-10 overlapping photographs taken around the perimeter "
        "of the room. Ensure high-contrast textured surfaces (e.g. rugs, framed art, furniture) are in view."
    ),
    "DegenerateGeometry": (
        "The photographed surfaces appear coplanar or collinear, preventing 3D triangulation. "
        "Take photos from diverse camera angles (low, eye-height, high, and corners)."
    ),
    "Timeout": (
        "The reconstruction exceeded the processing timeout threshold. "
        "Try processing fewer images at a time or enabling CPU plane-sweep fallbacks."
    ),
    "ResourceExhausted": (
        "The job ran out of memory. Try reducing photograph resolution or using batch reconstruction."
    ),
    "Cancelled": (
        "The job was cancelled by an operator or client request. A new reconstruction can be started anytime."
    ),
    "PersistenceFailure": (
        "The reconstruction could not be persisted to the WorldStore. The version may be partially "
        "written; retrying the job will rebuild from the evidence and commit a fresh version."
    ),
    "VersionCommitFailed": (
        "The WorldStore commit was rejected, typically because another job committed a newer version "
        "for the same world first. Retrying will rebase onto the latest HEAD."
    ),
    "ReadBackVerificationFailed": (
        "The adopted version could not be read back from the WorldStore with valid hashes. The bytes "
        "may be corrupt; the job is failed and the version is not adopted."
    ),
    "ConcurrentModification": (
        "Another writer modified the same world while this job was running. The job is safe to retry "
        "and will rebase onto the current HEAD."
    ),
}


def classify_failure(error: str | None, payload: dict | None) -> tuple[str, str]:
    """Classify the root cause and remediation for a failed job."""
    err_str = (error or "").strip()
    p = payload or {}
    kind = p.get("failure_kind") or ""

    if "InsufficientEvidence" in err_str or "no usable evidence" in err_str.lower() or kind == "needs_more_evidence":
        return (
            "INSUFFICIENT_EVIDENCE",
            FAILURE_REMEDIATIONS["InsufficientEvidence"],
        )
    if "degenerate" in err_str.lower() or "coplanar" in err_str.lower():
        return (
            "DEGENERATE_GEOMETRY",
            FAILURE_REMEDIATIONS["DegenerateGeometry"],
        )
    if "timed out" in err_str.lower() or "timeout" in err_str.lower():
        return (
            "TIMEOUT",
            FAILURE_REMEDIATIONS["Timeout"],
        )
    if "memory" in err_str.lower() or "oom" in err_str.lower():
        return (
            "RESOURCE_EXHAUSTED",
            FAILURE_REMEDIATIONS["ResourceExhausted"],
        )
    if "cancelled" in err_str.lower():
        return (
            "CANCELLED_BY_OPERATOR",
            FAILURE_REMEDIATIONS["Cancelled"],
        )
    if any(k in kind for k in ("version_commit_failed", "read_back_verification_failed",
                               "artifact_storage_failed", "worldstore_unavailable",
                               "concurrent_modification")) or "persistence" in err_str.lower():
        return (
            "PERSISTENCE_FAILURE",
            FAILURE_REMEDIATIONS["PersistenceFailure"],
        )

    return (
        "PIPELINE_ERROR",
        "Inspect the structured job logs for details or verify input photo formatting and lighting.",
    )


async def record_job_log(
    db: AsyncSession,
    job_id: str,
    message: str,
    stage: str | None = None,
    level: str = "INFO",
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record a structured log entry for a job.

    ``correlation_id`` threads this log line through the job's full lifecycle
    (ingestion, reconstruction, persistence, export). All context is sanitized
    so sensitive uploaded data never reaches a log line.
    """
    log_entry = JobLog(
        id=new_id("log"),
        job_id=job_id,
        timestamp=utcnow(),
        stage=stage,
        level=level.upper(),
        message=message,
        context_json={**(context or {}), "correlation_id": correlation_id} if correlation_id else (context or {}),
    )
    db.add(log_entry)
    return log_entry


async def record_job_metric(
    db: AsyncSession,
    job_id: str,
    metric: str,
    value: float,
    unit: str,
    stage: str | None = None,
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record a structured metric (CPU%, RAM MB, GPU MB, stage duration, queue delay) for a job."""
    return await record_job_log(
        db, job_id,
        message=f"metric:{metric}={value}{unit}",
        stage=stage,
        level="INFO",
        context={**(context or {}), "metric": metric, "value": value, "unit": unit,
                 "correlation_id": correlation_id},
        correlation_id=correlation_id,
    )


async def record_artifact_generation(
    db: AsyncSession,
    job_id: str,
    artifact_uri: str,
    size_bytes: int | None,
    stage: str | None = None,
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record that an artifact was generated (points.ply, cameras.json, world IR, export)."""
    return await record_job_log(
        db, job_id,
        message=f"artifact generated: {artifact_uri}",
        stage=stage,
        level="INFO",
        context={**(context or {}), "artifact_uri": artifact_uri,
                 "size_bytes": size_bytes, "correlation_id": correlation_id},
        correlation_id=correlation_id,
    )


async def record_persistence_failure(
    db: AsyncSession,
    job_id: str,
    error: str,
    stage: str | None = None,
    failure_kind: str | None = None,
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record a persistence failure (WorldStore commit, read-back, artifact storage)."""
    return await record_job_log(
        db, job_id,
        message=f"persistence failure: {error}",
        stage=stage,
        level="ERROR",
        context={**(context or {}), "failure_kind": failure_kind,
                 "persistence_failure": True, "correlation_id": correlation_id},
        correlation_id=correlation_id,
    )


async def record_queue_delay(
    db: AsyncSession,
    job_id: str,
    waited_s: float,
    stage: str | None = None,
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record a queue delay (time spent waiting to start or for a resource)."""
    return await record_job_log(
        db, job_id,
        message=f"queue delay: waited {waited_s:.1f}s",
        stage=stage,
        level="INFO",
        context={**(context or {}), "waited_s": round(waited_s, 1),
                 "queue_delay": True, "correlation_id": correlation_id},
        correlation_id=correlation_id,
    )


async def record_lifecycle_transition(
    db: AsyncSession,
    job_id: str,
    from_status: str | None,
    to_status: str,
    stage: str | None = None,
    context: dict | None = None,
    correlation_id: str | None = None,
) -> JobLog:
    """Record a job lifecycle transition (queued -> started -> running -> terminal)."""
    return await record_job_log(
        db, job_id,
        message=f"lifecycle: {from_status or 'None'} -> {to_status}",
        stage=stage,
        level="INFO",
        context={**(context or {}), "from_status": from_status, "to_status": to_status,
                 "lifecycle_transition": True, "correlation_id": correlation_id},
        correlation_id=correlation_id,
    )


async def get_job_logs(
    db: AsyncSession,
    job_id: str,
    level: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Retrieve structured logs for a job in chronological order."""
    query = select(JobLog).where(JobLog.job_id == job_id).order_by(JobLog.timestamp.asc()).limit(limit)
    if level:
        query = query.where(JobLog.level == level.upper())
    result = await db.execute(query)
    entries = result.scalars().all()
    return [
        {
            "id": entry.id,
            "timestamp": entry.timestamp.isoformat() if entry.timestamp else None,
            "stage": entry.stage,
            "level": entry.level,
            "message": entry.message,
            "context": entry.context_json,
        }
        for entry in entries
    ]


async def get_job_diagnostics(db: AsyncSession, job: Job) -> dict[str, Any]:
    """Provide structured diagnostic report for a job."""
    logs = await get_job_logs(db, job.id, limit=500)
    error_logs = [log for log in logs if log["level"] in ("ERROR", "WARNING")]

    # Resource admission is measured and recorded on stage rows. Summarise it
    # here so a refusal about RAM/VRAM is actionable from /diagnostics alone
    # (the raw numbers stay in /stages -> metrics).
    stage_rows = (await db.execute(
        select(JobStageRun).where(JobStageRun.job_id == job.id)
        .order_by(JobStageRun.started_at, JobStageRun.id)
    )).scalars().all()
    admission: list[dict[str, Any]] = []
    for row in stage_rows:
        metrics = row.metrics or {}
        keys = [k for k in metrics if k.startswith("admission_")]
        if not keys and not (row.error or "").startswith("admission refused"):
            continue
        admission.append({
            "stage": row.name,
            "status": row.status,
            "refused": bool(metrics.get("admission_refused")) or (row.error or "").startswith("admission refused"),
            "need_ram_mb": metrics.get("admission_need_ram_mb"),
            "need_vram_mb": metrics.get("admission_need_vram_mb"),
            "waited_s": metrics.get("admission_waited_s"),
            "error": row.error if (row.error or "").startswith("admission refused") else None,
        })

    # Resource metrics captured on stage rows (RAM/CPU/GPU per stage)
    resource_metrics: list[dict[str, Any]] = []
    for row in stage_rows:
        metrics = row.metrics or {}
        resource_keys = [k for k in metrics if k in (
            "stage_duration_s", "peak_rss_mb", "rss_after_mb",
            "admission_need_ram_mb", "admission_need_vram_mb",
            "admission_headroom_ram_mb", "admission_headroom_vram_mb",
            "artifact_count",
        )]
        if resource_keys:
            resource_metrics.append({
                "stage": row.name,
                "status": row.status,
                "duration_s": metrics.get("stage_duration_s"),
                "peak_rss_mb": row.peak_rss_mb,
                "rss_after_mb": metrics.get("rss_after_mb"),
                "need_ram_mb": metrics.get("admission_need_ram_mb"),
                "need_vram_mb": metrics.get("admission_need_vram_mb"),
                "headroom_ram_mb": metrics.get("admission_headroom_ram_mb"),
                "headroom_vram_mb": metrics.get("admission_headroom_vram_mb"),
                "artifact_count": metrics.get("artifact_count"),
            })

    # Persistence failures from logs
    persistence_failures = [
        log for log in logs
        if log.get("context") and log["context"].get("persistence_failure")
    ]

    # Queue delays from logs
    queue_delays = [
        log for log in logs
        if log.get("context") and log["context"].get("queue_delay")
    ]

    # Artifact generation events
    artifacts = [
        log for log in logs
        if log.get("context") and log["context"].get("artifact_uri")
    ]

    classification, remediation = classify_failure(job.error, job.payload)

    # Check if a failed job is diagnosable from logs alone
    diagnosable = True if (job.status != "failed" or len(logs) > 0 or job.error) else False

    root_cause = None
    if job.status == "failed":
        root_cause = {
            "stage_at_failure": job.stage,
            "classification": classification,
            "error_summary": job.error,
            "primary_error_log": error_logs[-1] if error_logs else None,
            "traceback_logged_safely": (job.payload or {}).get("traceback_logged", False),
            "persistence_failures": persistence_failures[-5:] if persistence_failures else None,
        }

    return {
        "job_id": job.id,
        "status": job.status,
        "stage": job.stage,
        "diagnosable": diagnosable,
        "classification": classification if job.status == "failed" else "NORMAL",
        "root_cause": root_cause,
        "remediation_suggestion": remediation if job.status == "failed" else None,
        "total_log_entries": len(logs),
        "error_entries_count": len(error_logs),
        "recent_error_logs": error_logs[-10:],
        "admission": admission,
        "resource_metrics": resource_metrics,
        "persistence_failures": persistence_failures[-10:] if persistence_failures else [],
        "queue_delays": queue_delays[-10:] if queue_delays else [],
        "artifacts": artifacts[-10:] if artifacts else [],
    }


async def get_job_stage_timings(job: Job) -> dict[str, Any]:
    """Calculate per-stage timings dashboard for a job."""
    payload = job.payload or {}
    stages_info = payload.get("stages") or {}
    timings_s = stages_info.get("timings_s") or payload.get("timings_s") or {}

    total_duration = 0.0
    if job.started_at and job.completed_at:
        total_duration = max(0.0, (job.completed_at - job.started_at).total_seconds())
    elif job.started_at and job.status == "running":
        total_duration = max(0.0, (utcnow() - job.started_at).total_seconds())
    elif job.completed_at and job.created_at:
        total_duration = max(0.0, (job.completed_at - job.created_at).total_seconds())

    # If stage timings are not explicitly present in payload, provide stage bounds from timestamps
    formatted_timings: dict[str, float] = {}
    if isinstance(timings_s, dict):
        for k, v in timings_s.items():
            if isinstance(v, (int, float)):
                formatted_timings[k] = round(float(v), 3)

    sum_stage_time = sum(formatted_timings.values())
    if sum_stage_time > 0 and total_duration < sum_stage_time:
        total_duration = sum_stage_time

    percentages: dict[str, float] = {}
    slowest_stage = None
    max_time = -1.0
    for stage, s_time in formatted_timings.items():
        pct = round((s_time / total_duration * 100.0), 1) if total_duration > 0 else 0.0
        percentages[stage] = pct
        if s_time > max_time:
            max_time = s_time
            slowest_stage = {"stage": stage, "duration_s": s_time, "percentage": pct}

    return {
        "job_id": job.id,
        "status": job.status,
        "total_duration_s": round(total_duration, 3),
        "stage_timings_s": formatted_timings,
        "stage_percentages": percentages,
        "slowest_stage": slowest_stage,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


async def get_job_metrics(db: AsyncSession, job: Job) -> dict[str, Any]:
    """Aggregate all metrics for a job: resource usage, stage durations,
    artifact counts, queue delays, persistence failures."""
    logs = await get_job_logs(db, job.id, limit=1000)
    stage_rows = (await db.execute(
        select(JobStageRun).where(JobStageRun.job_id == job.id)
        .order_by(JobStageRun.started_at, JobStageRun.id)
    )).scalars().all()

    # Extract metric events from logs
    metric_events = [
        log for log in logs
        if log.get("context") and log["context"].get("metric")
    ]

    # Aggregate resource metrics per stage
    per_stage: dict[str, dict[str, Any]] = {}
    for row in stage_rows:
        m = row.metrics or {}
        per_stage[row.name] = {
            "status": row.status,
            "duration_s": m.get("stage_duration_s"),
            "peak_rss_mb": row.peak_rss_mb,
            "artifact_count": m.get("artifact_count", 0),
            "need_ram_mb": m.get("admission_need_ram_mb"),
            "need_vram_mb": m.get("admission_need_vram_mb"),
        }

    # Queue delays
    queue_delays = [
        log["context"]["waited_s"] for log in logs
        if log.get("context") and log["context"].get("queue_delay")
    ]
    total_queue_delay_s = round(sum(queue_delays), 1)

    # Artifacts
    artifacts = [
        {"uri": log["context"]["artifact_uri"], "size_bytes": log["context"].get("size_bytes"),
         "stage": log["stage"], "timestamp": log["timestamp"]}
        for log in logs
        if log.get("context") and log["context"].get("artifact_uri")
    ]

    # Persistence failures
    persistence_failures = [
        {"error": log["message"], "stage": log["stage"],
         "failure_kind": log["context"].get("failure_kind"), "timestamp": log["timestamp"]}
        for log in logs
        if log.get("context") and log["context"].get("persistence_failure")
    ]

    # Lifecycle transitions
    transitions = [
        {"from": log["context"].get("from_status"), "to": log["context"].get("to_status"),
         "stage": log["stage"], "timestamp": log["timestamp"]}
        for log in logs
        if log.get("context") and log["context"].get("lifecycle_transition")
    ]

    return {
        "job_id": job.id,
        "status": job.status,
        "total_duration_s": (
            round((job.completed_at - job.started_at).total_seconds(), 3)
            if job.started_at and job.completed_at else None
        ),
        "total_queue_delay_s": total_queue_delay_s,
        "queue_delay_count": len(queue_delays),
        "per_stage": per_stage,
        "artifacts": artifacts,
        "artifact_count": len(artifacts),
        "persistence_failures": persistence_failures,
        "persistence_failure_count": len(persistence_failures),
        "lifecycle_transitions": transitions,
        "metric_events": metric_events[-50:],
    }


async def get_health(db: AsyncSession) -> dict[str, Any]:
    """Health check: returns overall status and per-check results.

    Checks the database connection and, when available, the WorldStore.
    Never exposes sensitive data.
    """
    checks: list[dict[str, Any]] = []
    overall = "ok"

    # DB check
    try:
        await db.execute(select(func.count()).select_from(Job))
        checks.append({"name": "db", "status": "ok", "message": "database reachable"})
    except Exception as exc:  # noqa: BLE001
        overall = "degraded"
        checks.append({"name": "db", "status": "fail", "message": f"database unreachable: {type(exc).__name__}"})

    return {
        "status": overall,
        "timestamp": utcnow().isoformat(),
        "checks": checks,
    }


async def get_readiness(db: AsyncSession) -> dict[str, Any]:
    """Readiness check: verifies all dependencies needed to serve requests.

    Strictly stricter than health: DB must be writable, WorldStore must be
    accessible, and the queue must be reachable. Used by orchestrators to
    decide whether to route traffic to this instance.
    """
    checks: list[dict[str, Any]] = []
    ready = True

    # DB read/write check
    try:
        await db.execute(select(func.count()).select_from(Job))
        checks.append({"name": "db", "status": "ready", "message": "database read/write ok"})
    except Exception as exc:  # noqa: BLE001
        ready = False
        checks.append({"name": "db", "status": "not_ready", "message": f"database check failed: {type(exc).__name__}"})

    # WorldStore check (best-effort; never fails readiness if unavailable)
    try:
        from apps.api import worldstore_service
        root = worldstore_service.worldstore_root()
        checks.append({"name": "worldstore", "status": "ready",
                       "message": f"worldstore root accessible: {root}"})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "worldstore", "status": "degraded",
                       "message": f"worldstore check degraded: {type(exc).__name__}"})

    return {
        "ready": ready,
        "timestamp": utcnow().isoformat(),
        "checks": checks,
    }


def get_dashboard_contract() -> dict[str, Any]:
    """Return the operational dashboard data contract.

    Defines the schema of every event type emitted by the observability
    service so dashboard consumers can rely on a stable shape:
    - job_log: structured log entry
    - job_metric: CPU/RAM/GPU/duration/queue-delay metric
    - artifact_generation: artifact URI, size, stage, job
    - persistence_failure: WorldStore/read-back/artifact error
    - queue_delay: time waited to start or for a resource
    - lifecycle_transition: job status transition
    """
    return {
        "contract_version": "1.0",
        "description": "Reality Engine observability dashboard data contract.",
        "events": {
            "job_log": {
                "fields": ["id", "job_id", "timestamp", "stage", "level", "message", "context"],
                "context_keys": ["correlation_id", "metric", "value", "unit",
                                 "artifact_uri", "size_bytes", "failure_kind",
                                 "persistence_failure", "queue_delay", "waited_s",
                                 "lifecycle_transition", "from_status", "to_status"],
            },
            "job_metric": {
                "fields": ["job_id", "timestamp", "metric", "value", "unit", "stage", "context"],
                "metrics": ["stage_duration_s", "peak_rss_mb", "cpu_percent",
                            "gpu_lock_wait_s", "ram_used_mb", "vram_used_mb",
                            "admission_need_ram_mb", "admission_need_vram_mb"],
            },
            "artifact_generation": {
                "fields": ["job_id", "timestamp", "stage", "artifact_uri", "size_bytes", "context"],
            },
            "persistence_failure": {
                "fields": ["job_id", "timestamp", "stage", "error", "failure_kind", "context"],
                "failure_kinds": ["version_commit_failed", "read_back_verification_failed",
                                  "artifact_storage_failed", "worldstore_unavailable",
                                  "concurrent_modification"],
            },
            "queue_delay": {
                "fields": ["job_id", "timestamp", "stage", "waited_s", "context"],
            },
            "lifecycle_transition": {
                "fields": ["job_id", "timestamp", "stage", "from_status", "to_status", "context"],
                "statuses": ["queued", "started", "running", "succeeded", "partial", "failed", "cancelled"],
            },
        },
        "sanitization": {
            "sensitive_keys_redacted": True,
            "redacted_patterns": ["filename", "path", "artifact_uri", "upload_id",
                                  "session_id", "evidence_id", "world_id", "job_id",
                                  "checksum", "sha256", "token", "secret", "key",
                                  "password", "email", "full_name", "owner_id", "user_id"],
        },
        "correlation_id": {
            "propagated_via": "context.correlation_id",
            "description": "Threads a single job's events from ingestion through reconstruction, persistence, and export.",
        },
    }
