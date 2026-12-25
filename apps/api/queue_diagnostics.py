"""Operational queue/worker diagnostics derived from durable Job rows.

Read-only. Tenant-scoped by default: a non-admin sees only the state of its own
jobs. No tenant identifiers, payloads, errors or artifact paths are exposed --
only aggregate counts, which is what an operator needs to answer "is work
moving?" without learning another tenant's business.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api import jobs as jobrunner
from apps.api.models import Job, utcnow
from reconstruction.proc import is_worker_alive

STATUSES = ("queued", "running", "succeeded", "partial", "failed", "cancelled")


def _scoped(statement, *, team_id: str | None, include_all: bool):
    """Add the tenant predicate unless the caller is allowed a fleet-wide view."""
    if include_all:
        return statement
    return statement.where(Job.team_id == team_id)


async def queue_diagnostics(db: AsyncSession, *, team_id: str | None, include_all: bool = False) -> dict:
    """Aggregate queue state. ``include_all`` is for system administrators only."""
    base = _scoped(select(Job.status, func.count()).group_by(Job.status),
                   team_id=team_id, include_all=include_all)
    counts = {name: 0 for name in STATUSES}
    for status, n in (await db.execute(base)).all():
        counts[status] = int(n)

    stale_after = jobrunner._stale_after_seconds()
    stale_cutoff = utcnow() - timedelta(seconds=stale_after)
    stale = (await db.execute(_scoped(
        select(func.count()).select_from(Job).where(
            Job.status == jobrunner.JOB_RUNNING, Job.heartbeat_at < stale_cutoff
        ), team_id=team_id, include_all=include_all))).scalar_one()

    oldest_queued = (await db.execute(_scoped(
        select(func.min(Job.created_at)).where(Job.status == jobrunner.JOB_QUEUED),
        team_id=team_id, include_all=include_all))).scalar_one()

    running = (await db.execute(_scoped(
        select(Job.id, Job.worker_id).where(Job.status == jobrunner.JOB_RUNNING),
        team_id=team_id, include_all=include_all))).all()
    live_workers = sum(1 for job_id, worker_id in running if worker_id and is_worker_alive(job_id))

    def _age_seconds(created) -> float | None:
        if not isinstance(created, datetime):
            return None
        now = utcnow()
        # SQLite returns naive datetimes; Postgres returns tz-aware ones.
        if created.tzinfo is None:
            created = created.replace(tzinfo=now.tzinfo)
        return max(0.0, (now - created).total_seconds())

    return {
        "queue_depth": counts["queued"],
        "running": counts["running"],
        "terminal": {name: counts[name] for name in ("succeeded", "partial", "failed", "cancelled")},
        "stale_running": int(stale),
        "live_workers": live_workers,
        "oldest_queued_age_s": _age_seconds(oldest_queued),
        "stale_after_s": stale_after,
    }
