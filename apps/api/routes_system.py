"""Routes: what the system has verified, and what this machine can run right now (engine.core.verification)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import AuthContext, Role, get_auth_context
from apps.api.db import get_db
from apps.api.queue_diagnostics import queue_diagnostics
from engine.core import verification

system = APIRouter(prefix="/api/system", tags=["system"])


@system.get("/verification")
async def get_verification() -> dict:
    """The verification registry (IMPLEMENTED / SYNTHETICALLY VERIFIED / REAL-WORLD VERIFIED, with EXTERNAL
    VERIFICATION PENDING items listed beside each capability) plus a probe-only runtime availability report."""
    return {**verification.report(), "runtime": [a.to_dict() for a in verification.runtime_availability()]}


@system.get("/workers")
async def get_worker_health(
    db: AsyncSession = Depends(get_db), auth: AuthContext = Depends(get_auth_context)
) -> dict:
    """Aggregate queue depth and worker liveness.

    Tenant-scoped for ordinary callers; system administrators receive the
    fleet-wide view. Only counts are returned -- never job payloads, errors,
    identifiers or other tenants' data.
    """
    return await queue_diagnostics(
        db, team_id=auth.tenant_id,
        include_all=bool(auth.role == Role.SYSTEM_ADMIN),
    )
