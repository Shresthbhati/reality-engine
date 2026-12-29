"""Routes: what the system has verified, and what this machine can run right now (engine.core.verification)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel

from apps.api.auth import AuthContext, Role, get_auth_context
from apps.api.db import get_db
from apps.api.queue_diagnostics import queue_diagnostics
from engine.core import verification
from engine.multiengine.admission_audit import admission_report

system = APIRouter(prefix="/api/system", tags=["system"])


@system.get("/verification")
async def get_verification() -> dict:
    """The verification registry (IMPLEMENTED / SYNTHETICALLY VERIFIED / REAL-WORLD VERIFIED, with EXTERNAL
    VERIFICATION PENDING items listed beside each capability) plus a probe-only runtime availability report."""
    return {**verification.report(), "runtime": [a.to_dict() for a in verification.runtime_availability()]}


@system.get("/admission")
async def get_admission_audit() -> dict:
    """Registry admission audit: classifies each engine by its honest implementation state."""
    return admission_report()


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

def _require_local_machine(request: Request) -> None:
    """These endpoints reveal/change this machine's tools; local callers only. Fail closed."""
    from apps.api.auth import _LOOPBACK

    host = request.client.host if request.client else "127.0.0.1"
    if host not in _LOOPBACK:
        raise HTTPException(403, "This endpoint is only available on this machine.")


@system.get("/tools")
async def get_tools(request: Request) -> dict:
    """Probe reconstruction tools on THIS machine: COLMAP discovery + video support."""
    _require_local_machine(request)
    from engine.pipeline import tools_probe

    return {"colmap": tools_probe.colmap_snapshot(), "video": tools_probe.video_snapshot()}


class ColmapPathIn(BaseModel):
    path: str


@system.put("/tools/colmap")
async def set_colmap_path(body: ColmapPathIn, request: Request) -> dict:
    """Point the reconstruction pipeline at a local COLMAP (file or folder);
    an empty path clears the saved setting. A non-empty invalid path is refused."""
    _require_local_machine(request)
    from engine.pipeline import tools_probe

    try:
        colmap = tools_probe.set_colmap_path(str(body.path or ""))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"colmap": colmap}



@system.get("/process-metrics")
async def get_process_metrics(request: Request) -> dict:
    """Peak/current process RSS and (where available) VRAM for this backend process.

    Local-machine only. Returns nulls when psutil/torch are unavailable rather
    than fabricating values.
    """
    _require_local_machine(request)
    rss_mb = None
    peak_rss_mb = None
    vram_mb = None
    peak_vram_mb = None
    try:
        import psutil

        proc = psutil.Process()
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        peak_rss_mb = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024 * 1024), 2)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return {
        "rss_mb": rss_mb,
        "peak_rss_mb": peak_rss_mb,
        "vram_mb": vram_mb,
        "peak_vram_mb": peak_vram_mb,
    }
