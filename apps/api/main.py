"""Reality Engine application API.

FastAPI service in front of the existing computational engine. The CLI and
this API share the same domain services; no computation is duplicated.

Run:  uvicorn apps.api.main:app --port 8100
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from apps.api import jobs as jobrunner
from apps.api.auth import auth_middleware
from apps.api.body_limit import BodyLimitMiddleware
from apps.api.db import dispose_db, init_db
from apps.api.routes_account import account_router, auth_router
from apps.api.routes_adoptions import adoptions_router
from apps.api.routes_artifacts import artifacts
from apps.api.routes_assets import assets_router
from apps.api.routes_assistant import assistant, assistant_tools
from apps.api.routes_completion import completion
from apps.api.routes_construction import construction
from apps.api.routes_crops import crops
from apps.api.routes_evidence_quality import quality
from apps.api.routes_export import export
from apps.api.routes_furniture import furniture_router
from apps.api.routes_geo import geo
from apps.api.multiscale_world import multiscale_world
from apps.api.routes_intent import estimate_router as intent_estimate
from apps.api.routes_intent import intent_router
from apps.api.routes_jobs import activity, jobs, notifications
from apps.api.routes_measurements import measurements
from apps.api.routes_navigation import navigation
from apps.api.routes_places import places
from apps.api.routes_misc import evidence, uploads
from apps.api.routes_procedural import procedural, templates_router
from apps.api.routes_proposals import pipeline_router, proposals
from apps.api.routes_query import query
from apps.api.routes_reconstructions import reconstructions, world_status
from apps.api.routes_registration import registration
from apps.api.routes_sessions import health, sessions
from apps.api.routes_sites import sites
from apps.api.routes_splats import splats_router
from apps.api.routes_spatial_global import spatial_global_router
from apps.api.routes_temporal import temporal_router
from apps.api.routes_bcf import bcf_router
from apps.api.routes_surface_quality import surface_quality_router
from apps.api.routes_drawings import drawings_router
from apps.api.studio_inspection import studio_inspection
from apps.api.studio_correction import studio_correction
from apps.api.studio_quality_summary import studio_quality_summary
from apps.api.routes_mep import mep_router
from apps.api.routes_collab import collab_router
from apps.api.routes_takeoff import takeoff_router
from apps.api.routes_life_safety import life_safety_router
from apps.api.routes_thermal_envelope import thermal_envelope_router
from apps.api.routes_system import system
from apps.api.routes_engines import engines_router
from apps.api.routes_evidence_world import evidence_world_router
from apps.api.routes_spatial_global import spatial_global_router
from apps.api.routes_technologies import technologies_router
from apps.api.routes_usage import router as usage_router
from apps.api.routes_billing import router as billing_router
from apps.api.routes_worlds import worlds

log = logging.getLogger("reality.api")

app = FastAPI(title="Reality Engine API", version="0.1.0")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # The request-id middleware is outermost, so the ID exists even when auth
    # or routing failed before the handler ran. Log it: a 500 response must be
    # traceable to one request without echoing internals to the caller.
    rid = getattr(request.state, "request_id", "-")
    log.exception("Unhandled server exception request_id=%s on %s %s: %s", rid, request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Request ID logged.", "code": "internal", "request_id": rid},
        headers={"X-Request-ID": rid},
    )


# CT03: every error reply carries a fixed `code` (from its status) and the request ID,
# beside the unchanged `detail`. Headers the raiser set (e.g. Retry-After) are kept.
_ERROR_CODES = {404: "not_found", 409: "conflict", 413: "too_large", 422: "invalid_input", 500: "internal"}


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    rid = getattr(request.state, "request_id", "-")
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": _ERROR_CODES.get(exc.status_code, "error"), "request_id": rid},
        headers={**(exc.headers or {}), "X-Request-ID": rid},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    rid = getattr(request.state, "request_id", "-")
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(exc.errors()), "code": _ERROR_CODES[422], "request_id": rid},
        headers={"X-Request-ID": rid},
    )


# Added first, so it sits innermost: auth and rate limiting run before it, and it wraps what the route reads.
app.add_middleware(BodyLimitMiddleware)


@app.middleware("http")
async def security_headers_middleware(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    return response
# Added before CORS so CORS stays outermost (401 responses still carry CORS headers).
app.middleware("http")(auth_middleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Outermost middleware: every response, including failures short-circuited by
# auth/CORS, carries a traceable request ID. An incoming ID is trusted only if
# it is a bounded, printable token -- an attacker-supplied header must never be
# reflected verbatim into a response or a log line.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    incoming = request.headers.get("X-Request-ID", "").strip()
    rid = incoming if _SAFE_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response

# `quality` before `evidence`: /api/evidence/quality must not be captured by /api/evidence/{evidence_id}
for router in (health, sessions, uploads, quality, evidence, reconstructions, world_status, registration, worlds, adoptions_router, proposals, pipeline_router, artifacts, geo, sites, places, procedural, templates_router, measurements, query, export, jobs, notifications, activity, system, intent_router, intent_estimate, completion, assistant_tools, assistant, technologies_router, engines_router, evidence_world_router, spatial_global_router, assets_router, usage_router, furniture_router, construction, navigation, splats_router, temporal_router, bcf_router, surface_quality_router, drawings_router, mep_router, collab_router, takeoff_router, life_safety_router,     thermal_envelope_router, crops, multiscale_world, studio_inspection, studio_correction, studio_quality_summary):
    app.include_router(router)

app.include_router(auth_router, prefix="/api/auth", tags=["auth"])
app.include_router(account_router, prefix="/api/account", tags=["account"])
app.include_router(billing_router)


@app.get('/health', tags=['health'])
@app.get('/healthz', tags=['health'])
async def healthz_check() -> dict:
    from apps.api.models import utcnow
    return {'status': 'ok', 'time': utcnow().isoformat()}


@app.on_event("startup")
async def _startup() -> None:
    await init_db()
    # Recover any jobs that were orphaned by a previous worker crash
    try:
        from apps.api.db import get_sessionmaker
        maker = get_sessionmaker()
        async with maker() as db:
            from reconstruction.proc import recover_orphaned_jobs
            await recover_orphaned_jobs(db)
    except Exception:
        import logging
        log = logging.getLogger("reality.api.startup")
        log.exception("startup orphan recovery failed")
    # A previous process may have died between writing a WorldStore version and adopting it: quarantine such
    # orphans BEFORE the worker starts, so a retry can never duplicate them. Never blocks startup.
    try:
        from apps.api import worldstore_service
        from apps.api.db import get_sessionmaker

        async with get_sessionmaker()() as db:
            report = await worldstore_service.reconcile_adoptions(db)
        if report["errors"]:
            import logging
            logging.getLogger("reality.api.startup").error("adoption recovery incomplete: %s", report["errors"])
    except Exception:
        import logging
        logging.getLogger("reality.api.startup").exception("startup adoption recovery failed")
    # first start on this PC: measure it, so only the models it can handle are offered and run (nothing is downloaded here)
    if os.environ.get("REALITY_ENV") != "test":
        try:
            from engine.hardware import model_gate

            if model_gate.load_benchmark() is None:
                await asyncio.to_thread(model_gate.run_benchmark)
        except Exception:
            import logging
            logging.getLogger("reality.api.startup").exception("hardware benchmark failed")
    enable_worker = (
        not os.environ.get("REALITY_DISABLE_IN_PROCESS_WORKER")
        and os.environ.get("ENABLE_WORKER", "true").lower() in ("true", "1", "yes")
    )
    if enable_worker:
        app.state.worker = asyncio.create_task(jobrunner.worker_loop())
    else:
        app.state.worker = None

    try:
        from engine.pipeline.facade import register_default_refinement_engines
        from engine.quality.refinement_engines import registered_kinds

        before = set(registered_kinds())
        register_default_refinement_engines()
        app.state.refinement_kinds = set(registered_kinds()) - before
    except Exception:
        import logging
        logging.getLogger("reality.api.startup").exception("refinement engine registration failed")

    # Wire licence-eligible depth model adapters into the depth_intelligence group at startup.
    # External registration per P0 rule #20: no changes to group.py/group_adapter.py/orchestrator.py/ports.py.
    # Weights load lazily on first inference, so startup wiring is fast and safe.
    # midas_dpt (CC-BY-NC-40, license_ineligible per preflight) is intentionally excluded.
    try:
        from engine_groups.depth_intelligence import DepthIntelligenceGroup
        from engine_groups.depth_intelligence.models.depth_anything_v2.adapter import (
            DepthAnythingV2ModelAdapter,
        )

        _depth_group = DepthIntelligenceGroup()
        _depth_adapter = DepthAnythingV2ModelAdapter()
        _depth_group.register_adapter(
            "depth_anything_v2", _depth_adapter, _depth_adapter.port_id()
        )
        app.state.depth_group = _depth_group
        app.state.depth_adapter = _depth_adapter
    except Exception:
        import logging

        logging.getLogger("reality.api.startup").exception("depth adapter wiring failed")

    # Wire every licence-eligible model that passed real inference + validation into app.state.
    # Weights load lazily on first inference, so startup wiring is fast and safe.
    # Registration here is deliberately separate from engine groups: formal detection /
    # segmentation / MVS groups are tracked as blocked work (see docs/IMPLEMENTATION_LEDGER.md).
    _verified_adapters: dict[str, object] = {}
    for _eid, _cls_path, _cls_name in (
        ("grounding_dino", "engine.multiengine.adapters.perception_detectors", "GroundingDinoEngineAdapter"),
        ("florence2", "engine.multiengine.adapters.perception_detectors", "Florence2EngineAdapter"),
        ("owlvit", "engine.multiengine.adapters.perception_detectors", "OwlVitEngineAdapter"),
        ("sam2", "engine.multiengine.adapters.perception_segmenters", "Sam2EngineAdapter"),
        ("open3d_tsdf", "engine.multiengine.adapters.volumetric_surface", "Open3DTSDFEngineAdapter"),
    ):
        try:
            _mod = __import__(_cls_path, fromlist=[_cls_name])
            _cls = getattr(_mod, _cls_name)
            _reg = __import__("engine.multiengine.registry", fromlist=["default_registry"]).default_registry(
                include_extended=True
            )
            _spec = _reg.get(_eid)
            _adapter = _cls(_spec)
            _verified_adapters[_eid] = _adapter
        except Exception:
            import logging

            logging.getLogger("reality.api.startup").exception("verified adapter wiring failed for %s", _eid)
    app.state.verified_adapters = _verified_adapters


@app.on_event("shutdown")
async def _shutdown() -> None:
    import logging

    log = logging.getLogger("reality.api.shutdown")
    # The registry is process-wide: take back what this app's startup added, so a stopped app leaves no engine behind.
    from engine.quality.refinement_engines import unregister_engine

    for kind in getattr(app.state, "refinement_kinds", ()):
        unregister_engine(kind)
    app.state.refinement_kinds = set()
    task = getattr(app.state, "worker", None)
    if task:
        task.cancel()
        try:
            # Bounded shutdown: a worker wedged in an uninterruptible
            # await must not wedge process exit (or test-client
            # teardown) forever -- running jobs are reaped as stale on
            # the next startup instead.
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            log.warning("worker did not stop within 10s; leaving it behind")
    try:
        await asyncio.wait_for(dispose_db(), timeout=10.0)
    except asyncio.TimeoutError:
        log.warning("db dispose timed out; leaving pool behind")
