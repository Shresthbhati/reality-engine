"""Refuse an oversized request body before Starlette spools the multipart form to disk."""

from __future__ import annotations

from fastapi import HTTPException
from starlette.responses import JSONResponse

from apps.api.routes_engines import _MAX_PHOTO_BYTES

# path -> most bytes of request body accepted (the file limit plus room for the multipart framing)
LIMITS = {"/api/engines/image-to-3d": _MAX_PHOTO_BYTES + 64 * 1024}
_TOO_LARGE = "The photo must be 15 MB or smaller"


class BodyLimitMiddleware:
    """Pure ASGI: it has to wrap ``receive``, which an ``http`` middleware cannot."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        limit = LIMITS.get(scope["path"]) if scope["type"] == "http" else None
        if limit is None:
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await JSONResponse({"detail": _TOO_LARGE, "code": "too_large"}, 413)(scope, receive, send)
        read = 0

        async def bounded():
            nonlocal read
            message = await receive()
            read += len(message.get("body", b""))
            if read > limit:
                raise HTTPException(413, _TOO_LARGE)  # FastAPI's form parser re-raises this one as is
            return message

        await self.app(scope, bounded, send)
