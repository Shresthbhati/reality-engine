"""Refuse an oversized request body before Starlette spools the multipart form to disk."""

from __future__ import annotations

from fastapi import HTTPException
from starlette.responses import JSONResponse

from apps.api.routes_engines import _MAX_PHOTO_BYTES
from apps.api.routes_misc import _CHECK_MAX_FILES, _max_upload_bytes
from apps.api.routes_reconstructions import MAX_FILES_PER_REQUEST

_FRAMING = 64 * 1024  # room for the multipart framing around one file
_FORM_TYPES = (b"multipart/form-data", b"application/x-www-form-urlencoded")
_PHOTO_PATH = "/api/engines/image-to-3d"


def _limit_for(path: str, headers: dict) -> int | None:
    """Most bytes of request body accepted, or None for a body that is not a form."""
    if path == _PHOTO_PATH:
        return _MAX_PHOTO_BYTES + _FRAMING
    if not headers.get(b"content-type", b"").lower().startswith(_FORM_TYPES):
        return None
    if path == "/api/uploads/resumable/start":  # fields only, no file
        return _FRAMING
    # Every other form is one file at most, unless named here: a new upload route is capped without being listed.
    files = {"/api/uploads/check": _CHECK_MAX_FILES, "/api/reconstructions": MAX_FILES_PER_REQUEST}.get(path, 1)
    return files * (_max_upload_bytes() + _FRAMING)


class BodyLimitMiddleware:
    """Pure ASGI: it has to wrap ``receive``, which an ``http`` middleware cannot."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        limit = _limit_for(scope["path"], headers)
        if limit is None:
            return await self.app(scope, receive, send)
        too_large = (
            "The photo must be 15 MB or smaller" if scope["path"] == _PHOTO_PATH
            else f"request body exceeds {limit} bytes; split the capture or raise UPLOAD_MAX_BYTES"
        )
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await JSONResponse({"detail": too_large, "code": "too_large"}, 413)(scope, receive, send)
        read = 0

        async def bounded():
            nonlocal read
            message = await receive()
            read += len(message.get("body", b""))
            if read > limit:
                raise HTTPException(413, too_large)  # FastAPI's form parser re-raises this one as is
            return message

        await self.app(scope, bounded, send)
