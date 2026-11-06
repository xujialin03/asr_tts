"""KWS detection proxy.

Relays a complete VAD segment to the optional, replaceable KWS service. When
disabled or unavailable the client returns a not-detected payload so the caller
falls back to exact text matching.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

import config
from clients import kws

router = APIRouter()


@router.post("/api/kws/detect")
async def kws_detect(request: Request) -> JSONResponse:
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="audio body is empty")
    if not config.KWS_ENABLED:
        return JSONResponse(
            {"available": False, "detected": False, "keyword": None, "engine": "disabled"}
        )
    return JSONResponse(await kws.detect(body))
