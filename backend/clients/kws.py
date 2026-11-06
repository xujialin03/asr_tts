"""KWS-service outbound call.

The KWS engine is optional and replaceable; when it is unreachable the client
either fails open (returns a not-detected payload so the route falls back to
exact text matching) or raises an HTTPException, per config.KWS_FAIL_OPEN.
"""

from __future__ import annotations

import logging

import httpx
from fastapi import HTTPException

import config
from clients._http import client

logger = logging.getLogger("uvicorn.error")


async def detect(body: bytes) -> dict:
    """Return the KWS result payload, or a not-detected fallback on failure.

    The returned dict always carries ``available``; callers rely on it to decide
    whether a detection signal is authoritative.
    """
    try:
        response = await client.post(
            f"{config.KWS_BASE_URL}/v1/detect",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
            timeout=httpx.Timeout(15.0, connect=2.0),
        )
        response.raise_for_status()
        result = response.json()
        result["available"] = True
        return result
    except (httpx.HTTPError, ValueError) as exc:
        if config.KWS_FAIL_OPEN:
            logger.warning("KWS unavailable, using exact text fallback: %s", exc)
            return {
                "available": False,
                "detected": False,
                "keyword": None,
                "engine": "fallback",
            }
        raise HTTPException(
            status_code=502,
            detail=f"KWS failed: {type(exc).__name__}: {exc}",
        ) from exc
