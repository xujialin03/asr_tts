"""Voiceprint-service outbound calls.

resolve (create/lookup a user with a wake word), identify (read-only lookup),
and the users/voiceprints CRUD. The status-code mapping matches the original
routes verbatim: resolve/identify force 502 on failure, user CRUD passes the
upstream status through.
"""

from __future__ import annotations

import httpx
from fastapi import HTTPException

import config
from clients._http import client


async def resolve(body: bytes) -> dict:
    try:
        response = await client.post(
            f"{config.VOICEPRINT_BASE_URL}/v1/resolve",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise HTTPException(
            status_code=502,
            detail=f"voiceprint resolve failed: {exc.response.status_code} {detail}",
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"voiceprint resolve failed: {type(exc).__name__}: {exc}",
        ) from exc


async def identify(body: bytes) -> dict:
    """Identify audio without creating a user or adding a voiceprint."""
    try:
        response = await client.post(
            f"{config.VOICEPRINT_BASE_URL}/v1/identify",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise HTTPException(
            status_code=502,
            detail=f"voiceprint identify failed: {exc.response.status_code} {detail}",
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"voiceprint identify failed: {type(exc).__name__}: {exc}",
        ) from exc


async def request(
    method: str,
    path: str,
    *,
    content: bytes | None = None,
    json_body: dict | None = None,
    params: dict | None = None,
) -> dict | list | None:
    try:
        response = await client.request(
            method,
            f"{config.VOICEPRINT_BASE_URL}{path}",
            content=content,
            json=json_body,
            params=params,
            headers={"Content-Type": "application/octet-stream"} if content is not None else None,
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
        response.raise_for_status()
        return response.json() if response.content else None
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=exc.response.text[:500]) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"voiceprint service failed: {type(exc).__name__}: {exc}",
        ) from exc
