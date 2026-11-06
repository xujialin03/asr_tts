"""Remote Breeze-TTS streaming client.

The upstream only supports one inference at a time, so a module-level lock
serializes calls and a request counter gives each stream a loggable id. The
streaming response is yielded as raw 16-bit PCM; the route wraps it in a
StreamingResponse. ``sample_rate`` is advertised by the service's /health and
fetched once at startup.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections.abc import AsyncIterable

import httpx
from fastapi import HTTPException

import config
from clients._http import client

logger = logging.getLogger("uvicorn.error")

# Fallback used until /health reports the service's sample rate.
DEFAULT_SAMPLE_RATE = 24000
sample_rate = DEFAULT_SAMPLE_RATE
_ref_bytes: bytes | None = None
_lock = asyncio.Lock()
_request_ids = itertools.count(1)


async def init() -> None:
    """Fetch the advertised sample rate and preload the reference voice audio."""
    global sample_rate, _ref_bytes
    try:
        r = await client.get(f"{config.TTS_BASE_URL}/health", timeout=10.0)
        sample_rate = int(r.json().get("sample_rate", DEFAULT_SAMPLE_RATE))
    except Exception:
        pass
    if config.TTS_REF_AUDIO:
        try:
            with open(config.TTS_REF_AUDIO, "rb") as f:
                _ref_bytes = f.read()
        except OSError:
            _ref_bytes = None


async def synthesize(text: str, instruction: str | None) -> tuple[AsyncIterable[bytes], int]:
    """Stream 16-bit mono PCM for ``text``.

    Returns an async generator yielding PCM chunks and the request id assigned
    for logging. The upstream lock is held for the whole stream and released
    when the generator finishes (or errors), so the caller must consume it fully
    inside a StreamingResponse.
    """
    request_id = next(_request_ids)
    started_at = time.monotonic()
    text = (text or "").strip()
    text_preview = text.replace("\n", " ")[:80]
    logger.info(
        "TTS request #%s received chars=%s text=%r locked=%s",
        request_id,
        len(text),
        text_preview,
        _lock.locked(),
    )
    if not text:
        logger.warning("TTS request #%s rejected: empty text", request_id)
        raise HTTPException(status_code=400, detail="text required")

    form = {"text": text, "cfg_scale": str(config.TTS_CFG_SCALE)}
    instruction = (instruction or "").strip() or config.TTS_PROMPT
    if instruction:
        form["instruction"] = instruction

    # Attach the fixed reference audio + its transcript so the cloned voice
    # stays consistent across every request.
    files = None
    if _ref_bytes:
        form["ref_text"] = config.TTS_REF_TEXT
        files = {"ref_audio": ("ref_voice.wav", _ref_bytes, "audio/wav")}

    if _lock.locked():
        logger.warning("TTS request #%s rejected: previous request still holds lock", request_id)
        raise HTTPException(status_code=409, detail="TTS 正在合成上一条，请稍后再试")

    await _lock.acquire()
    logger.info("TTS request #%s acquired lock", request_id)
    stream_cm = client.stream(
        "POST",
        f"{config.TTS_BASE_URL}/v1/audio/speech",
        data=form,
        files=files,
        timeout=httpx.Timeout(120.0, connect=10.0),
    )
    upstream = None
    try:
        upstream = await stream_cm.__aenter__()
        logger.info(
            "TTS request #%s upstream status=%s content_type=%s",
            request_id,
            upstream.status_code,
            upstream.headers.get("content-type", ""),
        )
        if upstream.status_code != 200:
            detail = (await upstream.aread()).decode(errors="replace")
            logger.error(
                "TTS request #%s upstream failed status=%s detail=%s",
                request_id,
                upstream.status_code,
                detail[:500],
            )
            raise HTTPException(status_code=502, detail=f"TTS failed: {upstream.status_code} {detail}")
    except BaseException as exc:
        if upstream is not None:
            await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
        _lock.release()
        logger.exception(
            "TTS request #%s failed before streaming after %.2fs; lock released",
            request_id,
            time.monotonic() - started_at,
        )
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=502,
            detail=f"TTS upstream connection failed: {type(exc).__name__}: {exc}",
        ) from exc

    async def relay():
        total_bytes = 0
        try:
            async for chunk in upstream.aiter_raw():
                total_bytes += len(chunk)
                yield chunk
            logger.info(
                "TTS request #%s stream completed bytes=%s elapsed=%.2fs",
                request_id,
                total_bytes,
                time.monotonic() - started_at,
            )
        except BaseException:
            logger.exception(
                "TTS request #%s stream interrupted bytes=%s elapsed=%.2fs",
                request_id,
                total_bytes,
                time.monotonic() - started_at,
            )
            raise
        finally:
            await stream_cm.__aexit__(None, None, None)
            _lock.release()
            logger.info("TTS request #%s lock released", request_id)

    return relay(), request_id
