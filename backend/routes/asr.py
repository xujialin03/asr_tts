"""ASR relay.

Silero VAD on the frontend yields a full float32 PCM speech segment; the
backend wraps it and calls the OpenAI-compatible ASR gateway in one shot.
Transcription lives on the Session so the result can seed ``last_asr`` and
buffer state.
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from clients._http import client
from routes._deps import _get_session

router = APIRouter()


@router.post("/api/transcribe")
async def transcribe(request: Request, session_id: str) -> JSONResponse:
    s = _get_session(session_id)
    body = await request.body()
    if not body:
        return JSONResponse({"language": "", "text": ""})
    try:
        result = await s.transcribe(client, body)
        return JSONResponse(result)
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:500] if e.response is not None else str(e)
        raise HTTPException(
            status_code=502,
            detail=f"ASR transcribe failed: {e.response.status_code if e.response else ''} {detail}",
        ) from e
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"ASR transcribe failed: {type(e).__name__}: {e}") from e
