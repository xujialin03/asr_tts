"""TTS route: relay the remote service's streaming PCM.

The heavy lifting (single-inference lock, reference-voice attach, streaming
lifecycle, request-id logging) lives in clients.tts; this handler only binds
the request body and frames the generator as a StreamingResponse with the
sample-rate and request-id headers.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from clients import tts

router = APIRouter()


class TtsReq(BaseModel):
    text: str
    instruction: str | None = Field(default=None, max_length=500)


@router.post("/api/tts")
async def tts_endpoint(req: TtsReq) -> StreamingResponse:
    try:
        stream, request_id = await tts.synthesize(req.text, req.instruction)
    except HTTPException:
        raise
    return StreamingResponse(
        stream,
        media_type="audio/pcm",
        headers={
            "X-Sample-Rate": str(tts.sample_rate),
            "X-TTS-Request-ID": str(request_id),
        },
    )
