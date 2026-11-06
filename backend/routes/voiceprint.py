"""Voiceprint management routes.

Diagnostics (resolve) plus the users/voiceprints CRUD. The transport calls live
in clients.voiceprint; this module only maps request/response shapes and keeps
session-local speaker state in sync after profile edits.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from clients import voiceprint
from session import sessions
from routes._deps import _get_session

router = APIRouter()


class VoiceprintUserUpdate(BaseModel):
    display_name: str | None = None
    preferred_name: str | None = None


@router.post("/api/voiceprint/resolve")
async def resolve_voiceprint(request: Request, session_id: str) -> JSONResponse:
    """Resolve audio for diagnostics without affecting the conversation."""
    _get_session(session_id)
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="audio body is empty")
    return JSONResponse(await voiceprint.resolve(body))


@router.get("/api/voiceprint/users")
async def voiceprint_users() -> JSONResponse:
    return JSONResponse(await voiceprint.request("GET", "/v1/users"))


@router.get("/api/voiceprint/users/{speaker_id}")
async def voiceprint_user(speaker_id: str) -> JSONResponse:
    return JSONResponse(await voiceprint.request("GET", f"/v1/users/{speaker_id}"))


@router.patch("/api/voiceprint/users/{speaker_id}")
async def update_voiceprint_user(speaker_id: str, req: VoiceprintUserUpdate) -> JSONResponse:
    changes = req.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=400, detail="no fields to update")
    result = await voiceprint.request("PATCH", f"/v1/users/{speaker_id}", json_body=changes)
    sessions.update_speaker_profile(
        speaker_id,
        result.get("display_name"),
        result.get("preferred_name"),
    )
    return JSONResponse(result)


@router.delete(
    "/api/voiceprint/users/{speaker_id}",
    status_code=204,
    response_class=Response,
)
async def delete_voiceprint_user(speaker_id: str) -> Response:
    await voiceprint.request("DELETE", f"/v1/users/{speaker_id}")
    sessions.remove_speaker(speaker_id)
    return Response(status_code=204)


@router.get("/api/voiceprint/users/{speaker_id}/voiceprints")
async def voiceprint_templates(speaker_id: str) -> JSONResponse:
    return JSONResponse(await voiceprint.request("GET", f"/v1/users/{speaker_id}/voiceprints"))


@router.post("/api/voiceprint/users/{speaker_id}/voiceprints/current", status_code=201)
async def add_current_voiceprint(
    speaker_id: str,
    audio_ref: str,
    label: str = "voice-command",
) -> JSONResponse:
    audio = sessions.find_voice_audio(speaker_id, audio_ref)
    if audio is None:
        raise HTTPException(status_code=404, detail="audio reference expired or does not belong to speaker")
    result = await voiceprint.request(
        "POST",
        f"/v1/users/{speaker_id}/voiceprints",
        content=audio,
        params={"label": label},
    )
    return JSONResponse(result, status_code=201)


@router.delete("/api/voiceprint/users/{speaker_id}/voiceprints")
async def delete_voiceprint_templates(speaker_id: str) -> JSONResponse:
    return JSONResponse(await voiceprint.request("DELETE", f"/v1/users/{speaker_id}/voiceprints"))


@router.delete(
    "/api/voiceprint/users/{speaker_id}/voiceprints/{voiceprint_id}",
    status_code=204,
    response_class=Response,
)
async def delete_voiceprint_template(speaker_id: str, voiceprint_id: str) -> Response:
    await voiceprint.request("DELETE", f"/v1/users/{speaker_id}/voiceprints/{voiceprint_id}")
    return Response(status_code=204)
