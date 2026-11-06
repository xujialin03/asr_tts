"""Session state and turn evaluation.

Owns: session start/get/delete, VAD turn begin/evaluate, and the session
performance counters. Speaker identity resolution (voiceprint resolve/identify)
lives here because the wake-vs-ambient branch that chooses between them is a
session-state concern, not a transport concern.
"""

from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

import config
from clients import voiceprint
from session import SpeakerIdentity, sessions
from routes._deps import _get_session

router = APIRouter()


class BeginTurnReq(BaseModel):
    source: str = "vad"
    assistant_speaking: bool = False


class TouchReq(BaseModel):
    session_id: str
    seconds: float | None = None
    force: bool = False


class PerformanceEventReq(BaseModel):
    stage: str = Field(min_length=1, max_length=80)
    elapsed_ms: float = Field(ge=0, le=600_000)
    turn_id: str | None = None
    detail: dict = Field(default_factory=dict)


@router.post("/api/session/start")
async def session_start() -> JSONResponse:
    # Only create the local app session here. Remote ASR sessions are started
    # lazily when audio is actually sent; otherwise VAD/chat-only usage leaks
    # idle remote ASR sessions and eventually makes the ASR service hang.
    s = sessions.create()
    return JSONResponse(s.snapshot())


@router.get("/api/session/{session_id}")
async def session_state(session_id: str) -> JSONResponse:
    return JSONResponse(_get_session(session_id).snapshot())


@router.delete("/api/session/{session_id}", status_code=204, response_class=Response)
async def end_session(session_id: str) -> Response:
    if not sessions.delete(session_id):
        raise HTTPException(status_code=404, detail="session not found")
    return Response(status_code=204)


@router.post("/api/session/{session_id}/turns")
async def begin_turn(session_id: str, req: BeginTurnReq) -> JSONResponse:
    if req.source != "vad":
        raise HTTPException(status_code=422, detail="source must be vad")
    turn = _get_session(session_id).begin_turn(req.source, req.assistant_speaking)
    return JSONResponse(
        {
            "turn_id": turn.id,
            "sequence": turn.sequence,
            "started_while_active": turn.started_while_active,
            "expires_at": turn.expires_at,
        }
    )


@router.post("/api/session/{session_id}/turns/{turn_id}/evaluate")
async def evaluate_turn(
    session_id: str,
    turn_id: str,
    audio: UploadFile,
    text: str = Form(default=""),
    language: str = Form(default=""),
    kws_detected: bool = Form(default=False),
    kws_keyword: str | None = Form(default=None),
    kws_available: bool | None = Form(default=None),
) -> JSONResponse:
    session = _get_session(session_id)
    body = await audio.read()
    if not body:
        raise HTTPException(status_code=400, detail="audio body is empty")

    async with session.turn_lock:
        turn = session.get_turn(turn_id)
        if not turn:
            raise HTTPException(status_code=404, detail="turn not found or expired")
        if turn.evaluated:
            raise HTTPException(status_code=409, detail="turn already evaluated")

        wake_detected = kws_detected or any(
            word and word in text for word in config.WAKE_WORDS
        )
        if not text:
            turn = session.reject_turn(turn_id, "ASR 未产生有效文本")
        else:
            try:
                # Only an explicit wake may resolve/create an identity. Ordinary
                # ambient speech uses identify, which is read-only and therefore
                # cannot fill the database with anonymous visitors.
                if wake_detected:
                    identity = SpeakerIdentity.from_result(await voiceprint.resolve(body))
                else:
                    identity = SpeakerIdentity.from_identify_result(await voiceprint.identify(body))
            except HTTPException as exc:
                turn = session.reject_turn(
                    turn_id,
                    f"声纹识别失败，本段未发送给助手：{exc.detail}",
                )
            else:
                if identity is None:
                    turn = session.reject_turn(turn_id, "未识别为当前会话成员，等待唤醒词加入")
                else:
                    try:
                        turn = session.evaluate_turn(
                            turn_id,
                            identity,
                            body,
                            text=text,
                            language=language,
                            kws_detected=kws_detected,
                            kws_keyword=kws_keyword,
                        )
                        if identity.speaker_id in session.participant_ids:
                            turn = await session.decide_turn(turn)
                    except (KeyError, ValueError) as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc

    result = turn.public()
    result.update(
        {
            "kws_detected": kws_detected,
            "kws_keyword": kws_keyword,
            "kws_available": kws_available,
            "session": session.snapshot(),
        }
    )
    return JSONResponse(result)


@router.post("/api/touch")
async def touch(req: TouchReq) -> JSONResponse:
    s = _get_session(req.session_id)
    if req.force:
        s.activate(req.seconds)
    return JSONResponse(
        {
            "active": s.is_active(),
            "active_remaining": round(s.active_remaining(), 1),
            "extended": req.force,
        }
    )


@router.post("/api/session/{session_id}/performance", status_code=204, response_class=Response)
async def record_performance(session_id: str, req: PerformanceEventReq) -> Response:
    session = _get_session(session_id)
    session.record_performance(
        req.stage,
        req.elapsed_ms,
        source="frontend",
        turn_id=req.turn_id,
        detail=req.detail,
    )
    return Response(status_code=204)


@router.get("/api/session/{session_id}/performance")
async def session_performance(session_id: str) -> JSONResponse:
    session = _get_session(session_id)
    return JSONResponse({"session_id": session.id, "events": session.performance_snapshot()})
