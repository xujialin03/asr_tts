"""Assistant chat turn consumption.

Hands an admitted turn to the in-process direct-LLM agent (via Session.chat)
and returns the spoken reply plus its per-reply TTS voice direction.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from routes._deps import _get_session

router = APIRouter()


class ChatReq(BaseModel):
    session_id: str
    turn_id: str


@router.post("/api/chat")
async def chat(req: ChatReq) -> JSONResponse:
    s = _get_session(req.session_id)
    try:
        reply = await s.chat(req.turn_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"chat reply failed: {exc}") from exc
    turn = s.get_turn(req.turn_id)
    return JSONResponse(
        {
            "reply": reply.text,
            "tts_instruction": reply.instruction,
            "speaker_id": turn.speaker.speaker_id if turn and turn.speaker else None,
            "active": s.is_active(),
            "active_remaining": round(s.active_remaining(), 1),
        }
    )
