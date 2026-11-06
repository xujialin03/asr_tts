"""Backend for the voice-chat pipeline.

Relays the remote Qwen3-ASR and Breeze-TTS services and answers assistant turns
with the in-process direct-LLM agent. Local sessions own the ASR, interaction,
and conversation state.

This module is the app factory only: middleware, router wiring, and startup /
shutdown hooks. Route handlers live in routes/, outbound service calls in
clients/.

Frontend flow:
  POST /api/session/start   -> create local interaction session -> {session_id}
  POST /api/transcribe      -> transcribe a full VAD segment via ASR gateway -> {language, text}
  POST /api/chat            -> consume an admitted turn -> {reply, tts_instruction}
  POST /api/tts             -> synthesize speech (streaming PCM)
"""

from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import config
from clients import tts
from clients._http import client
from routes import asr, chat, kws, sessions, tts as tts_routes, voiceprint
from session import sessions as session_manager

app = FastAPI(title="Voice Chat Backend", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions.router)
app.include_router(asr.router)
app.include_router(voiceprint.router)
app.include_router(kws.router)
app.include_router(chat.router)
app.include_router(tts_routes.router)


@app.on_event("startup")
async def _startup() -> None:
    await tts.init()
    asyncio.create_task(session_manager.warmup_decisions())


@app.on_event("shutdown")
async def _shutdown() -> None:
    await client.aclose()


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "asr": config.ASR_BASE_URL,
        "assistant": config.DIRECT_LLM_MODEL or "direct_llm",
        "tts": config.TTS_BASE_URL,
        "kws": config.KWS_BASE_URL if config.KWS_ENABLED else "disabled",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
