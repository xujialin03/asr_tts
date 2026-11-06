"""Shared route dependencies."""

from __future__ import annotations

from fastapi import HTTPException

from session import Session, sessions


def _get_session(session_id: str) -> Session:
    s = sessions.get(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="session not found")
    return s
