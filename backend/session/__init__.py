"""Session state and turn evaluation.

Splits into:
- session.data: pure dataclasses, helpers, and module-level constants
- session.session: the Session state machine + SessionManager + global instance
"""

from session.data import ChatReply, ObservedSpeaker, SpeakerIdentity, VoiceTurn
from session.session import Session, SessionManager, sessions

__all__ = [
    "ChatReply",
    "ObservedSpeaker",
    "Session",
    "SessionManager",
    "SpeakerIdentity",
    "VoiceTurn",
    "sessions",
]
