"""Per-session dataclasses, helpers, and tuning constants.

No state machine here — only the value types the Session manipulates and the
PCM-to-WAS encoder that ASR relay uses. Splitting these out keeps the Session
class body focused on turn lifecycle.
"""

from __future__ import annotations

import array
import io
import wave
from dataclasses import dataclass, field

from decision import InteractionDecision

ASR_SAMPLE_RATE = 16000
TURN_TTL_SECONDS = 300.0
AUDIO_REF_TTL_SECONDS = 300.0
MAX_OBSERVED_SPEAKERS = 32
CONTEXT_WINDOW_SIZE = 5
MAX_PERFORMANCE_EVENTS = 200
MAX_TOPICS = 8
MAX_TOPIC_CHARS = 80


@dataclass(frozen=True)
class ChatReply:
    """An assistant turn's spoken text and its per-reply TTS voice direction."""
    text: str
    instruction: str = ""


def pcm_to_wav(body: bytes) -> bytes:
    """Wrap raw little-endian float32 mono PCM into a 16 kHz PCM16 WAV.

    The OpenAI-compatible ASR gateway only accepts encoded audio (WAV/MP3/…),
    not the raw float32 buffer the browser VAD produces.
    """
    usable = len(body) - (len(body) % 4)
    samples = array.array("f")
    samples.frombytes(body[:usable])
    pcm16 = array.array("h")
    for x in samples:
        if x != x:  # NaN
            x = 0.0
        elif x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0
        pcm16.append(int(x * 32767))

    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(ASR_SAMPLE_RATE)
        wav.writeframes(pcm16.tobytes())
    return out.getvalue()


def _identity_named(display_name: str | None, preferred_name: str | None) -> bool:
    return bool(preferred_name or (display_name and not display_name.startswith("访客 ")))


@dataclass
class SpeakerIdentity:
    speaker_id: str
    display_name: str | None = None
    preferred_name: str | None = None
    identity_named: bool = False
    created: bool = False
    score: float | None = None

    @classmethod
    def from_result(cls, result: dict) -> "SpeakerIdentity":
        speaker = result.get("speaker") or {}
        display_name = speaker.get("display_name")
        preferred_name = speaker.get("preferred_name")
        return cls(
            speaker_id=str(result["speaker_id"]),
            display_name=display_name,
            preferred_name=preferred_name,
            identity_named=_identity_named(display_name, preferred_name),
            created=bool(result.get("created")),
            score=result.get("score"),
        )

    @classmethod
    def from_identify_result(cls, result: dict) -> "SpeakerIdentity | None":
        """Convert a non-mutating identify result, if it resolved a user."""
        user = result.get("user")
        if not isinstance(user, dict) or not user.get("id"):
            return None
        display_name = user.get("display_name")
        preferred_name = user.get("preferred_name")
        return cls(
            speaker_id=str(user["id"]),
            display_name=display_name,
            preferred_name=preferred_name,
            identity_named=_identity_named(display_name, preferred_name),
            created=False,
            score=result.get("score"),
        )

    def public(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "display_name": self.display_name,
            "preferred_name": self.preferred_name,
            "identity_named": self.identity_named,
            "created": self.created,
            "score": self.score,
        }


@dataclass
class ObservedSpeaker:
    identity: SpeakerIdentity
    first_seen_at: float
    last_seen_at: float
    last_text: str = ""
    last_score: float | None = None
    observation_count: int = 1

    def public(self) -> dict:
        return {
            **self.identity.public(),
            "first_seen_at": self.first_seen_at,
            "last_seen_at": self.last_seen_at,
            "last_text": self.last_text,
            "last_score": self.last_score,
            "observation_count": self.observation_count,
        }


@dataclass
class VoiceTurn:
    id: str
    sequence: int
    source: str
    assistant_speaking: bool
    started_at: float
    started_while_active: bool
    expires_at: float
    text: str = ""
    language: str = ""
    speaker: SpeakerIdentity | None = None
    wake_event: bool = False
    wake_detected: bool = False
    joined_session: bool = False
    should_reply: bool = False
    interrupt: bool = False
    reply_text: str = ""
    decision: InteractionDecision | None = None
    reason: str = ""
    buffer_merged: bool = False
    audio_ref: str | None = None
    evaluated: bool = False
    consumed: bool = False

    def public(self) -> dict:
        return {
            "turn_id": self.id,
            "sequence": self.sequence,
            "source": self.source,
            "started_while_active": self.started_while_active,
            "speaker": self.speaker.public() if self.speaker else None,
            "wake_event": self.wake_event,
            "joined_session": self.joined_session,
            "should_reply": self.should_reply,
            "interrupt": self.interrupt,
            "reply_text": self.reply_text,
            "is_addressed_to_ai": self.decision.is_addressed_to_ai if self.decision else None,
            "response_type": self.decision.response_type if self.decision else "silent",
            "confidence": self.decision.confidence if self.decision else None,
            "is_complete": self.decision.is_complete if self.decision else True,
            "buffer_merged": self.buffer_merged,
            "decision_reason": self.decision.reason if self.decision else "",
            "decision_fallback": self.decision.fallback if self.decision else False,
            "reason": self.reason,
        }


@dataclass
class VoiceAudioRef:
    token: str
    speaker_id: str
    turn_id: str | None
    body: bytes = field(repr=False)
    expires_at: float = 0.0
