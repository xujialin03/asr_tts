"""Uniform return shape for every skill action.

Each skill's ``handle`` returns a SkillOutcome; the agent's respond() consumes it
directly. Keeping one type means adding a skill never changes the agent's reply
wiring — only the handler and the registry line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SkillOutcome:
    preferred_name: str | None = None
    narration_text: str = ""
    narration_meta: dict[str, Any] | None = None
    invited_speaker_ids: tuple[str, ...] = ()
