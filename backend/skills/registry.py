"""Skill action routing.

Maps an action name to the skill module that handles it. The agent looks up the
handler here instead of branching with if/elif, so adding a skill is: define the
class + ``handle`` in a skill module, then register one line.

Each handler signature is ``async handle(turn: AgentTurn, action: str,
arguments: object) -> SkillOutcome``. Teleop actions share one prefix and one
server, so they are dispatched together via ``is_supported`` rather than a
literal name per line.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import config
from skills import session_skill, teleop_skill, voiceprint_skill
from skills.outcome import SkillOutcome

if TYPE_CHECKING:
    # Type-only import: skill handlers take AgentTurn but must not import the
    # agent package at runtime, which would cycle through skills -> agent.
    from agent.conversation_agent import AgentTurn

Handler = Callable[["AgentTurn", str, object], Awaitable[SkillOutcome]]

_HANDLERS: dict[str, Handler] = {
    voiceprint_skill.SET_CURRENT_PREFERRED_NAME: voiceprint_skill.handle,
    session_skill.INVITE_SPEAKER: session_skill.handle,
}


def resolve(action: str) -> Handler | None:
    """Return the handler for an action, or None if no skill owns it."""
    if action in _HANDLERS:
        return _HANDLERS[action]
    if config.TELEOP_ENABLED and teleop_skill.TeleopMCPSkill.is_supported(action):
        return teleop_skill.handle
    return None
