"""Lightweight in-process agent for direct voice conversations.

Session owns voice turns, speaker eligibility, and context persistence. This
agent owns prompt construction, structured reply parsing, and skill dispatch.
The direct model call lives in agent.llm; each skill's execution contract and
usage rule live in skills/*, and skills/registry maps an action name to a
handler, so the agent body stays one chat/execute/narrate loop.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import config
import prompts
from agent.contracts import (
    AgentReply,
    AgentTurn,
    MAX_TTS_INSTRUCTION_CHARS,
    RESPONSE_CONTRACT,
    TOOL_RESULT_CONTRACT,
)
from agent.llm import chat
from skills import session_skill, teleop_skill, voiceprint_skill
from skills.outcome import SkillOutcome
from skills.registry import resolve as resolve_skill

logger = logging.getLogger("uvicorn.error")


class VoiceConversationAgent:
    """Direct LLM agent scoped to one admitted voice turn at a time."""

    def _persona_block(self) -> str:
        # Persona prose and behavioral habits both come from the loaded persona
        # package (personas/<id>.md sections). The scaffold in agent_system.md
        # is shared across every persona.
        parts = [config.AGENT_PROSE] if config.AGENT_PROSE else []
        if config.AGENT_BEHAVIOR:
            parts.append("行为习惯：\n" + "\n".join(f"- {h}" for h in config.AGENT_BEHAVIOR))
        return "\n\n".join(parts)

    def _system_message(self) -> str:
        aliases = "、".join(f"“{word}”" for word in config.WAKE_WORDS if word)
        # Each skill owns both its action contract and its usage rule; the agent
        # only lists which skills are enabled for this session, so adding a skill
        # means one new module + one line here, with no prompt-string edits.
        skill_defs = [
            voiceprint_skill.VoiceprintManagementSkill.action_definition(),
            session_skill.SessionInviteSkill.action_definition(),
        ]
        skill_rules = [
            voiceprint_skill.VoiceprintManagementSkill.usage_rule(),
            session_skill.SessionInviteSkill.usage_rule(),
        ]
        if config.TELEOP_ENABLED:
            skill_defs.extend(teleop_skill.TeleopMCPSkill.definitions())
            skill_rules.append(teleop_skill.TeleopMCPSkill.usage_rule())
        return prompts.load("agent_system").format(
            agent_name=config.AGENT_NAME,
            persona_block=self._persona_block(),
            wake_word_aliases=aliases or "任何 ASR 对你名字的近音转写",
            skills=json.dumps(skill_defs, ensure_ascii=False, separators=(",", ":"), indent=1),
            skill_rules="\n".join(skill_rules),
        ) + "\n" + RESPONSE_CONTRACT

    def _messages(self, turn: AgentTurn, context: list[dict[str, Any]]) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self._system_message()}]
        for entry in context:
            role = entry.get("role")
            if role not in {"user", "assistant"}:
                continue
            content = str(entry.get("text") or "")
            speaker_id = entry.get("speaker_id")
            if role == "user" and speaker_id:
                content = f"[用户 {str(speaker_id)[:8]}] {content}"
            messages.append({"role": role, "content": content})
        voice_context = {
            "session_id": turn.session_id,
            "turn_id": turn.turn_id,
            "wake_event": turn.wake_event,
            "joined_session": turn.joined_session,
            "speaker": turn.speaker,
            "should_ask_name": turn.should_ask_name,
            "response_type": turn.response_type,
        }
        messages.append(
            {
                "role": "user",
                "content": (
                    "[VOICE_CONTEXT]"
                    + json.dumps(voice_context, ensure_ascii=False, separators=(",", ":"))
                    + "[/VOICE_CONTEXT]\n"
                    + ("请仅作一句简短确认或追问。\n" if turn.response_type == "brief" else "")
                    + turn.text
                ),
            }
        )
        return messages

    @staticmethod
    def _parse_reply(raw_reply: str) -> tuple[str, str, list[dict[str, Any]]]:
        raw_reply = (raw_reply or "").strip()
        start = raw_reply.find("{")
        if start < 0:
            raise RuntimeError("direct LLM response did not contain a JSON object")
        try:
            value, _ = json.JSONDecoder().raw_decode(raw_reply[start:])
        except json.JSONDecodeError as exc:
            raise RuntimeError("direct LLM returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise RuntimeError("direct LLM response must be a JSON object")
        text = value.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("direct LLM response text must be a non-empty string")
        instruction = value.get("instruction", "")
        if not isinstance(instruction, str):
            instruction = ""
        actions = value.get("actions", [])
        if not isinstance(actions, list):
            raise RuntimeError("direct LLM actions must be an array")
        if len(actions) > 1:
            raise RuntimeError("direct LLM may execute at most one skill action per turn")
        if actions and not isinstance(actions[0], dict):
            raise RuntimeError("direct LLM action must be an object")
        return text.strip(), " ".join(instruction.split())[:MAX_TTS_INSTRUCTION_CHARS], actions

    async def _execute_actions(
        self, turn: AgentTurn, actions: list[dict[str, Any]]
    ) -> SkillOutcome:
        """Route the single action to its skill handler.

        Voiceprint is a silent side effect (the model's own text covers it).
        Teleop actions return data the user must hear, so narration_text is the
        skill's fallback summary; respond() upgrades it via a second model pass.
        """
        if not actions:
            return SkillOutcome()
        action = actions[0]
        name = action.get("name")
        if not isinstance(name, str):
            raise RuntimeError("direct LLM action name must be a string")
        handler = resolve_skill(name)
        if handler is None:
            raise RuntimeError(f"unknown skill action: {name}")
        return await handler(turn, name, action.get("arguments"))

    async def _narrate_tool_result(
        self, turn: AgentTurn, messages: list[dict[str, Any]], meta: dict[str, Any]
    ) -> tuple[str, str] | None:
        """Second model pass: turn the executed tool's data into a spoken update."""
        narration_messages = messages + [
            {
                "role": "user",
                "content": TOOL_RESULT_CONTRACT.format(name=meta["action"], payload=meta["payload"]),
            }
        ]
        try:
            raw = await chat(narration_messages)
            text, instruction, actions = self._parse_reply(raw)
        except Exception as exc:
            logger.warning("teleop narration pass failed: %s", exc)
            return None
        if actions:
            logger.warning("teleop narration pass returned actions; ignoring")
        return text, instruction

    async def respond(self, turn: AgentTurn, context: list[dict[str, Any]]) -> AgentReply:
        if not config.DIRECT_LLM_MODEL:
            raise RuntimeError("direct_llm.model is required")
        started = time.monotonic()
        messages = self._messages(turn, context)
        text, instruction, actions = self._parse_reply(await chat(messages))
        outcome = await self._execute_actions(turn, actions)
        if outcome.narration_text:
            # Teleop result: prefer a model-narrated update over the raw summary.
            if outcome.narration_meta and outcome.narration_meta["ok"]:
                narrated = await self._narrate_tool_result(turn, messages, outcome.narration_meta)
                if narrated:
                    text, instruction = narrated
                else:
                    text = outcome.narration_text
            else:
                text = outcome.narration_text
        logger.info(
            "conversation agent session=%s turn=%s elapsed=%.2fs action=%s",
            turn.session_id,
            turn.turn_id,
            time.monotonic() - started,
            actions[0].get("name") if actions else None,
        )
        return AgentReply(
            text=text,
            instruction=instruction,
            preferred_name=outcome.preferred_name,
            invited_speaker_ids=outcome.invited_speaker_ids,
        )
