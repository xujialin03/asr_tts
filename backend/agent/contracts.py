"""Agent turn and reply dataclasses, plus the prompt/response contracts.

These are the agent's public types: the Session builds an AgentTurn and the
agent returns an AgentReply. RESPONSE_CONTRACT and TOOL_RESULT_CONTRACT are the
structured-output shapes the direct LLM must emit; they live here so the agent
class body stays focused on the chat/execute/narrate loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_TTS_INSTRUCTION_CHARS = 500

RESPONSE_CONTRACT = """[DIRECT_LLM_RESPONSE_CONTRACT]
只输出一个合法 JSON 对象，不要 Markdown 围栏或额外文字：
{"text":"要展示并朗读给用户的完整回复","instruction":"简短中文语气指令","actions":[{"name":"项目技能名","arguments":{}}]}

规则：
- text 是完整、自然的口语回复。
- instruction 是简短中文 TTS 语气指令。
- actions 必须是数组；无动作时为 []。
- 仅可使用系统消息列出的项目技能；不可虚构技能或传入未定义参数。
[/DIRECT_LLM_RESPONSE_CONTRACT]
"""

TOOL_RESULT_CONTRACT = """[TOOL_RESULT]
{name}
{payload}
[/TOOL_RESULT]
上一步技能已经真实执行。请用一两句口语、自然地转述上面的关键结果给用户（例如当前是否在运行、参数、数值概况），只输出 JSON 对象 {{"text":"...","instruction":"..."}}，不要 actions，不要念 URL。"""


@dataclass(frozen=True)
class AgentTurn:
    session_id: str
    turn_id: str
    speaker_id: str
    speaker: dict[str, Any]
    text: str
    wake_event: bool
    joined_session: bool
    should_ask_name: bool
    response_type: str


@dataclass(frozen=True)
class AgentReply:
    text: str
    instruction: str = ""
    preferred_name: str | None = None
    invited_speaker_ids: tuple[str, ...] = ()
