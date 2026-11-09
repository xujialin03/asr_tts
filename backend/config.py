"""Load config from a deployment file plus a per-character persona package.

config.yaml holds system/infrastructure settings (service addresses, database,
LLM endpoints, teleop) and the interaction state-machine knobs (interrupt regex,
active window, follow-up gate, VAD buffer) — things that generally stay the same
when you swap the assistant.

The character lives in a persona package: ``personas/<id>.yaml`` holds only the
machine parameters (name, wake words, voice) and ``personas/<id>.md`` holds all
persona prose — the decision-model one-liner (under ``## 决策摘要``), style, and
behavioral habits. Changing how the assistant talks is a single-file edit to the
.md. config.yaml's ``persona.id`` selects which package loads; switching to an
entirely different assistant means pointing at a new package. All public
``config.XXX`` names are preserved regardless of split.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

_BACKEND_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = os.getenv("CONFIG_PATH", str(_BACKEND_DIR / "config.yaml"))
_PERSONAS_DIR = Path(os.getenv("PERSONAS_DIR", str(_BACKEND_DIR / "personas")))


def _load(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_MD_KEY_LINE = re.compile(r"^-\s*(type|role|pronoun)\s*[:：]\s*(.+)$")


def _split_md_sections(text: str) -> tuple[str, str, list[str], str, str, str]:
    """Parse persona .md into (summary, prose, behavior, type, role, pronoun).

    ``## 决策摘要`` feeds the decision model (one line); ``## 行为习惯`` becomes
    the bullet list appended to the conversation system prompt; ``## 角色定位``
    carries machine-readable ``- type:`` / ``- role:`` / ``- pronoun:`` lines
    (consumed by the decision-model state) while its free text stays in the
    prose. Every other section passes through verbatim.
    """
    summary = ""
    behavior: list[str] = []
    type_ = ""
    role = ""
    pronoun = ""
    prose_parts: list[str] = []
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            heading = line[3:].strip()
            section = heading
            continue
        if line.startswith("# "):
            section = None
            continue
        if section == "决策摘要":
            if line:
                summary = line
        elif section == "行为习惯":
            if line.startswith(("-", "*")):
                behavior.append(line.lstrip("-*").strip())
        elif section == "角色定位":
            if key := _MD_KEY_LINE.match(line):
                which, value = key.group(1), key.group(2).strip()
                if which == "type":
                    type_ = value
                elif which == "role":
                    role = value
                else:
                    pronoun = value
            elif line:
                prose_parts.append(line)
        elif line:
            prose_parts.append(f"{section}：{line}" if section else line)
    return summary, "\n\n".join(prose_parts), behavior, type_, role, pronoun


_cfg = _load(_CONFIG_PATH)

# Persona package: selected by config.yaml persona.id. PERSONA_PATH overrides the
# .yaml path only (used by tests); the .md is taken from the same stem.
_persona_id = str(_cfg.get("persona", {}).get("id", "zhi-ling"))
_persona_path = (
    Path(os.environ["PERSONA_PATH"])
    if os.getenv("PERSONA_PATH")
    else _PERSONAS_DIR / f"{_persona_id}.yaml"
)
_persona = _load(_persona_path)
_persona_md_path = _persona_path.with_suffix(".md")
AGENT_PERSONA, AGENT_PROSE, AGENT_BEHAVIOR, AGENT_TYPE, AGENT_ROLE, AGENT_PRONOUN = (
    _split_md_sections(_persona_md_path.read_text(encoding="utf-8"))
    if _persona_md_path.exists()
    else ("", "", [], "", "", "")
)


def _url(svc: dict) -> str:
    return f"http://{svc['host']}:{svc['port']}"


services = _cfg.get("services", {})
_asr_service = services["asr"]
# The ASR gateway is OpenAI-compatible; base_url already includes the /v1 prefix
# when provided, otherwise host:port is used. An api_key is sent as Bearer auth.
ASR_BASE_URL = (_asr_service.get("base_url") or _url(_asr_service)).rstrip("/")
ASR_API_KEY = _asr_service.get("api_key", "")
ASR_MODEL = _asr_service.get("model", "qwen3-asr")
ASR_TIMEOUT_SECONDS = float(_asr_service.get("timeout_seconds", 60.0))
TTS_BASE_URL = _url(services["tts"])
_voiceprint_service = services["voiceprint"]
VOICEPRINT_BASE_URL = _url(_voiceprint_service)
_kws_service = services.get("kws", {})
KWS_ENABLED = bool(_kws_service.get("enabled", False))
KWS_BASE_URL = _url(_kws_service) if _kws_service.get("host") else ""
KWS_FAIL_OPEN = bool(_kws_service.get("fail_open", True))

_postgresql = _cfg["database"]["postgresql"]
POSTGRES_HOST = _postgresql["host"]
POSTGRES_PORT = int(_postgresql["port"])
POSTGRES_DATABASE = _postgresql.get("database", "qwen3_asr")
POSTGRES_USER = _postgresql.get("user", "qwen3_asr")
POSTGRES_PASSWORD = _postgresql.get("password", "")

# Conversation replies are served by the in-process direct-LLM agent, which calls
# an OpenAI-compatible chat model (see direct_llm below); the backend owns all
# conversation state and history.
_direct_llm = _cfg.get("direct_llm", {})
DIRECT_LLM_BASE_URL = _direct_llm.get("base_url", "http://127.0.0.1:9090/v1").rstrip("/")
DIRECT_LLM_MODEL = _direct_llm.get("model", "")
DIRECT_LLM_API_KEY = _direct_llm.get("api_key", "")
DIRECT_LLM_TIMEOUT_SECONDS = float(_direct_llm.get("timeout_seconds", 30))
DIRECT_LLM_MAX_TOKENS = int(_direct_llm.get("max_tokens", 512))
DIRECT_LLM_TEMPERATURE = float(_direct_llm.get("temperature", 0.7))
DIRECT_LLM_ENABLE_THINKING = bool(_direct_llm.get("enable_thinking", False))

# LeRobot SO101 teleop MCP (Streamable-HTTP JSON-RPC). The direct-LLM agent can
# start/stop teleop and read status/joint curves through this server. It moves a
# physical robot, so TELEOP_ENABLED requires both an explicit opt-in and a token.
# The token lives in config.yaml (gitignored) or TELEOP_MCP_TOKEN in the env.
_teleop = _cfg.get("teleop", {})
TELEOP_MCP_URL = str(_teleop.get("url", "")).strip()
TELEOP_MCP_TOKEN = os.getenv("TELEOP_MCP_TOKEN") or str(_teleop.get("token", "")).strip()
TELEOP_TIMEOUT_SECONDS = float(_teleop.get("timeout_seconds", 30))
TELEOP_ENABLED = bool(_teleop.get("enabled", False)) and bool(
    TELEOP_MCP_URL and TELEOP_MCP_TOKEN
)

# ---- character identity (from the persona package) ----
AGENT_ID = _persona_id
AGENT_NAME = _persona["name"]
# AGENT_PERSONA (one line, from the md's ## 决策摘要) feeds the decision model;
# AGENT_ROLE / AGENT_PRONOUN (md's ## 角色定位 key lines) feed the decision state;
# AGENT_PROSE + AGENT_BEHAVIOR (from the md) feed the conversation agent.

# A speaker joins an active session only by a wake word. Names double as wake
# words, so the list travels with the persona package, not the infra config.
WAKE_WORDS = _persona["wake_words"]

# ---- interaction state machine (from config.yaml, survives a persona swap) ----
_interaction = _cfg.get("interaction", {})
# Continuation-fallback gate: when the decision model marks a participant turn
# as addressed to the assistant but chooses not to respond, we still reply if the utterance looks
# like a follow-up question. Markers are interrogative/continuation cues; finals
# are sentence-final particles that usually signal a question.
FOLLOWUP_MARKERS = _interaction.get("followup_markers", [])
FOLLOWUP_SENTENCE_FINALS = _interaction.get("followup_sentence_finals", [])
ACTIVE_WINDOW_SECONDS = float(_interaction.get("active_window_seconds", 20))

# Input buffer: VAD pauses can split one utterance into several ASR segments.
# When the decision model flags a segment as an incomplete fragment, we hold it
# and merge following segments from the same speaker until the utterance is
# complete or the buffer times out.
_buffer = _cfg["buffer"]
BUFFER_ENABLED = bool(_buffer["enabled"])
BUFFER_MAX_WAIT_SECONDS = float(_buffer["max_wait_seconds"])
BUFFER_MAX_SEGMENTS = int(_buffer["max_segments"])
BUFFER_MAX_CHARS = int(_buffer["max_chars"])
INTERRUPT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in _interaction.get("interrupt_patterns", [])
]

# ---- voice identity (from the persona package's voice section) ----
_voice = _persona.get("voice", {})
TTS_PROMPT = _voice.get("prompt", "")
TTS_CFG_SCALE = max(1.0, min(float(_voice.get("cfg_scale", 4)), 10.0))
TTS_REF_TEXT = _voice.get("ref_text", "")

# ref_audio is stored relative to the backend dir (e.g. assets/ref_voice.wav).
_ref = _voice.get("ref_audio", "")
TTS_REF_AUDIO = str(_BACKEND_DIR / _ref) if _ref else ""

# Interaction decision model: an OpenAI-compatible generative model that judges
# whether a turn is addressed to the assistant and whether to reply now.
_decision_model = _cfg.get("decision_model", {})
DECISION_MODEL_BASE_URL = _decision_model.get(
    "base_url", "http://mo.sy.cn:8000/v1"
)
DECISION_MODEL_NAME = _decision_model.get("model", "qwen3.6-35b-awq")
DECISION_MODEL_API_KEY = _decision_model.get("api_key", "")
DECISION_MODEL_TIMEOUT_SECONDS = float(_decision_model.get("timeout_seconds", 8.0))
DECISION_MODEL_MAX_TOKENS = int(_decision_model.get("max_tokens", 512))
# Thinking mode emits a long reasoning trace before the JSON, burning the output
# budget (truncation) and adding ~3s of latency; disabling it keeps ~1s.
DECISION_MODEL_ENABLE_THINKING = bool(_decision_model.get("enable_thinking", False))
DECISION_MODEL_MAX_RETRIES = int(_decision_model.get("max_retries", 3))
