"""Direct-LLM transport for the conversation agent.

Single OpenAI-compatible chat/completions call against config.DIRECT_LLM_*.
Isolated from the agent class so the agent's decision logic stays free of httpx
plumbing and is mockable in tests.
"""

from __future__ import annotations

import httpx

import config


async def chat(messages: list[dict[str, str]]) -> str:
    payload = {
        "model": config.DIRECT_LLM_MODEL,
        "messages": messages,
        "temperature": config.DIRECT_LLM_TEMPERATURE,
        "max_tokens": config.DIRECT_LLM_MAX_TOKENS,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": config.DIRECT_LLM_ENABLE_THINKING},
    }
    headers = {"Authorization": f"Bearer {config.DIRECT_LLM_API_KEY}"} if config.DIRECT_LLM_API_KEY else {}
    async with httpx.AsyncClient(
        base_url=config.DIRECT_LLM_BASE_URL,
        timeout=httpx.Timeout(config.DIRECT_LLM_TIMEOUT_SECONDS, connect=5.0),
        headers=headers,
    ) as client:
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
    try:
        raw_reply = response.json()["choices"][0]["message"]["content"]
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("direct LLM returned an invalid chat response") from exc
    if not isinstance(raw_reply, str):
        raise RuntimeError("direct LLM returned an empty response")
    return raw_reply
