"""Filesystem-backed prompt templates for the voice agent.

Templates live next to the Python that consumes them (not in persona.yaml or
config.yaml) because they are structural — they reference {skills}, JSON output
contracts, and decision-schema placeholders that couple to parser code. Only the
*character* content (name, wake words, TTS voice) stays in persona.yaml.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load(name: str) -> str:
    """Read a ``prompts/<name>.md`` template as text, stripping one trailing newline."""
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")
