"""Shared outbound HTTP plumbing for the backend.

A single httpx.AsyncClient is reused across requests (connection pooling) and
closed on app shutdown. Exception-to-HTTP mapping is intentionally NOT shared
here: voiceprint user CRUD passes the upstream status through verbatim, while
resolve/identify/TTS force a 502. Each client replicates the exact mapping its
endpoint needs.
"""

from __future__ import annotations

import httpx

# Long read timeout: a chunk/transcribe call blocks until the remote returns.
client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))


async def close() -> None:
    await client.aclose()
