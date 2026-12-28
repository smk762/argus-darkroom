"""Keep a service token out of an error message.

A server's error reply is its own text, and it can repeat the ``Authorization`` header it was sent. Those replies end up
in logs, in records and in the SSE stream.
"""

from __future__ import annotations

REDACTED = "[redacted]"
# A reply cut to length can end inside the token. A prefix shorter than this is too easy to match by accident.
_MIN_PREFIX = 8


def redact_token(text: str, token: str | None) -> str:
    """*text* without *token*, or the start of it where *text* was cut inside it. Call it before any further cut."""
    token = (token or "").strip()
    if not token:
        return text
    text = text.replace(token, REDACTED)
    for n in range(min(len(token) - 1, len(text)), min(_MIN_PREFIX, len(token)) - 1, -1):
        if text.endswith(token[:n]):
            return text[:-n] + REDACTED
    return text
