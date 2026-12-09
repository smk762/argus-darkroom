"""Read an HTTP response body under a size cap and a total deadline.

``urlopen``'s timeout bounds each socket read, not the exchange: a server that sends a byte at a time keeps one
``resp.read(n)`` going for as long as it likes. :func:`read_capped` reads in chunks and stops once the deadline
passes. One read already waiting can still take up to the socket timeout. Callers start the deadline when the headers
have arrived, so an answer already on its way is never refused: opened with timeout *T* and a deadline *T* after the
headers, the body is done within about *2T* of them, however slowly it arrives.
"""

from __future__ import annotations

import time
from typing import Protocol

CHUNK_BYTES = 64 * 1024


class _Body(Protocol):
    def read1(self, n: int = -1, /) -> bytes: ...


def read_capped(resp: _Body, limit: int, deadline: float) -> bytes:
    """Up to ``limit + 1`` bytes of *resp*, so a caller can tell an over-long body by its length.

    Raises :class:`TimeoutError` once ``time.monotonic()`` passes *deadline* with the body unfinished.
    """
    chunks: list[bytes] = []
    size = 0
    while size <= limit:
        if time.monotonic() >= deadline:
            raise TimeoutError("the answer took longer than its deadline to arrive")
        chunk = resp.read1(min(CHUNK_BYTES, limit + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)
