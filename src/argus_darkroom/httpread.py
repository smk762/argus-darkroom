"""Read an HTTP response body under a size cap and a total deadline.

``urlopen``'s timeout bounds each socket read, not the exchange: a server that sends a byte at a time keeps one
``resp.read(n)`` going for as long as it likes. :func:`read_capped` reads in chunks, and before each read sets the
socket timeout to the time still left on the deadline when the body exposes one. A read that blocks past that raises
:class:`TimeoutError`. Callers start the deadline when the headers have arrived, so an answer already on its way is
never refused for having been slow to start.
"""

from __future__ import annotations

import time
from typing import Protocol

CHUNK_BYTES = 64 * 1024


class _Body(Protocol):
    def read1(self, n: int = -1, /) -> bytes: ...


def _socket_of(resp: object) -> object | None:
    """A socket-like object on *resp* (``settimeout``), or *resp* itself when it has one.

    ``urlopen`` returns an ``HTTPResponse`` whose socket sits on ``fp.raw``. A test double can implement
    ``settimeout`` directly.
    """
    seen: list[object] = []
    obj: object | None = resp
    for _ in range(4):
        if obj is None or any(obj is earlier for earlier in seen):
            break
        seen.append(obj)
        for attr in ("_sock", "sock"):
            sock = getattr(obj, attr, None)
            if sock is not None and hasattr(sock, "settimeout"):
                return sock
        nxt = getattr(obj, "fp", None)
        if nxt is None:
            nxt = getattr(obj, "raw", None)
        obj = nxt
    if hasattr(resp, "settimeout"):
        return resp
    return None


def _arm_deadline(resp: object, deadline: float) -> None:
    """Raise once *deadline* has passed, and limit the next blocking read to the time still left."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("the answer took longer than its deadline to arrive")
    settimeout = getattr(_socket_of(resp), "settimeout", None)
    if settimeout is not None:
        settimeout(remaining)


def read_capped(resp: _Body, limit: int, deadline: float) -> bytes:
    """Up to ``limit + 1`` bytes of *resp*, so a caller can tell an over-long body by its length.

    Raises :class:`TimeoutError` once ``time.monotonic()`` passes *deadline* with the body unfinished, including
    when a single ``read1`` would block past it.
    """
    chunks: list[bytes] = []
    size = 0
    while size <= limit:
        _arm_deadline(resp, deadline)
        try:
            chunk = resp.read1(min(CHUNK_BYTES, limit + 1 - size))
        except TimeoutError as exc:
            raise TimeoutError("the answer took longer than its deadline to arrive") from exc
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)
