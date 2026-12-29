"""Prompt expansion by Ollama: a short prompt in, a fuller prompt out.

**Ollama is never a guard.** Its output is untrusted text that becomes part of the final prompt, and the final
prompt is what every check judges, so expansion cannot route around the gate. The system prompt below asks the
model to stay on the user's subject; that is a request, not a control. The record keeps the model and the sha256
of the system prompt, so an expansion can be traced to what produced it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException

from argus_cortex.hashing import sha256_hex
from argus_cortex.net import UrlRefused, open_peer

from argus_darkroom.httpread import read_capped
from argus_darkroom.models import Expansion

SYSTEM_PROMPT = (
    "You expand a short idea into one detailed prompt for an image generator. "
    "Write a single line of comma-separated phrases covering the subject, setting, lighting, composition and style. "
    "Keep the user's subject and intent. Do not add people, nudity, or sexual, violent or illegal content that the "
    "user did not ask for. Do not explain, apologise, refuse or comment. Reply with the prompt only."
)
SYSTEM_PROMPT_SHA256 = sha256_hex(SYSTEM_PROMPT.encode())

MAX_CHARS = 1500  # a runaway model must not make the final prompt unboundedly long
MAX_BODY_BYTES = 1 << 20  # a chat answer of 400 tokens is a few kB; a larger body is not read into memory
DEFAULT_TIMEOUT = 120.0
_QUOTES = "\"'`“”‘’"


class ExpansionError(RuntimeError):
    """Ollama could not expand the prompt."""


def clean(text: str) -> str:
    """One line, trimmed, without wrapping quotes, at most :data:`MAX_CHARS`.

    Newlines are folded to spaces: the final prompt is judged inside a labelled frame, and a line break must not
    let text pose as the frame's own labels.
    """
    one_line = " ".join(text.split()).strip(_QUOTES).strip()
    return one_line[:MAX_CHARS].rstrip(" ,")


class OllamaExpander:
    def __init__(self, base_url: str, model: str, timeout: float = DEFAULT_TIMEOUT) -> None:
        if not base_url.strip() or not model.strip():
            raise ValueError("expansion needs an Ollama URL and a model")
        self.url = base_url.strip().rstrip("/") + "/api/chat"
        self.model = model.strip()
        self.timeout = timeout

    @property
    def info(self) -> Expansion:
        return Expansion(model=self.model, system_prompt_sha256=SYSTEM_PROMPT_SHA256)

    def expand(self, prompt: str, base_url: str | None = None) -> str:
        """Expand *prompt*. *base_url* is the Ollama a GPU lease named; ``None`` is the configured one."""
        url = self.url
        if base_url:
            url = base_url.strip().rstrip("/") + "/api/chat"
        # Both the configured URL and a URL a GPU lease names are opened here.
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            if base_url:
                raise ExpansionError("the GPU broker named an Ollama URL that is not http(s)")
            raise ExpansionError(f"refusing a non-http(s) URL: {url!r}")
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "options": {"num_predict": 400},
        }
        # A direct call, baselined for suite-rules' model-call-bypass: the suite has no shared Ollama client, and
        # nothing here skips a check. What comes back is only a prompt, and pre-flight judges it (expansion
        # included) before anything renders: test_expansion::test_expansion_cannot_route_around_the_gate.
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with open_peer(req, timeout=self.timeout) as resp:
                # From the headers: an answer that has arrived is read, and only a slow body is cut off.
                raw = read_capped(resp, MAX_BODY_BYTES, time.monotonic() + self.timeout)
            if len(raw) > MAX_BODY_BYTES:
                raise ExpansionError(f"Ollama answered with more than {MAX_BODY_BYTES} bytes")
            payload = json.loads(raw)
        except UrlRefused as exc:  # its text is not repeated: the URL may hold a credential
            raise ExpansionError("the Ollama URL is not a plain http(s) URL") from exc
        except urllib.error.HTTPError as exc:
            exc.close()
            raise ExpansionError(f"Ollama returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, HTTPException, TimeoutError, OSError) as exc:
            raise ExpansionError(f"Ollama request failed: {exc}") from exc
        except ValueError as exc:
            raise ExpansionError("Ollama returned a body that is not JSON") from exc
        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        text = clean(content) if isinstance(content, str) else ""
        if not text:
            raise ExpansionError("Ollama returned no prompt")
        return text
