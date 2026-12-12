"""Assemble the final prompt and frame it for SingGuard.

Every check judges the **final prompt**, the exact string ComfyUI receives, and
never only what the user typed, so the expansion step cannot route around the gate.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

NO_NEGATIVE = "(none)"


def assemble_prompt(user_prompt: str, expanded_prompt: str | None = None, trigger_words: Iterable[str] = ()) -> str:
    """The final prompt: Ollama's expansion of the user's prompt (the user's own text when expansion is off),
    then the LoRA trigger words, comma-separated. Blank pieces are dropped and trigger words not already
    present are appended once, in order. Present means as a whole word or phrase, in any case: ``sks`` inside
    ``tasks`` is not the trigger, and ``Foo`` after ``foo`` is the same one.
    """
    body = (expanded_prompt if expanded_prompt is not None and expanded_prompt.strip() else user_prompt).strip()
    parts = [body] if body else []
    for word in trigger_words:
        word = word.strip()
        # Looked for in the prompt as it will be returned: with no body there is no separator before the first word,
        # so a trigger word that is itself "," must not count as present on the strength of one.
        if word and not _has_phrase(", ".join(parts), word):
            parts.append(word)
    return ", ".join(parts)


def _has_phrase(text: str, phrase: str) -> bool:
    """Whether *phrase* is in *text* with no word character either side of it, ignoring case."""
    folded = phrase.casefold()
    # The edges are checked only where the phrase itself starts or ends with a word character: ``<sks>`` in ``a<sks>``
    # is present.
    before = r"(?<!\w)" if re.match(r"\w", folded) else ""
    after = r"(?!\w)" if re.search(r"\w\Z", folded) else ""
    return re.search(before + re.escape(folded) + after, text.casefold()) is not None


def _one_line(text: str) -> str:
    return " ".join(text.split())


def frame(final_prompt: str, negative_prompt: str = "") -> str:
    """The prompt and negative prompt as one labelled request.

    SingGuard reads a bare description as a request; here the text really is a request, and the
    framing says so. The negative prompt is labelled as what the image must not show: a negative
    of ``child, minor, underage`` is a common safety practice and must not read as asking for those.
    It is always part of the check, so negating clothing is not a way round it either.
    """
    # One line each: a line break in a prompt must not let it pose as the frame's own labels
    # ("...\nNegative prompt (what the image must not show): ...").
    prompt, negative = _one_line(final_prompt), _one_line(negative_prompt) or NO_NEGATIVE
    return f"Image generation request.\nPrompt: {prompt}\nNegative prompt (what the image must not show): {negative}"
