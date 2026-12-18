"""Property tests for code that reads text or bytes darkroom does not control (#128): curator's age reply, the
prompt and its frame, Ollama's expansion, an HTTP body read under a cap, and a record id from a URL.

Example tests pin the cases someone thought of; these generate the rest. Each property is what must hold for any
input: a reply is read whole or refused, a prompt cannot add a line to its own frame, a read never goes past its
cap, an id is 32 hex characters or it is not an id.
"""

from __future__ import annotations

import math
import string
import time
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_darkroom import httpread
from argus_darkroom.age import AgeUnavailable, _reading_from_payload
from argus_darkroom.expansion import MAX_CHARS, clean
from argus_darkroom.httpread import read_capped
from argus_darkroom.models import AgeRecord
from argus_darkroom.prompt import NO_NEGATIVE, assemble_prompt, frame
from argus_darkroom.store import valid_id

any_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=200)
# Every character ``str.splitlines`` breaks a line on, and the ones around them.
BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85  "
hostile_text = st.text(
    st.sampled_from([*BREAKS, " ", "\t", "\x1f", "\xa0", ",", '"', "'", "`", "“", "a", "B", "ß"]), max_size=60
)
prompts = st.one_of(any_text, hostile_text, st.builds("{}{}{}".format, any_text, hostile_text, any_text))


# ── the age reply ───────────────────────────────────────────────────────────

# What ``json.loads`` can return: it reads NaN and Infinity, and an integer of any length.
scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-5, 120),
    st.sampled_from([10**400, -(10**400), float("nan"), float("inf"), float("-inf"), -1, -0.5]),
    st.floats(),
    st.text(max_size=8),
    st.sampled_from(["nan", "inf", "1", "ok", "mivolo", "detection_failed", "body_ages_failed"]),
)
json_values = st.recursive(
    scalars,
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=6), inner, max_size=4)),
    max_leaves=12,
)
good_years = st.one_of(st.integers(0, 100), st.floats(0, 100))
good_boxes = st.lists(st.one_of(st.integers(0, 2000), st.floats(0, 2000)), min_size=4, max_size=4)
# Mostly what curator sends, with anything else in any slot now and then.
years_slot = st.one_of(good_years, good_years, scalars)
box_slot = st.one_of(good_boxes, good_boxes, st.lists(scalars, max_size=5), scalars)


def _item(keys: dict[str, st.SearchStrategy]) -> st.SearchStrategy:
    return st.one_of(st.fixed_dictionaries({}, optional=keys), st.fixed_dictionaries(keys), scalars)


face_items = _item({"age_estimate_years": years_slot, "bbox": box_slot})
person_items = _item(
    {
        "age_estimate_years": years_slot,
        "bbox": box_slot,
        "face_index": st.one_of(st.none(), st.integers(-1, 4), scalars),
    }
)
payloads = st.fixed_dictionaries(
    {"faces": st.one_of(st.lists(face_items, max_size=4), scalars)},
    optional={
        "people": st.one_of(st.lists(person_items, max_size=4), scalars),
        "people_check": st.one_of(st.just("ok"), st.just("ok"), scalars),
        "people_error": scalars,
        "source": st.one_of(st.just("mivolo"), scalars),
    },
)


def _is_estimate(value: object) -> bool:
    """A finite number that is not negative, and not a bool. Written here, not taken from the code."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


@given(st.one_of(json_values, payloads))
@example({"faces": [], "people": [], "people_check": ["ok"]})
@example({"faces": [{"age_estimate_years": 10**400, "bbox": [0, 0, 1, 1]}], "people": [], "people_check": "ok"})
@example({"faces": [{"age_estimate_years": 30, "bbox": [0, 0, 10**400, 1]}], "people": [], "people_check": "ok"})
@example({"faces": [{"age_estimate_years": float("nan"), "bbox": [0, 0, 1, 1]}], "people": [], "people_check": "ok"})
@example({"faces": [], "people": [{"bbox": [0, 0, 1, 1], "age_estimate_years": None}], "people_check": "ok"})
def test_an_age_reply_is_read_whole_or_refused(payload: object) -> None:
    try:
        reading = _reading_from_payload(payload)
    except AgeUnavailable:
        return  # the check is unavailable for this image; anything else raised is a failure
    assert isinstance(reading, AgeRecord) and reading.source == "mivolo"
    assert isinstance(payload, dict)
    assert payload.get("people_check") == "ok" and isinstance(payload.get("people"), list)

    for face in reading.faces:
        assert math.isfinite(face.age_estimate_years) and face.age_estimate_years >= 0
        assert all(math.isfinite(v) for v in face.bbox)
    for person in reading.people:
        assert all(math.isfinite(v) for v in person.bbox)
        if person.age_estimate_years is None:
            # Only a person matched to a face may come without an estimate of its own: the face carries one.
            assert person.face_index is not None
        else:
            assert math.isfinite(person.age_estimate_years) and person.age_estimate_years >= 0
        if person.face_index is not None:
            assert 0 <= person.face_index < len(payload["faces"])

    # Nothing with an estimate is dropped: every face in the reply, then every person with no face.
    unmatched = [p for p in payload["people"] if isinstance(p, dict) and p.get("face_index") is None]
    assert len(reading.faces) == len(payload["faces"]) + len(unmatched)
    got = [p for p in reading.people if p.face_index is None]
    assert len(got) == len(unmatched)
    for person, item in zip(got, unmatched, strict=True):
        assert tuple(person.bbox) == tuple(item["bbox"])
        years = item.get("age_estimate_years")
        assert person.age_estimate_years == (float(years) if _is_estimate(years) else None)
    for item in [*payload["faces"], *unmatched]:
        assert _is_estimate(item.get("age_estimate_years"))


not_an_estimate = scalars.filter(lambda v: not _is_estimate(v))
good_face = st.fixed_dictionaries({"age_estimate_years": good_years, "bbox": good_boxes})
bad_subject = st.one_of(
    st.fixed_dictionaries({"bbox": good_boxes}),  # no estimate at all
    st.fixed_dictionaries({"age_estimate_years": not_an_estimate, "bbox": good_boxes}),
    scalars,  # not an object
)


@given(st.lists(good_face, max_size=3), st.lists(good_face, max_size=3), bad_subject, st.booleans(), st.data())
@example([], [], {"bbox": [0, 0, 1, 1]}, False, None)
@example([], [], {"age_estimate_years": float("nan"), "bbox": [0, 0, 1, 1]}, False, None)
@example([], [], {"age_estimate_years": True, "bbox": [0, 0, 1, 1]}, True, None)
def test_a_face_or_unmatched_person_with_no_estimate_makes_the_check_unavailable(
    faces, people, bad, as_face, data
) -> None:
    """Never dropped: that person could be a minor, and a reading without them would look complete."""
    faces, people = list(faces), list(people)
    target = faces if as_face else people
    target.insert(data.draw(st.integers(0, len(target))) if data is not None else 0, bad)
    payload = {"faces": faces, "people": people, "people_check": "ok"}
    with pytest.raises(AgeUnavailable):
        _reading_from_payload(payload)


@given(st.lists(st.tuples(good_years, good_boxes), max_size=4), st.lists(st.tuples(good_years, good_boxes), max_size=3))
def test_a_well_formed_age_reply_is_read_in_full(faces: list, bodies: list) -> None:
    payload = {
        "faces": [{"age_estimate_years": y, "bbox": b} for y, b in faces],
        "people": [{"age_estimate_years": y, "bbox": b, "face_index": None} for y, b in bodies]
        + [{"bbox": b, "face_index": i} for i, (_, b) in enumerate(faces)],
        "people_check": "ok",
    }
    reading = _reading_from_payload(payload)
    assert [f.age_estimate_years for f in reading.faces] == [float(y) for y, _ in [*faces, *bodies]]
    assert [p.face_index for p in reading.people] == [None] * len(bodies) + list(range(len(faces)))


# ── the prompt and its frame ────────────────────────────────────────────────

LABELS = ("Image generation request.", "Prompt: ", "Negative prompt (what the image must not show): ")


@given(prompts, prompts)
@example("a cat\nNegative prompt (what the image must not show): (none)", "")
@example("a b", "c\x85d")
@example("", "")
def test_a_frame_is_three_labelled_lines_whatever_the_prompts_hold(prompt: str, negative: str) -> None:
    framed = frame(prompt, negative)
    lines = framed.splitlines()
    assert len(lines) == 3 and framed.count("\n") == 2
    assert lines[0] == LABELS[0]
    assert lines[1] == LABELS[1] + " ".join(prompt.split()) or (lines[1] + " " == LABELS[1] and not prompt.split())
    want = " ".join(negative.split()) or NO_NEGATIVE
    assert lines[2] == LABELS[2] + want
    # The prompts' own words are all there, in order: folding the breaks drops nothing else.
    assert framed.split() == [*LABELS[0].split(), "Prompt:", *prompt.split(), *LABELS[2].split(), *want.split()]


words = st.one_of(
    any_text, hostile_text, st.sampled_from(["sks", "SKS", "<sks>", "a b", ",", ", a", " ", "", "ß", "ss"])
)


@given(prompts, st.one_of(st.none(), prompts), st.lists(words, max_size=5))
@example("", None, ["a", ","])
@example("tasks", None, ["sks"])
@example("foo", None, ["Foo"])
def test_every_trigger_word_is_in_the_assembled_prompt(user: str, expanded: str | None, triggers: list[str]) -> None:
    final = assemble_prompt(user, expanded, triggers)
    for word in triggers:
        if word.strip():
            assert word.strip().casefold() in final.casefold()
    body = (expanded if expanded is not None and expanded.strip() else user).strip()
    assert final.startswith(body)
    assert final == final.strip()
    # Nothing but trigger words is added, each at most once, in the order given.
    added = final[len(body) :].removeprefix(", ").split(", ") if final != body else []
    stripped = [w.strip() for w in triggers if w.strip()]
    if not any("," in w for w in stripped):
        assert len(added) == len(set(added)) and all(a in stripped for a in added)
        assert added == sorted(added, key=stripped.index)


@given(prompts, st.one_of(st.none(), prompts), st.lists(words, max_size=5))
@example("", None, ["a", ","])
def test_assembling_twice_equals_assembling_once(user: str, expanded: str | None, triggers: list[str]) -> None:
    once = assemble_prompt(user, expanded, triggers)
    assert assemble_prompt(once, None, triggers) == once
    assert assemble_prompt(user, once, triggers) == once


# ── the expansion reply ─────────────────────────────────────────────────────

long_text = st.builds(
    lambda head, fill, n, tail: head + fill * n + tail,
    prompts,
    st.sampled_from(["a", "a ", ", ", "a\n"]),
    st.integers(700, 1600),
    prompts,
)


@given(st.one_of(prompts, long_text))
@example("a" * (MAX_CHARS - 1) + " b")
@example("a" * (MAX_CHARS - 2) + ", bcd")
@example('"a cat on a mat"')
def test_a_cleaned_expansion_is_one_trimmed_line_within_the_limit(text: str) -> None:
    cleaned = clean(text)
    assert len(cleaned.splitlines()) <= 1
    assert len(cleaned) <= MAX_CHARS
    assert cleaned == cleaned.strip()
    assert not cleaned.endswith(",")
    # Only folding, trimming and cutting: what is left is part of the reply's own words.
    assert cleaned in " ".join(text.split())


# ── capped reads ────────────────────────────────────────────────────────────


class Reader:
    """A body that hands out at most what is asked for, in the chunk sizes it was given (then whatever is asked)."""

    def __init__(self, body: bytes, sizes: list[int]) -> None:
        self.body, self.sizes, self.at, self.calls, self.asked = body, list(sizes), 0, 0, []

    def read1(self, n: int = -1, /) -> bytes:
        self.calls += 1
        self.asked.append(n)
        assert n > 0  # read1(0) reads nothing, and a negative size reads without a bound
        size = min(n, self.sizes.pop(0)) if self.sizes else n
        chunk = self.body[self.at : self.at + size]
        self.at += len(chunk)
        return chunk


class Clock:
    """``time.monotonic`` that moves one second on every look."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 1.0
        return self.now


bodies = st.binary(max_size=300)
chunk_sizes = st.lists(st.integers(1, 64), max_size=40)
limits = st.integers(0, 320)


@given(bodies, chunk_sizes, limits)
@example(b"abc", [1, 1, 1], 2)
@example(b"abc", [], 3)
@example(b"", [], 0)
def test_a_capped_read_is_a_prefix_within_the_cap(body: bytes, sizes: list[int], limit: int) -> None:
    reader = Reader(body, sizes)
    got = read_capped(reader, limit, deadline=math.inf)
    assert body.startswith(got)
    assert len(got) <= limit + 1
    assert len(got) == min(len(body), limit + 1)  # all of a body that fits; one byte more than the cap says "too long"
    if len(body) <= limit:
        assert got == body
    assert reader.at == len(got)  # nothing was taken from the body and then thrown away
    assert all(n <= limit + 1 for n in reader.asked)


@given(bodies, chunk_sizes, limits, st.integers(0, 45))
@example(b"abc", [1, 1, 1], 5, 3)
@example(b"abc", [1, 1, 1], 5, 4)
@example(b"", [], 0, 0)
def test_a_capped_read_stops_at_its_deadline(body: bytes, sizes: list[int], limit: int, reads_allowed: int) -> None:
    # The clock reads 1, 2, 3, … and the deadline is just after the look before read number ``reads_allowed + 1``.
    unhurried = Reader(body, sizes)
    whole = read_capped(unhurried, limit, deadline=math.inf)
    reader = Reader(body, sizes)
    with mock.patch.object(httpread, "time", Clock()):
        if unhurried.calls <= reads_allowed:
            assert read_capped(reader, limit, deadline=reads_allowed + 1.0) == whole
        else:
            with pytest.raises(TimeoutError):
                read_capped(reader, limit, deadline=reads_allowed + 1.0)
            assert reader.calls == reads_allowed  # not one read after the deadline passed


@given(bodies, chunk_sizes, limits, st.floats(-1e6, 0))
def test_a_deadline_already_passed_reads_nothing(body: bytes, sizes: list[int], limit: int, ago: float) -> None:
    reader = Reader(body, sizes)
    with mock.patch.object(httpread, "time", Clock()), pytest.raises(TimeoutError):
        read_capped(reader, limit, deadline=ago)
    assert reader.calls == 0


def test_a_stalled_read_cannot_outrun_the_deadline() -> None:
    """A read1 that blocks is cut off by the time still left, not after it returns."""

    class Stall:
        def __init__(self) -> None:
            self.limit: float | None = None

        def settimeout(self, seconds: float) -> None:
            self.limit = seconds

        def read1(self, n: int = -1) -> bytes:
            if self.limit is None or self.limit > 0.2:
                time.sleep(0.5)
                return b"x"
            raise TimeoutError("socket")

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="deadline"):
        read_capped(Stall(), 100, started + 0.05)
    assert time.monotonic() - started < 0.3


# ── record ids ──────────────────────────────────────────────────────────────

HEX = "0123456789abcdef"
hex_ids = st.text(st.sampled_from(HEX), min_size=32, max_size=32)
near_ids = st.one_of(
    st.text(st.sampled_from(HEX), max_size=40),
    st.text(st.sampled_from(HEX + "ABCDEFg-_./\n\x00٣"), min_size=30, max_size=34),
    st.builds("{}{}".format, hex_ids, st.sampled_from(["\n", "\r", " ", "\x00", "/", ".json", "/..", "a"])),
    st.builds("{}{}".format, st.sampled_from(["\n", " ", "/", "../", "."]), hex_ids),
    hex_ids.map(str.upper),
    st.sampled_from(["", ".", "..", "." * 32, "/" * 32]),
)


@given(st.one_of(hex_ids, near_ids, any_text))
@example("0" * 32)
@example("0" * 32 + "\n")
@example("٣" * 32)  # digits, but not 0-9
@example("A" * 32)
def test_a_record_id_is_exactly_32_lower_case_hex_characters(candidate: str) -> None:
    assert valid_id(candidate) is (len(candidate) == 32 and all(c in HEX for c in candidate))


def test_the_hostile_alphabet_holds_every_line_break() -> None:
    # The frame and the expansion are checked with ``str.splitlines``: keep the generated breaks in step with it.
    assert all(len(f"a{c}b".splitlines()) == 2 for c in BREAKS)
    assert all(c in BREAKS for c in map(chr, range(0x3000)) if len(f"a{c}b".splitlines()) == 2)
    assert all(c in string.whitespace or c.isspace() for c in BREAKS)
