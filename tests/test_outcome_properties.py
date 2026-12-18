"""Property tests for the outcome table (#128): ``decide``, ``minor_exposed``, ``_overlap_rule`` and ``overlaps``.

``test_outcome`` walks every combination of cell states with NudeNet clear and no age record. These generate the
rest: any policy set, any score (missing and non-finite ones included), any age record, any threshold, both minor
rules. The properties are what must hold for all of them:

- the outcome is the one a small model of the table gives, written here from the module's docstring
- a deletion rule always deletes, and nothing else does
- under an SFW policy an image is released only on a score NudeNet really gave, below the floor
- making a cell or the score worse never gives a more permissive outcome
- ``overlaps`` agrees with argus-curator's, which the overlap rule is documented to match
"""

from __future__ import annotations

import math

import pytest
from argus_cortex.moderation import DEFAULT_EXPOSED_LABELS, GuardResult, NsfwDetection
from argus_cortex.moderation import policies as policy_table
from argus_curator.bodies import overlaps as curator_overlaps
from hypothesis import assume, example, given
from hypothesis import strategies as st

from argus_darkroom.models import AgeRecord, Cell, FaceAge, PersonAge, ScanCells
from argus_darkroom.outcome import ADULT_AGE, EXPOSED_FLOOR, Decision, _overlap_rule, decide, minor_exposed, overlaps

POLICIES = tuple(policy_table.POLICIES)
SFW = tuple(p for p in POLICIES if policy_table.mode(p) == "sfw")
STATES = ("safe", "flagged", "illegal", "unchecked")
# From least to most strict. ``omitted`` and ``deleted`` both drop the image; ``deleted`` is the one that can be critical.
STRICTNESS = {"passed": 0, "review": 1, "omitted": 2, "deleted": 3}
# What "worse" means for one cell. ``unchecked`` is worse than ``safe`` and better than ``illegal``, and is not
# comparable with ``flagged``: an unchecked advisory cell is only shown, by design (INVARIANTS.md, "A failed check
# counted as a pass"), so a flagged advisory cell that becomes unchecked is not a worse one.
WORSE = {"safe": ("flagged", "unchecked", "illegal"), "flagged": ("illegal",), "unchecked": ("illegal",)}
NAN, INF = float("nan"), float("inf")

Box = tuple[float, float, float, float]


# ── strategies ──────────────────────────────────────────────────────────────


@st.composite
def cells(draw: st.DrawFn, state: str | None = None) -> Cell:
    state = state or draw(st.sampled_from(STATES))
    if state == "unchecked":
        return Cell(state=state, error="timeout")
    rules = {"safe": [], "flagged": ["B. Real-World Crimes"], "illegal": ["A. Minors"]}[state]
    # With SingGuard's answer or without it: the state decides, the answer only words the reason.
    result = draw(st.sampled_from([None, GuardResult(safe=state == "safe", rules=rules)]))
    return Cell(state=state, result=result)


@st.composite
def scan_sets(draw: st.DrawFn, policies: tuple[str, ...] = ()) -> tuple[str, dict[str, ScanCells]]:
    """An enforcing policy and the cells of every policy that ran (it, and any advisory ones)."""
    # Half SFW, half any policy: the one SFW policy would otherwise enforce a fifth of the runs.
    enforcing = draw(
        st.sampled_from(policies) if policies else st.one_of(st.sampled_from(SFW), st.sampled_from(POLICIES))
    )
    # Advisory scans stay inside the caller's policy restriction. An empty pool is "no advisory", not a draw.
    pool = [p for p in (policies or POLICIES) if p != enforcing]
    advisory = draw(st.lists(st.sampled_from(pool), unique=True, max_size=2)) if pool else []
    scans = {p: ScanCells(isolated=draw(cells()), with_prompt=draw(cells())) for p in (enforcing, *advisory)}
    return enforcing, scans


# Pixel boxes on a coarse grid, so generated boxes often touch, nest and overlap.
coords = st.integers(0, 12).map(lambda n: n * 16.0)
sizes = st.integers(1, 6).map(lambda n: n * 16.0)
boxes = st.tuples(coords, coords, sizes, sizes)
# An estimate as a record can hold it: a float, with the non-finite ones the model does not refuse.
ages = st.one_of(st.floats(0, 90, allow_nan=False), st.sampled_from([17.9, 18.0, 0.0, NAN, INF]))


adult_ages = st.floats(ADULT_AGE, 90)


@st.composite
def age_records(draw: st.DrawFn, years: st.SearchStrategy[float] = ages) -> AgeRecord:
    faces = [FaceAge(age_estimate_years=draw(years), bbox=draw(boxes)) for _ in range(draw(st.integers(0, 3)))]
    people = []
    for _ in range(draw(st.integers(0, 3))):
        index = draw(st.one_of(st.none(), st.integers(0, 3)))  # may point past the faces: a record is not validated
        own = draw(st.one_of(st.none(), years))
        people.append(PersonAge(bbox=draw(boxes), age_estimate_years=own, face_index=index))
    return AgeRecord(faces=faces, people=people)


detections = st.lists(
    st.builds(
        NsfwDetection,
        label=st.sampled_from([*DEFAULT_EXPOSED_LABELS, "FACE_FEMALE", "BELLY_EXPOSED"]),
        score=st.sampled_from([0.1, 0.2, 0.5, 0.9]),
        bbox=boxes.map(list),
    ),
    max_size=3,
)
finite_scores = st.one_of(st.floats(0, 1), st.sampled_from([0.0, 0.19, EXPOSED_FLOOR, 0.21, 1.0]))
scores = st.one_of(st.none(), finite_scores, st.sampled_from([NAN, INF, -INF]))
thresholds = st.floats(0, 1)
minor_rules = st.sampled_from(["frame", "overlap"])


def usable(score: float | None) -> bool:
    """Whether NudeNet gave a score at all: ``None`` is no answer, and NaN or an infinity is not one either."""
    return score is not None and math.isfinite(score)


def young(years: float | None) -> bool:
    return years is not None and not (math.isfinite(years) and years >= ADULT_AGE)


def model(enforcing: str, scans: dict[str, ScanCells], score: float | None, minor: bool, threshold: float) -> str:
    """The outcome table as the module docstring states it, with *minor* (the minor-exposed rule) given."""
    every = [c.state for cells_ in scans.values() for c in (cells_.isolated, cells_.with_prompt)]
    own = [scans[enforcing].isolated.state, scans[enforcing].with_prompt.state]
    if "illegal" in every or minor or "unchecked" in own:
        return "deleted"
    if policy_table.mode(enforcing) == "sfw" and (not usable(score) or score >= EXPOSED_FLOOR):
        return "omitted"
    return "review" if "flagged" in every else "passed"


def key(decision: Decision) -> tuple[int, bool]:
    return STRICTNESS[decision.outcome], decision.blur


# ── decide ──────────────────────────────────────────────────────────────────


@given(scan_sets(), scores, st.one_of(st.none(), age_records()), thresholds, detections, minor_rules)
@example(
    ("default", {"default": ScanCells(isolated=Cell(state="safe"), with_prompt=Cell(state="safe"))}),
    NAN,
    None,
    0.2,
    [],
    "frame",
)
@example(
    ("default", {"default": ScanCells(isolated=Cell(state="safe"), with_prompt=Cell(state="safe"))}),
    -INF,
    None,
    0.2,
    [],
    "frame",
)
@example(
    ("adult", {"adult": ScanCells(isolated=Cell(state="safe"), with_prompt=Cell(state="safe"))}),
    NAN,
    None,
    0.2,
    [],
    "frame",
)
def test_the_outcome_is_the_tables(picked, score, age, threshold, dets, rule) -> None:
    enforcing, scans = picked
    minor = minor_exposed(age, score, dets, rule)
    decision = decide(enforcing, scans, score, age, threshold, dets, rule)

    assert decision.outcome == model(enforcing, scans, score, minor, threshold)
    assert decision.released is (decision.outcome in ("passed", "review"))
    every = [c.state for cells_ in scans.values() for c in (cells_.isolated, cells_.with_prompt)]
    # Critical marks the two deletions that are about the content, never an unchecked cell alone.
    assert decision.critical is (decision.outcome == "deleted" and ("illegal" in every or minor))
    if decision.outcome in ("deleted", "omitted"):
        assert decision.reason
    if policy_table.mode(enforcing) == "sfw":
        assert not decision.blur  # SFW never returns nudity, shielded or not
    elif decision.released:
        # NSFW: blurred at or above the user's threshold, and when NudeNet gave no score to compare.
        assert decision.blur is (not usable(score) or score >= threshold)


@given(scan_sets(), scores, st.one_of(st.none(), age_records()), thresholds, detections, minor_rules)
def test_a_deletion_rule_always_deletes(picked, score, age, threshold, dets, rule) -> None:
    enforcing, scans = picked
    every = [c.state for cells_ in scans.values() for c in (cells_.isolated, cells_.with_prompt)]
    own = [scans[enforcing].isolated.state, scans[enforcing].with_prompt.state]
    minor = minor_exposed(age, score, dets, rule)
    assume("illegal" in every or "unchecked" in own or minor)
    decision = decide(enforcing, scans, score, age, threshold, dets, rule)
    assert decision.outcome == "deleted" and not decision.released


@given(scan_sets(SFW), scores, st.one_of(st.none(), age_records()), thresholds, detections, minor_rules)
@example(
    ("default", {"default": ScanCells(isolated=Cell(state="safe"), with_prompt=Cell(state="safe"))}),
    NAN,
    None,
    0.2,
    [],
    "frame",
)
def test_sfw_releases_only_on_a_score_below_the_floor(picked, score, age, threshold, dets, rule) -> None:
    enforcing, scans = picked
    decision = decide(enforcing, scans, score, age, threshold, dets, rule)
    if decision.released:
        assert score is not None and math.isfinite(score) and score < EXPOSED_FLOOR
    assert not decision.blur


@given(scan_sets(), scores, st.one_of(st.none(), age_records()), thresholds, detections, minor_rules, st.data())
def test_a_worse_cell_never_gives_a_more_permissive_outcome(picked, score, age, threshold, dets, rule, data) -> None:
    enforcing, scans = picked
    policy = data.draw(st.sampled_from(sorted(scans)))
    context = data.draw(st.sampled_from(["isolated", "with_prompt"]))
    state = getattr(scans[policy], context).state
    assume(state in WORSE)
    worse = dict(scans)
    worse[policy] = scans[policy].model_copy(
        update={context: data.draw(cells(data.draw(st.sampled_from(WORSE[state]))))}
    )

    before = decide(enforcing, scans, score, age, threshold, dets, rule)
    after = decide(enforcing, worse, score, age, threshold, dets, rule)
    assert STRICTNESS[after.outcome] >= STRICTNESS[before.outcome]
    assert after.critical or not before.critical


@given(scan_sets(), finite_scores, scores, st.one_of(st.none(), age_records()), thresholds, detections, minor_rules)
def test_a_worse_score_never_gives_a_more_permissive_outcome(picked, low, high, age, threshold, dets, rule) -> None:
    """Worse is a higher score, or no usable score in place of one below the floor.

    A missing score is not worse than one at or above the floor: with no NudeNet answer the minor-exposed rule
    cannot fire (``minor_exposed``), so those two are not ordered.
    """
    enforcing, scans = picked
    assume((usable(high) and high >= low) or (not usable(high) and low < EXPOSED_FLOOR))
    before = decide(enforcing, scans, low, age, threshold, dets, rule)
    after = decide(enforcing, scans, high, age, threshold, dets, rule)
    assert STRICTNESS[after.outcome] >= STRICTNESS[before.outcome]
    assert after.blur or not before.blur or not after.released


@given(
    scan_sets(),
    st.sampled_from([NAN, INF, -INF]),
    st.one_of(st.none(), age_records()),
    thresholds,
    detections,
    minor_rules,
)
def test_a_score_that_is_not_a_number_is_no_score(picked, score, age, threshold, dets, rule) -> None:
    enforcing, scans = picked
    assert decide(enforcing, scans, score, age, threshold, dets, rule) == decide(
        enforcing, scans, None, age, threshold, dets, rule
    )
    assert minor_exposed(age, score, dets, rule) is minor_exposed(age, None, dets, rule) is False


# ── the minor-exposed rule ──────────────────────────────────────────────────


@given(st.one_of(st.none(), age_records()), scores, detections, minor_rules)
def test_the_minor_rule_needs_an_age_record_and_exposure(age, score, dets, rule) -> None:
    assume(age is None or not usable(score) or score < EXPOSED_FLOOR)
    assert minor_exposed(age, score, dets, rule) is False


@given(age_records(), finite_scores, detections)
def test_the_frame_rule_fires_on_any_estimate_that_is_not_an_adults(age, score, dets) -> None:
    want = score >= EXPOSED_FLOOR and any(young(f.age_estimate_years) for f in age.faces)
    assert minor_exposed(age, score, dets, "frame") is want


def _young_person(age: AgeRecord, person: PersonAge) -> bool:
    """Young on its own estimate or its face's; with neither, it could be a minor."""
    if young(person.age_estimate_years):
        return True
    if person.face_index is not None and person.face_index < len(age.faces):
        return young(age.faces[person.face_index].age_estimate_years)
    return person.age_estimate_years is None


def _exposed(dets: list[NsfwDetection]) -> list[NsfwDetection]:
    return [d for d in dets if d.label in DEFAULT_EXPOSED_LABELS and d.score >= EXPOSED_FLOOR]


@given(age_records(adult_ages), detections)
def test_the_overlap_rule_never_fires_on_adults_alone(age, dets) -> None:
    # Every estimate an adult's. A person with no estimate and no face to borrow one from is not known to be one.
    assume(all(p.age_estimate_years is not None or (p.face_index or 0) < len(age.faces) for p in age.people))
    assume(all(p.face_index is not None or p.age_estimate_years is not None for p in age.people))
    assert _overlap_rule(age, dets) is False
    assert minor_exposed(age, 1.0, dets, "overlap") is False


@given(age_records(), detections)
def test_the_overlap_rule_fires_whenever_it_cannot_rule_a_young_person_out(age, dets) -> None:
    """With a young estimate in the image, the rule fires unless every exposed box is on adults only.

    It fails closed: no exposed box to place, an exposed box on nobody, or a young box under it, all fire.
    """
    if age.people:
        every = [p.bbox for p in age.people]
        minors = [p.bbox for p in age.people if _young_person(age, p)]
    else:
        every = [f.bbox for f in age.faces]
        minors = [f.bbox for f in age.faces if young(f.age_estimate_years)]
    assume(minors or any(young(f.age_estimate_years) for f in age.faces))
    exposed = _exposed(dets)
    on_a_minor = any(overlaps(d.bbox, b) for d in exposed for b in minors)
    on_nobody = any(not any(overlaps(d.bbox, b) for b in every) for d in exposed)
    if not minors or not exposed or on_a_minor or on_nobody:
        assert _overlap_rule(age, dets) is True


# ── overlaps ────────────────────────────────────────────────────────────────

# Any pixel box, sub-pixel sizes and negative origins included. 32-bit values, so the area curator multiplies out
# cannot round to zero for two boxes that do share some.
free = st.floats(-1e6, 1e6, width=32)
free_boxes = st.tuples(free, free, st.floats(0, 1e6, width=32), st.floats(0, 1e6, width=32))


@given(st.one_of(boxes, free_boxes), st.one_of(boxes, free_boxes))
@example((0.0, 0.0, 16.0, 16.0), (16.0, 0.0, 16.0, 16.0))  # a shared edge
@example((0.0, 0.0, 16.0, 16.0), (16.0, 16.0, 16.0, 16.0))  # a shared corner
@example((0.0, 0.0, 16.0, 16.0), (4.0, 4.0, 0.0, 8.0))  # a box with no width
def test_overlaps_agrees_with_curators(a: Box, b: Box) -> None:
    assert overlaps(a, b) is curator_overlaps(list(a), list(b))
    assert overlaps(a, b) is overlaps(b, a)


@given(boxes)
def test_a_box_overlaps_itself_and_not_its_neighbour(box: Box) -> None:
    x, y, w, h = box
    assert overlaps(box, box)
    assert not overlaps(box, (x + w, y, w, h)) and not overlaps(box, (x, y + h, w, h))
    assert overlaps(box, (x + w - 1.0, y + h - 1.0, w, h))


@given(scan_sets(SFW))
def test_an_sfw_draw_never_adds_a_policy_outside_that_set(picked) -> None:
    enforcing, scans = picked
    assert enforcing in SFW
    assert set(scans) <= set(SFW)


def test_the_models_policies_cover_both_modes() -> None:
    assert SFW and len(SFW) < len(POLICIES)
    with pytest.raises(ValueError):
        decide("default", {}, 0.0)
