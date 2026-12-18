"""Model-based test of the record store (#128): hypothesis runs random sequences of the store's operations, in the
order its callers may make them, against a small model of what should be on disk, and after every step compares
the output root with the model.

The store itself is only files: it does not know an outcome, and ``write_image`` writes what it is given. The
rules below are therefore the callers' own steps (the engine's release, ``POST /depth/{id}``,
``DELETE /record/{id}``, ``POST /purge``), each with the condition its caller checks first. What the test adds to
the example tests is that no order of them, and no write that fails or is cut short part-way, breaks these:

- a depth map never exists without its image
- a record that is deleted, omitted, refused or failed never has an image file
- ``load`` returns the last record saved, and a write that fails leaves the one before it whole
- after ``delete`` no file of that id remains, temporary files included
- the root holds exactly the files the model expects: nothing is left behind, nothing is written outside it
"""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from argus_darkroom import store as store_module
from argus_darkroom.models import Cell, DepthRecord, GenerationRecord, GuardRecord, ImageRecord, RequestRecord
from argus_darkroom.store import DEPTH_SUFFIX, RecordStore

IDS = ("0" * 32, "a" * 32, "0123456789abcdef" * 2)
NOT_IDS = (
    "",
    ".",
    "..",
    "../" + IDS[0],
    IDS[0] + "\n",
    IDS[0].upper().replace("0", "A"),
    IDS[0][:31],
    IDS[0] + ".json",
)
# The model's own copy of the rule, not the code's: only these two outcomes write an image.
RELEASED = ("passed", "review")
DROPPED = ("deleted", "omitted", "refused", "failed")
SUFFIXES = ("json", "png", "depth.png")

ids = st.sampled_from(IDS)
pngs = st.binary(min_size=1, max_size=64)


def new_record(record_id: str, outcome: str) -> GenerationRecord:
    return GenerationRecord(
        id=record_id,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        darkroom_version="0",
        outcome=outcome,
        request=RequestRecord(mode="sfw", user_prompt="a", final_prompt="a"),
        guard=GuardRecord(enforcing_policy="default", thinking="cascade", preflight={"default": Cell(state="safe")}),
        image=None if outcome in ("refused", "failed") else ImageRecord(sha256="0" * 64, phash="0", width=8, height=8),
    )


DEPTH = DepthRecord(model="m", model_license="l", sha256="0" * 64, width=8, height=8, workflow="depth")


class Store(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.outside = Path(tempfile.mkdtemp(prefix="darkroom-store-model-"))
        self.root = self.outside / "root"
        self.store = RecordStore(self.root)
        self.records: dict[str, GenerationRecord] = {}
        self.images: dict[str, bytes] = {}
        self.depths: dict[str, bytes] = {}
        self.leftovers: dict[str, set[str]] = {i: set() for i in IDS}  # what a killed write left, by id

    def teardown(self) -> None:
        shutil.rmtree(self.outside, ignore_errors=True)

    def _save(self, record: GenerationRecord) -> None:
        self.store.save(record)
        # The model keeps what was saved, not the object the caller goes on changing.
        self.records[record.id] = record.model_copy(deep=True)

    def _current(self, record_id: str) -> GenerationRecord:
        return self.records[record_id].model_copy(deep=True)

    # -- the engine: one verdict per record, and only a released image is written ------------------------

    @rule(record_id=ids, outcome=st.sampled_from(DROPPED))
    def judge_and_drop(self, record_id: str, outcome: str) -> None:
        if record_id in self.records:
            return  # a record's outcome is decided once
        self._save(new_record(record_id, outcome))

    @rule(record_id=ids, outcome=st.sampled_from(RELEASED), png=pngs)
    def judge_and_release(self, record_id: str, outcome: str, png: bytes) -> None:
        if record_id in self.records:
            return
        record = new_record(record_id, outcome)
        record.image.path = self.store.write_image(record_id, png)
        assert record.image.path == f"{record_id}.png"
        self.images[record_id] = png
        self._save(record)

    @rule(record_id=ids, outcome=st.sampled_from(RELEASED), png=pngs)
    def release_whose_record_cannot_be_saved(self, record_id: str, outcome: str, png: bytes) -> None:
        """``Engine._release``: the image is written, the record's save fails, and the image goes too."""
        if record_id in self.records:
            return
        record = new_record(record_id, outcome)
        record.image.path = self.store.write_image(record_id, png)
        with _failing_rename(".json"), pytest.raises(OSError):
            self.store.save(record)
        self.store.remove_image(record_id)

    # -- POST /depth/{id}: only of an image that is stored ----------------------------------------------

    @precondition(lambda self: bool(self.images))
    @rule(data=st.data(), png=pngs)
    def make_depth(self, data: st.DataObject, png: bytes) -> None:
        record_id = data.draw(st.sampled_from(sorted(self.images)))
        assert self.store.write_depth(record_id, png) == f"{record_id}{DEPTH_SUFFIX}"
        self.depths[record_id] = png
        record = self._current(record_id)
        record.depth = DEPTH
        self._save(record)

    # -- DELETE /record/{id}: the image and its depth map go, the record stays ----------------------------

    @rule(record_id=ids)
    def remove_image(self, record_id: str) -> None:
        self.store.remove_image(record_id)  # safe for any id, stored or not
        self.images.pop(record_id, None)
        self.depths.pop(record_id, None)
        if record_id in self.records and self.records[record_id].image is not None:
            record = self._current(record_id)
            record.image.path, record.depth, record.removed_at = None, None, datetime(2026, 1, 2, tzinfo=UTC)
            self._save(record)

    # -- POST /purge ---------------------------------------------------------------------------------------

    @rule(record_id=ids)
    def delete(self, record_id: str) -> None:
        assert self.store.delete(record_id) == int(record_id in self.images)
        self.records.pop(record_id, None)
        self.images.pop(record_id, None)
        self.depths.pop(record_id, None)
        self.leftovers[record_id].clear()
        assert not [p.name for p in self.root.iterdir() if p.name.startswith(record_id)]
        assert not self.store.exists(record_id) and self.store.load(record_id) is None

    # -- writes that do not finish -----------------------------------------------------------------------

    @rule(record_id=ids, suffix=st.sampled_from(SUFFIXES), png=pngs)
    def write_that_fails(self, record_id: str, suffix: str, png: bytes) -> None:
        """The rename fails (a full disk, say): the caller sees the error, the file is as it was, no temp is left."""
        with _failing_rename("." + suffix), pytest.raises(OSError):
            if suffix == "json":
                self.store.save(new_record(record_id, "failed"))
            elif suffix == "png":
                self.store.write_image(record_id, png)
            else:
                self.store.write_depth(record_id, png)

    @rule(record_id=ids, suffix=st.sampled_from(SUFFIXES), token=st.integers(0, 2**32), png=pngs)
    def write_that_is_killed(self, record_id: str, suffix: str, token: int, png: bytes) -> None:
        """The process dies between the temp file and the rename: its temp file stays until the record is purged."""
        name = f"{record_id}.{token:032x}.{suffix}.tmp"
        (self.root / name).write_bytes(png)
        self.leftovers[record_id].add(name)

    # -- reads -------------------------------------------------------------------------------------------

    @rule(record_id=ids)
    def load(self, record_id: str) -> None:
        assert self.store.load(record_id) == self.records.get(record_id)
        assert self.store.exists(record_id) is (record_id in self.records)

    @rule(name=st.sampled_from(NOT_IDS))
    def ask_for_what_is_not_an_id(self, name: str) -> None:
        assert self.store.load(name) is None and not self.store.exists(name)
        for path in (self.store.record_path, self.store.image_path, self.store.depth_path, self.store.delete):
            with pytest.raises(ValueError):
                path(name)

    # -- what holds after every step ---------------------------------------------------------------------

    @invariant()
    def the_root_holds_exactly_what_the_model_expects(self) -> None:
        want = {f"{i}.json" for i in self.records} | {f"{i}.png" for i in self.images}
        want |= {f"{i}{DEPTH_SUFFIX}" for i in self.depths} | {n for names in self.leftovers.values() for n in names}
        assert {p.name for p in self.root.iterdir()} == want
        assert [p.name for p in self.outside.iterdir()] == ["root"]  # nothing beside the root

    @invariant()
    def a_depth_map_has_its_image(self) -> None:
        for record_id in IDS:
            if self.store.depth_path(record_id).is_file():
                assert self.store.image_path(record_id).is_file()
                assert self.store.depth_path(record_id).read_bytes() == self.depths[record_id]

    @invariant()
    def only_a_released_record_has_an_image(self) -> None:
        for record_id in IDS:
            image = self.store.image_path(record_id)
            loaded = self.store.load(record_id)
            assert loaded == self.records.get(record_id)
            if image.is_file():
                assert loaded is not None and loaded.outcome in RELEASED and loaded.image.path == image.name
                assert image.read_bytes() == self.images[record_id]
            elif loaded is not None and loaded.image is not None:
                assert loaded.image.path is None and loaded.depth is None

    @invariant()
    def paging_counts_every_record(self) -> None:
        page, total = self.store.page(limit=len(IDS) + 1)
        assert total == len(self.records) and {r.id for r in page} == set(self.records)
        released = self.store.page(outcome="passed")[1] + self.store.page(outcome="review")[1]
        assert released >= len(self.images)


class _failing_rename:
    """``os.replace`` raising for the store's writes to a path with *suffix*, as a full or read-only disk would."""

    def __init__(self, suffix: str) -> None:
        self.suffix = suffix
        self.patch = mock.patch.object(store_module.os, "replace", self._replace)
        self.real = os.replace

    def _replace(self, src, dst, **kw) -> None:
        if str(dst).endswith(self.suffix):
            raise OSError(28, "No space left on device")
        self.real(src, dst, **kw)

    def __enter__(self) -> None:
        self.patch.start()

    def __exit__(self, *exc) -> None:
        self.patch.stop()


def test_record_store_model() -> None:
    run_state_machine_as_test(Store, settings=settings(stateful_step_count=30))
