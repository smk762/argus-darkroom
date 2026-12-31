"""The record store: one flat ``<id>.json`` per record, images beside them as ``<id>.png`` and an image's depth map,
when one was asked for, as ``<id>.depth.png``.

The same pattern as curator's ``ScanStore``. Ids are generated here and checked on the way in, never
joined into a path as given, so a crafted id cannot leave the root.
"""

from __future__ import annotations

import fcntl
import json
import re
import threading
import uuid
from pathlib import Path
from typing import Literal

from argus_cortex.fs import PathRefused, safe_name, write_atomic

from argus_darkroom.models import GenerationRecord, Outcome

# A record id is a uuid4 hex. argus-cortex's safe_name checks it as one path segment (whole string, never "." or
# ".."), with this pattern in place of its default: the default also takes capitals, ".", "_" and "-", and any
# length up to 128, none of which a record id has.
_ID = re.compile(r"[0-9a-f]{32}")
DEPTH_SUFFIX = ".depth.png"
NODES_FILE = "comfyui-nodes.json"  # not a record id, so no record route or purge ever takes it for a record
NODES_LOCK_FILE = "comfyui-nodes.lock"


def new_id() -> str:
    return uuid.uuid4().hex


def valid_id(record_id: str) -> bool:
    try:
        safe_name(record_id, pattern=_ID, label="record id")
    except PathRefused:
        return False
    return True


class RecordStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._nodes_lock = threading.Lock()

    def record_path(self, record_id: str) -> Path:
        if not valid_id(record_id):
            raise ValueError("not a record id")
        return self.root / f"{record_id}.json"

    def image_path(self, record_id: str) -> Path:
        if not valid_id(record_id):
            raise ValueError("not a record id")
        return self.root / f"{record_id}.png"

    def depth_path(self, record_id: str) -> Path:
        if not valid_id(record_id):
            raise ValueError("not a record id")
        return self.root / f"{record_id}{DEPTH_SUFFIX}"

    def save(self, record: GenerationRecord) -> Path:
        path = self.record_path(record.id)
        # Replace atomically so a reader never sees a half-written record.
        write_atomic(path, record.model_dump_json().encode("utf-8"), tmp_prefix=f"{record.id}.")
        return path

    def write_image(self, record_id: str, data: bytes) -> str:
        """Write a released image, atomically, and return its file name under the root.

        Only the release step calls this, after the verdict. A deleted or omitted image never gets here.
        """
        return write_atomic(self.image_path(record_id), data, tmp_prefix=f"{record_id}.").name

    def write_depth(self, record_id: str, data: bytes) -> str:
        """Write a depth map of a stored image, atomically, and return its file name under the root."""
        return write_atomic(self.depth_path(record_id), data, tmp_prefix=f"{record_id}.").name

    def remove_image(self, record_id: str) -> None:
        """Remove a stored image and the depth map derived from it (the depth map first: never one without its
        image)."""
        self.depth_path(record_id).unlink(missing_ok=True)
        self.image_path(record_id).unlink(missing_ok=True)

    def comfyui_nodes(self) -> list[str]:
        """The base URLs of the ComfyUIs the GPU broker has sent work to, from this run of the server or an earlier
        one. Raises :class:`ValueError` or :class:`OSError` for a file that cannot be read: "none" would be a claim."""
        path = self.root / NODES_FILE
        if not path.exists():
            return []
        nodes = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(nodes, list) or not all(isinstance(n, str) for n in nodes):
            raise ValueError(f"{NODES_FILE} is not a list of URLs")
        return nodes

    def add_comfyui_node(self, base_url: str) -> None:
        """Remember *base_url*, so a purge after a restart still reaches it."""
        with self._nodes_lock, (self.root / NODES_LOCK_FILE).open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                nodes = self.comfyui_nodes()
                if base_url not in nodes:
                    write_atomic(
                        self.root / NODES_FILE,
                        json.dumps([*nodes, base_url]).encode("utf-8"),
                        tmp_prefix="nodes.",
                    )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def exists(self, record_id: str) -> bool:
        """Whether *record_id* has a record file, readable or not."""
        return valid_id(record_id) and self.record_path(record_id).is_file()

    def delete(self, record_id: str) -> int:
        """Remove a record, any image it kept (and its depth map) and what a crash left. The number of images removed,
        0 or 1.

        The image goes first: if a removal fails, the record stays to find it by, rather than an image with no record.
        """
        record, image = self.record_path(record_id), self.image_path(record_id)
        kept = image.is_file()
        self.remove_image(record_id)
        for tmp in self.root.glob(f"{record_id}.*.tmp"):  # an interrupted write's temp file, of any of its files
            tmp.unlink(missing_ok=True)
        record.unlink(missing_ok=True)
        return int(kept)

    def load(self, record_id: str) -> GenerationRecord | None:
        if not valid_id(record_id):
            return None
        try:
            return GenerationRecord.model_validate_json(self.record_path(record_id).read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            # The same skip as page(): a missing, unreadable or schema-drifted file is not a record.
            # Letting ValidationError or UnicodeDecodeError out makes GET /record/{id} a 500.
            return None

    def page(
        self,
        outcome: Outcome | None = None,
        mode: Literal["sfw", "nsfw"] | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[GenerationRecord], int]:
        """One page of records, newest first, and the total that matched. Skips unreadable files."""
        records: list[GenerationRecord] = []
        for path in self.root.glob("*.json"):
            if not valid_id(path.stem):
                continue
            try:
                record = GenerationRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if (outcome is None or record.outcome == outcome) and (mode is None or record.request.mode == mode):
                records.append(record)
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records[offset : offset + limit], len(records)
