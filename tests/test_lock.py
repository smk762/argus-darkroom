"""Lockfile dependency invariants."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_lock_has_only_headless_opencv() -> None:
    doc = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    names = {pkg["name"] for pkg in doc["package"]}
    assert "opencv-python-headless" in names
    assert "opencv-python" not in names
