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


def test_uv_waits_a_week_before_taking_a_new_release() -> None:
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]
    assert uv["exclude-newer"] == "7 days"
    # Only the suite's own packages, released in step with this one, skip the wait.
    assert uv["exclude-newer-package"] == {"argus-cortex": False, "argus-curator": False}
    # The lock was resolved under the same rule.
    options = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["options"]
    assert options["exclude-newer-span"] == "P7D"
