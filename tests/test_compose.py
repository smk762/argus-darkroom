"""Compose mounts the suite settings directory, not a single suite.env file."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _service(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text())["services"]["darkroom"]


def _mount_target(volume: object) -> str:
    if isinstance(volume, dict):
        return str(volume.get("target", ""))
    parts = str(volume).split(":")
    return parts[1] if len(parts) > 1 else parts[0]


def test_compose_mounts_the_suite_directory_read_only_with_its_group() -> None:
    from argus_cortex.settings import SUITE_GID

    service = _service("compose.yaml")
    assert "/etc/argus:/etc/argus:ro" in service["volumes"]
    assert not any(_mount_target(v) == "/etc/argus/suite.env" for v in service["volumes"])
    assert service["group_add"] == [str(SUITE_GID)]


def test_compose_suite_overlay_repeats_only_the_mount() -> None:
    service = _service("compose.suite.yaml")
    assert service["volumes"] == ["/etc/argus:/etc/argus:ro"]
    assert "group_add" not in service


def test_compose_does_not_inject_curator_token_in_environment() -> None:
    service = _service("compose.yaml")
    env = service.get("environment", {})
    assert "ARGUS_CURATOR_API_TOKEN" not in env
