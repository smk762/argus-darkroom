"""Compose mounts the suite settings directory, not a single suite.env file."""

from __future__ import annotations

from pathlib import Path

import yaml

from argus_darkroom import declared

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


def _environment_names(service: dict) -> set[str]:
    """The variables *service* sets, from either form compose takes: a mapping, or a list of ``NAME[=value]``."""
    env = service["environment"]
    assert isinstance(env, dict | list)
    return set(env) if isinstance(env, dict) else {str(entry).partition("=")[0].strip() for entry in env}


def test_environment_names_are_read_from_both_forms_compose_takes() -> None:
    for env in ({"TOKEN": "x", "OTHER": None}, ["TOKEN=x", "OTHER"]):
        assert _environment_names({"environment": env}) == {"TOKEN", "OTHER"}


def test_compose_puts_no_declared_secret_in_the_environment() -> None:
    """`docker inspect` shows a container's environment. A secret reaches darkroom in the mounted suite file."""
    secrets = {s.name for s in declared.SETTINGS if s.secret}
    assert secrets >= {"ARGUS_CURATOR_API_TOKEN", "ARGUS_GPU_BROKER_TOKEN"}
    services = {p.name: yaml.safe_load(p.read_text())["services"] for p in ROOT.glob("compose*.yaml")}
    assert "compose.yaml" in services
    assert not secrets & _environment_names(services["compose.yaml"]["darkroom"])
    for name, by_service in services.items():
        for service in by_service.values():
            assert "env_file" not in service, name  # a whole file of variables, secrets included
            if "environment" in service:
                assert not secrets & _environment_names(service), name
