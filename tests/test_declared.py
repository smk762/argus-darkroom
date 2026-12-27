"""The declared settings (cortex ADR-0010): ``.env.example`` is generated from them, ``Settings`` is read from them, and
compose passes each one through under its own name or the name ``.env`` used before."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from argus_cortex.settings import render_env_example

from argus_darkroom import declared
from argus_darkroom.config import ConfigError, Settings, Unguarded
from argus_darkroom.server import create_app

ROOT = Path(__file__).resolve().parents[1]
OWN = "ARGUS_DARKROOM_"
OWN_NAMES = [s.name for s in declared.SETTINGS if s.name.startswith(OWN)]
# Paths inside the container: the image sets them, and a blank from compose would hide the image's value.
SET_BY_THE_IMAGE = {OWN + name for name in ("MODELS_ROOT", "WORKFLOW", "OUTPUT_ROOT")}
# Deliberately left to the mounted suite file (see compose.yaml).
SUITE_FILE_ONLY = {"ARGUS_CURATOR_URL", "ARGUS_CURATOR_API_TOKEN"}


@pytest.fixture(autouse=True)
def nothing_set(monkeypatch) -> None:
    for name in OWN_NAMES:
        monkeypatch.delenv(name, raising=False)


def _suite_file(monkeypatch, tmp_path: Path, text: str) -> None:
    suite = tmp_path / "suite.env"
    suite.write_text(text)
    suite.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(suite))


def _expand(value: str, env: dict[str, str]) -> str:
    """Compose's ``${VAR:-default}``, nested: the innermost first, as none of the defaults here holds a brace."""
    pattern = re.compile(r"\$\{(\w+):-([^${}]*)\}")
    while match := pattern.search(value):
        # An outer variable's default is already expanded when it is reached, so this gives compose's result.
        value = value[: match.start()] + (env.get(match[1]) or match[2]) + value[match.end() :]
    assert "${" not in value
    return value


def _container_env(env: dict[str, str]) -> dict[str, str]:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    return {name: _expand(str(value), env) for name, value in service["environment"].items()}


def test_the_committed_env_example_is_the_generated_one() -> None:
    command = "python -m argus_cortex.settings --env-example argus_darkroom.declared:SETTINGS"
    assert (ROOT / ".env.example").read_text() == render_env_example(declared.SETTINGS, command=command)


def test_every_setting_defined_is_listed() -> None:
    listed = set(declared.SETTINGS)
    assert {v for v in vars(declared).values() if isinstance(v, declared.Setting)} <= listed


def test_the_declared_defaults_are_the_settings_defaults(monkeypatch) -> None:
    monkeypatch.setenv(OWN + "SINGGUARD_URL", "http://guard:9150")
    assert Settings.from_env() == Settings(singguard_url="http://guard:9150")


def test_the_suite_file_supplies_a_setting_and_the_environment_wins(monkeypatch, tmp_path) -> None:
    _suite_file(
        monkeypatch,
        tmp_path,
        f"{OWN}SINGGUARD_URL=http://guard:9150\n{OWN}THINKING=slow\n{OWN}MINOR_EXPOSED=overlap\n",
    )
    assert (Settings.from_env().thinking, Settings.from_env().minor_exposed) == ("slow", "overlap")
    monkeypatch.setenv(OWN + "MINOR_EXPOSED", "frame")
    assert Settings.from_env().minor_exposed == "frame"


@pytest.mark.parametrize("name", ["MINOR_EXPOSED", "POLICY", "THINKING", "ALLOW_NSFW", "READ_ONLY", "DEVMODE"])
def test_a_mistyped_value_in_the_suite_file_stops_the_start(monkeypatch, tmp_path, name) -> None:
    """Fails closed there as in the environment, with a guard configured or not."""
    for guard in (f"{OWN}SINGGUARD_URL=http://guard:9150\n", ""):
        _suite_file(monkeypatch, tmp_path, f"{guard}{OWN}{name}=made-up\n")
        with pytest.raises(ConfigError):
            Settings.for_server()


# --- compose --------------------------------------------------------------------------------------------


def test_compose_passes_every_declared_setting_the_process_reads() -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    assert service["env_file"] == [".env"]
    passed = set(service.get("environment", {}))
    unpassed = {s.name for s in declared.SETTINGS} - passed
    compose_only = {declared.COMPOSE_MODELS_ROOT, declared.COMPOSE_PUBLIC_URL, declared.COMPOSE_SAFELIGHT_CONTEXT}
    suite_urls = {s.name for s in declared.SUITE_URLS}
    assert unpassed == SET_BY_THE_IMAGE | SUITE_FILE_ONLY | suite_urls | set(OWN_NAMES) | {s.name for s in compose_only}


def test_compose_env_file_value_cannot_be_overridden_by_a_shell_export() -> None:
    """Compose gives an explicit ``environment`` entry precedence over ``env_file``.

    Keep a real .env value authoritative for the security settings even when a developer's
    shell happens to export the same ARGUS_DARKROOM_* name.
    """
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    # Exercise every ARGUS_DARKROOM_* setting rather than only one URL and two policy
    # settings: the old interpolation block had to be removed as a whole.
    dotenv = {name: f"from-dotenv-{name}" for name in OWN_NAMES}
    shell = {name: f"from-shell-{name}" for name in dotenv}
    explicit = service.get("environment", {})
    assert service["env_file"] == [".env"]
    for name, dotenv_value in dotenv.items():
        # This is the precedence rule relevant to the regression: interpolation uses the
        # shell, while env_file supplies the value only when compose has no explicit entry.
        actual = _expand(str(explicit[name]), shell) if name in explicit else dotenv_value
        assert actual == dotenv_value
        assert actual != shell[name]


def test_compose_does_not_interpolate_declared_darkroom_settings() -> None:
    """Shell exports must not override declared values loaded from the explicit .env file."""
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    explicit = service.get("environment", {})
    assert service["env_file"] == [".env"]
    # Any declared name in the interpolation block would take precedence over env_file.
    assert not (set(OWN_NAMES) & set(explicit))


@pytest.mark.parametrize("name", sorted(set(OWN_NAMES) - SET_BY_THE_IMAGE - {OWN + "POLICY"}))
def test_compose_reads_the_declared_name_then_the_name_env_used_before(name) -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    assert name not in service["environment"]


@pytest.mark.parametrize("setting", declared.SUITE_URLS, ids=lambda s: s.name)
def test_compose_falls_back_to_the_suite_wide_url_last(setting) -> None:
    service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["darkroom"]
    assert setting.name not in service["environment"]


def test_an_old_env_file_keeps_its_guards_through_compose(monkeypatch) -> None:
    old = {"SINGGUARD_URL": "http://guard:9150", "NUDENET_URL": "http://nudenet:8130", "READ_ONLY": "1"}
    monkeypatch.setenv(OWN + "SINGGUARD_URL", old["SINGGUARD_URL"])
    monkeypatch.setenv(OWN + "NUDENET_URL", old["NUDENET_URL"])
    monkeypatch.setenv(OWN + "READ_ONLY", old["READ_ONLY"])
    settings = Settings.from_env()
    assert (settings.singguard_url, settings.nudenet_url) == (old["SINGGUARD_URL"], old["NUDENET_URL"])
    assert settings.read_only and not settings.allow_nsfw and not settings.devmode


def test_a_copied_env_example_starts_closed(monkeypatch, tmp_path) -> None:
    """Every line of it is a comment: with no SingGuard URL set, compose's own defaults build no engine."""
    assert all(not line or line.startswith("#") for line in (ROOT / ".env.example").read_text().splitlines())
    for name, value in _container_env({}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(OWN + "OUTPUT_ROOT", str(tmp_path))
    assert isinstance(Settings.for_server(), Unguarded)
    assert create_app().state.engine is None
