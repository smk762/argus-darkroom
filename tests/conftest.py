from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import settings as _hyp

sys.path.insert(0, str(Path(__file__).parent))

from fake_comfyui import FakeComfyUI  # noqa: E402
from fakes import FakeNudeNet, FakeOllama, FakeSingGuard  # noqa: E402
from rig import Rig  # noqa: E402

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a green
# one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts (thousands of
# examples per test) when the outcome table, a parser or the record store changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))


@pytest.fixture(autouse=True)
def no_gpu_broker(monkeypatch) -> None:
    """A host's ARGUS_GPU_* must not reach the tests: an engine built without a coordinator gates nothing."""
    for name in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_URL", "ARGUS_GPU_TENANT_MANIFEST", "ARGUS_GPU_TENANT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_suite_settings(monkeypatch) -> None:
    """A developer's suite file and suite-wide peer URLs must not reach the tests: a test names every URL it uses."""
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")
    for peer in ("SINGGUARD", "NUDENET", "COMFYUI", "OLLAMA", "CURATOR", "PUPPET"):
        monkeypatch.delenv(f"ARGUS_{peer}_URL", raising=False)
    for name in ("ARGUS_CURATOR_API_TOKEN", "ARGUS_PLAIN_HTTP_KEY_HOSTS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def singguard() -> Iterator[FakeSingGuard]:
    with FakeSingGuard() as fake:
        yield fake


@pytest.fixture
def comfyui() -> Iterator[FakeComfyUI]:
    with FakeComfyUI() as fake:
        yield fake


@pytest.fixture
def nudenet() -> Iterator[FakeNudeNet]:
    with FakeNudeNet() as fake:
        yield fake


@pytest.fixture
def rig(tmp_path, singguard, comfyui, nudenet, monkeypatch) -> Rig:
    r = Rig(tmp_path, singguard, comfyui, nudenet)
    monkeypatch.setattr(tempfile, "tempdir", str(r.systmp))
    return r


@pytest.fixture
def ollama() -> Iterator[FakeOllama]:
    with FakeOllama() as fake:
        yield fake
