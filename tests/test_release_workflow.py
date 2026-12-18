"""The release workflow: which tag moves ``latest``, which jobs may publish to PyPI, and what the image is built from.

The ``release-tag`` step's script is run here as GitHub would run it, with a ``git`` that answers ``ls-remote`` from a
list of tags.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "release.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text())["jobs"]
TAGS = ("v1.2.4", "v1.2.5", "v2.0.0", "v2.1.0rc1", "v2.1.0-rc.2", "v1.3.0b2")

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the workflow's scripts are bash")


def release_tag(tmp_path: Path, event: str, pushed: str = "", tags: tuple[str, ...] = TAGS) -> dict[str, str]:
    """The ``release-tag`` step's outputs for *event*, with *tags* on the remote (annotated, as the repo's are)."""
    refs = "".join(f"{i:040x}\trefs/tags/{tag}\n{i:039x}c\trefs/tags/{tag}^{{}}\n" for i, tag in enumerate(tags))
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "refs").write_text(refs)
    git = tmp_path / "bin" / "git"
    git.parent.mkdir()
    git.write_text(f'#!/bin/sh\n[ "$1" = ls-remote ] || exit 64\ncat "{tmp_path / "refs"}"\n')
    git.chmod(0o755)
    out = tmp_path / "output"
    out.write_text("")
    script = next(step["run"] for step in JOBS["release-tag"]["steps"] if step.get("id") == "tag")
    env = {
        "PATH": f"{git.parent}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_EVENT_NAME": event,
        "GITHUB_REF_NAME": pushed,
        "GITHUB_SHA": "pushed-sha",
        "GITHUB_OUTPUT": str(out),
        "CORTEX_VERSION": "9.9.9",
    }
    subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], env=env, check=True, capture_output=True)
    return dict(line.split("=", 1) for line in out.read_text().splitlines())


def test_pushing_the_newest_final_release_moves_latest(tmp_path: Path) -> None:
    assert release_tag(tmp_path, "push", "v2.0.0") == {"tag": "v2.0.0", "sha": "pushed-sha", "latest": "true"}


@pytest.mark.parametrize("pushed", ["v2.1.0rc1", "v2.1.0-rc.2", "v1.3.0b2", "v1.2.5"])
def test_a_pre_release_or_a_backport_is_published_but_does_not_move_latest(tmp_path: Path, pushed: str) -> None:
    assert release_tag(tmp_path, "push", pushed) == {"tag": pushed, "sha": "pushed-sha", "latest": "false"}


def test_a_cortex_dispatch_rebuilds_the_newest_final_release_as_latest(tmp_path: Path) -> None:
    out = release_tag(tmp_path, "repository_dispatch")
    assert out == {"tag": "v2.0.0", "sha": f"{2:039x}c", "latest": "true"}  # the peeled commit, not the tag object
    assert release_tag(tmp_path / "none", "repository_dispatch", tags=("v0.1.0rc1",)) == {}


def test_the_image_is_tagged_latest_only_when_release_tag_says_so() -> None:
    assert JOBS["release-tag"]["outputs"]["latest"] == "${{ steps.tag.outputs.latest }}"
    meta = next(step for step in JOBS["publish-image"]["steps"] if step.get("id") == "meta")
    latest = [line for line in meta["with"]["tags"].splitlines() if "value=latest" in line]
    assert latest == ["type=raw,value=latest,enable=${{ needs.release-tag.outputs.latest == 'true' }}"]


def jobs_that_can_mint_oidc(jobs: dict) -> set[str]:
    """Job names whose permissions grant ``id-token``. A non-mapping, including ``write-all``, is a failure:
    ``"id-token" in "write-all"`` is false, so a substring check would miss a job that can mint a token."""
    may = set()
    for name, job in jobs.items():
        permissions = job.get("permissions", {})
        if not isinstance(permissions, dict):
            raise AssertionError(f"{name} permissions must be a mapping, not {permissions!r}")
        if "id-token" in permissions:
            may.add(name)
    return may


def test_only_the_pypi_jobs_can_mint_an_oidc_token() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow["permissions"] == {"contents": "read"}
    may = jobs_that_can_mint_oidc(JOBS)
    assert may == {"publish-testpypi", "publish-pypi"}
    for name in may:
        assert JOBS[name]["permissions"] == {"id-token": "write"}


def test_write_all_is_not_a_way_around_the_oidc_guard() -> None:
    with pytest.raises(AssertionError, match="mapping"):
        jobs_that_can_mint_oidc({"loose": {"permissions": "write-all"}})


def test_the_image_is_built_from_the_commit_its_revision_label_names() -> None:
    steps = JOBS["publish-image"]["steps"]
    checkout = next(step for step in steps if step["uses"].startswith("actions/checkout@"))
    meta = next(step for step in steps if step.get("id") == "meta")
    assert checkout["with"]["ref"] == "${{ needs.release-tag.outputs.sha }}"
    assert meta["with"]["labels"] == "org.opencontainers.image.revision=${{ needs.release-tag.outputs.sha }}"
