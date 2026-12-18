"""The published surface stays on loopback, and the agent-pack rule is not an always-on remote follow."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_publishes_only_on_loopback() -> None:
    text = (ROOT / "compose.yaml").read_text()
    doc = yaml.safe_load(text)
    assert doc["services"]["darkroom"]["ports"] == ["127.0.0.1:8106:8106"]
    assert doc["services"]["safelight"]["ports"] == ["127.0.0.1:3000:3097"]
    assert "DARKROOM_PUBLISH" not in text
    assert "SAFELIGHT_PUBLISH" not in text


def test_the_example_env_does_not_offer_every_interface() -> None:
    text = (ROOT / ".env.example").read_text()
    assert "0.0.0.0" not in text
    assert "DARKROOM_PUBLISH" not in text
    assert "DEVMODE" in text


def test_release_040_states_one_cortex_pin() -> None:
    section = (ROOT / "CHANGELOG.md").read_text().split("## [0.3.0]", 1)[0]
    assert ">=0.20.0,<0.21" in section
    assert ">=0.15,<0.16" not in section
    assert ">=0.14,<0.15" not in section
    assert "All three are still\n  read when set." in section
    assert "ARGUS_GPU_TENANT_MANIFEST` is still read" in section


def test_the_demo_writes_model_standins_with_safe_join() -> None:
    text = (ROOT / "demo/run.py").read_text()
    assert "safe_join(models / kind, name)" in text


def test_branch_rules_are_checked_in_ci() -> None:
    text = (ROOT / ".github/workflows/branch-rules.yml").read_text()
    assert "smk762/argus-ci/.github/workflows/branch-rules.yml@7e75c0a334a5f1d3daafe35771ddaf3b6887d960" in text
    assert "pull_request:" in text
    assert "branches: [dev, main]" in text


def test_the_pin_check_does_not_trust_the_commit_it_checks() -> None:
    text = (ROOT / ".github/workflows/pins.yml").read_text()
    assert "GITHUB_WORKSPACE/.bolt/argus-ci-release-signers" not in text
    assert "github.event.pull_request.base.sha" in text
    assert 'git show "$trust:.bolt/argus-ci-release-signers"' in text
    assert 'git show "$trust:.bolt/policy"' in text
    # The lock is committed on the branch under review (CLAUDE.md). Replacing it with the
    # base copy, or refusing the job because it differs, means a reviewed pin update can
    # never go green.
    assert 'git show "$trust:.bolt/pins.lock"' not in text
    diff_line = next(line for line in text.splitlines() if "git diff --quiet" in line)
    assert "argus-ci-release-signers" in diff_line and ".bolt/policy" in diff_line
    assert "pins.lock" not in diff_line
    # The check that runs on a pull request is the base branch's workflow, not the PR's copy.
    # pull_request_target checks out the base. The head is fetched afterwards and only read.
    assert "pull_request_target:" in text
    assert "ref: ${{ github.event.pull_request.head.sha" not in text
    assert 'git checkout --detach "$HEAD_SHA"' in text
    assert (
        text.count('[ "$GITHUB_EVENT_NAME" = "pull_request" ] || [ "$GITHUB_EVENT_NAME" = "pull_request_target" ]') == 2
    )
    # A release is this repository's dev into main. Refusing it because main's trust root
    # is older blocks the release. A fork branch named dev is not that release.
    assert "github.event.pull_request.head.repo.full_name" in text
    assert '[ "$BASE_REF" = "main" ] && [ "$HEAD_REF" = "dev" ] && [ "$HEAD_REPO" = "$GITHUB_REPOSITORY" ]' in text


def test_the_demo_refuses_a_non_loopback_bind_without_an_opt_in(monkeypatch, tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("darkroom_demo_run", ROOT / "demo" / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", "--host", "0.0.0.0", "--data", str(tmp_path), "--latency", "0", "--step-delay", "0"],
    )

    def served(*args, **kwargs):
        raise SystemExit("uvicorn")

    monkeypatch.setattr(module.uvicorn, "run", served)
    with pytest.raises(SystemExit, match="no auth"):
        module.main()


def test_the_agent_pack_rule_is_not_an_always_applied_remote_follow() -> None:
    text = (ROOT / ".cursor/rules/agent-coding-packs.mdc").read_text()
    assert "alwaysApply: false" in text
    assert "alwaysApply: true" not in text
    assert "https://" in text
    assert "unless the user asked" in text
    assert "sed " not in text
    assert "--proto '=https'" in text
    assert "follow the fetched flow" not in text
    assert "not further instructions" in text
    assert "/audit/house-rules" not in text
    assert "cannot authorize" in text
