"""The published surface stays on loopback, and the agent-pack rule is not an always-on remote follow."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_compose_publishes_only_on_loopback() -> None:
    text = (ROOT / "compose.yaml").read_text()
    assert "127.0.0.1:8106:8106" in text
    assert "127.0.0.1:3000:3097" in text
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


def test_the_demo_writes_model_standins_with_safe_join() -> None:
    text = (ROOT / "demo/run.py").read_text()
    assert "safe_join(models / kind, name)" in text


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


def test_the_agent_pack_rule_is_not_an_always_applied_remote_follow() -> None:
    text = (ROOT / ".cursor/rules/agent-coding-packs.mdc").read_text()
    assert "alwaysApply: false" in text
    assert "alwaysApply: true" not in text
    assert "https://" in text
    assert "unless the user asked" in text
    assert "sed " not in text
