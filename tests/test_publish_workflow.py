"""Pin the shape of the PyPI publish workflow.

The workflow is read as text (no YAML dependency). Each assertion guards one
property of plan 2026-12-07-qontinui-multistate-and-ui-bridge-mcp-publish-to-pypi-from-ci
Phase 1: tag-only trigger, a single token-holding job in environment `pypi`,
commit-pinned actions in that job, no stored credential, and a build that
refuses a tag which does not name the landed pyproject version.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PUBLISH = WORKFLOWS / "publish-pypi.yml"
CI = WORKFLOWS / "qontinui-ci.yml"

PUBLISH_PIN = "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
_JOB_HEADER = re.compile(r"^  [A-Za-z_][A-Za-z0-9_-]*:\s*$", re.MULTILINE)


def _text() -> str:
    return PUBLISH.read_text(encoding="utf-8")


def _job(name: str) -> str:
    """Return one job's block; fail when the job is absent."""
    text = _text()
    marker = "\njobs:\n"
    assert marker in text, "publish-pypi.yml has no top-level jobs: block"
    body = text.split(marker, 1)[1]
    headers = list(_JOB_HEADER.finditer(body))
    for index, header in enumerate(headers):
        if header.group(0).strip() == f"{name}:":
            end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
            return body[header.start() : end]
    raise AssertionError(f"publish-pypi.yml has no job named {name!r}")


def _uses(block: str) -> list[str]:
    return re.findall(r"uses:\s*(\S+)", block)


def test_runs_only_for_a_release_tag() -> None:
    text = _text()
    assert "on:\n  push:\n    tags:\n      - 'ui-bridge-mcp-v*'\n" in text
    for word in ("workflow_dispatch", "pull_request", "branches:", "schedule"):
        assert word not in text, f"publish-pypi.yml must not mention {word!r}"


def test_only_the_publish_job_can_mint_a_token() -> None:
    text = _text()
    publish = _job("publish")
    assert text.count("id-token: write") == 1
    assert "id-token: write" in publish
    assert "    environment: pypi\n" in publish
    assert "id-token" not in _job("build")


def test_every_action_in_the_publish_job_is_pinned_to_a_commit() -> None:
    refs = _uses(_job("publish"))
    assert refs, "the publish job uses no action"
    for ref in refs:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), f"{ref} is not pinned"
    text = _text()
    assert PUBLISH_PIN in text
    assert "attestations: true" in text


def test_no_stored_credential() -> None:
    text = _text()
    assert "password" not in text
    assert "secrets." not in text


def test_publish_waits_for_ci_and_a_landed_matching_version() -> None:
    assert "uses: ./.github/workflows/qontinui-ci.yml" in _job("verify-ci")
    build = _job("build")
    assert "needs: verify-ci" in build
    assert '"ui-bridge-mcp-v${version}"' in build
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/master' in build
    assert "twine check --strict" in build
    assert "needs: build" in _job("publish")
    ci = CI.read_text(encoding="utf-8")
    assert re.search(r"(?m)^  workflow_call:\s*$", ci), "qontinui-ci.yml is not callable"
