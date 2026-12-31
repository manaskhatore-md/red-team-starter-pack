"""The linter, secret-scan, and Python-floor setup: checks that do not need GitHub or ruff to run."""

import re
import tomllib
from pathlib import Path

import yaml

from redteam.runtime import MIN_PYTHON

ROOT = Path(__file__).resolve().parents[1]
_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _lint_workflow():
    return yaml.safe_load((ROOT / ".github" / "workflows" / "lint.yml").read_text(encoding="utf-8"))


def _pre_commit_rev(repo_suffix: str) -> str:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    revs = [repo["rev"] for repo in config["repos"] if repo["repo"].endswith(repo_suffix)]
    assert len(revs) == 1, f".pre-commit-config.yaml should have one {repo_suffix} entry"
    return revs[0].removeprefix("v")


def _pinned_in_requirements():
    text = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    pins = re.findall(r"^ruff==([^\s#]+)\s*(?:#.*)?$", text, flags=re.MULTILINE)
    assert len(pins) == 1, "requirements-dev.txt should pin ruff exactly once, as ruff==X.Y.Z"
    return pins[0]


def _lint_job_version():
    workflow = _lint_workflow()
    ruff_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("astral-sh/ruff-action@")
    ]
    assert len(ruff_steps) == 1, "lint.yml should run astral-sh/ruff-action once"
    version = (ruff_steps[0].get("with") or {}).get("version")
    assert version, "lint.yml astral-sh/ruff-action step must set with.version"
    return str(version)


def test_the_hook_and_the_lint_job_run_the_ruff_version_that_requirements_pin():
    # Ruff adds rules and changes findings between versions. If one of these is bumped
    # alone, a commit can pass the hook on your machine and then fail the Lint job on
    # the pull request, or the other way round.
    pinned = _pinned_in_requirements()
    assert _pre_commit_rev("/ruff-pre-commit") == pinned, "bump the ruff-pre-commit rev in .pre-commit-config.yaml to match"
    assert _lint_job_version() == pinned, "bump version: in .github/workflows/lint.yml to match"


def test_gitleaks_ci_job_matches_pre_commit_and_scans_full_history_safely():
    workflow = _lint_workflow()
    assert workflow.get("permissions") == {"contents": "read"}
    assert "gitleaks" in workflow["jobs"], "lint.yml should run gitleaks in CI"
    steps = workflow["jobs"]["gitleaks"]["steps"]

    checkout = next((s for s in steps if s.get("uses", "").startswith("actions/checkout@")), None)
    assert checkout is not None, "gitleaks job must check out the repository"
    assert (checkout.get("with") or {}).get("fetch-depth") == 0, "gitleaks job must set fetch-depth: 0 to scan git history"

    run_steps = [s for s in steps if "gitleaks" in s.get("run", "")]
    assert len(run_steps) == 1, "gitleaks job should have one step that runs gitleaks"
    step = run_steps[0]
    env = step.get("env") or {}
    ci_version = str(env.get("GITLEAKS_VERSION", ""))
    assert ci_version == _pre_commit_rev("/gitleaks"), (
        "bump GITLEAKS_VERSION in .github/workflows/lint.yml to match .pre-commit-config.yaml"
    )
    assert _SHA256.fullmatch(str(env.get("GITLEAKS_SHA256", ""))), "gitleaks job must pin a 64-hex SHA256 checksum"
    script = step["run"]
    assert "sha256sum -c" in script, "gitleaks job must verify the downloaded archive checksum"
    assert "--redact" in script, "gitleaks CI command must pass --redact so secrets are not printed in public logs"
    assert "--log-opts=" in script, "gitleaks CI command must pass --log-opts so PRs and main do not scan --all remote refs"
    assert "PR_BASE_SHA" in env and "PR_HEAD_SHA" in env, "gitleaks job must pass PR base/head SHAs via env"
    assert "HEAD" in script and "pull_request" in script, "gitleaks job should scope PR runs to base..head and main runs to HEAD"
    assert step.get("shell") == "bash", (
        "gitleaks step pipes into sha256sum and must set shell: bash (-e and pipefail)"
    )


def test_lint_workflow_pins_actions_to_full_commit_shas():
    workflow = _lint_workflow()
    uses = [
        step["uses"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "uses" in step
    ]
    assert uses, "expected lint.yml to reference GitHub Actions"
    for ref in uses:
        action, sep, rev = ref.partition("@")
        assert sep and _COMMIT_SHA.fullmatch(rev), f"{action} in lint.yml should be pinned to a 40-char commit SHA, got {ref!r}"


def test_python_floor_matches_across_pyproject_ruff_and_runtime():
    data = _pyproject()
    requires_python = data["project"].get("requires-python")
    expected_floor = f">={MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
    assert requires_python == expected_floor, f"pyproject.toml requires-python should be {expected_floor!r}"

    target_version = data["tool"]["ruff"].get("target-version")
    expected_target = f"py{MIN_PYTHON[0]}{MIN_PYTHON[1]}"
    assert target_version == expected_target, f"[tool.ruff] target-version should be {expected_target!r}"

    tests_workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))
    matrix_versions = tests_workflow["jobs"]["tests"]["strategy"]["matrix"]["python-version"]
    parsed_versions = [tuple(int(part) for part in str(v).split(".")[:2]) for v in matrix_versions]
    assert min(parsed_versions) == MIN_PYTHON, (
        f"oldest python-version in .github/workflows/tests.yml ({min(parsed_versions)}) should match MIN_PYTHON ({MIN_PYTHON})"
    )

    selected = set(data["tool"]["ruff"]["lint"].get("select", []))
    required_rules = {
        "F", "B", "ASYNC", "PLE", "PIE", "ISC001",
        "S112", "S113", "S301", "S307", "S324", "S501", "S506",
        "RUF006", "T10", "PGH004",
    }
    assert required_rules <= selected, f"missing expected Ruff rules: {sorted(required_rules - selected)}"
