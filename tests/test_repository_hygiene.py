"""Guards against committing secrets, third-party models or AWS-dependent CI."""
import re
import subprocess

import pytest
import yaml

from conftest import REPO_ROOT

SECRET_PATTERNS = {
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "MongoDB URL with real credentials": re.compile(r"mongodb(\+srv)?://[^<\s:/]+:[^<\s@]+@"),
    "hardcoded password/token": re.compile(
        r"(PASSWORD|TOKEN|SECRET)[\"']?\]?\s*[=:]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']", re.IGNORECASE
    ),
    "private key": re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
}
TEXT_SUFFIXES = {".py", ".yml", ".yaml", ".toml", ".txt", ".md", ".cfg", ".ini", ".html", ".example", ""}


def _tracked_files():
    result = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    return [REPO_ROOT / line for line in result.stdout.splitlines()]


def test_no_secrets_in_tracked_files():
    findings = []
    for path in _tracked_files():
        if path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append(f"{path.relative_to(REPO_ROOT)}: {label}")
    assert findings == []


def test_env_file_is_not_tracked():
    assert not any(p.name == ".env" for p in _tracked_files())


def test_no_pretrained_model_files_are_committed():
    assert not [p for p in _tracked_files() if p.suffix in {".pkl", ".joblib"}]


def _workflow(name):
    with open(REPO_ROOT / ".github" / "workflows" / name) as f:
        return yaml.safe_load(f)


def test_ci_workflow_needs_no_aws_secrets():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "secrets." not in text
    assert "aws-actions/" not in text
    assert "AWS_ACCESS_KEY_ID" not in text
    assert "self-hosted" not in text


def test_aws_deploy_workflow_is_manual_only():
    workflow = _workflow("deploy-aws.yml")
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 parses `on` as True
    assert set(triggers) == {"workflow_dispatch"}
