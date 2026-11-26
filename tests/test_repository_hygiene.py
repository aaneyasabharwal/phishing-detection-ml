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


def test_ci_runs_real_checks_not_placeholders():
    workflow = _workflow("ci.yml")
    steps = [s for job in workflow["jobs"].values() for s in job["steps"]]
    commands = " ".join(s.get("run", "") for s in steps)
    for required in ("ruff check", "pytest -m unit", "pytest -m integration",
                     'pytest -m "api or dashboard"', "pip wheel", "docker build", "curl"):
        assert required in commands, required
    for step in steps:  # no step that only prints a message
        run = step.get("run", "").strip()
        assert not (run.startswith("echo") and "\n" not in run), step
    assert all(job["runs-on"] == "ubuntu-latest" for job in workflow["jobs"].values())


def test_dockerfile_is_reproducible_and_safe():
    text = (REPO_ROOT / "Dockerfile").read_text()
    assert "FROM python:3.11-slim-bookworm" in text
    assert "pip install -r requirements.txt" in text
    assert "USER appuser" in text and "HEALTHCHECK" in text
    assert "EXPOSE 8000" in text
    # the non-root user must be able to write where MLflow creates ./mlruns (WORKDIR /app)
    assert "chown -R appuser:appuser /app/data /app/mlruns" in text
    copy_lines = [line for line in text.splitlines() if line.startswith("COPY")]
    assert not any(".env" in line for line in copy_lines), "secrets must not be copied into the image"
    ignored = (REPO_ROOT / ".dockerignore").read_text().split()
    for entry in (".env", ".venv", "model_store", "mlflow.db", ".git"):
        assert entry in ignored, entry


def test_ports_are_consistent_across_app_docker_and_compose():
    import app

    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    assert "8000:8000" in compose["services"]["api"]["ports"]
    assert "API_PORT=8000" in (REPO_ROOT / "Dockerfile").read_text()
    assert '"API_PORT", "8000"' in (REPO_ROOT / "app.py").read_text()
    assert "-p 8080:8000" in (REPO_ROOT / ".github" / "workflows" / "deploy-aws.yml").read_text()
    assert app.app.title


def test_every_test_module_is_assigned_to_a_ci_stage():
    from conftest import _STAGES

    modules = {p.stem for p in (REPO_ROOT / "tests").glob("test_*.py")}
    assigned = set().union(*_STAGES.values())
    assert modules == assigned
