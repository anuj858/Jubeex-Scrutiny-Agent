"""Execute the workflow image step against stub ECR and Docker commands."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/deploy.yml"
DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def run_images(tmp_path):
    step = next(
        item
        for item in yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy"]["steps"]
        if item.get("id") == "images"
    )
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    stub = (
        "#!"
        + sys.executable
        + "\n"
        + """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
state = Path(os.environ["IMAGE_STATE"])
published = json.loads(state.read_text())
with open(os.environ["COMMAND_LOG"], "a") as log:
    log.write(json.dumps([Path(sys.argv[0]).name, *args]) + "\\n")
if Path(sys.argv[0]).name == "aws":
    if os.environ.get("LOOKUP_FAILURE"):
        print("An error occurred (" + os.environ["LOOKUP_FAILURE"] + ")", file=sys.stderr)
        sys.exit(254)
    tag = next(a.split("=", 1)[1] for a in args if a.startswith("imageTag="))
    component = tag.split("-", 1)[0]
    if component not in published:
        print("An error occurred (ImageNotFoundException)", file=sys.stderr)
        sys.exit(254)
    print(os.environ.get("RETURN_DIGEST", "sha256:" + "a" * 64))
elif args[0] == "push":
    if os.environ.get("PUSH_FAILURE"):
        sys.exit(1)
    component = args[1].rsplit(":", 1)[1].split("-", 1)[0]
    published.append(component)
    state.write_text(json.dumps(published))
"""
    )
    for name in ("aws", "docker"):
        executable = binary_dir / name
        executable.write_text(stub)
        executable.chmod(0o755)

    def run(existing=(), **overrides):
        state = tmp_path / "state.json"
        commands = tmp_path / "commands.jsonl"
        output = tmp_path / "outputs.txt"
        state.write_text(json.dumps(list(existing)))
        commands.write_text("")
        output.write_text("")
        env = {
            **os.environ,
            "PATH": str(binary_dir) + os.pathsep + os.environ["PATH"],
            "IMAGE_STATE": str(state),
            "COMMAND_LOG": str(commands),
            "AWS_ACCOUNT_ID": "893338224943",
            "AWS_REGION": "ap-south-1",
            "REPOSITORY": "jubeex-prod-scrutiny-agent",
            "GITHUB_SHA": "151270dcc1df6f5c4b39474f44aa3ff5019f539e",
            "GITHUB_OUTPUT": str(output),
            **overrides,
        }
        result = subprocess.run(
            ["bash", "-c", step["run"]],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return (
            result,
            [json.loads(line) for line in commands.read_text().splitlines()],
            output.read_text(),
        )

    return run


@pytest.mark.parametrize(
    "existing", [(), ("api",), ("api", "worker", "agent"), ("api", "agent")]
)
def test_reruns_reuse_published_images_and_push_only_missing(run_images, existing):
    result, commands, output = run_images(existing)
    assert result.returncode == 0, result.stderr
    pushed = [
        c[2].split(":")[-1].split("-")[0]
        for c in commands
        if c[:2] == ["docker", "push"]
    ]
    assert pushed == [c for c in ("api", "worker", "agent") if c not in existing]
    builds = [c for c in commands if c[:2] == ["docker", "build"]]
    assert [c[3] for c in builds] == [
        {"api": "Dockerfile.api", "worker": "Dockerfile.worker", "agent": "Dockerfile"}[
            c
        ]
        for c in ("api", "worker", "agent")
        if c not in existing
    ]
    assert len(output.splitlines()) == 3
    assert all(line.endswith("@" + DIGEST) for line in output.splitlines())


@pytest.mark.parametrize(
    "failure", ["AccessDeniedException", "RepositoryNotFoundException"]
)
def test_lookup_errors_are_not_treated_as_missing_images(run_images, failure):
    result, commands, output = run_images(LOOKUP_FAILURE=failure)
    assert result.returncode != 0
    assert failure in result.stderr
    assert not any(c[0] == "docker" for c in commands)
    assert not output


def test_push_failure_stops_before_deployment_outputs(run_images):
    result, _, output = run_images(PUSH_FAILURE="true")
    assert result.returncode != 0
    assert not output


def test_invalid_registry_digest_stops_before_deployment_outputs(run_images):
    result, _, output = run_images(("api",), RETURN_DIGEST="None")
    assert result.returncode != 0
    assert "Invalid image digest" in result.stderr
    assert not output
