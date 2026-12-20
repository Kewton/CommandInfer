"""Release workflow checks.

These tests read ``.github/workflows/release.yml`` and the release
documentation without network access. The tag/version check is not
reimplemented here: the test extracts the script embedded in the workflow
between the ``release-tag-check`` markers and runs it against temporary
pyproject and dist files, so the normal and failure paths exercise the code
that actually runs on a release.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import textwrap
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
README = REPO_ROOT / "README.md"
HARNESS = REPO_ROOT / "docs" / "dev" / "team-harness.md"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
PYPROJECT = REPO_ROOT / "pyproject.toml"

PUBLISH_ACTION = "pypa/gh-action-pypi-publish@release/v1"


# --- workflow structure ------------------------------------------------------


def _load_workflow() -> dict:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML resolves the bare ``on`` key to the boolean True (YAML 1.1).
    if True in data:
        data["on"] = data.pop(True)
    return data


def _permissions(job: dict) -> dict:
    return job.get("permissions") or {}


def _uses(steps: list[dict]) -> list[str]:
    return [step.get("uses", "") for step in steps]


def _run_text(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def _publish_step(job: dict) -> dict:
    steps = [
        step for step in job.get("steps", []) if step.get("uses", "").startswith(PUBLISH_ACTION)
    ]
    assert len(steps) == 1, f"expected one {PUBLISH_ACTION} step, found {steps}"
    return steps[0]


def test_triggers() -> None:
    on = _load_workflow()["on"]
    assert on["release"]["types"] == ["published"]
    assert "pull_request" in on
    assert "workflow_dispatch" in on


def test_verify_job_runs_for_every_trigger() -> None:
    verify = _load_workflow()["jobs"]["verify"]
    assert "if" not in verify
    assert _permissions(verify) == {"contents": "read"}

    runs = _run_text(verify)
    for command in (
        "uv sync --locked",
        "ruff check .",
        "ruff format --check .",
        "pytest -q tests",
        "uv build",
        "pytest -q tests/test_packaging.py",
    ):
        assert command in runs

    inspect = [step for step in verify["steps"] if "test_packaging.py" in step.get("run", "")]
    assert len(inspect) == 1
    assert inspect[0]["env"]["COMMANDINFER_DIST_DIR"] == "dist"
    assert "actions/upload-artifact@v4" in _uses(verify["steps"])


def test_publish_pypi_job_is_limited_to_published_releases() -> None:
    job = _load_workflow()["jobs"]["publish-pypi"]
    assert "github.event_name == 'release'" in job["if"]
    assert "github.event.action == 'published'" in job["if"]
    assert job["needs"] == "verify"
    assert job["environment"] == "pypi"
    assert _permissions(job) == {"id-token": "write"}
    assert "actions/download-artifact@v4" in _uses(job["steps"])

    publish = _publish_step(job)
    assert "repository-url" not in publish.get("with", {})
    assert "password" not in publish.get("with", {})


def test_publish_testpypi_job_is_limited_to_manual_runs() -> None:
    job = _load_workflow()["jobs"]["publish-testpypi"]
    assert "github.event_name == 'workflow_dispatch'" in job["if"]
    assert job["needs"] == "verify"
    assert job["environment"] == "testpypi"
    assert _permissions(job) == {"id-token": "write"}
    assert "actions/download-artifact@v4" in _uses(job["steps"])

    publish = _publish_step(job)
    assert publish["with"]["repository-url"] == "https://test.pypi.org/legacy/"
    assert "password" not in publish.get("with", {})


def test_id_token_is_limited_to_the_publish_jobs() -> None:
    workflow = _load_workflow()
    holders = {
        name
        for name, job in workflow["jobs"].items()
        if _permissions(job).get("id-token") == "write"
    }
    assert holders == {"publish-pypi", "publish-testpypi"}
    assert _permissions(workflow["jobs"]["verify"]).get("id-token") is None
    assert workflow["permissions"] == {"contents": "read"}


# --- tag / version check -----------------------------------------------------


def _tag_check_script() -> str:
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "# release-tag-check:start" in line)
    end = next(i for i, line in enumerate(lines) if "# release-tag-check:end" in line)
    return textwrap.dedent("\n".join(lines[start + 1 : end])) + "\n"


def _write_wheel(dist: Path, version: str) -> None:
    metadata = f"Metadata-Version: 2.1\nName: commandinfer\nVersion: {version}\n"
    wheel = dist / f"commandinfer-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr(f"commandinfer-{version}.dist-info/METADATA", metadata)


def _write_sdist(dist: Path, version: str) -> None:
    metadata = f"Metadata-Version: 2.1\nName: commandinfer\nVersion: {version}\n"
    payload = metadata.encode("utf-8")
    sdist = dist / f"commandinfer-{version}.tar.gz"
    info = tarfile.TarInfo(f"commandinfer-{version}/PKG-INFO")
    info.size = len(payload)
    with tarfile.open(sdist, "w:gz") as tf:
        tf.addfile(info, io.BytesIO(payload))


def _prepare_tag_check(tmp_path: Path, *, version: str) -> tuple[Path, Path, Path]:
    script = tmp_path / "check_tag.py"
    script.write_text(_tag_check_script(), encoding="utf-8")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "commandinfer"\nversion = "{version}"\n', encoding="utf-8"
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    return script, pyproject, dist


def _invoke_tag_check(
    script: Path, *, pyproject: Path, dist: Path, tag: str
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "RELEASE_TAG": tag,
        "RELEASE_PYPROJECT": str(pyproject),
        "DIST_DIR": str(dist),
    }
    return subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_tag_check(
    tmp_path: Path,
    *,
    version: str,
    tag: str,
    wheel_version: str | None = None,
    sdist_version: str | None = None,
) -> subprocess.CompletedProcess[str]:
    script, pyproject, dist = _prepare_tag_check(tmp_path, version=version)
    _write_wheel(dist, wheel_version or version)
    _write_sdist(dist, sdist_version or version)
    return _invoke_tag_check(script, pyproject=pyproject, dist=dist, tag=tag)


def test_tag_check_accepts_the_matching_tag(tmp_path: Path) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0", tag="v0.2.0")
    assert result.returncode == 0, result.stderr
    assert "match version 0.2.0" in result.stdout


def test_tag_check_accepts_a_matching_prerelease(tmp_path: Path) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0rc1", tag="v0.2.0rc1")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("tag", ["0.2.0", "vv0.2.0", "V0.2.0", "v0.2.1"])
def test_tag_check_rejects_a_bad_tag(tmp_path: Path, tag: str) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0", tag=tag)
    assert result.returncode != 0
    assert "does not match" in result.stderr


def test_tag_check_rejects_a_prerelease_tag_for_a_final_version(tmp_path: Path) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0", tag="v0.2.0rc1")
    assert result.returncode != 0
    assert "does not match" in result.stderr


def test_tag_check_rejects_a_wheel_version_mismatch(tmp_path: Path) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0", tag="v0.2.0", wheel_version="0.1.9")
    assert result.returncode != 0
    assert "metadata version" in result.stderr


def test_tag_check_rejects_an_sdist_version_mismatch(tmp_path: Path) -> None:
    result = _run_tag_check(tmp_path, version="0.2.0", tag="v0.2.0", sdist_version="0.1.9")
    assert result.returncode != 0
    assert "metadata version" in result.stderr


def test_tag_check_requires_both_a_wheel_and_an_sdist(tmp_path: Path) -> None:
    script, pyproject, dist = _prepare_tag_check(tmp_path, version="0.2.0")

    _write_wheel(dist, "0.2.0")
    result = _invoke_tag_check(script, pyproject=pyproject, dist=dist, tag="v0.2.0")
    assert result.returncode != 0
    assert "need both" in result.stderr

    _write_sdist(dist, "0.2.0")
    (dist / "commandinfer-0.2.0-py3-none-any.whl").unlink()
    result = _invoke_tag_check(script, pyproject=pyproject, dist=dist, tag="v0.2.0")
    assert result.returncode != 0
    assert "need both" in result.stderr


# --- documentation -----------------------------------------------------------


def test_readme_documents_packaged_install() -> None:
    text = README.read_text(encoding="utf-8")
    assert "uv tool install commandinfer" in text
    assert "pipx install commandinfer" in text


def test_harness_documents_the_testpypi_rehearsal() -> None:
    text = HARNESS.read_text(encoding="utf-8")
    assert "Start the TestPyPI rehearsal" in text
    assert "release/v<version>" in text
    assert "testpypi" in text
    assert "pip install --index-url https://test.pypi.org/simple/" in text
    assert "--extra-index-url https://pypi.org/simple/" in text
    assert "commandinfer==<version>" in text
    assert "commandinfer --help" in text
    assert "0.2.0rc2" in text
    assert "cannot be reused" in text


def test_changelog_has_an_unreleased_section() -> None:
    text = CHANGELOG.read_text(encoding="utf-8")
    assert text.lstrip().startswith("# Changelog")
    assert "Keep a Changelog" in text
    assert "## [Unreleased]" in text


def test_pyproject_narrows_the_sdist() -> None:
    with PYPROJECT.open("rb") as f:
        sdist = tomllib.load(f)["tool"]["hatch"]["build"]["targets"]["sdist"]
    included = sdist["only-include"]
    assert set(included) == {"src/commandinfer", "README.md", "LICENSE"}
    for excluded in ("eval", ".commandmate", "docs/dev", "benchmarks/results", "workspace"):
        assert all(excluded not in entry for entry in included)
