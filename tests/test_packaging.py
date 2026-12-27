"""Packaging checks: the src layout builds, and the built wheel works on its own.

The build test runs ``uv build --offline`` and installs the wheel into a fresh
virtual environment with ``--offline --no-deps``. The runtime dependencies come
from the current environment through a ``.pth`` file, so nothing is downloaded.
Set ``COMMANDINFER_DIST_DIR`` to inspect an existing ``dist/`` (one wheel, one
sdist) instead of building.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import commandinfer
from commandinfer import vllm_proxy
from commandinfer.download_models import discover_config_names
from commandinfer.providers import runpod
from commandinfer.providers.base import load_model_config

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_CONFIGS = {
    "llm-jp-4.1-33b",
    "qwen3.8-27b",
    "qwen3.8-27b-nvfp4",
    "qwen3.8-27b-nvfp4-131k",
    "qwen4-35b-a3b-fp8",
}


def _pyproject_version() -> str:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


# --- source-tree checks (no build) -------------------------------------------


def test_version_matches_pyproject() -> None:
    assert commandinfer.__version__ == _pyproject_version()


def test_runpod_user_agent_uses_package_version() -> None:
    assert runpod.DEFAULT_USER_AGENT == f"CommandInfer/{_pyproject_version()}"


def test_default_user_agent_lives_at_package_root() -> None:
    expected = f"CommandInfer/{_pyproject_version()}"
    assert commandinfer.DEFAULT_USER_AGENT == expected
    assert runpod.DEFAULT_USER_AGENT == commandinfer.DEFAULT_USER_AGENT


def test_proxy_default_user_agent_has_no_version() -> None:
    assert vllm_proxy.DEFAULT_USER_AGENT == "CommandInfer"


def test_proxy_host_user_agent_resolves_version() -> None:
    assert vllm_proxy.resolve_host_user_agent() == f"CommandInfer/{_pyproject_version()}"


def test_proxy_host_user_agent_without_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(_name: str) -> str:
        raise PackageNotFoundError("commandinfer")

    monkeypatch.setattr("importlib.metadata.version", _missing)
    assert vllm_proxy.resolve_host_user_agent() == "CommandInfer"


def test_proxy_create_cmd_passes_host_user_agent() -> None:
    cmd = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-test",
        upstream_url="https://example.invalid/v1",
    )
    assert f"VLLM_PROXY_USER_AGENT=CommandInfer/{_pyproject_version()}" in cmd

    explicit = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-test",
        upstream_url="https://example.invalid/v1",
        user_agent="Custom/1",
    )
    assert "VLLM_PROXY_USER_AGENT=Custom/1" in explicit


def test_proxy_main_defaults_to_env_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_PROXY_USER_AGENT", raising=False)
    assert _main_user_agent_default(monkeypatch) == "CommandInfer"
    monkeypatch.setenv("VLLM_PROXY_USER_AGENT", "CommandInfer/9.9.9-test")
    assert _main_user_agent_default(monkeypatch) == "CommandInfer/9.9.9-test"


def _main_user_agent_default(monkeypatch: pytest.MonkeyPatch) -> str:
    """Return the ``--user-agent`` default ``vllm_proxy.main`` builds from the environment."""
    import argparse

    captured: dict[str, str] = {}
    real_parse = argparse.ArgumentParser.parse_args

    def _parse(self: argparse.ArgumentParser, args=None, namespace=None):  # type: ignore[no-untyped-def]
        ns = real_parse(self, args, namespace)
        captured["ua"] = ns.user_agent
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _parse)
    with pytest.raises(SystemExit):
        vllm_proxy.main(["--upstream", "https://example.invalid/v1"])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", real_parse)
    return captured["ua"]


@pytest.mark.parametrize(
    "spec",
    ["qwen3.8-27b", "qwen3.8-27b.yaml", "configs/qwen3.8-27b.yaml", "missing-dir/qwen3.8-27b.yaml"],
)
def test_load_model_config_falls_back_to_bundled(
    spec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert load_model_config(spec)["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"


def test_load_model_config_prefers_existing_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "qwen3.8-27b.yaml").write_text("model:\n  id: local/override\n", encoding="utf-8")
    assert load_model_config("qwen3.8-27b.yaml")["model"]["id"] == "local/override"
    assert load_model_config(tmp_path / "qwen3.8-27b.yaml")["model"]["id"] == "local/override"


def test_load_model_config_unknown_name_raises() -> None:
    with pytest.raises(FileNotFoundError, match="no-such-model"):
        load_model_config("no-such-model")


def test_discover_config_names_bundled_and_explicit_dir(tmp_path: Path) -> None:
    assert set(discover_config_names()) == BUNDLED_CONFIGS
    (tmp_path / "a.yaml").write_text("model: {}\n", encoding="utf-8")
    (tmp_path / "b.yml").write_text("model: {}\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("", encoding="utf-8")
    assert discover_config_names(tmp_path) == ["a"]


# --- built distribution checks ------------------------------------------------


def _uv() -> str:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        pytest.fail("uv is required for the packaging test (the project is managed with uv)")
    return uv


def _clean_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}
    }
    env["PYTHONNOUSERSITE"] = "1"
    return env


@pytest.fixture(scope="module")
def dist_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    preset = os.environ.get("COMMANDINFER_DIST_DIR")
    if preset:
        return Path(preset)
    out = tmp_path_factory.mktemp("dist")
    result = subprocess.run(
        [_uv(), "build", "--offline", "--python", sys.executable, "--out-dir", str(out)],
        cwd=REPO_ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return out


def _only(dist: Path, pattern: str) -> Path:
    found = sorted(dist.glob(pattern))
    assert len(found) == 1, f"expected one {pattern} in {dist}, found {found}"
    return found[0]


@pytest.fixture(scope="module")
def wheel_path(dist_dir: Path) -> Path:
    return _only(dist_dir, "commandinfer-*.whl")


@pytest.fixture(scope="module")
def sdist_path(dist_dir: Path) -> Path:
    return _only(dist_dir, "commandinfer-*.tar.gz")


def test_wheel_contents(wheel_path: Path) -> None:
    assert wheel_path.name.startswith(f"commandinfer-{_pyproject_version()}-")
    with zipfile.ZipFile(wheel_path) as zf:
        names = zf.namelist()

    configs = {
        Path(n).stem for n in names if n.startswith("commandinfer/configs/") and n.endswith(".yaml")
    }
    assert configs == BUNDLED_CONFIGS
    for required in (
        "commandinfer/__init__.py",
        "commandinfer/cli.py",
        "commandinfer/config.py",
        "commandinfer/batch.py",
        "commandinfer/vllm_proxy.py",
        "commandinfer/download_models.py",
        "commandinfer/providers/base.py",
        "commandinfer/providers/command.py",
        "commandinfer/providers/endpoint.py",
        "commandinfer/providers/contract.py",
        "commandinfer/providers/loader.py",
        "commandinfer/providers/registry.py",
        "commandinfer/providers/runpod.py",
        "commandinfer/benchmarks/eval_throughput.py",
        "commandinfer/configs/__init__.py",
        "commandinfer/contracts/__init__.py",
        "commandinfer/contracts/agent_result.py",
        "commandinfer/adapters/__init__.py",
        "commandinfer/adapters/base.py",
        "commandinfer/adapters/commandagent.py",
        "commandinfer/adapters/generic.py",
        "commandinfer/jobqueue/__init__.py",
        "commandinfer/jobqueue/apply.py",
        "commandinfer/jobqueue/cli.py",
        "commandinfer/jobqueue/drain.py",
        "commandinfer/jobqueue/lock.py",
        "commandinfer/jobqueue/policy.py",
        "commandinfer/jobqueue/schema.py",
        "commandinfer/jobqueue/store.py",
        "commandinfer/runners/__init__.py",
        "commandinfer/runners/base.py",
        "commandinfer/runners/local_repo.py",
    ):
        assert required in names

    top_level = {n.split("/", 1)[0] for n in names}
    assert top_level == {"commandinfer", f"commandinfer-{_pyproject_version()}.dist-info"}
    for name in names:
        assert not name.startswith(("tests/", "workspace/", "scripts/", "logs/"))
        assert "swebench_" not in name
        assert "/test_" not in name

    with zipfile.ZipFile(wheel_path) as zf:
        entry_points = next(
            zf.read(n).decode() for n in names if n.endswith(".dist-info/entry_points.txt")
        )
    assert "commandinfer = commandinfer.cli:main" in entry_points


def test_sdist_contents(sdist_path: Path) -> None:
    with tarfile.open(sdist_path) as tf:
        names = [m.name.split("/", 1)[1] for m in tf.getmembers() if "/" in m.name]
    assert "pyproject.toml" in names
    assert "src/commandinfer/vllm_proxy.py" in names
    assert {
        Path(n).stem
        for n in names
        if n.startswith("src/commandinfer/configs/") and n.endswith(".yaml")
    } == BUNDLED_CONFIGS
    for name in names:
        assert not name.startswith(("workspace/", "logs/", "dist/", ".venv/"))
        assert Path(name).name != ".env"


@pytest.fixture(scope="module")
def installed_venv(wheel_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    venv = tmp_path_factory.mktemp("wheel-venv") / "venv"
    env = _clean_env()
    subprocess.run(
        [_uv(), "venv", "--offline", "--python", sys.executable, str(venv)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    python = venv / "bin" / "python"
    subprocess.run(
        [
            _uv(),
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--python",
            str(python),
            str(wheel_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    # Reuse the runtime dependencies of the current environment without
    # downloading. Plain path lines in a .pth file add only those directories.
    import httpx
    import yaml

    dep_dirs = {str(Path(m.__file__).resolve().parent.parent) for m in (httpx, yaml)}
    site_dir = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (Path(site_dir) / "_commandinfer_test_deps.pth").write_text(
        "\n".join(sorted(dep_dirs)) + "\n", encoding="utf-8"
    )
    return venv


def test_installed_wheel_provider_contract_imports_without_pytest(
    installed_venv: Path, tmp_path: Path
) -> None:
    import httpx
    import yaml

    source_site = Path(httpx.__file__).resolve().parent.parent
    assert Path(yaml.__file__).resolve().parent.parent == source_site
    wheel_site = next((installed_venv / "lib").glob("python*/site-packages"))
    deps_dir = tmp_path / "runtime-deps"
    deps_dir.mkdir()
    excluded = (
        "pytest",
        "_pytest",
        "pluggy",
        "iniconfig",
        "packaging",
        "pygments",
        "ruff",
        "_virtualenv",
        "commandinfer",
        "_editable_impl_commandinfer",
        "__pycache__",
    )
    for entry in source_site.iterdir():
        if entry.name.startswith(excluded):
            continue
        (deps_dir / entry.name).symlink_to(entry)

    probe = (
        "import importlib.util, json, sys\n"
        f"sys.path.insert(0, {str(wheel_site)!r})\n"
        f"sys.path.insert(0, {str(deps_dir)!r})\n"
        "assert importlib.util.find_spec('pytest') is None\n"
        "from commandinfer.providers import contract\n"
        "from commandinfer.providers.base import ProviderCapabilities\n"
        "print(json.dumps({\n"
        "  'violation_is_assertion': issubclass(contract.ProviderContractViolation, AssertionError),\n"
        "  'scenarios': list(contract.DEFAULT_SCENARIOS),\n"
        "  'secret_env': list(ProviderCapabilities().secret_env),\n"
        "}))\n"
    )
    result = subprocess.run(
        [str(installed_venv / "bin" / "python"), "-S", "-c", probe],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["violation_is_assertion"] is True
    assert data["scenarios"]
    assert data["secret_env"] == []


def test_installed_wheel_cli_help(installed_venv: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [str(installed_venv / "bin" / "commandinfer"), "--help"],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "bench" in result.stdout


def test_installed_wheel_bundled_configs(installed_venv: Path, tmp_path: Path) -> None:
    probe = (
        "import json, commandinfer\n"
        "from commandinfer.providers.base import load_model_config\n"
        "from commandinfer.download_models import discover_config_names\n"
        "print(json.dumps({\n"
        "    'file': commandinfer.__file__,\n"
        "    'version': commandinfer.__version__,\n"
        "    'model_id': load_model_config('qwen3.8-27b')['model']['id'],\n"
        "    'names': discover_config_names(),\n"
        "}))\n"
    )
    result = subprocess.run(
        [str(installed_venv / "bin" / "python"), "-c", probe],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert Path(data["file"]).resolve().is_relative_to(installed_venv.resolve())
    assert data["version"] == _pyproject_version()
    assert data["model_id"] == "Qwen/Qwen3.8-27B-FP8"
    assert set(data["names"]) == BUNDLED_CONFIGS


def test_installed_vllm_proxy_runs_standalone(installed_venv: Path, tmp_path: Path) -> None:
    proxy = next((installed_venv / "lib").glob("python*/site-packages/commandinfer/vllm_proxy.py"))
    result = subprocess.run(
        [sys.executable, "-I", str(proxy), "--help"],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--user-agent" in result.stdout


def test_wheel_contains_a_working_package_proxy(
    wheel_path: Path, installed_venv: Path, tmp_path: Path
) -> None:
    with zipfile.ZipFile(wheel_path) as zf:
        assert "commandinfer/package_proxy.py" in zf.namelist()
    proxy = next(
        (installed_venv / "lib").glob("python*/site-packages/commandinfer/package_proxy.py")
    )
    # -S leaves site-packages out: the relay needs only the standard library and its neighbour.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(proxy), "--help"],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--ctrl-dir" in result.stdout
