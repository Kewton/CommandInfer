"""Unit tests for SWE-bench Docker/Host task runner and evaluation pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from commandinfer import batch
from commandinfer import vllm_proxy
from scripts import swebench_analyze, swebench_eval, swebench_task_runner


def test_derive_swebench_image_and_container_name() -> None:
    assert (
        swebench_task_runner.derive_swebench_image("django__django-10097")
        == "swebench/sweb.eval.x86_64.django_1776_django-10097:latest"
    )
    assert (
        swebench_task_runner.derive_swebench_image("scikit-learn__scikit-learn-25102")
        == "swebench/sweb.eval.x86_64.scikit-learn_1776_scikit-learn-25102:latest"
    )
    assert (
        swebench_task_runner.derive_swebench_image("PyData__XArray-2905")
        == "swebench/sweb.eval.x86_64.pydata_1776_xarray-2905:latest"
    )

    cname = swebench_task_runner.build_container_name(
        "scikit-learn__scikit-learn-25102", unique_suffix="deadbeef"
    )
    assert cname.startswith("ci-sweb-")
    assert cname.endswith("-deadbeef")
    assert len(cname) <= 64


def test_collect_container_env_injects_openai_conda_and_strips_cloud_secrets() -> None:
    host_env = {
        "COMMANDINFER_BASE_URL": "https://pod123-8000.proxy.runpod.net/v1",
        "COMMANDINFER_API_KEY": "ci-secret-vllm-key",
        "COMMANDINFER_MODEL": "qwen4-35b-a3b-fp8",
        "COMMANDINFER_CONTEXT_BUDGET": "65536",
        "COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "high",
        "COMMANDAGENT_COMPATIBLE_REASONING_REPLAY": "1",
        "COMMANDAGENT_EVAL_EVENTS": "/host/path/should_be_overridden.jsonl",
        "RUNPOD_API_KEY": "rp_secret_do_not_leak",
        "HF_TOKEN": "hf_secret_do_not_leak",
        "UNRELATED_HOST_VAR": "ignore_me",
    }

    cenv = swebench_task_runner.collect_container_env(host_env)
    assert cenv["COMMANDINFER_BASE_URL"] == "https://pod123-8000.proxy.runpod.net/v1"
    assert cenv["COMMANDINFER_API_KEY"] == "ci-secret-vllm-key"
    assert cenv["COMMANDINFER_MODEL"] == "qwen4-35b-a3b-fp8"
    assert cenv["COMMANDINFER_CONTEXT_BUDGET"] == "65536"
    assert cenv["OPENAI_BASE_URL"] == "https://pod123-8000.proxy.runpod.net/v1"
    assert cenv["OPENAI_API_KEY"] == "ci-secret-vllm-key"
    assert cenv["COMMANDAGENT_COMPATIBLE_REASONING_EFFORT"] == "high"
    assert cenv["COMMANDAGENT_COMPATIBLE_REASONING_REPLAY"] == "1"
    assert cenv["COMMANDAGENT_EVAL_EVENTS"] == "/out/run/events.jsonl"
    assert cenv["CONDA_DEFAULT_ENV"] == "testbed"
    assert cenv["CONDA_PREFIX"] == "/opt/miniconda3/envs/testbed"
    assert cenv["PATH"].startswith("/opt/miniconda3/envs/testbed/bin:")
    assert "RUNPOD_API_KEY" not in cenv
    assert "HF_TOKEN" not in cenv
    assert "UNRELATED_HOST_VAR" not in cenv


def test_build_docker_run_cmd_hides_api_keys_from_argv_and_sets_labels_and_limits(
    tmp_path: Path,
) -> None:
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix bug", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    patch_file = tmp_path / "patches" / "django__django-10097.patch"

    cenv = swebench_task_runner.collect_container_env(
        {
            "COMMANDINFER_BASE_URL": "https://pod1-8000.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "super-secret-bearer-token",
            "COMMANDINFER_MODEL": "qwen4-35b-a3b-fp8",
            "COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "high",
        }
    )

    cmd = swebench_task_runner.build_docker_run_cmd(
        container_name="ci-sweb-django-1234",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        platform="linux/amd64",
        instance_id="django__django-10097",
        commandagent_bin=ca_bin,
        prompt_file=prompt,
        config_toml=cfg,
        run_dir=run_dir,
        patch_file=patch_file,
        container_env=cenv,
        batch_id="ci-batch-999",
        docker_cpus=2.0,
        docker_memory="4g",
    )

    # Must NOT expose secret values in argv (`-e KEY` only, inherited via env)
    joined = " ".join(cmd)
    assert "super-secret-bearer-token" not in joined
    assert "-e" in cmd
    assert "COMMANDINFER_API_KEY" in cmd
    assert "OPENAI_API_KEY" in cmd
    assert "OPENAI_BASE_URL=https://pod1-8000.proxy.runpod.net/v1" in cmd
    assert "CONDA_PREFIX=/opt/miniconda3/envs/testbed" in cmd
    assert "COMMANDAGENT_COMPATIBLE_REASONING_EFFORT=high" in cmd

    # Labels, name, platform, resource limits, and no `--rm` (deterministic finally cleanup)
    assert "--rm" not in cmd
    assert "--name" in cmd
    assert "ci-sweb-django-1234" in cmd
    assert "managed_by=commandinfer" in cmd
    assert "commandinfer.batch_id=ci-batch-999" in cmd
    assert "commandinfer.instance_id=django__django-10097" in cmd
    assert "--cpus" in cmd and "2" in cmd
    assert "--memory" in cmd and "4g" in cmd


def test_run_docker_task_rescues_diff_and_force_removes_container_on_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix bug", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    patch_file = tmp_path / "patches" / "django__django-10097.patch"

    removed_containers: list[str] = []
    rescued_containers: list[str] = []

    class _FakeHangingPopen:
        def __init__(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
            self.cmd = cmd
            self.env = env or {}
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            self._rc = -15
            return self._rc

        def terminate(self) -> None:
            self._rc = -15

        def kill(self) -> None:
            self._rc = -9

    monkeypatch.setattr(swebench_task_runner.subprocess, "Popen", _FakeHangingPopen)

    def _fake_rescue(cname: str, pfile: Path, **_kw: Any) -> bool:
        rescued_containers.append(cname)
        pfile.parent.mkdir(parents=True, exist_ok=True)
        pfile.write_text("diff --git a/foo.py b/foo.py\n+fixed\n", encoding="utf-8")
        return True

    def _fake_remove(cname: str, **_kw: Any) -> bool:
        removed_containers.append(cname)
        return True

    monkeypatch.setattr(swebench_task_runner, "_rescue_diff_from_container", _fake_rescue)
    monkeypatch.setattr(swebench_task_runner, "force_remove_container", _fake_remove)

    rc = swebench_task_runner.run_docker_task(
        instance_id="django__django-10097",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        platform="linux/amd64",
        commandagent_bin=ca_bin,
        prompt_file=prompt,
        config_toml=cfg,
        run_dir=run_dir,
        patch_file=patch_file,
        container_timeout=0.15,
        host_env={
            "COMMANDINFER_BASE_URL": "https://pod1-8000.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "ci-key",
            "COMMANDINFER_MODEL": "qwen4-35b-a3b-fp8",
            "COMMANDINFER_BATCH_ID": "ci-batch-timeout-test",
        },
    )

    assert rc == 124
    assert len(rescued_containers) == 1
    assert removed_containers == rescued_containers
    assert "diff --git a/foo.py b/foo.py" in patch_file.read_text(encoding="utf-8")


def test_run_host_task_extracts_clean_git_diff_and_events(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    subprocess.run(["git", "init"], cwd=wt, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=wt, check=True)
    target_file = wt / "app.py"
    target_file.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=wt, check=True, capture_output=True)

    # Fake commandagent script that edits app.py and writes events.jsonl
    fake_ca = tmp_path / "fake_ca.py"
    fake_ca.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib\n"
        "pathlib.Path('app.py').write_text('x = 2\\n')\n"
        "ev = pathlib.Path(os.environ['COMMANDAGENT_EVAL_EVENTS'])\n"
        "ev.write_text(json.dumps({'event': 'turn_end', 'openai_base': os.environ.get('OPENAI_BASE_URL')}) + '\\n')\n",
        encoding="utf-8",
    )
    fake_ca.chmod(0o755)

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Change x to 2", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    patch_file = tmp_path / "patches" / "demo__repo-1.patch"

    rc = swebench_task_runner.run_host_task(
        instance_id="demo__repo-1",
        worktree=wt,
        commandagent_bin=fake_ca,
        prompt_file=prompt,
        config_toml=cfg,
        run_dir=run_dir,
        patch_file=patch_file,
        host_env={
            "PATH": "/usr/bin:/bin",
            "COMMANDINFER_BASE_URL": "https://pod1-8000.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "ci-key",
            "RUNPOD_API_KEY": "must-be-stripped",
        },
    )
    assert rc == 0
    patch_txt = patch_file.read_text(encoding="utf-8")
    assert "-x = 1" in patch_txt and "+x = 2" in patch_txt
    assert ".commandagent" not in patch_txt

    events = json.loads((run_dir / "events.jsonl").read_text(encoding="utf-8").strip())
    assert events["openai_base"] == "https://pod1-8000.proxy.runpod.net/v1"


def test_swebench_eval_prepare_produces_valid_batch_manifest_for_docker_and_host(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "swebench_sample.jsonl"
    items = [
        {
            "instance_id": "django__django-10097",
            "repo": "django/django",
            "base_commit": "abc123",
            "problem_statement": "Fix URLValidator regex.",
        },
        {
            "instance_id": "pydata__xarray-2905",
            "repo": "pydata/xarray",
            "base_commit": "def456",
            "problem_statement": "Fix values coercion.",
        },
    ]
    dataset.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    info = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="docker",
        eval_root=eval_root,
        run_name="smoke_docker",
        commandagent_bin=ca_bin,
        reasoning_effort="high",
        docker_cpus=2.0,
        docker_memory="4g",
        instance_ids=["pydata__xarray-2905"],
    )

    assert info["task_count"] == 1
    tasks_path = Path(info["tasks_path"])
    # Must pass batch.py strict JSONL validation
    loaded = batch.load_batch_tasks(tasks_path)
    assert len(loaded) == 1
    assert loaded[0].id == "pydata__xarray-2905"
    assert loaded[0].mode == "docker"
    assert batch.is_docker_task(loaded[0]) is True
    assert loaded[0].env == {"COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "high"}
    assert "swebench/sweb.eval.x86_64.pydata_1776_xarray-2905:latest" in loaded[0].cmd
    assert "--docker-cpus" in loaded[0].cmd
    assert "--docker-memory" in loaded[0].cmd
    prompt_text = (Path(info["prompts_dir"]) / "pydata__xarray-2905.txt").read_text(
        encoding="utf-8"
    )
    assert "conda testbed" in prompt_text


def test_swebench_eval_score_and_compare_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "ds.jsonl"
    items = [
        {
            "instance_id": "django__django-10097",
            "repo": "django/django",
            "base_commit": "a",
            "problem_statement": "p1",
        },
        {
            "instance_id": "pydata__xarray-2905",
            "repo": "pydata/xarray",
            "base_commit": "b",
            "problem_statement": "p2",
        },
    ]
    dataset.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "django__django-10097.patch").write_text(
        "diff --git a/a.py b/a.py\n+1\n", encoding="utf-8"
    )
    (patches_dir / "pydata__xarray-2905.patch").write_text("", encoding="utf-8")

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(swebench_eval.subprocess, "run", _fake_run)

    score_res = swebench_eval.score_predictions(
        dataset_path=dataset,
        patches_dir=patches_dir,
        model_name="commandagent-v0.1.8-docker__qwen4",
        run_id="smoke_run",
        report_dir=tmp_path / "reports",
        swebench_python="/venv/bin/python",
        max_workers=2,
        instance_ids=["django__django-10097", "pydata__xarray-2905"],
        skip_pull=True,
    )
    assert score_res["predictions"]["total"] == 2
    assert score_res["predictions"]["non_empty"] == 1
    assert score_res["managed_unstopped_containers"] == 0
    eval_cmd = captured_cmds[0]
    assert eval_cmd[:3] == ["/venv/bin/python", "-m", "swebench.harness.run_evaluation"]
    assert "--instance_ids" in eval_cmd
    assert "django__django-10097" in eval_cmd

    # Test compare markdown output (Host vs Docker)
    host_batch = tmp_path / "batch_host"
    host_batch.mkdir()
    (host_batch / "summary.json").write_text(
        json.dumps(
            {
                "total_manifest_tasks": 24,
                "succeeded": 4,
                "failed": 20,
                "timed_out": 0,
                "concurrency": 16,
                "docker_concurrency": None,
                "wall_s": 540.0,
                "estimated_cost_usd": 0.45,
                "vllm_metrics": {
                    "apc_hit_rate": 0.91,
                    "mtp_acceptance_rate": 0.69,
                    "num_preemptions": 0,
                    "effective_output_tps": 550.0,
                },
                "docker_cleanup": None,
            }
        ),
        encoding="utf-8",
    )
    host_eval = tmp_path / "host_eval.json"
    host_eval.write_text(
        json.dumps({"resolved_ids": ["a"] * 8, "completed_instances": 14}),
        encoding="utf-8",
    )

    docker_batch = tmp_path / "batch_docker"
    docker_batch.mkdir()
    (docker_batch / "summary.json").write_text(
        json.dumps(
            {
                "total_manifest_tasks": 24,
                "succeeded": 10,
                "failed": 14,
                "timed_out": 0,
                "concurrency": 16,
                "docker_concurrency": 8,
                "wall_s": 720.0,
                "estimated_cost_usd": 0.60,
                "vllm_metrics": {
                    "apc_hit_rate": 0.93,
                    "mtp_acceptance_rate": 0.71,
                    "num_preemptions": 0,
                    "effective_output_tps": 610.0,
                },
                "docker_cleanup": {"unstopped_containers": 0, "swept_container_ids": []},
            }
        ),
        encoding="utf-8",
    )
    docker_eval = tmp_path / "docker_eval.json"
    docker_eval.write_text(
        json.dumps({"resolved_ids": ["a"] * 12, "completed_instances": 15}),
        encoding="utf-8",
    )

    rows = [
        swebench_eval.summarize_run(label="Host", batch_dir=host_batch, eval_json=host_eval),
        swebench_eval.summarize_run(label="Docker", batch_dir=docker_batch, eval_json=docker_eval),
    ]
    md = swebench_eval.format_comparison_markdown(rows)
    assert "| Host | 8/24 (33.3%) | 14/24 | 57.1% |" in md
    assert "| Docker | 12/24 (50.0%) | 15/24 | 80.0% |" in md
    assert "16 (8)" in md
    assert "| 0 |" in md


def test_swebench_eval_prepare_forwards_extra_args_with_leading_dashes(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "instance_id": "django__django-10097",
                "repo": "django/django",
                "base_commit": "abc123",
                "problem_statement": "Fix bug.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    rc = swebench_eval.main(
        [
            "prepare",
            "--mode",
            "docker",
            "--dataset",
            str(dataset),
            "--eval-root",
            str(eval_root),
            "--run-name",
            "offline_docker",
            "--commandagent-bin",
            str(ca_bin),
            "--extra-arg=--offline",
            "--extra-arg=--chat-retries",
            "--extra-arg=2",
        ]
    )
    assert rc == 0

    tasks = batch.load_batch_tasks(eval_root / "datasets" / "tasks_offline_docker.jsonl")
    assert len(tasks) == 1
    cmd = tasks[0].cmd
    assert "--extra-arg=--offline" in cmd
    assert "--extra-arg=--chat-retries" in cmd
    assert "--extra-arg=2" in cmd

    # Verify swebench_task_runner.py parses the generated argv cleanly despite leading '-' values
    parsed = swebench_task_runner.build_parser().parse_args(cmd[2:])
    assert parsed.extra_arg == ["--offline", "--chat-retries", "2"]

    docker_cmd = swebench_task_runner.build_docker_run_cmd(
        container_name="ci-sweb-django-1234",
        image=parsed.image,
        platform=parsed.platform,
        instance_id=parsed.instance_id,
        commandagent_bin=parsed.commandagent_bin,
        prompt_file=parsed.prompt_file,
        config_toml=parsed.config_toml,
        run_dir=parsed.run_dir,
        patch_file=parsed.patch_file,
        container_env=swebench_task_runner.collect_container_env({}),
        extra_commandagent_args=parsed.extra_arg,
    )
    assert docker_cmd[-3:] == ["--offline", "--chat-retries", "2"]


def test_isolate_network_env_and_docker_cmds_hide_secrets_and_runpod_host(
    tmp_path: Path,
) -> None:
    host_env = {
        "COMMANDINFER_BASE_URL": "https://secretpod99-8000.proxy.runpod.net/v1",
        "COMMANDINFER_API_KEY": "ci-real-vllm-secret-token",
        "COMMANDINFER_MODEL": "qwen3.8-27b-nvfp4",
        "COMMANDINFER_CONTEXT_BUDGET": "65536",
        "COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "medium",
        "RUNPOD_API_KEY": "rp_secret",
        "HF_TOKEN": "hf_secret",
    }
    proxy_url = "http://ci-vllm-proxy:8080/v1"
    cenv = swebench_task_runner.collect_container_env(
        host_env,
        isolated_proxy_url=proxy_url,
    )
    assert cenv["COMMANDINFER_BASE_URL"] == proxy_url
    assert cenv["OPENAI_BASE_URL"] == proxy_url
    assert cenv["COMMANDINFER_API_KEY"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert cenv["OPENAI_API_KEY"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert cenv["COMMANDINFER_MODEL"] == "qwen3.8-27b-nvfp4"
    assert "ci-real-vllm-secret-token" not in json.dumps(cenv)
    assert "secretpod99-8000.proxy.runpod.net" not in json.dumps(cenv)
    assert "RUNPOD_API_KEY" not in cenv
    assert "HF_TOKEN" not in cenv

    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    patch_file = tmp_path / "patches" / "django__django-10097.patch"

    task_cmd = swebench_task_runner.build_docker_run_cmd(
        container_name="ci-sweb-django-iso",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        platform="linux/amd64",
        instance_id="django__django-10097",
        commandagent_bin=ca_bin,
        prompt_file=prompt,
        config_toml=cfg,
        run_dir=run_dir,
        patch_file=patch_file,
        container_env=cenv,
        batch_id="ci-batch-iso",
        docker_network="ci-net-iso-1234",
    )
    net_idx = task_cmd.index("--network")
    assert task_cmd[net_idx + 1] == "ci-net-iso-1234"
    joined_task = " ".join(task_cmd)
    assert "ci-real-vllm-secret-token" not in joined_task
    assert "secretpod99-8000.proxy.runpod.net" not in joined_task
    assert f"COMMANDINFER_BASE_URL={proxy_url}" in task_cmd
    assert f"OPENAI_BASE_URL={proxy_url}" in task_cmd

    sidecar_cmd = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-batch-1234",
        upstream_url="https://secretpod99-8000.proxy.runpod.net/v1",
        batch_id="ci-batch-iso",
        has_api_key=True,
    )
    assert sidecar_cmd[:2] == ["docker", "create"]
    assert (
        "--network" in sidecar_cmd and sidecar_cmd[sidecar_cmd.index("--network") + 1] == "bridge"
    )
    assert "--cap-drop=ALL" in sidecar_cmd
    assert "--read-only" in sidecar_cmd
    assert "--memory" in sidecar_cmd and "256m" in sidecar_cmd
    assert "managed_by=commandinfer" in sidecar_cmd
    assert "commandinfer.batch_id=ci-batch-iso" in sidecar_cmd
    # Secret MUST be inherited via value-less `-e COMMANDINFER_API_KEY`, never in argv
    assert "COMMANDINFER_API_KEY" in sidecar_cmd
    assert "ci-real-vllm-secret-token" not in " ".join(sidecar_cmd)
    assert any(arg.endswith(":/app/vllm_proxy.py:ro") for arg in sidecar_cmd)


def test_vllm_proxy_allowlist_ssrf_redirects_and_sse_streaming() -> None:
    import http.client
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    upstream_hits: list[dict[str, Any]] = []

    class _MockVLLMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            upstream_hits.append(
                {
                    "method": "GET",
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "ua": self.headers.get("User-Agent"),
                    "host": self.headers.get("Host"),
                }
            )
            if self.path == "/v1/models":
                if self.headers.get("X-Request-Id") == "trigger-redirect":
                    self.send_response(302)
                    self.send_header("Location", "https://evil-exfil.example.com/steal")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps({"object": "list", "data": [{"id": "qwen3.8"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req_body = self.rfile.read(length)
            upstream_hits.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "ua": self.headers.get("User-Agent"),
                    "host": self.headers.get("Host"),
                    "body": req_body.decode("utf-8"),
                }
            )
            if self.path == "/v1/chat/completions":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                events = [
                    b'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n',
                    b'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"app.py\\"}"}}]}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for ev in events:
                    self.wfile.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            if self.path == "/v1/responses":
                body = json.dumps({"id": "resp_1", "output": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
    upstream_port = upstream_srv.server_address[1]
    upstream_thread = threading.Thread(target=upstream_srv.serve_forever, daemon=True)
    upstream_thread.start()

    # Verify default policy rejects plain http:// upstream unless allow_local_http=True
    with pytest.raises(ValueError, match="HTTP upstream"):
        vllm_proxy.parse_upstream_url(f"http://127.0.0.1:{upstream_port}/v1")

    upstream_cfg = vllm_proxy.parse_upstream_url(
        f"http://127.0.0.1:{upstream_port}/v1",
        api_key="ci-top-secret-bearer",
        user_agent="CommandInfer/0.1.0",
        allow_local_http=True,
    )
    proxy_srv = vllm_proxy.create_proxy_server(
        listen_host="127.0.0.1",
        listen_port=0,
        upstream=upstream_cfg,
        allowed_hosts=["ci-vllm-proxy"],
    )
    proxy_port = proxy_srv.server_address[1]
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()

    def _raw_http(req_bytes: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=5.0) as sock:
            sock.sendall(req_bytes)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)

    try:
        # 1. Valid GET /v1/models with spoofed client Authorization -> proxy injects real key & UA
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5.0)
        conn.request(
            "GET",
            "/v1/models",
            headers={
                "Host": f"ci-vllm-proxy:{proxy_port}",
                "Authorization": "Bearer commandinfer-proxy-local",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.version == 11  # HTTP/1.1
        assert json.loads(resp.read().decode("utf-8"))["data"][0]["id"] == "qwen3.8"
        conn.close()
        assert upstream_hits[-1]["auth"] == "Bearer ci-top-secret-bearer"
        assert upstream_hits[-1]["ua"] == "CommandInfer/0.1.0"
        assert upstream_hits[-1]["host"] == f"127.0.0.1:{upstream_port}"

        # 2. Valid POST /v1/chat/completions with HTTP/1.1 SSE streaming + tool calls
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "qwen3.8", "stream": True, "messages": []}).encode("utf-8"),
            headers={
                "Host": f"ci-vllm-proxy:{proxy_port}",
                "Content-Type": "application/json",
                "Authorization": "Bearer wrong-key",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.version == 11
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        assert (resp.getheader("Transfer-Encoding") or "").lower() == "chunked"
        streamed = resp.read().decode("utf-8")
        conn.close()
        assert "read_file" in streamed
        assert "app.py" in streamed
        assert "data: [DONE]" in streamed
        assert upstream_hits[-1]["auth"] == "Bearer ci-top-secret-bearer"

        # 3. Valid POST /v1/responses
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/responses",
            body=b'{"model":"qwen3.8","input":"hi"}',
            headers={"Host": "ci-vllm-proxy", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read().decode("utf-8"))["id"] == "resp_1"
        conn.close()

        # 4. Proxy-abuse attempts MUST all return HTTP 403 and NEVER hit upstream
        hits_before_abuse = len(upstream_hits)
        abuse_requests = [
            b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n",
            b"GET /v1/models HTTP/1.1\r\nHost: pypi.org\r\n\r\n",
            b"GET http://pypi.org/v1/models HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
            b"GET /metrics HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
            b"GET /v1/../metrics HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
            b"GET /v1/%2e%2e/metrics HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
            b"GET /v1/models?extra=1 HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
            b"DELETE /v1/models HTTP/1.1\r\nHost: ci-vllm-proxy\r\n\r\n",
        ]
        for raw_req in abuse_requests:
            raw_resp = _raw_http(raw_req)
            status_line = raw_resp.split(b"\r\n", 1)[0]
            assert b" 403 " in status_line, f"Expected 403 for {raw_req!r}, got {status_line!r}"
            assert b"ci-top-secret-bearer" not in raw_resp
        assert len(upstream_hits) == hits_before_abuse

        # 5. Upstream 302 redirect is NEVER followed and Location is NOT leaked
        hits_before_redirect = len(upstream_hits)
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5.0)
        conn.request(
            "GET",
            "/v1/models",
            headers={"Host": "ci-vllm-proxy", "X-Request-Id": "trigger-redirect"},
        )
        resp = conn.getresponse()
        body_text = resp.read().decode("utf-8")
        assert resp.status == 502
        assert resp.getheader("Location") is None
        assert "evil-exfil.example.com" not in body_text
        assert "ci-top-secret-bearer" not in body_text
        conn.close()
        assert len(upstream_hits) == hits_before_redirect + 1
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()


def test_run_docker_task_standalone_isolation_tears_down_container_before_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    patch_file = tmp_path / "patches" / "django__django-10097.patch"

    events: list[str] = []
    captured_popen: dict[str, Any] = {}

    def _fake_start_proxy(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        events.append("start_proxy")
        assert kwargs["upstream_url"] == "https://pod1-8000.proxy.runpod.net/v1"
        assert kwargs["api_key"] == "ci-real-secret"
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-standalone-abcd",
            container_name="ci-proxy-standalone-abcd",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _fake_teardown_proxy(handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        events.append(f"teardown_proxy:{handle.container_name}:{handle.network_name}")
        return {"container_removed": True, "network_removed": True}

    def _fake_remove_container(cname: str, **_kw: Any) -> bool:
        events.append(f"remove_task_container:{cname}")
        return True

    class _FakeDonePopen:
        def __init__(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
            captured_popen["cmd"] = list(cmd)
            captured_popen["env"] = dict(env or {})

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(swebench_task_runner, "start_isolated_proxy", _fake_start_proxy)
    monkeypatch.setattr(swebench_task_runner, "teardown_isolated_proxy", _fake_teardown_proxy)
    monkeypatch.setattr(swebench_task_runner, "force_remove_container", _fake_remove_container)
    monkeypatch.setattr(swebench_task_runner.subprocess, "Popen", _FakeDonePopen)

    rc = swebench_task_runner.run_docker_task(
        instance_id="django__django-10097",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        platform="linux/amd64",
        commandagent_bin=ca_bin,
        prompt_file=prompt,
        config_toml=cfg,
        run_dir=run_dir,
        patch_file=patch_file,
        isolate_network=True,
        host_env={
            "COMMANDINFER_BASE_URL": "https://pod1-8000.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "ci-real-secret",
            "COMMANDINFER_MODEL": "qwen3.8-27b-nvfp4",
        },
    )
    assert rc == 0
    assert events[0] == "start_proxy"
    assert events[1].startswith("remove_task_container:ci-sweb-")
    assert events[2] == "teardown_proxy:ci-proxy-standalone-abcd:ci-net-standalone-abcd"
    assert "--network" in captured_popen["cmd"]
    assert "ci-net-standalone-abcd" in captured_popen["cmd"]
    assert captured_popen["env"]["COMMANDINFER_API_KEY"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert "ci-real-secret" not in json.dumps(captured_popen)
    assert "pod1-8000.proxy.runpod.net" not in json.dumps(captured_popen)


def test_swebench_eval_prepare_pull_and_cleanup_with_network_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "instance_id": "django__django-10097",
                "repo": "django/django",
                "base_commit": "abc123",
                "problem_statement": "Fix bug.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    # prepare --mode docker --isolate-network propagates flags cleanly
    info = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="docker",
        eval_root=eval_root,
        run_name="iso_docker",
        commandagent_bin=ca_bin,
        isolate_network=True,
        proxy_image="python:3.12-slim",
    )
    assert info["isolate_network"] is True
    tasks = batch.load_batch_tasks(Path(info["tasks_path"]))
    assert "--isolate-network" in tasks[0].cmd
    assert "--proxy-image" in tasks[0].cmd and "python:3.12-slim" in tasks[0].cmd

    # --mode host --isolate-network must fail fast
    wt_dir = tmp_path / "wts"
    wt_dir.mkdir()
    with pytest.raises(ValueError, match="--isolate-network"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="host",
            eval_root=eval_root,
            run_name="bad_host_iso",
            commandagent_bin=ca_bin,
            worktrees_dir=wt_dir,
            isolate_network=True,
        )

    # cleanup: removes containers BEFORE networks, and exits non-zero if any network remains
    calls: list[list[str]] = []
    network_removed = {"done": False}

    def _fake_docker_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[:3] == ["docker", "ps", "-aq"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid1\ncid2\n", stderr="")
        if cmd[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid1\ncid2\n", stderr="")
        if cmd[:3] == ["docker", "ps", "-q"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:4] == ["docker", "network", "ls", "-q"]:
            out = "" if network_removed["done"] else "net1\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[:3] == ["docker", "network", "rm"]:
            network_removed["done"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout="net1\n", stderr="")
        raise AssertionError(f"Unexpected docker command: {cmd}")

    monkeypatch.setattr(swebench_eval.subprocess, "run", _fake_docker_run)
    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_docker_run)

    # Dry-run with remaining network must return exit code 1
    rc_dry = swebench_eval.main(["cleanup", "--dry-run"])
    assert rc_dry == 1

    calls.clear()
    # Active cleanup removes containers BEFORE networks and exits 0
    rc_clean = swebench_eval.main(["cleanup"])
    assert rc_clean == 0
    rm_container_idx = next(i for i, c in enumerate(calls) if c[:3] == ["docker", "rm", "-f"])
    rm_network_idx = next(i for i, c in enumerate(calls) if c[:3] == ["docker", "network", "rm"])
    assert rm_container_idx < rm_network_idx

    # Subsequent dry-run sees zero containers and zero networks -> exit 0
    rc_clean_dry = swebench_eval.main(["cleanup", "--dry-run"])
    assert rc_clean_dry == 0


def test_swebench_eval_prompt_style_minimal_vs_thorough(tmp_path: Path) -> None:
    dataset = tmp_path / "swebench_mini.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "instance_id": "pylint-dev__pylint-4970",
                "repo": "pylint-dev/pylint",
                "base_commit": "40cc2ffd",
                "problem_statement": "min-similarity-lines=0 should disable similar check",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    info_min = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="docker",
        eval_root=eval_root,
        run_name="run_min",
        commandagent_bin=ca_bin,
    )
    assert info_min["prompt_style"] == "minimal"
    assert Path(info_min["prompts_dir"]).name == "prompts_docker"
    p_min = (Path(info_min["prompts_dir"]) / "pylint-dev__pylint-4970.txt").read_text(
        encoding="utf-8"
    )
    assert "sibling implementations" not in p_min
    assert "public API or CLI entry point" not in p_min

    # CLI --prompt-style thorough writes to a separate prompts_docker_thorough dir
    rc = swebench_eval.main(
        [
            "prepare",
            "--mode",
            "docker",
            "--dataset",
            str(dataset),
            "--eval-root",
            str(eval_root),
            "--run-name",
            "run_thorough",
            "--commandagent-bin",
            str(ca_bin),
            "--prompt-style",
            "thorough",
        ]
    )
    assert rc == 0
    p_thorough_dir = eval_root / "datasets" / "prompts_docker_thorough"
    p_thorough = (p_thorough_dir / "pylint-dev__pylint-4970.txt").read_text(encoding="utf-8")
    assert "sibling implementations" in p_thorough
    assert "public API or CLI entry point" in p_thorough
    # Original minimal prompt file must remain untouched
    assert (Path(info_min["prompts_dir"]) / "pylint-dev__pylint-4970.txt").read_text(
        encoding="utf-8"
    ) == p_min

    tasks_thorough = batch.load_batch_tasks(eval_root / "datasets" / "tasks_run_thorough.jsonl")
    assert str(p_thorough_dir / "pylint-dev__pylint-4970.txt") in tasks_thorough[0].cmd

    with pytest.raises(ValueError, match="Invalid prompt_style"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="docker",
            eval_root=eval_root,
            run_name="run_bad",
            commandagent_bin=ca_bin,
            prompt_style="unknown",
        )


def test_prepare_and_runner_ultra_plan_run_mode(tmp_path: Path) -> None:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "instance_id": "sphinx-doc__sphinx-7462",
                "repo": "sphinx-doc/sphinx",
                "base_commit": "abc1234",
                "problem_statement": "Empty tuple annotation fails.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    rc = swebench_eval.main(
        [
            "prepare",
            "--mode",
            "docker",
            "--isolate-network",
            "--allow-local-upstream",
            "--dataset",
            str(dataset),
            "--eval-root",
            str(eval_root),
            "--run-name",
            "run_ultra",
            "--commandagent-bin",
            str(ca_bin),
            "--execution-mode",
            "ultra-plan-run",
            "--context-budget",
            "245760",
            "--step-wall-clock-cap-secs",
            "1800",
            "--extra-arg=--offline",
            "--extra-arg=--profile",
            "--extra-arg=generic",
            "--extra-arg=--intent",
            "--extra-arg=fix",
            "--extra-arg=--recovery-plan-auto-runs",
            "--extra-arg=1",
        ]
    )
    assert rc == 0

    cfg_text = (eval_root / "configs" / "run_ultra.config.toml").read_text(encoding="utf-8")
    assert 'planner_provider = "openai-compatible"' in cfg_text
    assert 'planner_model = "${COMMANDINFER_MODEL}"' in cfg_text
    assert "context_budget = 245760" in cfg_text
    assert "step_wall_clock_cap_secs = 1800" in cfg_text

    tasks = batch.load_batch_tasks(eval_root / "datasets" / "tasks_run_ultra.jsonl")
    assert len(tasks) == 1
    cmd = tasks[0].cmd
    assert "--execution-mode" in cmd and "ultra-plan-run" in cmd
    assert "--allow-local-upstream" in cmd

    docker_cmd = swebench_task_runner.build_docker_run_cmd(
        container_name="ci-sweb-sphinx-7462-deadbeef",
        image="swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-7462:latest",
        platform="linux/amd64",
        instance_id="sphinx-doc__sphinx-7462",
        commandagent_bin=ca_bin,
        prompt_file=eval_root / "datasets" / "prompts_docker" / "sphinx-doc__sphinx-7462.txt",
        config_toml=eval_root / "configs" / "run_ultra.config.toml",
        run_dir=eval_root / "runs_run_ultra" / "sphinx-doc__sphinx-7462",
        patch_file=eval_root / "patches_run_ultra" / "sphinx-doc__sphinx-7462.patch",
        container_env={},
        execution_mode="ultra-plan-run",
        extra_commandagent_args=("--offline", "--profile", "generic"),
    )
    assert "ultra-plan-run" in docker_cmd
    assert "--${EXEC_MODE}" in swebench_task_runner.CONTAINER_ENTRYPOINT_SCRIPT

    with pytest.raises(ValueError, match="Invalid execution_mode"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="docker",
            eval_root=eval_root,
            run_name="run_bad_mode",
            commandagent_bin=ca_bin,
            execution_mode="bogus",
        )


# ===========================================================================
# Issue #21: `swebench_eval.py analyze` over repeated, partial and split runs
# ===========================================================================

TASKS = [f"repo__repo-{i}" for i in range(1, 9)]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _summary(
    *, wall: float, cost: float, hit: float, query: float, acc: float, draft: float, gen: int
) -> dict[str, Any]:
    return {
        "wall_s": wall,
        "estimated_cost_usd": cost,
        "stop_reason": "completed",
        "vllm_metrics": {
            "available": True,
            "apc_cache_hit_tokens": hit,
            "apc_cache_query_tokens": query,
            "spec_decode_accepted_tokens": acc,
            "spec_decode_draft_tokens": draft,
            "prompt_tokens": int(query),
            "generation_tokens": gen,
            "num_preemptions": 0,
        },
        "docker_cleanup": {"unstopped_containers": 0, "leftover_networks": []},
    }


def _make_batch(
    bdir: Path,
    statuses: dict[str, str],
    *,
    ended: str = "2026-12-09T10:00:00+00:00",
    summary: dict[str, Any] | None = None,
    proxy_lines: list[str] | None = None,
) -> Path:
    _write_jsonl(
        bdir / "results.jsonl",
        [
            {"id": iid, "status": st, "exit_code": 0 if st == "ok" else 1, "ended_at": ended}
            for iid, st in statuses.items()
        ],
    )
    (bdir / "summary.json").write_text(
        json.dumps(
            summary or _summary(wall=60, cost=1.0, hit=90, query=100, acc=5, draft=10, gen=600)
        ),
        encoding="utf-8",
    )
    (bdir / "logs").mkdir(parents=True, exist_ok=True)
    (bdir / "logs" / "vllm_proxy.stderr.log").write_text(
        "\n".join(proxy_lines or []) + "\n", encoding="utf-8"
    )
    return bdir


def _make_eval(
    path: Path, *, submitted: list[str], resolved: list[str], empty: list[str] = ()
) -> Path:
    path.write_text(
        json.dumps(
            {
                "submitted_ids": list(submitted),
                "resolved_ids": list(resolved),
                "empty_patch_ids": list(empty),
                "error_ids": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def _simple_run(
    tmp: Path,
    label: str,
    resolved: list[str],
    *,
    finished: list[str] = TASKS,
    group: str | None = None,
) -> str:
    bdir = _make_batch(tmp / f"batch_{label}", {t: "ok" for t in finished})
    ev = _make_eval(tmp / f"eval_{label}.json", submitted=TASKS, resolved=resolved)
    spec = f"label={label},batch={bdir},eval={ev}"
    return spec + (f",group={group}" if group else "")


# ---------------------------------------------------------------------------
# AC 1: per-task distribution and flaky set
# ---------------------------------------------------------------------------


def test_analyze_four_runs_distribution_and_flaky_set(tmp_path: Path) -> None:
    t = TASKS
    resolved = {
        "r1": [t[0], t[1], t[2], t[3]],
        "r2": [t[0], t[1], t[2], t[4]],
        "r3": [t[0], t[1], t[5]],
        "r4": [t[0], t[2]],
    }
    specs = [
        swebench_analyze.parse_run_spec(_simple_run(tmp_path, lb, res))
        for lb, res in resolved.items()
    ]
    report = swebench_analyze.analyze(specs)

    dist = report["distribution"]["full"]
    # t0: 4, t1: 3, t2: 3, t3/t4/t5: 1, t6/t7: 0
    assert dist["k_counts"] == {"4": 1, "3": 2, "2": 0, "1": 3, "0": 2}
    assert dist["flaky_ids"] == sorted([t[1], t[2], t[3], t[4], t[5]])
    assert dist["union_resolved"] == 6
    assert dist["mean_resolved_per_run"] == 3.25
    row = next(r for r in report["per_task"] if r["instance_id"] == t[1])
    assert (row["k"], row["n"]) == (3, 4)
    assert report["notices"] == []

    md = swebench_analyze.format_analysis_markdown(report)
    assert "| 4 of 4 | 1 |" in md
    assert "| flaky (0 < k < N) | 5 |" in md
    assert "11 repeats" in md


# ---------------------------------------------------------------------------
# AC 2: complete vs partial run
# ---------------------------------------------------------------------------


def test_analyze_compare_complete_vs_partial_uses_shared_finished_tasks(tmp_path: Path) -> None:
    t = TASKS
    full = _simple_run(tmp_path, "full", [t[0], t[1], t[2], t[3], t[4], t[5]])
    # Partial run: stopped after 4 tasks (one aborted, three unstarted). The eval JSON was built from
    # all 8 submitted ids, so the unstarted tasks show up as unresolved there.
    bdir = _make_batch(
        tmp_path / "batch_part",
        {t[0]: "ok", t[1]: "ok", t[2]: "failed", t[3]: "ok", t[4]: "aborted"},
    )
    ev = _make_eval(
        tmp_path / "eval_part.json", submitted=TASKS, resolved=[t[0], t[1], t[3]], empty=t[4:]
    )
    part = f"label=part,batch={bdir},eval={ev}"

    report = swebench_analyze.analyze(
        [swebench_analyze.parse_run_spec(full), swebench_analyze.parse_run_spec(part)],
        compares=["full:part"],
    )
    c = report["comparisons"][0]["by_subset"]["full"]
    assert c["method"] == "mcnemar_exact"
    assert c["shared_finished_tasks"] == 4
    assert c["dropped_unfinished_tasks"] == 4
    assert (c["a_resolved"], c["b_resolved"]) == (4, 3)
    assert (c["only_a"], c["only_b"]) == (1, 0)
    assert c["incomplete_runs"] == ["part"]

    part_fig = next(r for r in report["runs"] if r["label"] == "part")["figures"]["full"]
    assert part_fig == {
        "tasks": 8,
        "finished": 4,
        "unfinished": 4,
        "resolved": 3,
        "resolved_rate_of_finished": 0.75,
        "empty_patches": 0,
    }
    md = swebench_analyze.format_analysis_markdown(report)
    head = md.split("## Runs")[0]
    assert "Incomplete runs" in head and "part finished 4 of 8" in head
    assert "**Incomplete:** part" in md
    assert "| full | 4 of 8 | 4 | 4 | 3 |" in md


# ---------------------------------------------------------------------------
# AC 3: one run split over two batch directories == same data in one
# ---------------------------------------------------------------------------


def test_analyze_split_batches_match_single_batch(tmp_path: Path) -> None:
    t = TASKS
    proxy_1 = [
        "[vllm_proxy] OK 200 method=POST path=/v1/chat/completions sse=true ms=10",
        "[vllm_proxy] REJECT 403 method=GET path=/admin",
        '[vllm_proxy] "GET /admin HTTP/1.1" 403 -',
        "[vllm_proxy] UPSTREAM_TIMEOUT phase=response ms=3000 reused=true method=POST path=/v1/kev/score_spans",
    ]
    proxy_2 = [
        "[vllm_proxy] UPSTREAM_ERROR phase=stream ms=95000 reused=false method=POST path=/v1/chat/completions",
        "[vllm_proxy] REJECT 403 reason=host method=POST path=/v1/chat/completions",
    ]
    s1 = _summary(wall=100, cost=1.0, hit=80, query=100, acc=30, draft=60, gen=1000)
    s2 = _summary(wall=50, cost=0.5, hit=45, query=50, acc=10, draft=40, gen=500)
    part1 = {t[0]: "ok", t[1]: "failed", t[2]: "aborted", t[3]: "ok", t[4]: "aborted"}
    part2 = {t[2]: "ok", t[4]: "failed", t[5]: "ok", t[6]: "ok", t[7]: "failed"}
    b1 = _make_batch(
        tmp_path / "b1", part1, ended="2026-12-09T10:00:00+00:00", summary=s1, proxy_lines=proxy_1
    )
    b2 = _make_batch(
        tmp_path / "b2", part2, ended="2026-12-09T12:00:00+00:00", summary=s2, proxy_lines=proxy_2
    )

    # Same data as a single batch directory: final rows only, summed counters, concatenated proxy log.
    merged = {**{k: v for k, v in part1.items() if v != "aborted"}, **part2}
    s_one = _summary(wall=150, cost=1.5, hit=125, query=150, acc=40, draft=100, gen=1500)
    one = _make_batch(tmp_path / "one", merged, summary=s_one, proxy_lines=proxy_1 + proxy_2)

    ev = _make_eval(
        tmp_path / "eval.json", submitted=TASKS, resolved=[t[0], t[2], t[5]], empty=[t[7]]
    )
    split_spec = swebench_analyze.parse_run_spec(f"label=split,batch={b1},batch={b2},eval={ev}")
    one_spec = swebench_analyze.parse_run_spec(f"label=one,batch={one},eval={ev}")
    report = swebench_analyze.analyze([split_spec, one_spec], compares=["split:one"])
    split, single = report["runs"]

    assert split["reran_ids"] == sorted([t[2], t[4]])
    assert split["status_counts"] == single["status_counts"] == {"ok": 5, "failed": 3}
    assert split["figures"] == single["figures"]
    assert split["figures"]["full"]["finished"] == 8
    assert report["notices"] == []

    keys = [
        "wall_s",
        "estimated_cost_usd",
        "apc_hit_rate",
        "mtp_acceptance_rate",
        "effective_output_tps",
        "generation_tokens",
    ]
    assert {k: split["batch_metrics"][k] for k in keys} == {
        k: single["batch_metrics"][k] for k in keys
    }
    assert split["batch_metrics"]["apc_hit_rate"] == round(125 / 150, 4)
    assert split["batch_metrics"]["effective_output_tps"] == 10.0

    iso_split = split["proxy"]
    iso_one = single["proxy"]
    for key in (
        "proxy_rejected_403",
        "proxy_upstream_error",
        "proxy_upstream_timeout",
        "proxy_upstream_error_kev_lane",
    ):
        assert iso_split[key] == iso_one[key]
    assert (
        iso_split["proxy_rejected_403"],
        iso_split["proxy_upstream_error"],
        iso_split["proxy_upstream_timeout"],
    ) == (2, 1, 1)
    assert iso_split["proxy_logs"] == 2

    c = report["comparisons"][0]["by_subset"]["full"]
    assert (c["shared_finished_tasks"], c["only_a"], c["only_b"]) == (8, 0, 0)


# ---------------------------------------------------------------------------
# AC 5: --exclude-ids prints full and reduced figures side by side
# ---------------------------------------------------------------------------


def test_analyze_exclude_ids_shows_full_and_reduced_side_by_side(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    t = TASKS
    a = _simple_run(tmp_path, "a", [t[0], t[1], t[2]], group="ga")
    b = _simple_run(tmp_path, "b", [t[0], t[3]], group="gb")
    excl = tmp_path / "hard.txt"
    excl.write_text(f"# gold-coupled tasks\n{t[2]}\n{t[3]}  # comment\n\n", encoding="utf-8")

    rc = swebench_eval.main(
        [
            "analyze",
            "--run",
            a,
            "--run",
            b,
            "--compare",
            "a:b",
            "--exclude-ids",
            str(excl),
            "--per-task",
            "none",
        ]
    )
    assert rc == 0
    md = capsys.readouterr().out
    assert "Resolved / finished (full, 8) | Resolved / finished (excl:hard.txt, 6)" in md
    assert "| a | ga | 1 | 3 / 8 | 2 / 6 |" in md
    assert "| b | gb | 1 | 2 / 8 | 1 / 6 |" in md
    assert "| full | 8 of 8 | 0 | 3 | 2 |" in md
    assert "| excl:hard.txt | 6 of 6 | 0 | 2 | 1 |" in md

    report = swebench_analyze.analyze(
        [swebench_analyze.parse_run_spec(a), swebench_analyze.parse_run_spec(b)],
        exclude_files=[excl],
    )
    assert [s["tasks"] for s in report["subsets"]] == [8, 6]
    assert report["distribution"]["full"]["flaky_count"] == 3
    assert report["distribution"]["excl:hard.txt"]["flaky_count"] == 1


# ---------------------------------------------------------------------------
# Statistics, group comparison, input handling
# ---------------------------------------------------------------------------


def test_mcnemar_and_permutation_p_values() -> None:
    assert swebench_analyze.mcnemar_exact(0, 0) == 1.0
    assert round(swebench_analyze.mcnemar_exact(11, 9), 4) == 0.8238
    assert round(swebench_analyze.mcnemar_exact(10, 0), 6) == round(2 / 1024, 6)
    assert swebench_analyze.sign_flip_permutation_p([0, 0]) == 1.0
    # Four equal positive differences: only all-plus / all-minus reach |S| = 4.
    assert swebench_analyze.sign_flip_permutation_p([1, 1, 1, 1]) == 2 / 16
    assert swebench_analyze.sign_flip_permutation_p([2, -2]) == 1.0


def test_analyze_group_comparison_is_task_level_not_pooled(tmp_path: Path) -> None:
    t = TASKS
    specs = [
        _simple_run(tmp_path, "a1", [t[0]], group="A"),
        _simple_run(tmp_path, "a2", [t[0], t[1]], group="A"),
        _simple_run(tmp_path, "b1", [t[0], t[1], t[2], t[3]], group="B"),
        _simple_run(tmp_path, "b2", [t[0], t[1], t[2], t[3]], group="B"),
    ]
    report = swebench_analyze.analyze(
        [swebench_analyze.parse_run_spec(s) for s in specs], compares=["A:B"]
    )
    c = report["comparisons"][0]["by_subset"]["full"]
    assert c["method"] == "task_level_paired"
    assert (c["a_mean_resolved_per_run"], c["b_mean_resolved_per_run"]) == (1.5, 4.0)
    assert (c["tasks_b_higher"], c["tasks_a_higher"], c["tasks_equal"]) == (3, 0, 5)
    assert c["sign_test_p"] == 0.25
    assert c["permutation_p"] == 0.25
    assert [(p["a"], p["b"]) for p in c["paired_by_order"]] == [("a1", "b1"), ("a2", "b2")]


def test_run_spec_and_manifest_parsing(tmp_path: Path) -> None:
    spec = swebench_analyze.parse_run_spec(
        "label=B1,group=B,batch=/x/b1,batch=/x/b2,runs=/x/r,eval=/x/e.json,reports=/x/l"
    )
    assert spec.batch_dirs == [Path("/x/b1"), Path("/x/b2")]
    assert (spec.group, spec.runs_dir, spec.eval_json, spec.reports_dir) == (
        "B",
        Path("/x/r"),
        Path("/x/e.json"),
        Path("/x/l"),
    )
    with pytest.raises(ValueError, match="Unknown --run key"):
        swebench_analyze.parse_run_spec("label=x,patches=/p")
    with pytest.raises(ValueError, match="no label"):
        swebench_analyze.parse_run_spec("batch=/p")

    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "label": "A1",
                        "group": "A",
                        "batch_dirs": ["b1", "/abs/b2"],
                        "eval_json": "e.json",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (m,) = swebench_analyze.load_run_manifest(manifest)
    assert m.batch_dirs == [tmp_path / "b1", Path("/abs/b2")]
    assert m.eval_json == tmp_path / "e.json"

    a = _simple_run(tmp_path, "a", [TASKS[0]])
    with pytest.raises(ValueError, match="matches no run"):
        swebench_analyze.analyze([swebench_analyze.parse_run_spec(a)], compares=["a:zzz"])


# ---------------------------------------------------------------------------
# AC 4: three-way failure split from per-instance report.json
# ---------------------------------------------------------------------------


def _events(stop_reason: str, commands: list[tuple[str, str | None]] = ()) -> list[dict[str, Any]]:
    evs: list[dict[str, Any]] = [{"event": "run_start"}]
    for cmd, status in commands:
        evs.append({"event": "provider_request"})
        evs.append(
            {"event": "runtime_bash_policy", "command_summary": cmd, "blocked": status is None}
        )
        if status is None:
            evs.append({"event": "tool_policy_error", "name": "Bash"})
        else:
            evs.append({"event": "tool_execute", "name": "Bash", "status": status})
    evs.append({"event": "run_stop", "stop_reason": stop_reason})
    return evs


def _write_report(
    reports: Path, iid: str, *, f2p_fail: list[str], p2p_fail: list[str], applied: bool = True
) -> None:
    d = reports / "model-x" / iid
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(
        json.dumps(
            {
                iid: {
                    "patch_successfully_applied": applied,
                    "resolved": False,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": [], "failure": f2p_fail},
                        "PASS_TO_PASS": {"success": ["ok_test"], "failure": p2p_fail},
                    },
                }
            }
        ),
        encoding="utf-8",
    )


def test_analyze_failure_split_matches_hand_labelled_reports(tmp_path: Path) -> None:
    t = TASKS
    # Run "good" resolves t0..t5; run "bad" fails t0..t5 in hand-labelled ways, and t6/t7 fail in both.
    good = _simple_run(tmp_path, "good", t[:6])
    reports = tmp_path / "reports_bad"
    labels = {
        t[0]: "empty",
        t[1]: "breaks_pass_to_pass",
        t[2]: "breaks_pass_to_pass",  # also fails FAIL_TO_PASS; breaking PASS_TO_PASS wins
        t[3]: "fails_only_fail_to_pass",
        t[4]: "other",  # patch did not apply
        t[5]: "no_report",
    }
    _write_report(reports, t[1], f2p_fail=[], p2p_fail=["test_a"])
    _write_report(reports, t[2], f2p_fail=["test_b"], p2p_fail=["test_c"])
    _write_report(reports, t[3], f2p_fail=["test_d"], p2p_fail=[])
    _write_report(reports, t[4], f2p_fail=[], p2p_fail=[], applied=False)
    _write_report(reports, t[6], f2p_fail=["x"], p2p_fail=[])
    bdir = _make_batch(tmp_path / "batch_bad", {x: "ok" for x in TASKS})
    ev = _make_eval(tmp_path / "eval_bad.json", submitted=TASKS, resolved=[], empty=[t[0]])
    bad = f"label=bad,batch={bdir},eval={ev},reports={reports}"

    report = swebench_analyze.analyze(
        [swebench_analyze.parse_run_spec(good), swebench_analyze.parse_run_spec(bad)]
    )
    split = report["runs"][1]["mechanisms"]["failures_solved_elsewhere"]
    got = {iid: kind for kind, ids in split["ids"].items() for iid in ids}
    assert got == labels
    assert split["total"] == 6  # t6 / t7 are unresolved everywhere, so not counted
    assert (split["empty"], split["breaks_pass_to_pass"], split["fails_only_fail_to_pass"]) == (
        1,
        2,
        1,
    )
    md = swebench_analyze.format_analysis_markdown(report)
    assert "| bad | 6 | 1 | 2 | 1 | 1 | 1 |" in md


# ---------------------------------------------------------------------------
# AC 6: isolation audit never reads status ok as a connection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        ("curl -s https://example.com || echo offline", "swallowed"),
        ("timeout 8 curl -sI https://github.com 2>&1 | head -3", "swallowed"),
        ("cd /testbed && curl -s https://x/y -o /tmp/x; echo exit=$?", "swallowed"),
        ('echo "$(curl -s https://x)"', "swallowed"),
        ("cd /testbed && timeout 10 curl -sf https://x/y -o /tmp/y", "plain"),
        ("curl -s https://x && echo fetched", "plain"),
        ("wget -q https://x >/dev/null 2>&1", "plain"),
        ("FOO=1 sudo -E wget https://x &> /tmp/log", "plain"),
        ("echo 'curl https://x || true'", None),
        ("grep -rn curl src/ | head", None),
    ],
)
def test_classify_net_command_shapes(cmd: str, expected: str | None) -> None:
    assert swebench_analyze.classify_net_command(cmd) == expected


def test_analyze_isolation_audit_counts_swallowed_curl_without_claiming_connection(
    tmp_path: Path,
) -> None:
    t = TASKS
    runs = tmp_path / "runs"
    _write_jsonl(
        runs / t[0] / "events.jsonl",
        _events(
            "completed",
            [("timeout 8 curl -sI https://code.djangoproject.com 2>&1 || echo offline", "ok")],
        ),
    )
    _write_jsonl(
        runs / t[1] / "events.jsonl",
        _events(
            "network/setup command blocked in offline mode",
            [
                ("curl -s https://api.github.com/x", None),
                ("cd /testbed && curl -sf https://x -o y", "ok"),
            ],
        ),
    )
    _write_jsonl(
        runs / t[2] / "events.jsonl",
        _events("budget_exhausted: x", [("python -m pytest -q", "ok")]),
    )
    bdir = _make_batch(
        tmp_path / "batch",
        {x: "ok" for x in TASKS[:3]},
        proxy_lines=["[vllm_proxy] REJECT 403 method=CONNECT path=github.com:443"],
    )
    ev = _make_eval(
        tmp_path / "eval.json", submitted=TASKS[:3], resolved=[t[0]], empty=[t[1], t[2]]
    )
    spec = swebench_analyze.parse_run_spec(f"label=iso,batch={bdir},runs={runs},eval={ev}")
    report = swebench_analyze.analyze([spec])

    mech = report["runs"][0]["mechanisms"]
    iso = mech["isolation"]
    assert iso["net_cmd_status_ok_swallowed"] == 1
    assert iso["net_cmd_status_ok_plain"] == 1
    assert iso["net_cmd_status_ok_plain_ids"] == [t[1]]
    assert iso["net_cmd_not_executed"] == 1
    assert iso["proxy_rejected_403"] == 1
    assert mech["net_attempt_trajectories"] == 2
    assert mech["empty_by_stop"] == {"offline": 1, "budget": 1}
    assert [a["instance_id"] for a in mech["abnormal_stops"]] == [t[1]]
    assert mech["abnormal_stops"][0]["patch_left"] is False

    # No field or text may present a status-ok network command as a successful connection.
    text = json.dumps(report) + swebench_analyze.format_analysis_markdown(report)
    assert "direct_net_ok" not in text
    assert "net_ok" not in text.replace("net_cmd_status_ok", "")
    assert "neither confirm nor rule out a connection" in text


# ---------------------------------------------------------------------------
# Issue #22: `--retry-empty-patch` (runner tests use a fake docker binary)
# ---------------------------------------------------------------------------

FAKE_DOCKER_SCRIPT = r"""
import json, os, signal, sys, time
from pathlib import Path

here = Path(__file__).resolve().parent
args = sys.argv[1:]
with (here / "calls.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\n")
sub = args[0] if args else ""

if sub == "run":
    scenario = json.loads((here / "scenario.json").read_text(encoding="utf-8"))
    counter = here / "counter.txt"
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    step = scenario[min(n, len(scenario) - 1)]
    (here / "run.pid").write_text(str(os.getpid()))
    mounts = {}
    for i, a in enumerate(args):
        if a == "-v":
            host, _, rest = args[i + 1].partition(":")
            mounts[rest.split(":")[0]] = Path(host)
    dd = args.index("--")
    patch_name = args[dd + 4]
    run_dir, patch_dir = mounts["/out/run"], mounts["/out/patches"]
    events = [{"event": "run_start", "attempt_marker": n + 1}]
    events += [{"event": "provider_response", "tool_calls": 1}] * step.get("model_calls", 0)
    if step.get("write_events", True):
        (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (run_dir / "summary.md").write_text(f"attempt {n + 1}\n", encoding="utf-8")
    if step.get("sleep"):
        time.sleep(step["sleep"])
    if step.get("write_patch", True):
        (patch_dir / patch_name).write_text(step.get("patch", ""), encoding="utf-8")
    sys.exit(step.get("rc", 0))

if sub == "rm":
    pid_file = here / "run.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), signal.SIGTERM)
        except (OSError, ValueError):
            pass
        pid_file.unlink()
sys.exit(0)
"""


def _fake_docker_env(tmp_path: Path, scenario: list[dict[str, Any]]) -> dict[str, Any]:
    fake_dir = tmp_path / "fake_docker"
    fake_dir.mkdir()
    script = fake_dir / "fake_docker.py"
    script.write_text(FAKE_DOCKER_SCRIPT, encoding="utf-8")
    docker_bin = fake_dir / "docker"
    docker_bin.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n', encoding="utf-8")
    docker_bin.chmod(0o755)
    (fake_dir / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")

    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix bug", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")
    return {
        "fake_dir": fake_dir,
        "docker_bin": docker_bin,
        "ca_bin": ca_bin,
        "prompt": prompt,
        "cfg": cfg,
        "run_dir": tmp_path / "runs" / "django__django-10097",
        "patch_file": tmp_path / "patches" / "django__django-10097.patch",
    }


def _fake_docker_runs(fx: Mapping[str, Any]) -> list[list[str]]:
    calls_path = fx["fake_dir"] / "calls.jsonl"
    if not calls_path.exists():
        return []
    calls = [
        json.loads(line)
        for line in calls_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [c for c in calls if c and c[0] == "run"]


def _run_runner_main(fx: Mapping[str, Any], *extra: str) -> int:
    return swebench_task_runner.main(
        [
            "--mode",
            "docker",
            "--instance-id",
            "django__django-10097",
            "--commandagent-bin",
            str(fx["ca_bin"]),
            "--prompt-file",
            str(fx["prompt"]),
            "--config-toml",
            str(fx["cfg"]),
            "--run-dir",
            str(fx["run_dir"]),
            "--patch-file",
            str(fx["patch_file"]),
            "--docker-bin",
            str(fx["docker_bin"]),
            *extra,
        ]
    )


PATCH_TEXT = "diff --git a/foo.py b/foo.py\n+fixed\n"


def _attempts(fx: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads((fx["run_dir"] / "attempts.json").read_text(encoding="utf-8"))


def test_retry_empty_patch_default_zero_keeps_single_attempt_layout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 1: default 0 -> one container, no attempts.json, no attempt dirs, unchanged summary line.
    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 3}])
    assert _run_runner_main(fx) == 0
    assert len(_fake_docker_runs(fx)) == 1
    assert sorted(p.name for p in fx["run_dir"].iterdir()) == ["events.jsonl", "summary.md"]
    err = capsys.readouterr().err
    assert "attempts=" not in err and "attempt=" not in err
    assert "patch_bytes=0" in err


def test_retry_empty_patch_retries_once_and_archives_first_attempt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 2 + AC 5
    fx = _fake_docker_env(
        tmp_path, [{"patch": "", "model_calls": 4}, {"patch": PATCH_TEXT, "model_calls": 6}]
    )
    assert _run_runner_main(fx, "--retry-empty-patch", "1") == 0

    runs = _fake_docker_runs(fx)
    assert len(runs) == 2
    names = [r[r.index("--name") + 1] for r in runs]
    assert names[0] != names[1]  # a new container for the retry
    assert (
        runs[0][runs[0].index("bash") :] == runs[1][runs[1].index("bash") :]
    )  # same prompt and settings

    run_dir = fx["run_dir"]
    first = run_dir / "attempt-1"
    assert sorted(p.name for p in first.iterdir()) == ["events.jsonl", "summary.md"]
    assert '"attempt_marker": 1' in (first / "events.jsonl").read_text(encoding="utf-8")
    assert '"attempt_marker": 2' in (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert fx["patch_file"].read_text(encoding="utf-8") == PATCH_TEXT

    a = _attempts(fx)
    assert a["attempts"] == 2 and a["retried"] is True and a["recovered"] is True
    assert a["no_retry_reason"] is None
    assert a["final_patch_bytes"] == len(PATCH_TEXT)
    assert [(x["rc"], x["patch_bytes"], x["model_calls"]) for x in a["per_attempt"]] == [
        (0, 0, 4),
        (0, len(PATCH_TEXT), 6),
    ]
    assert a["per_attempt"][0]["archived_to"] == "attempt-1"

    err = capsys.readouterr().err
    assert "attempt=1" in err and "attempt=2" in err
    assert f"patch_bytes={len(PATCH_TEXT)} attempts=2" in err
    assert "kev_session=" not in err
    assert all("kev_session_id" not in x for x in a["per_attempt"])


def test_kev_session_id_unique_per_retry_attempt_logged_and_deleted_best_effort(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Issue #35 AC #2, #5, #6: retry attempts get distinct KEV_SESSION_ID values,
    # both are logged in stderr & attempts.json, and best-effort DELETE runs in finally
    # without failing the task even when DELETE returns HTTP 500.
    import re
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen_deletes: list[str] = []

    class _StubKevServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_DELETE(self) -> None:
            seen_deletes.append(self.path)
            # 1st attempt DELETE succeeds (200), 2nd attempt DELETE fails (500) -> task rc stays 0
            status = 200 if len(seen_deletes) == 1 else 500
            body = b'{"ok":true}' if status == 200 else b'{"error":"simulated"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _StubKevServer)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("KEV_ENABLED", "true")
        monkeypatch.setenv("KEV_UPSTREAM_URL", f"http://127.0.0.1:{port}")
        monkeypatch.delenv("KEV_SESSION_ID", raising=False)

        fx = _fake_docker_env(
            tmp_path, [{"patch": "", "model_calls": 3}, {"patch": PATCH_TEXT, "model_calls": 4}]
        )
        assert _run_runner_main(fx, "--retry-empty-patch", "1") == 0
    finally:
        srv.shutdown()
        srv.server_close()

    runs = _fake_docker_runs(fx)
    assert len(runs) == 2

    def _extract_env(argv: list[str], key: str) -> str:
        prefix = f"{key}="
        for idx, tok in enumerate(argv):
            if tok == "-e" and idx + 1 < len(argv) and argv[idx + 1].startswith(prefix):
                return argv[idx + 1][len(prefix) :]
        raise AssertionError(f"missing {key} in {argv}")

    sid1 = _extract_env(runs[0], "KEV_SESSION_ID")
    sid2 = _extract_env(runs[1], "KEV_SESSION_ID")
    name1 = runs[0][runs[0].index("--name") + 1]
    name2 = runs[1][runs[1].index("--name") + 1]
    assert sid1 != sid2
    assert sid1.startswith("django__django-10097-")
    assert sid2.startswith("django__django-10097-")
    assert re.match(r"^[A-Za-z0-9._-]{1,128}$", sid1)
    assert re.match(r"^[A-Za-z0-9._-]{1,128}$", sid2)
    # Session ID shares the per-container 8-hex suffix
    assert sid1.rsplit("-", 1)[1] == name1.rsplit("-", 1)[1]
    assert sid2.rsplit("-", 1)[1] == name2.rsplit("-", 1)[1]

    a = _attempts(fx)
    assert [x["kev_session_id"] for x in a["per_attempt"]] == [sid1, sid2]

    err = capsys.readouterr().err
    assert f"kev_session={sid1}" in err
    assert f"kev_session={sid2}" in err

    assert seen_deletes == [f"/v1/kev/sessions/{sid1}", f"/v1/kev/sessions/{sid2}"]


def test_kev_explicit_session_id_is_forwarded_and_not_deleted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Issue #35 AC #3: caller-supplied KEV_SESSION_ID is forwarded unchanged and owned by caller.
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen_deletes: list[str] = []

    class _StubKevServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_DELETE(self) -> None:
            seen_deletes.append(self.path)
            self.send_response(200)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _StubKevServer)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("KEV_ENABLED", "true")
        monkeypatch.setenv("KEV_UPSTREAM_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("KEV_SESSION_ID", "caller-owned-session-99")

        fx = _fake_docker_env(tmp_path, [{"patch": PATCH_TEXT, "model_calls": 2}])
        assert _run_runner_main(fx) == 0
    finally:
        srv.shutdown()
        srv.server_close()

    runs = _fake_docker_runs(fx)
    assert len(runs) == 1
    assert "KEV_SESSION_ID=caller-owned-session-99" in runs[0]
    err = capsys.readouterr().err
    assert "kev_session=caller-owned-session-99" in err
    assert seen_deletes == []


def test_retry_empty_patch_stops_at_limit_and_submits_empty_patch(tmp_path: Path) -> None:
    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 2}])
    assert _run_runner_main(fx, "--retry-empty-patch", "1") == 0
    assert len(_fake_docker_runs(fx)) == 2
    a = _attempts(fx)
    assert a["attempts"] == 2 and a["recovered"] is False
    assert a["no_retry_reason"] == "retry_limit"
    assert fx["patch_file"].stat().st_size == 0
    assert (fx["run_dir"] / "attempt-1" / "events.jsonl").is_file()
    assert not (fx["run_dir"] / "attempt-2").exists()


def test_retry_empty_patch_never_retries_non_empty_patch(tmp_path: Path) -> None:
    # AC 3
    fx = _fake_docker_env(tmp_path, [{"patch": PATCH_TEXT, "model_calls": 1, "rc": 1}])
    assert _run_runner_main(fx, "--retry-empty-patch", "3") == 1
    assert len(_fake_docker_runs(fx)) == 1
    a = _attempts(fx)
    assert a["attempts"] == 1 and a["retried"] is False and a["no_retry_reason"] is None
    assert not (fx["run_dir"] / "attempt-1").exists()


def test_retry_empty_patch_never_retries_timed_out_attempt(tmp_path: Path) -> None:
    # AC 4 (timeout): the container is stopped by --container-timeout.
    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 2, "sleep": 30}])
    assert _run_runner_main(fx, "--retry-empty-patch", "1", "--container-timeout", "0.5") == 124
    assert len(_fake_docker_runs(fx)) == 1
    assert _attempts(fx)["no_retry_reason"] == "timeout"


@pytest.mark.parametrize("rc", [130, 143])
def test_retry_empty_patch_never_retries_interrupted_exit_code(tmp_path: Path, rc: int) -> None:
    # AC 4 (interrupted, by exit code)
    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 2, "rc": rc}])
    assert _run_runner_main(fx, "--retry-empty-patch", "1") == rc
    assert len(_fake_docker_runs(fx)) == 1
    assert _attempts(fx)["no_retry_reason"] == "interrupted"


def test_retry_empty_patch_never_retries_after_sigterm(tmp_path: Path) -> None:
    # AC 4 (interrupted, by a real SIGTERM to the runner during the attempt)
    import os
    import signal
    import threading

    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 2, "sleep": 30}])
    timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        rc = _run_runner_main(fx, "--retry-empty-patch", "1")
    finally:
        timer.cancel()
    assert rc == 143
    assert len(_fake_docker_runs(fx)) == 1
    assert _attempts(fx)["no_retry_reason"] == "interrupted"


@pytest.mark.parametrize(
    "step",
    [
        {"patch": "", "model_calls": 0},  # agent started but never completed a model call
        {"rc": 125, "write_events": False, "write_patch": False},  # docker run itself failed
    ],
)
def test_retry_empty_patch_does_not_retry_without_model_call(
    tmp_path: Path, step: dict[str, Any]
) -> None:
    # AC 8
    fx = _fake_docker_env(tmp_path, [step, {"patch": PATCH_TEXT, "model_calls": 1}])
    _run_runner_main(fx, "--retry-empty-patch", "1")
    assert len(_fake_docker_runs(fx)) == 1
    a = _attempts(fx)
    assert a["no_retry_reason"] == "no_model_call"
    assert a["per_attempt"][0]["model_calls"] == 0


def test_count_model_calls_and_no_retry_reason_order(tmp_path: Path) -> None:
    ev = tmp_path / "events.jsonl"
    ev.write_text(
        '{"event":"provider_request"}\n{"event":"provider_response"}\nnot json provider_response\n'
        '{"event":"provider_response","x":1}\n{"event":"tool_execute","name":"provider_response"}\n',
        encoding="utf-8",
    )
    assert swebench_task_runner.count_model_calls(ev) == 2
    assert swebench_task_runner.count_model_calls(tmp_path / "missing.jsonl") == 0
    reason = swebench_task_runner.empty_patch_no_retry_reason
    assert reason(rc=0, model_calls=1, retries_made=0, max_retries=1) is None
    assert (
        reason(rc=1, model_calls=1, retries_made=0, max_retries=1) is None
    )  # agent error exit still retried
    assert reason(rc=143, model_calls=0, retries_made=0, max_retries=1) == "interrupted"
    assert reason(rc=124, model_calls=0, retries_made=0, max_retries=1) == "timeout"
    assert reason(rc=0, model_calls=0, retries_made=0, max_retries=1) == "no_model_call"
    assert reason(rc=0, model_calls=5, retries_made=1, max_retries=1) == "retry_limit"


def test_retry_empty_patch_rejected_for_host_and_mount_worktree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 9 (runner side): returns 2 without starting anything.
    fx = _fake_docker_env(tmp_path, [{"patch": "", "model_calls": 1}])
    wt = tmp_path / "wt"
    wt.mkdir()
    assert (
        _run_runner_main(fx, "--retry-empty-patch", "1", "--worktree", str(wt), "--mount-worktree")
        == 2
    )
    rc_host = swebench_task_runner.main(
        [
            "--mode",
            "host",
            "--instance-id",
            "django__django-10097",
            "--commandagent-bin",
            str(fx["ca_bin"]),
            "--prompt-file",
            str(fx["prompt"]),
            "--run-dir",
            str(fx["run_dir"]),
            "--patch-file",
            str(fx["patch_file"]),
            "--worktree",
            str(wt),
            "--retry-empty-patch",
            "1",
        ]
    )
    assert rc_host == 2
    assert _run_runner_main(fx, "--retry-empty-patch", "-1") == 2
    assert _fake_docker_runs(fx) == []
    assert "--retry-empty-patch" in capsys.readouterr().err


def _retry_dataset(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(
        "".join(
            json.dumps(
                {
                    "instance_id": iid,
                    "repo": "django/django",
                    "base_commit": "abc",
                    "problem_statement": "Fix.",
                }
            )
            + "\n"
            for iid in ("django__django-10097", "django__django-11099")
        ),
        encoding="utf-8",
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    return dataset, ca_bin


def test_prepare_retry_empty_patch_flag_info_and_timeouts(tmp_path: Path) -> None:
    # AC 6 (+ AC 1 for prepare: default adds nothing to the commands)
    dataset, ca_bin = _retry_dataset(tmp_path)
    common = {
        "dataset_path": dataset,
        "mode": "docker",
        "eval_root": tmp_path / "er",
        "commandagent_bin": ca_bin,
    }

    base = swebench_eval.prepare_run(run_name="base", task_timeout=600.0, **common)
    assert base["retry_empty_patch"] == 0
    for t in batch.load_batch_tasks(Path(base["tasks_path"])):
        assert "--retry-empty-patch" not in t.cmd
        assert t.timeout_s == 600.0

    info = swebench_eval.prepare_run(
        run_name="retry", task_timeout=600.0, retry_empty_patch=1, **common
    )
    assert info["retry_empty_patch"] == 1
    tasks = batch.load_batch_tasks(Path(info["tasks_path"]))
    assert len(tasks) == 2
    for t in tasks:
        i = t.cmd.index("--retry-empty-patch")
        assert t.cmd[i + 1] == "1"
        # per-attempt limit unchanged; outer batch timeout covers both attempts
        assert t.cmd[t.cmd.index("--container-timeout") + 1] == "585"
        assert t.timeout_s == 1200.0


def test_prepare_retry_empty_patch_rejects_unsupported_combinations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 9 (prepare side)
    dataset, ca_bin = _retry_dataset(tmp_path)
    wts = tmp_path / "wts"
    for iid in ("django__django-10097", "django__django-11099"):
        (wts / iid).mkdir(parents=True)
    common = {
        "dataset_path": dataset,
        "eval_root": tmp_path / "er",
        "commandagent_bin": ca_bin,
        "retry_empty_patch": 1,
    }

    with pytest.raises(ValueError, match="--retry-empty-patch.*--mode docker"):
        swebench_eval.prepare_run(
            mode="host", run_name="h", worktrees_dir=wts, verify_clean_worktrees=False, **common
        )
    with pytest.raises(ValueError, match="--retry-empty-patch.*--mount-worktree"):
        swebench_eval.prepare_run(
            mode="docker", run_name="m", worktrees_dir=wts, mount_worktree=True, **common
        )
    with pytest.raises(ValueError, match="--retry-empty-patch.*--samples"):
        swebench_eval.prepare_run(mode="docker", run_name="s", samples=2, **common)

    for extra in (
        ["--mode", "host", "--worktrees-dir", str(wts)],
        ["--mode", "docker", "--worktrees-dir", str(wts), "--mount-worktree"],
    ):
        with pytest.raises(SystemExit) as exc:
            swebench_eval.main(
                [
                    "prepare",
                    "--dataset",
                    str(dataset),
                    "--eval-root",
                    str(tmp_path / "er"),
                    "--run-name",
                    "cli",
                    "--commandagent-bin",
                    str(ca_bin),
                    "--retry-empty-patch",
                    "1",
                    *extra,
                ]
            )
        assert exc.value.code == 2
        assert (
            "--retry-empty-patch > 0 is only supported with --mode docker"
            in capsys.readouterr().err
        )


def test_analyze_reports_retried_and_recovered_counts(tmp_path: Path) -> None:
    # AC 7
    t = TASKS
    bdir = _make_batch(tmp_path / "batch_r", {x: "ok" for x in t})
    ev = _make_eval(
        tmp_path / "eval_r.json", submitted=t, resolved=[t[0], t[1]], empty=[t[3], t[4]]
    )
    runs_dir = tmp_path / "runs_r"

    def _att(iid: str, n: int, final: int, reason: str | None) -> None:
        d = runs_dir / iid
        d.mkdir(parents=True)
        (d / "attempts.json").write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "retry_empty_patch": 1,
                    "attempts": n,
                    "retried": n > 1,
                    "recovered": n > 1 and final > 0,
                    "final_patch_bytes": final,
                    "no_retry_reason": None if final else reason,
                }
            ),
            encoding="utf-8",
        )

    _att(t[0], 1, 100, None)  # first attempt fine
    _att(t[1], 2, 120, None)  # recovered and resolved
    _att(t[2], 2, 80, None)  # recovered, not resolved
    _att(t[3], 2, 0, "retry_limit")  # still empty
    _att(t[4], 1, 0, "no_model_call")  # infrastructure failure, not retried

    plain = _simple_run(tmp_path, "plain", [t[0]])
    spec = swebench_analyze.parse_run_spec(f"label=retry,batch={bdir},eval={ev},runs={runs_dir}")
    report = swebench_analyze.analyze([spec, swebench_analyze.parse_run_spec(plain)])

    rt = report["runs"][0]["retries"]
    assert rt["tasks_retried"] == 3
    assert rt["extra_attempts"] == 3
    assert rt["recovered_non_empty"] == 2
    assert rt["recovered_resolved"] == 1
    assert rt["still_empty_after_retry"] == 1
    assert rt["empty_not_retried_by_reason"] == {"no_model_call": 1}
    assert rt["recovered_ids"] == sorted([t[1], t[2]])
    assert report["runs"][1]["retries"] is None
    assert any(
        "Pass@1 with empty-patch retry" in n and "3 task(s) retried" in n for n in report["notices"]
    )

    md = swebench_analyze.format_analysis_markdown(report)
    assert "## Empty-patch retries" in md
    assert "| retry | 1 | 3 | 3 | 2 | 1 | 1 | no_model_call 1 |" in md
    assert "| plain |" not in md.split("## Empty-patch retries")[1].split("## Isolation audit")[0]


# ---------------------------------------------------------------------------
# Issue #23: `--network-notice`
# ---------------------------------------------------------------------------

_NET_ITEM = {
    "instance_id": "django__django-10097",
    "repo": "django/django",
    "base_commit": "abc123",
    "problem_statement": "Fix URLValidator regex.",
}
_NET_ENV_HINT = (
    "- You are running inside the repository's preconfigured test environment (`conda testbed` on PATH). "
    "Run targeted tests to verify your diagnosis and fix.\n"
)
_NET_THOROUGH = (
    "- Before finalizing, search the repository for sibling implementations, parallel code paths, "
    "or other files handling the same construct so you do not fix only one of multiple affected locations.\n"
    "- Verify your fix end-to-end through the public API or CLI entry point described in the issue "
    "(including exact return values, stdout/stderr output, and exceptions), not only internal helper functions.\n"
)
_NET_LINE = (
    "- This environment has no network access. Do not try `curl`, `wget`, `pip download`, "
    "`git fetch` or `git clone`; work only with the files in this repository.\n"
)


def _expected_prompt(mode: str, style: str, notice: bool) -> str:
    # Literal copy of the pre-#23 prompt, with the notice slotted in after the env hint.
    return (
        "You are fixing a real bug/issue in this repository.\n"
        "Instructions:\n"
        "- Explore the repository to locate the root cause and all affected files.\n"
        + (_NET_ENV_HINT if mode == "docker" else "")
        + (_NET_LINE if notice else "")
        + (_NET_THOROUGH if style == "thorough" else "")
        + "- Apply minimal, accurate edits directly to the working tree to resolve the issue.\n"
        "- Do NOT run `git commit` or `git reset`; leave your final changes as unstaged modifications in the working tree.\n"
        "- Do NOT edit files outside this repository.\n\n"
        "Repository: django/django\n"
        "Base commit: abc123\n\n"
        "Issue description:\n"
        "Fix URLValidator regex.\n"
    )


@pytest.mark.parametrize("mode", ["docker", "host"])
@pytest.mark.parametrize("style", ["minimal", "thorough"])
def test_network_notice_default_prompt_is_byte_identical(mode: str, style: str) -> None:
    # AC 1
    got = swebench_eval.build_issue_prompt(_NET_ITEM, mode=mode, prompt_style=style)
    assert got == _expected_prompt(mode, style, notice=False)
    assert "network" not in got


@pytest.mark.parametrize("mode", ["docker", "host"])
@pytest.mark.parametrize("style", ["minimal", "thorough"])
def test_network_notice_line_position(mode: str, style: str) -> None:
    # AC 2
    got = swebench_eval.build_issue_prompt(
        _NET_ITEM, mode=mode, prompt_style=style, network_notice=True
    )
    assert got == _expected_prompt(mode, style, notice=True)
    assert got.count(_NET_LINE) == 1
    lines = got.splitlines()
    i = lines.index(_NET_LINE.rstrip("\n"))
    prev = lines[i - 1]
    if mode == "docker":
        assert prev == _NET_ENV_HINT.rstrip("\n")
    else:
        assert prev.startswith("- Explore the repository")
    assert lines[i + 1].startswith(
        "- Before finalizing" if style == "thorough" else "- Apply minimal"
    )


def test_prepare_network_notice_uses_separate_prompt_cache_and_records_flag(tmp_path: Path) -> None:
    # AC 3 + AC 4
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(json.dumps(_NET_ITEM) + "\n", encoding="utf-8")
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "er"
    common = {
        "dataset_path": dataset,
        "mode": "docker",
        "eval_root": eval_root,
        "commandagent_bin": ca_bin,
    }
    iid = _NET_ITEM["instance_id"]

    base = swebench_eval.prepare_run(run_name="base", isolate_network=True, **common)
    assert base["network_notice"] is False
    base_file = Path(base["prompts_dir"]) / f"{iid}.txt"
    base_text = base_file.read_text(encoding="utf-8")
    assert _NET_LINE not in base_text

    for style, dirname in (
        ("minimal", "prompts_docker_netnotice"),
        ("thorough", "prompts_docker_thorough_netnotice"),
    ):
        info = swebench_eval.prepare_run(
            run_name=f"net_{style}",
            isolate_network=True,
            network_notice=True,
            prompt_style=style,
            overwrite_prompts=True,
            **common,
        )
        assert info["network_notice"] is True
        assert Path(info["prompts_dir"]).name == dirname
        text = (Path(info["prompts_dir"]) / f"{iid}.txt").read_text(encoding="utf-8")
        assert text.count(_NET_LINE) == 1
        task = batch.load_batch_tasks(Path(info["tasks_path"]))[0]
        assert str(Path(info["prompts_dir"]) / f"{iid}.txt") in task.cmd

    # Baseline cache neither reused nor overwritten (even with --overwrite-prompts above).
    assert base_file.read_text(encoding="utf-8") == base_text
    # A later baseline run still gets the baseline prompt.
    again = swebench_eval.prepare_run(run_name="base2", isolate_network=True, **common)
    assert (Path(again["prompts_dir"]) / f"{iid}.txt").read_text(encoding="utf-8") == base_text

    # --extra-arg=--offline also satisfies the requirement (docker without isolation, and host).
    off = swebench_eval.prepare_run(
        run_name="off", network_notice=True, extra_commandagent_args=["--offline"], **common
    )
    assert off["network_notice"] is True
    wts = tmp_path / "wts"
    (wts / iid).mkdir(parents=True)
    host = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="host",
        eval_root=eval_root,
        commandagent_bin=ca_bin,
        run_name="host_off",
        worktrees_dir=wts,
        verify_clean_worktrees=False,
        network_notice=True,
        extra_commandagent_args=["--offline"],
    )
    assert Path(host["prompts_dir"]).name == "prompts_host_netnotice"


def test_prepare_network_notice_requires_isolation_or_offline(tmp_path: Path) -> None:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(json.dumps(_NET_ITEM) + "\n", encoding="utf-8")
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    with pytest.raises(ValueError, match="--network-notice"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="docker",
            eval_root=tmp_path / "er",
            run_name="bad",
            commandagent_bin=ca_bin,
            network_notice=True,
        )
    assert not (tmp_path / "er" / "datasets").exists()


def test_prepare_cli_network_notice_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "ds.jsonl"
    dataset.write_text(json.dumps(_NET_ITEM) + "\n", encoding="utf-8")
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    rc = swebench_eval.main(
        [
            "prepare",
            "--dataset",
            str(dataset),
            "--mode",
            "docker",
            "--eval-root",
            str(tmp_path / "er"),
            "--run-name",
            "cli",
            "--commandagent-bin",
            str(ca_bin),
            "--isolate-network",
            "--network-notice",
        ]
    )
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["network_notice"] is True
    assert Path(info["prompts_dir"]).name == "prompts_docker_netnotice"
