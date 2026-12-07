"""Unit tests for SWE-bench Docker/Host task runner and evaluation pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import batch
from scripts import swebench_eval, swebench_task_runner, vllm_proxy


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
    prompt_text = (Path(info["prompts_dir"]) / "pydata__xarray-2905.txt").read_text(encoding="utf-8")
    assert "conda testbed" in prompt_text


def test_swebench_eval_score_and_compare_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "ds.jsonl"
    items = [
        {"instance_id": "django__django-10097", "repo": "django/django", "base_commit": "a", "problem_statement": "p1"},
        {"instance_id": "pydata__xarray-2905", "repo": "pydata/xarray", "base_commit": "b", "problem_statement": "p2"},
    ]
    dataset.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "django__django-10097.patch").write_text("diff --git a/a.py b/a.py\n+1\n", encoding="utf-8")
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
    assert "--network" in sidecar_cmd and sidecar_cmd[sidecar_cmd.index("--network") + 1] == "bridge"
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
    p_min = (Path(info_min["prompts_dir"]) / "pylint-dev__pylint-4970.txt").read_text(encoding="utf-8")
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
    assert (Path(info_min["prompts_dir"]) / "pylint-dev__pylint-4970.txt").read_text(encoding="utf-8") == p_min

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

