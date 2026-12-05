"""Unit tests for SWE-bench Docker/Host task runner and evaluation pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import batch
from scripts import swebench_eval, swebench_task_runner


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
