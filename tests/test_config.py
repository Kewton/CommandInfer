"""Tests for model config normalization, user overrides, rates.yaml, and config commands."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from commandinfer import batch, cli, config
from commandinfer.benchmarks import eval_throughput
from commandinfer.config import (
    ConfigError,
    ModelConfigSource,
    load_bundled_model_config,
    load_model_config,
    load_model_config_with_source,
    load_rate_overrides,
    normalize_model_config,
    redact_config_for_display,
)
from commandinfer.download_models import resolve_targets
from commandinfer.providers import runpod as runpod_module
from commandinfer.providers.base import (
    ComputeProvider,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    apply_vllm_overrides,
    build_vllm_args,
)
from commandinfer.providers.endpoint import EndpointProvider
from commandinfer.providers.registry import register_provider, unregister_provider
from commandinfer.providers.runpod import (
    RunPodProvider,
    get_default_hourly_rate,
    get_effective_hourly_rate,
    load_runpod_rate_overrides,
    resolve_gpu_type_id,
)

BUNDLED_CONFIG_NAMES = (
    "llm-jp-4.1-33b",
    "qwen3.8-27b",
    "qwen3.8-27b-nvfp4",
    "qwen3.8-27b-nvfp4-131k",
    "qwen4-35b-a3b-fp8",
)


def _write(path: Path, content: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def _bundled_raw(name: str) -> dict[str, Any]:
    path = files("commandinfer.configs") / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _legacy_build_vllm_args(raw: dict[str, Any]) -> list[str]:
    model_cfg = raw.get("model", {})
    runtime_cfg = raw.get("runtime", {})
    vllm_cfg = raw.get("vllm", {})
    args: list[str] = [
        "--model",
        str(model_cfg.get("id")),
        "--host",
        "0.0.0.0",
        "--port",
        str(runtime_cfg.get("port", 8000)),
    ]
    if model_cfg.get("served_model_name"):
        args.extend(["--served-model-name", str(model_cfg["served_model_name"])])
    if model_cfg.get("quantization"):
        args.extend(["--quantization", str(model_cfg["quantization"])])
    if vllm_cfg.get("enable_prefix_caching", False):
        args.append("--enable-prefix-caching")
    if vllm_cfg.get("kv_cache_dtype"):
        args.extend(["--kv-cache-dtype", str(vllm_cfg["kv_cache_dtype"])])
    if vllm_cfg.get("max_num_seqs") is not None:
        args.extend(["--max-num-seqs", str(vllm_cfg["max_num_seqs"])])
    if vllm_cfg.get("max_model_len") is not None:
        args.extend(["--max-model-len", str(vllm_cfg["max_model_len"])])
    if vllm_cfg.get("gpu_memory_utilization") is not None:
        args.extend(["--gpu-memory-utilization", str(vllm_cfg["gpu_memory_utilization"])])
    if vllm_cfg.get("dtype"):
        args.extend(["--dtype", str(vllm_cfg["dtype"])])
    if vllm_cfg.get("trust_remote_code", False):
        args.append("--trust-remote-code")
    if vllm_cfg.get("enable_auto_tool_choice", False):
        args.append("--enable-auto-tool-choice")
    if vllm_cfg.get("tool_call_parser"):
        args.extend(["--tool-call-parser", str(vllm_cfg["tool_call_parser"])])
    if vllm_cfg.get("tool_parser_plugin"):
        args.extend(["--tool-parser-plugin", str(vllm_cfg["tool_parser_plugin"])])
    if vllm_cfg.get("reasoning_parser"):
        args.extend(["--reasoning-parser", str(vllm_cfg["reasoning_parser"])])
    if vllm_cfg.get("reasoning_parser_plugin"):
        args.extend(["--reasoning-parser-plugin", str(vllm_cfg["reasoning_parser_plugin"])])
    for extra in vllm_cfg.get("extra_args") or []:
        args.append(str(extra))
    return args


def _new_format_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    serving_vllm: dict[str, Any] = {
        key: raw["runtime"][key]
        for key in ("image", "port", "health_check_path", "startup_timeout_seconds")
        if key in raw.get("runtime", {})
    }
    serving_vllm.update(raw.get("vllm", {}))
    serving_vllm["env"] = dict(raw.get("env", {}))
    return {
        "name": raw.get("name"),
        "description": raw.get("description"),
        "model": dict(raw.get("model", {})),
        "serving": {"vllm": serving_vllm},
        "providers": {"runpod": dict(raw.get("hardware", {}))},
    }


class _FakeProvider:
    def __init__(self) -> None:
        self.provision_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: dict[str, Any] | None = None,
    ) -> InstanceInfo:
        self.provision_calls.append(
            {
                "gpu_type": gpu_type,
                "model_config": model_config,
                "volume_id": volume_id,
            }
        )
        return InstanceInfo(
            instance_id="pod_cfg_fake",
            endpoint_url="https://pod_cfg_fake-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=1.09,
            created_at=datetime.now(timezone.utc),
            volume_id=volume_id,
            api_key="ci-test-key",
            status=InstanceStatus.STARTING,
            metadata={},
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        return f"https://{instance_id}-8000.proxy.runpod.net"

    def get_cost_estimate(self, instance_id: str) -> float:
        return 0.1

    def terminate(self, instance_id: str) -> None:
        self.terminated_ids.append(instance_id)

    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        inst = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
            vllm_overrides=vllm_overrides,
        )
        try:
            inst.endpoint_url = self.wait_until_ready(inst.instance_id, timeout=timeout)
            inst.status = InstanceStatus.READY
            yield inst
        finally:
            self.terminate(inst.instance_id)


def _write_tasks(path: Path) -> Path:
    path.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", "pass"]}) + "\n",
        encoding="utf-8",
    )
    return path


def _patch_batch_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)


def _capture_timer_intervals(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    intervals: list[float] = []

    class _FakeTimer:
        def __init__(
            self,
            interval: float,
            function: Any,
            args: Any = None,
            kwargs: Any = None,
        ) -> None:
            self.interval = interval
            self.daemon = False
            intervals.append(float(interval))

        def start(self) -> None:
            return None

        def cancel(self) -> None:
            return None

    monkeypatch.setattr(runpod_module.threading, "Timer", _FakeTimer)
    return intervals


def test_bundled_configs_match_previous_build_vllm_args_and_views() -> None:
    for name in BUNDLED_CONFIG_NAMES:
        raw = _bundled_raw(name)
        loaded = load_model_config(name)
        assert build_vllm_args(loaded) == _legacy_build_vllm_args(raw)
        assert loaded["model"] == raw["model"]
        assert loaded["hardware"] == raw["hardware"]
        assert loaded["runtime"] == raw["runtime"]
        assert loaded["vllm"] == raw["vllm"]
        assert loaded["env"] == raw["env"]
        assert loaded["providers"]["runpod"] == raw["hardware"]
        assert loaded["serving"]["vllm"]["image"] == raw["runtime"]["image"]
        assert loaded["serving"]["vllm"]["port"] == raw["runtime"]["port"]
        assert (
            loaded["serving"]["vllm"]["startup_timeout_seconds"]
            == raw["runtime"]["startup_timeout_seconds"]
        )
        assert loaded["serving"]["vllm"]["env"] == raw["env"]
        for key, value in raw["vllm"].items():
            assert loaded["serving"]["vllm"][key] == value


def test_new_format_yaml_matches_legacy_build_args_overrides_and_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    raw = _bundled_raw("qwen3.8-27b")
    new_cfg_path = _write(tmp_path / "new-format.yaml", _new_format_from_raw(raw))

    old_loaded = load_model_config("qwen3.8-27b")
    new_loaded, source = load_model_config_with_source(new_cfg_path)
    assert source.kind == "explicit"
    assert build_vllm_args(new_loaded) == build_vllm_args(old_loaded)
    assert build_vllm_args(new_loaded) == _legacy_build_vllm_args(raw)

    overrides = {"max_model_len": 131072, "max_num_seqs": 32}
    old_overridden = apply_vllm_overrides(old_loaded, overrides)
    new_overridden = apply_vllm_overrides(new_loaded, overrides)
    assert build_vllm_args(new_overridden) == build_vllm_args(old_overridden)
    assert new_overridden["vllm"]["max_model_len"] == 131072
    assert new_overridden["serving"]["vllm"]["max_model_len"] == 131072
    assert new_overridden["vllm"]["max_num_seqs"] == 32
    assert new_overridden["serving"]["vllm"]["max_num_seqs"] == 32
    assert "max_model_len" not in new_loaded["vllm"] or new_loaded["vllm"]["max_model_len"] == 40960

    raw_new_overridden = apply_vllm_overrides(_new_format_from_raw(raw), overrides)
    assert raw_new_overridden["vllm"]["max_model_len"] == 131072
    assert raw_new_overridden["serving"]["vllm"]["max_model_len"] == 131072
    assert build_vllm_args(raw_new_overridden) == build_vllm_args(old_overridden)

    def make_handler(captured: list[dict[str, Any]]) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            assert "podFindAndDeployOnDemand" in body["query"]
            pod_input = body["variables"]["input"]
            captured.append(pod_input)
            if pod_input["gpuTypeId"] == "NVIDIA B200":
                return httpx.Response(
                    200,
                    json={"errors": [{"message": "There are no longer any instances available"}]},
                )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_equiv",
                            "name": pod_input["name"],
                            "desiredStatus": "RUNNING",
                            "costPerHr": 2.69,
                        }
                    }
                },
            )

        return handler

    def provision_inputs(spec: str | Path) -> list[dict[str, Any]]:
        captured: list[dict[str, Any]] = []
        client = httpx.Client(transport=httpx.MockTransport(make_handler(captured)))
        provider = RunPodProvider(
            api_key="test-key",
            vllm_api_key="fixed-secret-key",
            cloud_type="SECURE",
            max_runtime_seconds=None,
            terminate_on_exit=False,
            http_client=client,
        )
        provider.provision(gpu_type="B200", model_config=spec)
        return captured

    old_inputs = provision_inputs("qwen3.8-27b")
    new_inputs = provision_inputs(new_cfg_path)
    assert [entry["gpuTypeId"] for entry in old_inputs] == [
        "NVIDIA B200",
        "NVIDIA L40S",
    ]
    assert [entry["gpuTypeId"] for entry in new_inputs] == [
        "NVIDIA B200",
        "NVIDIA L40S",
    ]
    for old_input, new_input in zip(old_inputs, new_inputs):
        assert {k: v for k, v in old_input.items() if k != "name"} == {
            k: v for k, v in new_input.items() if k != "name"
        }
    capsys.readouterr()


def test_mixed_format_conflicts_and_unknown_sections() -> None:
    equal = normalize_model_config(
        {
            "model": {"id": "m"},
            "runtime": {"engine": "vllm", "port": 8000},
            "vllm": {"max_num_seqs": 16},
            "env": {"HF_HOME": "/workspace/huggingface"},
            "hardware": {"recommended_gpu": "NVIDIA L40S"},
            "serving": {"vllm": {"port": 8000, "max_model_len": 4096}},
            "providers": {"runpod": {"recommended_gpu": "NVIDIA L40S"}},
            "custom_top": {"keep": True},
        }
    )
    assert equal["serving"]["vllm"]["port"] == 8000
    assert equal["serving"]["vllm"]["max_num_seqs"] == 16
    assert equal["serving"]["vllm"]["max_model_len"] == 4096
    assert equal["vllm"]["max_num_seqs"] == 16
    assert equal["vllm"]["max_model_len"] == 4096
    assert equal["runtime"]["port"] == 8000
    assert equal["runtime"]["engine"] == "vllm"
    assert equal["hardware"]["recommended_gpu"] == "NVIDIA L40S"
    assert equal["serving"]["vllm"]["env"] == {"HF_HOME": "/workspace/huggingface"}
    assert equal["env"] == {"HF_HOME": "/workspace/huggingface"}
    assert equal["custom_top"] == {"keep": True}
    assert equal["vllm"]["max_num_seqs"] == 16
    equal["vllm"]["max_num_seqs"] = 99
    assert equal["serving"]["vllm"]["max_num_seqs"] == 16

    unknown = normalize_model_config(
        {
            "model": {"id": "m"},
            "serving": {"vllm": {"unknown_arg": 1}, "other": {"x": 2}},
            "providers": {"runpod": {"custom_setting": "y"}, "other": {"z": 3}},
        }
    )
    assert unknown["serving"]["vllm"]["unknown_arg"] == 1
    assert unknown["serving"]["other"] == {"x": 2}
    assert unknown["vllm"]["unknown_arg"] == 1
    assert unknown["providers"]["runpod"]["custom_setting"] == "y"
    assert unknown["providers"]["other"] == {"z": 3}
    assert unknown["hardware"]["custom_setting"] == "y"

    conflicts = [
        {
            "model": {"id": "m"},
            "runtime": {"port": 8000},
            "serving": {"vllm": {"port": 9000}},
        },
        {
            "model": {"id": "m"},
            "vllm": {"max_model_len": 4096},
            "serving": {"vllm": {"max_model_len": "4096"}},
        },
        {
            "model": {"id": "m"},
            "vllm": {"max_model_len": 4096},
            "serving": {"vllm": {"max_model_len": 8192}},
        },
        {
            "model": {"id": "m"},
            "env": {"HF_TOKEN": "one"},
            "serving": {"vllm": {"env": {"HF_TOKEN": "two"}}},
        },
        {
            "model": {"id": "m"},
            "hardware": {"recommended_gpu": "NVIDIA L40S"},
            "providers": {"runpod": {"recommended_gpu": "NVIDIA B200"}},
        },
        {
            "model": {"id": "m"},
            "runtime": {"engine": "sglang"},
            "serving": {"vllm": {"port": 8000}},
        },
    ]
    for payload in conflicts:
        with pytest.raises(ConfigError):
            normalize_model_config(payload)


def test_user_config_precedence_source_switch_and_list_show(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dir_one = tmp_path / "cfg-one"
    dir_two = tmp_path / "cfg-two"
    _write(
        dir_one / "configs" / "qwen3.8-27b.yaml",
        {
            "model": {"id": "user/override", "served_model_name": "user-override"},
            "serving": {"vllm": {"port": 8100}},
            "providers": {"runpod": {"recommended_gpu": "NVIDIA L40S"}},
        },
    )
    _write(
        dir_one / "configs" / "user-only.yaml",
        {"model": {"id": "user/only"}},
    )
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(dir_one))

    cfg, source = load_model_config_with_source("qwen3.8-27b")
    assert source.kind == "user"
    assert source.overrides_bundled is True
    assert source.path.endswith("qwen3.8-27b.yaml")
    assert cfg["model"]["id"] == "user/override"
    assert cfg["runtime"]["port"] == 8100

    rc_list = cli.main(["config", "list"])
    out = capsys.readouterr()
    assert rc_list == 0
    assert "qwen3.8-27b | source=user" in out.out
    assert "override=yes" in out.out
    assert "user-only | source=user" in out.out
    assert "override=no" in out.out
    assert "qwen3.8-27b-nvfp4 | source=bundled" in out.out

    rc_show = cli.main(["config", "show", "qwen3.8-27b"])
    out = capsys.readouterr()
    assert rc_show == 0
    assert "source=user" in out.out
    assert "override=yes" in out.out
    assert "user/override" in out.out
    assert "serving:" in out.out
    assert "providers:" in out.out
    assert "runtime:" in out.out
    assert "hardware:" in out.out

    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(dir_two))
    cfg_two, source_two = load_model_config_with_source("qwen3.8-27b")
    assert source_two.kind == "bundled"
    assert source_two.overrides_bundled is False
    assert cfg_two["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"
    assert load_bundled_model_config("qwen3.8-27b")["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"
    rc_list_two = cli.main(["config", "list"])
    out_two = capsys.readouterr()
    assert rc_list_two == 0
    assert "qwen3.8-27b | source=bundled" in out_two.out
    assert "user-only" not in out_two.out


def test_config_commands_do_not_import_provider_modules(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parent.parent / "src"
    env = {
        **os.environ,
        "COMMANDINFER_CONFIG_DIR": str(tmp_path / "cfg"),
        "PYTHONPATH": str(repo_src),
    }
    code = (
        "import sys\n"
        "from commandinfer import cli\n"
        "rc = cli.main(['config', 'list'])\n"
        "imported = any(\n"
        "    name == 'commandinfer.providers' or name.startswith('commandinfer.providers.')\n"
        "    for name in sys.modules\n"
        ")\n"
        "print('PROVIDER_IMPORTED=' + str(imported))\n"
        "raise SystemExit(rc)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PROVIDER_IMPORTED=False" in result.stdout


def test_broken_user_override_never_falls_back_and_exits_2_before_provision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dummy_secret = "hf_dummy_broken_secret_999"
    user_dir = tmp_path / "cfg-broken"
    _write(
        user_dir / "configs" / "qwen3.8-27b.yaml",
        f"model:\n  id: user/broken\nenv:\n  HF_TOKEN: {dummy_secret}\nbroken: [unterminated\n",
    )
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(user_dir))

    with pytest.raises(ConfigError) as exc_info:
        load_model_config_with_source("qwen3.8-27b")
    message = str(exc_info.value)
    assert "line" in message and "column" in message
    assert dummy_secret not in message
    assert "user/broken" not in message

    rc_show = cli.main(["config", "show", "qwen3.8-27b"])
    out = capsys.readouterr()
    assert rc_show == 2
    assert dummy_secret not in out.out and dummy_secret not in out.err
    assert "line" in out.err and "column" in out.err

    rc_list = cli.main(["config", "list"])
    out = capsys.readouterr()
    assert rc_list == 2
    assert "qwen3.8-27b | source=user" in out.out
    assert dummy_secret not in out.out and dummy_secret not in out.err
    assert "ERROR" in out.err

    factory_calls: list[Any] = []
    fake = _FakeProvider()

    def factory(**_kwargs: Any) -> _FakeProvider:
        factory_calls.append(True)
        return fake

    rc_up = cli.main(["up", "--config", "qwen3.8-27b"], provider_factory=factory)
    out = capsys.readouterr()
    assert rc_up == 2
    assert fake.provision_calls == []
    assert factory_calls == []
    assert dummy_secret not in out.err

    child_marker = tmp_path / "child-ran.txt"
    rc_exec = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(child_marker)!r}).write_text('ran')",
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_exec == 2
    assert not child_marker.exists()
    assert fake.provision_calls == []
    assert factory_calls == []
    assert dummy_secret not in out.err

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    _patch_batch_no_network(monkeypatch)
    rc_batch = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_batch == 2
    assert fake.provision_calls == []
    assert factory_calls == []
    assert dummy_secret not in out.err


def test_rates_hierarchy_overrides_fallback_and_cost_estimate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-rates"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    assert RunPodProvider.hourly_rate("L40S", cloud_type="SECURE") == pytest.approx(1.09)

    _write(
        cfg_dir / "rates.yaml",
        {
            "runpod": {
                "SECURE": {"L40S": 3.5},
                "COMMUNITY": {"B200": 9.0},
            }
        },
    )
    assert load_runpod_rate_overrides() == {
        "SECURE": {resolve_gpu_type_id("L40S"): 3.5},
        "COMMUNITY": {resolve_gpu_type_id("B200"): 9.0},
    }
    assert RunPodProvider.hourly_rate("L40S", cloud_type="SECURE") == pytest.approx(3.5)
    assert RunPodProvider.hourly_rate("NVIDIA L40S", cloud_type="SECURE") == pytest.approx(3.5)
    assert RunPodProvider.hourly_rate("L40S", cloud_type="COMMUNITY") == pytest.approx(
        get_default_hourly_rate("L40S", "COMMUNITY")
    )
    assert RunPodProvider.hourly_rate("B200", cloud_type="COMMUNITY") == pytest.approx(9.0)
    assert RunPodProvider.hourly_rate("B200", cloud_type="SECURE") == pytest.approx(
        get_default_hourly_rate("B200", "SECURE")
    )
    assert RunPodProvider.hourly_rate("A100", cloud_type="SECURE") == pytest.approx(
        get_default_hourly_rate("A100", "SECURE")
    )
    assert get_effective_hourly_rate("totally-unknown-gpu") is None
    assert RunPodProvider.hourly_rate("totally-unknown-gpu") == 0.0

    cap_secure = batch.compute_effective_max_runtime(
        3600,
        max_budget_usd=1.0,
        gpu_type="L40S",
        cloud_type="SECURE",
    )
    assert cap_secure == int(1.0 / 3.5 * 3600) + 300
    cap_community = batch.compute_effective_max_runtime(
        3600,
        max_budget_usd=1.0,
        gpu_type="B200",
        cloud_type="COMMUNITY",
    )
    assert cap_community == int(1.0 / 9.0 * 3600) + 300

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "podFindAndDeployOnDemand" in body["query"]:
            pod_input = body["variables"]["input"]
            captured.append(pod_input)
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_rates",
                            "name": pod_input["name"],
                            "desiredStatus": "RUNNING",
                            "costPerHr": 0.5,
                        }
                    }
                },
            )
        if "GetPod" in body["query"]:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_rates",
                            "costPerHr": 0.5,
                            "runtime": {"uptimeInSeconds": 3600},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {body['query']}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
    )
    instance = provider.provision("L40S", "qwen3.8-27b", volume_id="vol_rates")
    assert instance.hourly_cost_usd == pytest.approx(3.5)
    assert instance.metadata["hourly_rate_source"] == "rates"
    assert provider.get_cost_estimate(instance.instance_id) == pytest.approx(3.5)
    assert capsys.readouterr().err == ""

    def handler_high(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        pod_input = body["variables"]["input"]
        return httpx.Response(
            200,
            json={
                "data": {
                    "podFindAndDeployOnDemand": {
                        "id": "pod_rates_high",
                        "name": pod_input["name"],
                        "desiredStatus": "RUNNING",
                        "costPerHr": 5.0,
                    }
                }
            },
        )

    client_high = httpx.Client(transport=httpx.MockTransport(handler_high))
    provider_high = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client_high,
    )
    instance_high = provider_high.provision("L40S", "qwen3.8-27b")
    assert instance_high.hourly_cost_usd == pytest.approx(3.5)
    err = capsys.readouterr().err
    assert "5.0000" in err and "3.5000" in err
    assert "WARNING" in err


def test_rates_invalid_values_rejected_with_exit_2_before_provision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-invalid-rates"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    invalid_values = ["0", "-1", ".nan", ".inf", '"2.5"', "true", "null"]

    for raw_value in invalid_values:
        _write(
            cfg_dir / "rates.yaml",
            f"runpod:\n  SECURE:\n    L40S: {raw_value}\n",
        )
        with pytest.raises(ConfigError) as exc_info:
            load_rate_overrides(gpu_normalizer=resolve_gpu_type_id)
        assert "rates.yaml" in str(exc_info.value)

        calls: list[Any] = []
        fake = _FakeProvider()

        def factory(**_kwargs: Any) -> _FakeProvider:
            calls.append(True)
            return fake

        rc = cli.main(["up", "--config", "qwen3.8-27b"], provider_factory=factory)
        out = capsys.readouterr()
        assert rc == 2
        assert calls == []
        assert fake.provision_calls == []
        assert "rates.yaml" in out.err

        rc_exec = cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=factory,
        )
        out = capsys.readouterr()
        assert rc_exec == 2
        assert calls == []
        assert fake.provision_calls == []
        assert "rates.yaml" in out.err

        rc_bench = cli.main(["bench", "--provision", "--config", "qwen3.8-27b"])
        out = capsys.readouterr()
        assert rc_bench == 2
        assert calls == []
        assert fake.provision_calls == []
        assert "rates.yaml" in out.err

    _write(
        cfg_dir / "rates.yaml",
        "runpod:\n  SECURE:\n    L40S: 1.0\n    NVIDIA L40S: 2.0\n",
    )
    with pytest.raises(ConfigError, match="duplicate GPU"):
        load_rate_overrides(gpu_normalizer=resolve_gpu_type_id)

    _write(
        cfg_dir / "rates.yaml",
        "runpod:\n  INVALID:\n    L40S: 1.0\n",
    )
    with pytest.raises(ConfigError, match="SECURE or COMMUNITY"):
        load_rate_overrides(gpu_normalizer=resolve_gpu_type_id)

    secret = "hf_rates_syntax_secret"
    _write(
        cfg_dir / "rates.yaml",
        f"runpod:\n  SECURE:\n    L40S: 1.0\n  broken: [\n    secret: {secret}\n",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_rate_overrides(gpu_normalizer=resolve_gpu_type_id)
    message = str(exc_info.value)
    assert "line" in message and "column" in message
    assert secret not in message


def test_unknown_rate_budget_rejection_warning_and_batch_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-unknown-rate"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    _patch_batch_no_network(monkeypatch)
    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")

    calls: list[Any] = []
    fake = _FakeProvider()

    def factory(**kwargs: Any) -> _FakeProvider:
        calls.append(dict(kwargs))
        return fake

    rc_unknown_budget = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "Unknown GPU XYZ",
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_unknown_budget"),
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_unknown_budget == 2
    assert calls == []
    assert fake.provision_calls == []
    assert "rates.yaml" in out.err and "--max-budget-usd" in out.err

    rc_unknown_no_budget = cli.main(
        [
            "up",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "Unknown GPU XYZ",
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_unknown_no_budget == 0
    assert len(fake.provision_calls) == 1
    assert "unknown" in out.err.lower() and "rates.yaml" in out.err

    calls.clear()
    fake2 = _FakeProvider()

    def factory2(**kwargs: Any) -> _FakeProvider:
        calls.append(dict(kwargs))
        return fake2

    rc_override_cap = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "L40S",
            "--max-runtime",
            "3600",
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_override_cap"),
        ],
        provider_factory=factory2,
    )
    capsys.readouterr()
    assert rc_override_cap == 0
    assert calls[0]["max_runtime_seconds"] == int(1.0 / 3.5 * 3600) + 300
    assert calls[0]["max_budget_usd"] == pytest.approx(1.0)
    summary = json.loads((tmp_path / "out_override_cap" / "summary.json").read_text())
    assert summary["config_source"]["kind"] == "bundled"
    assert summary["config_source"]["path"].endswith("qwen3.8-27b.yaml")


def test_rates_are_switched_in_same_process_and_endpoint_does_not_read_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dir_one = tmp_path / "rates-one"
    dir_two = tmp_path / "rates-two"
    _write(dir_one / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    _write(
        dir_two / "rates.yaml",
        "\n".join(
            [
                "runpod:",
                "  INVALID:",
                "    L40S: 1.0",
            ]
        ),
    )
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(dir_one))
    assert RunPodProvider.hourly_rate("L40S", cloud_type="SECURE") == pytest.approx(3.5)
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(dir_two))
    with pytest.raises(ConfigError):
        RunPodProvider.hourly_rate("L40S", cloud_type="SECURE")
    assert (
        batch.compute_effective_max_runtime(
            3600,
            max_budget_usd=1.0,
            gpu_type="L40S",
            cloud_type="SECURE",
            provider=EndpointProvider,
        )
        == 3600
    )


def test_config_show_and_errors_never_print_dummy_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-secrets"
    secrets = [
        "hf_dummy_secret_value",
        "vllm_dummy_secret_value",
        "custom_env_dummy_secret",
        "arg_dummy_secret",
        "inline_dummy_secret",
        "top_dummy_token_secret",
    ]
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(
        cfg_dir / "configs" / "qwen3.8-27b.yaml",
        {
            "model": {
                "id": "user/secret-model",
                "served_model_name": "secret-model",
                "custom_token": secrets[5],
            },
            "serving": {
                "vllm": {
                    "port": 8000,
                    "max_model_len": 4096,
                    "extra_args": [
                        "--api-key",
                        secrets[3],
                        f"--hf-token={secrets[4]}",
                        "--max-model-len",
                        "4096",
                    ],
                    "env": {
                        "HF_TOKEN": secrets[0],
                        "VLLM_API_KEY": secrets[1],
                        "CUSTOM_SETTING": secrets[2],
                    },
                }
            },
            "env": {
                "HF_TOKEN": secrets[0],
                "VLLM_API_KEY": secrets[1],
                "CUSTOM_SETTING": secrets[2],
            },
            "providers": {"runpod": {"recommended_gpu": "NVIDIA L40S"}},
            "hardware": {"recommended_gpu": "NVIDIA L40S"},
        },
    )

    rc = cli.main(["config", "show", "qwen3.8-27b"])
    out = capsys.readouterr()
    assert rc == 0
    for secret in secrets:
        assert secret not in out.out
        assert secret not in out.err
    assert "***" in out.out
    assert "--max-model-len" in out.out
    assert "4096" in out.out
    assert "secret-model" in out.out

    raw = load_model_config("qwen3.8-27b")
    redacted = redact_config_for_display(raw)
    assert redacted["env"]["HF_TOKEN"] == "***"
    assert redacted["serving"]["vllm"]["env"]["VLLM_API_KEY"] == "***"
    assert redacted["model"]["custom_token"] == "***"
    assert redacted["vllm"]["extra_args"][1] == "***"
    assert redacted["vllm"]["extra_args"][2] == "--hf-token=***"
    assert redacted["vllm"]["extra_args"][4] == "4096"

    conflict_dir = tmp_path / "cfg-conflict"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(conflict_dir))
    _write(
        conflict_dir / "configs" / "qwen3.8-27b.yaml",
        {
            "model": {"id": "user/conflict"},
            "env": {"HF_TOKEN": "conflict_secret_one"},
            "serving": {"vllm": {"env": {"HF_TOKEN": "conflict_secret_two"}}},
        },
    )
    with pytest.raises(ConfigError) as exc_info:
        load_model_config("qwen3.8-27b")
    assert "conflict_secret_one" not in str(exc_info.value)
    assert "conflict_secret_two" not in str(exc_info.value)
    rc_conflict = cli.main(["config", "show", "qwen3.8-27b"])
    out = capsys.readouterr()
    assert rc_conflict == 2
    assert "conflict_secret_one" not in out.err
    assert "conflict_secret_two" not in out.err


def test_exec_and_batch_record_config_source_in_output_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-source"
    _write(
        cfg_dir / "configs" / "qwen3.8-27b.yaml",
        _new_format_from_raw(_bundled_raw("qwen3.8-27b")),
    )
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _patch_batch_no_network(monkeypatch)
    fake = _FakeProvider()

    rc_exec = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    out = capsys.readouterr()
    assert rc_exec == 0
    assert "[exec] config source: source=user" in out.err
    assert "override=yes" in out.err
    assert "qwen3.8-27b.yaml" in out.err

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    out_dir = tmp_path / "out"
    rc_batch = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    out = capsys.readouterr()
    assert rc_batch == 0
    assert "[batch] config source: source=user" in out.err
    assert "override=yes" in out.err
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["config_source"]["kind"] == "user"
    assert summary["config_source"]["path"].endswith("qwen3.8-27b.yaml")


def test_download_models_ignores_user_config_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-download"
    _write(
        cfg_dir / "configs" / "qwen3.8-27b.yaml",
        {"model": {"id": "user/override"}},
    )
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    targets = resolve_targets(["qwen3.8-27b"], download_all=False)
    assert targets[0]["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"
    assert load_model_config("qwen3.8-27b")["model"]["id"] == "user/override"


def test_config_source_type_contract() -> None:
    source = ModelConfigSource(kind="bundled", path="/tmp/x.yaml")
    assert source.kind == "bundled"
    assert source.overrides_bundled is False
    assert config.display_path(Path.home() / "x.yaml") == "~/x.yaml"


def test_rates_drive_cap_timer_cost_estimate_and_batch_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-same-rate"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    _patch_batch_no_network(monkeypatch)
    intervals = _capture_timer_intervals(monkeypatch)
    captured_inputs: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                pod_input = body["variables"]["input"]
                captured_inputs.append(pod_input)
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_same_rate",
                                "name": pod_input["name"],
                                "desiredStatus": "RUNNING",
                                "costPerHr": 0.5,
                            }
                        }
                    },
                )
            if "GetPod" in query:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "pod": {
                                "id": "pod_same_rate",
                                "costPerHr": 0.5,
                                "runtime": {"uptimeInSeconds": 300},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected GraphQL query: {query}")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})
        raise AssertionError(f"Unexpected URL: {request.url}")

    created_providers: list[RunPodProvider] = []

    def factory(**kwargs: Any) -> RunPodProvider:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = RunPodProvider(
            api_key="test-key",
            cloud_type=kwargs.get("cloud_type", "SECURE"),
            max_runtime_seconds=kwargs.get("max_runtime_seconds"),
            max_budget_usd=kwargs.get("max_budget_usd"),
            requested_max_runtime_seconds=kwargs.get("requested_max_runtime_seconds"),
            idle_timeout_seconds=kwargs.get("idle_timeout_seconds"),
            vllm_api_key=kwargs.get("vllm_api_key"),
            poll_interval=0.01,
            terminate_on_exit=False,
            http_client=client,
            cost_cache_ttl_seconds=0.0,
            rest_retry_backoff_seconds=0.0,
        )
        created_providers.append(provider)
        return provider

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    out_dir = tmp_path / "out_same_rate"
    rc = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "L40S",
            "--max-runtime",
            "3600",
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc == 0, out.err

    expected_cap = int(1.0 / 3.5 * 3600) + 300
    expected_estimate = round((300.0 / 3600.0) * 3.5, 6)
    assert len(captured_inputs) == 1
    env_map = {item["key"]: item["value"] for item in captured_inputs[0]["env"]}
    assert env_map["MAX_RUNTIME_SECONDS"] == str(expected_cap)
    assert intervals == [expected_cap]
    assert len(created_providers) == 1
    assert created_providers[0].get_cost_estimate("pod_same_rate") == pytest.approx(
        expected_estimate
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["estimated_cost_usd"] == pytest.approx(expected_estimate)


def test_fallback_gpu_cap_and_timer_use_selected_gpu_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-fallback-rate"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(
        cfg_dir / "rates.yaml",
        {
            "runpod": {
                "SECURE": {
                    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 2.0,
                    "NVIDIA B200": 8.0,
                }
            }
        },
    )
    intervals = _capture_timer_intervals(monkeypatch)
    captured_inputs: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.runpod.io"
        body = json.loads(request.content.decode("utf-8"))
        assert "podFindAndDeployOnDemand" in body["query"]
        pod_input = body["variables"]["input"]
        captured_inputs.append(pod_input)
        if pod_input["gpuTypeId"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition":
            return httpx.Response(
                200,
                json={"errors": [{"message": "There are no longer any instances available"}]},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "podFindAndDeployOnDemand": {
                        "id": "pod_fallback_rate",
                        "name": pod_input["name"],
                        "desiredStatus": "RUNNING",
                        "costPerHr": 8.0,
                    }
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=2100,
        max_budget_usd=1.0,
        requested_max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=client,
    )
    instance = provider.provision(
        gpu_type="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        model_config="qwen3.8-27b-nvfp4-131k",
    )
    assert [entry["gpuTypeId"] for entry in captured_inputs] == [
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "NVIDIA B200",
    ]
    caps = [
        {item["key"]: item["value"] for item in entry["env"]}["MAX_RUNTIME_SECONDS"]
        for entry in captured_inputs
    ]
    assert caps == ["2100", "750"]
    assert intervals == [750]
    assert instance.gpu_type == "NVIDIA B200"


def test_unknown_rate_with_budget_issues_zero_requests_and_blocks_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-unknown-budget"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _patch_batch_no_network(monkeypatch)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise AssertionError(f"Unexpected network request: {request.url}")

    direct_client = httpx.Client(transport=httpx.MockTransport(handler))
    direct_provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=int(1.0 / 1.09 * 3600) + 300,
        max_budget_usd=1.0,
        requested_max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=direct_client,
    )
    with pytest.raises(ProviderConfigError, match="rates.yaml"):
        direct_provider.provision("Unknown GPU XYZ", "qwen3.8-27b")
    assert requests == []

    factory_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> RunPodProvider:
        factory_calls.append(dict(kwargs))
        client = httpx.Client(transport=httpx.MockTransport(handler))
        return RunPodProvider(
            api_key="test-key",
            cloud_type=kwargs.get("cloud_type", "SECURE"),
            max_runtime_seconds=kwargs.get("max_runtime_seconds"),
            max_budget_usd=kwargs.get("max_budget_usd"),
            requested_max_runtime_seconds=kwargs.get("requested_max_runtime_seconds"),
            terminate_on_exit=False,
            http_client=client,
        )

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    rc_unknown = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "Unknown GPU XYZ",
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_unknown"),
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_unknown == 2
    assert factory_calls == []
    assert requests == []
    assert "rates.yaml" in out.err

    fallback_cfg = _write(
        tmp_path / "fallback-unknown.yaml",
        {
            "model": {"id": "test/model"},
            "hardware": {
                "recommended_gpu": "L40S",
                "fallback_gpus": ["Unknown Fallback GPU XYZ"],
            },
        },
    )
    rc_fallback = cli.main(
        [
            "batch",
            "--config",
            str(fallback_cfg),
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_fallback_unknown"),
        ],
        provider_factory=factory,
    )
    out = capsys.readouterr()
    assert rc_fallback == 2
    assert factory_calls == []
    assert requests == []
    assert "Unknown Fallback GPU XYZ" in out.err
    assert "rates.yaml" in out.err

    fallback_client = httpx.Client(transport=httpx.MockTransport(handler))
    fallback_provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=int(1.0 / 1.09 * 3600) + 300,
        max_budget_usd=1.0,
        requested_max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=fallback_client,
    )
    with pytest.raises(ProviderConfigError, match="rates.yaml"):
        fallback_provider.provision(gpu_type="L40S", model_config=str(fallback_cfg))
    assert requests == []


@pytest.mark.parametrize("mutation", ["corrupt", "change", "delete"])
def test_cost_estimate_keeps_startup_rate_after_rates_file_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    cfg_dir = tmp_path / f"cfg-startup-rate-{mutation}"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    get_pod_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query = body["query"]
        if "podFindAndDeployOnDemand" in query:
            pod_input = body["variables"]["input"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_startup_rate",
                            "name": pod_input["name"],
                            "desiredStatus": "RUNNING",
                            "costPerHr": 0.5,
                        }
                    }
                },
            )
        if "GetPod" in query:
            get_pod_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_startup_rate",
                            "costPerHr": 0.5,
                            "runtime": {"uptimeInSeconds": 3600},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {query}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
        cost_cache_ttl_seconds=0.0,
    )
    instance = provider.provision("L40S", "qwen3.8-27b")
    assert instance.hourly_cost_usd == pytest.approx(3.5)
    assert instance.metadata["hourly_rate_source"] == "rates"

    if mutation == "corrupt":
        _write(
            cfg_dir / "rates.yaml",
            "runpod:\n  SECURE:\n    L40S: [\n",
        )
    elif mutation == "change":
        _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 9.0}}})
    else:
        (cfg_dir / "rates.yaml").unlink()

    assert provider.get_cost_estimate(instance.instance_id) == pytest.approx(3.5)
    assert get_pod_calls["n"] == 1


def test_batch_budget_stop_works_after_rates_file_breaks_post_provision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-broken-after-provision"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    _patch_batch_no_network(monkeypatch)
    intervals = _capture_timer_intervals(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                pod_input = body["variables"]["input"]
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_broken_rates",
                                "name": pod_input["name"],
                                "desiredStatus": "RUNNING",
                                "costPerHr": 0.5,
                            }
                        }
                    },
                )
            if "GetPod" in query:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "pod": {
                                "id": "pod_broken_rates",
                                "costPerHr": 0.5,
                                "runtime": {"uptimeInSeconds": 3600},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected query: {query}")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})
        raise AssertionError(f"Unexpected URL: {request.url}")

    def factory(**kwargs: Any) -> RunPodProvider:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = RunPodProvider(
            api_key="test-key",
            cloud_type=kwargs.get("cloud_type", "SECURE"),
            max_runtime_seconds=kwargs.get("max_runtime_seconds"),
            max_budget_usd=kwargs.get("max_budget_usd"),
            requested_max_runtime_seconds=kwargs.get("requested_max_runtime_seconds"),
            idle_timeout_seconds=kwargs.get("idle_timeout_seconds"),
            vllm_api_key=kwargs.get("vllm_api_key"),
            poll_interval=0.01,
            terminate_on_exit=False,
            http_client=client,
            cost_cache_ttl_seconds=0.0,
            rest_retry_backoff_seconds=0.0,
        )
        original_provision = provider.provision

        def provision_then_break(*args: Any, **provision_kwargs: Any) -> InstanceInfo:
            instance = original_provision(*args, **provision_kwargs)
            _write(
                cfg_dir / "rates.yaml",
                "runpod:\n  SECURE:\n    L40S: [\n",
            )
            return instance

        provider.provision = provision_then_break  # type: ignore[method-assign]
        return provider

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    out_dir = tmp_path / "out_broken_after_provision"
    rc = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "L40S",
            "--max-runtime",
            "3600",
            "--max-budget-usd",
            "1.0",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=factory,
    )
    capsys.readouterr()
    assert rc == 1
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "budget_exceeded"
    assert summary["completed_tasks"] == 0
    assert summary["unstarted"] == 1
    assert summary["estimated_cost_usd"] == pytest.approx(3.5)
    assert intervals == [int(1.0 / 3.5 * 3600) + 300]


def test_unknown_rate_cost_estimate_caches_get_pod_within_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-unknown-cache"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    get_pod_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query = body["query"]
        if "podFindAndDeployOnDemand" in query:
            pod_input = body["variables"]["input"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_unknown_cache",
                            "name": pod_input["name"],
                            "desiredStatus": "RUNNING",
                        }
                    }
                },
            )
        if "GetPod" in query:
            get_pod_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_unknown_cache",
                            "runtime": {"uptimeInSeconds": 60},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {query}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
        cost_cache_ttl_seconds=60.0,
    )
    instance = provider.provision("Unknown GPU Cache Test", "qwen3.8-27b")
    assert instance.metadata["hourly_rate_source"] == "unknown"
    assert instance.metadata["hourly_rate_known"] is False

    with pytest.raises(ProviderError, match="unknown"):
        provider.get_cost_estimate(instance.instance_id)
    with pytest.raises(ProviderError, match="unknown"):
        provider.get_cost_estimate(instance.instance_id)
    assert get_pod_calls["n"] == 1


def test_config_list_rejects_duplicate_gpu_aliases_without_provider_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-duplicate-alias"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(
        cfg_dir / "rates.yaml",
        "runpod:\n  SECURE:\n    L40S: 1.0\n    NVIDIA L40S: 2.0\n",
    )

    rc = cli.main(["config", "list"])
    out = capsys.readouterr()
    assert rc == 2
    assert "qwen3.8-27b | source=bundled" in out.out
    assert "duplicate GPU" in out.err

    repo_src = Path(__file__).resolve().parent.parent / "src"
    env = {
        **os.environ,
        "COMMANDINFER_CONFIG_DIR": str(cfg_dir),
        "PYTHONPATH": str(repo_src),
    }
    code = (
        "import sys\n"
        "from commandinfer import cli\n"
        "rc = cli.main(['config', 'list'])\n"
        "imported = any(\n"
        "    name == 'commandinfer.providers' or name.startswith('commandinfer.providers.')\n"
        "    for name in sys.modules\n"
        ")\n"
        "print('PROVIDER_IMPORTED=' + str(imported))\n"
        "raise SystemExit(rc)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2
    assert "PROVIDER_IMPORTED=False" in result.stdout
    assert "qwen3.8-27b | source=bundled" in result.stdout
    assert "duplicate GPU" in result.stderr


@pytest.mark.parametrize(
    "gpu_type, provision_cost, expected_source",
    [
        ("L40S", 1.0, "runpod"),
        ("L40S", None, "default"),
        ("Unknown GPU Remote Cost", None, "unknown"),
    ],
)
def test_cost_estimate_adopts_remote_cost_without_rates_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gpu_type: str,
    provision_cost: float | None,
    expected_source: str,
) -> None:
    cfg_dir = tmp_path / "cfg-remote-cost"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query = body["query"]
        if "podFindAndDeployOnDemand" in query:
            pod_input = body["variables"]["input"]
            pod_payload: dict[str, Any] = {
                "id": "pod_remote_cost",
                "name": pod_input["name"],
                "desiredStatus": "RUNNING",
            }
            if provision_cost is not None:
                pod_payload["costPerHr"] = provision_cost
            return httpx.Response(
                200,
                json={"data": {"podFindAndDeployOnDemand": pod_payload}},
            )
        if "GetPod" in query:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_remote_cost",
                            "costPerHr": 3.0,
                            "runtime": {"uptimeInSeconds": 3600},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {query}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
        cost_cache_ttl_seconds=0.0,
    )
    instance = provider.provision(gpu_type, "qwen3.8-27b")
    assert instance.metadata["hourly_rate_source"] == expected_source
    assert provider.get_cost_estimate(instance.instance_id) == pytest.approx(3.0)
    assert instance.hourly_cost_usd == pytest.approx(3.0)
    assert instance.metadata["hourly_rate_known"] is True


def test_cost_estimate_concurrent_unknown_does_not_overwrite_known_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-concurrent-cost"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    first_started = threading.Event()
    release_first = threading.Event()
    call_lock = threading.Lock()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query = body["query"]
        if "podFindAndDeployOnDemand" in query:
            pod_input = body["variables"]["input"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_race_cost",
                            "name": pod_input["name"],
                            "desiredStatus": "RUNNING",
                        }
                    }
                },
            )
        if "GetPod" in query:
            with call_lock:
                calls["n"] += 1
                index = calls["n"]
            if index == 1:
                first_started.set()
                if not release_first.wait(timeout=5.0):
                    raise AssertionError("first GetPod request was not released")
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "pod": {
                                "id": "pod_race_cost",
                                "runtime": {"uptimeInSeconds": 100},
                            }
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_race_cost",
                            "costPerHr": 2.0,
                            "runtime": {"uptimeInSeconds": 3600},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {query}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
        cost_cache_ttl_seconds=60.0,
    )
    instance = provider.provision("Unknown GPU Race", "qwen3.8-27b")
    assert instance.metadata["hourly_rate_known"] is False
    results: dict[str, Any] = {}

    def call_cost(name: str) -> None:
        try:
            results[name] = provider.get_cost_estimate(instance.instance_id)
        except Exception as exc:
            results[name] = exc

    slow_thread = threading.Thread(target=call_cost, args=("slow_unknown",), daemon=True)
    fast_thread = threading.Thread(target=call_cost, args=("fast_known",), daemon=True)
    try:
        slow_thread.start()
        assert first_started.wait(timeout=5.0)
        fast_thread.start()
        fast_thread.join(timeout=5.0)
        assert not fast_thread.is_alive()
        assert isinstance(results.get("fast_known"), float)
        assert results["fast_known"] == pytest.approx(2.0)
        release_first.set()
        slow_thread.join(timeout=5.0)
        assert not slow_thread.is_alive()
    finally:
        release_first.set()
    slow_result = results.get("slow_unknown")
    assert isinstance(slow_result, float)
    assert slow_result == pytest.approx(round((100.0 / 3600.0) * 2.0, 6))
    assert instance.hourly_cost_usd == pytest.approx(2.0)
    assert instance.metadata["hourly_rate_known"] is True
    assert isinstance(provider.get_cost_estimate(instance.instance_id), float)
    assert calls["n"] == 2


def test_empty_model_config_rejected_and_empty_rates_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-empty"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    empty_mapping = tmp_path / "empty-map.yaml"
    empty_mapping.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="empty"):
        load_model_config(empty_file)
    with pytest.raises(ConfigError, match="empty"):
        load_model_config(empty_mapping)

    factory_calls: list[Any] = []
    fake = _FakeProvider()

    def factory(**_kwargs: Any) -> _FakeProvider:
        factory_calls.append(True)
        return fake

    rc = cli.main(["up", "--config", str(empty_file)], provider_factory=factory)
    out = capsys.readouterr()
    assert rc == 2
    assert factory_calls == []
    assert fake.provision_calls == []
    assert "empty" in out.err

    _write(cfg_dir / "rates.yaml", "")
    assert load_rate_overrides() == {}
    assert RunPodProvider.hourly_rate("L40S", cloud_type="SECURE") == pytest.approx(1.09)
    rc_list = cli.main(["config", "list"])
    assert rc_list == 0


def test_config_list_ignores_current_directory_named_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-cwd"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "qwen3.8-27b").mkdir()

    rc_dir = cli.main(["config", "list"])
    out_dir = capsys.readouterr()
    assert rc_dir == 0
    assert "qwen3.8-27b | source=bundled" in out_dir.out
    assert "source=explicit" not in out_dir.out

    (tmp_path / "qwen3.8-27b").rmdir()
    (tmp_path / "qwen3.8-27b").write_text("model:\n  id: cwd/model\n", encoding="utf-8")
    rc_file = cli.main(["config", "list"])
    out_file = capsys.readouterr()
    assert rc_file == 0
    assert "qwen3.8-27b | source=bundled" in out_file.out
    assert "source=explicit" not in out_file.out


def test_config_list_reports_user_config_directory_as_broken(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-dir-entry"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    (cfg_dir / "configs" / "qwen3.8-27b.yaml").mkdir(parents=True)

    rc = cli.main(["config", "list"])
    out = capsys.readouterr()
    assert rc == 2
    assert "qwen3.8-27b | source=user" in out.out
    assert "not a file" in out.err
    assert "Traceback" not in out.err


def test_broken_symlinks_rejected_for_model_config_and_rates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-symlink"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    missing_target = tmp_path / "missing-target.yaml"
    model_link = cfg_dir / "configs" / "qwen3.8-27b.yaml"
    model_link.parent.mkdir(parents=True)
    model_link.symlink_to(missing_target)

    explicit_link = tmp_path / "explicit-link.yaml"
    explicit_link.symlink_to(missing_target)
    with pytest.raises(ConfigError, match="broken symbolic link"):
        load_model_config(explicit_link)
    with pytest.raises(ConfigError, match="broken symbolic link"):
        load_model_config_with_source("qwen3.8-27b")

    rc_show = cli.main(["config", "show", "qwen3.8-27b"])
    out_show = capsys.readouterr()
    assert rc_show == 2
    assert "broken symbolic link" in out_show.err

    rc_list = cli.main(["config", "list"])
    out_list = capsys.readouterr()
    assert rc_list == 2
    assert "qwen3.8-27b | source=user" in out_list.out
    assert "broken symbolic link" in out_list.err

    model_link.unlink()
    rates_link = cfg_dir / "rates.yaml"
    rates_link.symlink_to(tmp_path / "missing-rates.yaml")
    with pytest.raises(ConfigError, match="broken symbolic link"):
        load_rate_overrides()

    def factory(**_kwargs: Any) -> _FakeProvider:
        raise AssertionError("provider must not be created")

    rc_up = cli.main(["up", "--config", "qwen3.8-27b"], provider_factory=factory)
    out_up = capsys.readouterr()
    assert rc_up == 2
    assert "broken symbolic link" in out_up.err

    rc_list_broken_rates = cli.main(["config", "list"])
    assert rc_list_broken_rates == 2


def test_non_vllm_engine_keeps_runtime_and_omits_serving_vllm() -> None:
    cfg = normalize_model_config(
        {
            "model": {"id": "m"},
            "runtime": {
                "engine": "sglang",
                "image": "example/image:latest",
                "port": 9000,
                "startup_timeout_seconds": 120,
            },
            "hardware": {"recommended_gpu": "NVIDIA L40S"},
            "env": {"A": "1"},
        }
    )
    assert cfg["runtime"]["engine"] == "sglang"
    assert cfg["runtime"]["image"] == "example/image:latest"
    assert cfg["runtime"]["port"] == 9000
    assert "vllm" not in cfg.get("serving", {})
    assert cfg.get("vllm", {}) == {}
    assert cfg["env"] == {"A": "1"}
    normalize_model_config(cfg)

    with pytest.raises(ConfigError):
        normalize_model_config(
            {
                "model": {"id": "m"},
                "runtime": {"engine": "sglang", "port": 9000},
                "vllm": {"max_model_len": 4096},
            }
        )
    with pytest.raises(ConfigError):
        normalize_model_config(
            {
                "model": {"id": "m"},
                "runtime": {"engine": "sglang"},
                "serving": {"vllm": {"port": 8000}},
            }
        )


@pytest.mark.parametrize(
    "raw_env_value",
    ["inf", "NaN", "not-a-number", "1e999", "9" * 400, "1000000000"],
)
def test_budget_cap_handles_unusable_env_max_runtime_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_env_value: str,
) -> None:
    cfg_dir = tmp_path / "cfg-env-max-runtime"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(cfg_dir / "rates.yaml", {"runpod": {"SECURE": {"L40S": 3.5}}})
    _capture_timer_intervals(monkeypatch)
    config_path = _write(
        tmp_path / "env-max-runtime.yaml",
        {
            "model": {"id": "m"},
            "serving": {
                "vllm": {
                    "port": 8000,
                    "env": {"MAX_RUNTIME_SECONDS": raw_env_value},
                }
            },
            "providers": {"runpod": {"recommended_gpu": "NVIDIA L40S"}},
        },
    )
    captured_inputs: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        pod_input = body["variables"]["input"]
        captured_inputs.append(pod_input)
        return httpx.Response(
            200,
            json={
                "data": {
                    "podFindAndDeployOnDemand": {
                        "id": "pod_env_max",
                        "name": pod_input["name"],
                        "desiredStatus": "RUNNING",
                        "costPerHr": 3.5,
                    }
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=int(1.0 / 3.5 * 3600) + 300,
        max_budget_usd=1.0,
        requested_max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=client,
    )
    provider.provision("L40S", config_path)
    env_map = {item["key"]: item["value"] for item in captured_inputs[0]["env"]}
    assert env_map["MAX_RUNTIME_SECONDS"] == str(int(1.0 / 3.5 * 3600) + 300)


def test_bench_provision_unknown_rate_reports_unknown_and_json_null(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-bench-unknown"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    calls: dict[str, Any] = {"run": None}

    class UnknownRateBenchProvider(ComputeProvider):
        name = "unknown-rate-bench"
        capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)

        @classmethod
        def from_cli_args(cls, args: Any, **common: Any) -> UnknownRateBenchProvider:
            return cls()

        def provision(self, gpu_type: str, model_config: str, volume_id: str | None = None):
            raise AssertionError("managed_instance must be used")

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            return "https://bench.invalid"

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

        def terminate(self, instance_id: str) -> None:
            return None

        @contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: Any = None,
        ):
            try:
                yield InstanceInfo(
                    instance_id="pod_bench_unknown",
                    endpoint_url="https://bench.invalid",
                    provider="unknown-rate-bench",
                    gpu_type=gpu_type,
                    model_config=model_config,
                    hourly_cost_usd=0.0,
                    api_key="bench-key",
                    status=InstanceStatus.READY,
                    metadata={"hourly_rate_known": False},
                )
            finally:
                self.terminate("pod_bench_unknown")

    async def fake_run_benchmark(**kwargs: Any) -> Any:
        calls["run"] = kwargs
        rate = kwargs["hourly_rate_usd"]
        return eval_throughput.BenchmarkReport(
            model=kwargs["model"],
            base_url=kwargs["base_url"],
            concurrency=kwargs["concurrency"],
            num_requests=kwargs["num_requests"],
            succeeded=kwargs["num_requests"],
            failed=0,
            wall_time_s=0.1,
            cold_start_s=None,
            total_prompt_tokens=10,
            total_completion_tokens=5,
            completion_tps=50.0,
            total_tps=150.0,
            latency_p50_s=0.1,
            latency_p95_s=0.1,
            latency_max_s=0.1,
            apc_hit_rate=None,
            apc_cache_hit_tokens=None,
            hourly_rate_usd=rate,
            batch_cost_usd=None if rate is None else 0.0,
            cost_per_completed_task_usd=None if rate is None else 0.0,
        )

    monkeypatch.setattr(eval_throughput, "run_benchmark", fake_run_benchmark)
    json_path = tmp_path / "bench.json"
    register_provider("unknown-rate-bench", UnknownRateBenchProvider)
    try:
        rc = eval_throughput.main(
            [
                "--provision",
                "--provider",
                "unknown-rate-bench",
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "1",
                "--num-requests",
                "1",
                "--json-out",
                str(json_path),
            ]
        )
    finally:
        unregister_provider("unknown-rate-bench")
    out = capsys.readouterr()
    assert rc == 0
    assert calls["run"]["hourly_rate_usd"] is None
    assert "unknown" in out.out.lower()
    assert "1.09" not in out.out
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["hourly_rate_usd"] is None
    assert payload["batch_cost_usd"] is None
    assert payload["cost_per_completed_task_usd"] is None


def test_run_benchmark_with_unknown_rate_keeps_cost_fields_null() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "id": "cmpl",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        if request.url.path == "/metrics":
            return httpx.Response(200, text="")
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await eval_throughput.run_benchmark(
                base_url="https://bench.invalid/v1",
                model="m",
                concurrency=1,
                num_requests=1,
                warmup=False,
                hourly_rate_usd=None,
                http_client=client,
            )

    report = asyncio.run(_run())
    assert report.hourly_rate_usd is None
    assert report.batch_cost_usd is None
    assert report.cost_per_completed_task_usd is None


@pytest.mark.parametrize(
    "actual_cost, expected_timer",
    [(2.69, 1638), (0.5, 3600)],
)
def test_timer_shortens_to_actual_cost_cap_without_rates_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    actual_cost: float,
    expected_timer: int,
) -> None:
    cfg_dir = tmp_path / "cfg-timer-actual"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    intervals = _capture_timer_intervals(monkeypatch)
    captured_inputs: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        pod_input = body["variables"]["input"]
        captured_inputs.append(pod_input)
        return httpx.Response(
            200,
            json={
                "data": {
                    "podFindAndDeployOnDemand": {
                        "id": "pod_timer_actual",
                        "name": pod_input["name"],
                        "desiredStatus": "RUNNING",
                        "costPerHr": actual_cost,
                    }
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        cloud_type="SECURE",
        max_runtime_seconds=3600,
        max_budget_usd=1.0,
        requested_max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=client,
    )
    provider.provision("L40S", "qwen3.8-27b")
    env_map = {item["key"]: item["value"] for item in captured_inputs[0]["env"]}
    assert env_map["MAX_RUNTIME_SECONDS"] == "3600"
    assert intervals == [expected_timer]


def test_preflight_rate_check_runs_for_inherited_hourly_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg-inherited-rate"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))

    class ParentInheritedRateProvider(ComputeProvider):
        name = "inherited-rate"
        capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)

        @classmethod
        def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
            raise ConfigError("inherited hourly_rate failure")

        @classmethod
        def from_cli_args(cls, args: Any, **common: Any) -> Any:
            raise AssertionError("provider must not be created")

        def provision(self, gpu_type: str, model_config: str, volume_id: str | None = None):
            raise AssertionError("provider must not be created")

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            return ""

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

        def terminate(self, instance_id: str) -> None:
            return None

    class InheritedRateProvider(ParentInheritedRateProvider):
        pass

    register_provider("inherited-rate", InheritedRateProvider)
    try:

        def factory(**_kwargs: Any) -> Any:
            raise AssertionError("provider factory must not be created")

        rc_cli = cli.main(
            ["up", "--provider", "inherited-rate", "--config", "qwen3.8-27b"],
            provider_factory=factory,
        )
        out_cli = capsys.readouterr()
        assert rc_cli == 2
        assert "inherited hourly_rate failure" in out_cli.err

        rc_bench = eval_throughput.main(
            ["--provision", "--provider", "inherited-rate", "--config", "qwen3.8-27b"]
        )
        out_bench = capsys.readouterr()
        assert rc_bench == 2
        assert "inherited hourly_rate failure" in out_bench.err
    finally:
        unregister_provider("inherited-rate")


def test_load_runpod_rate_overrides_normalizes_only_runpod_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-runpod-only-aliases"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    _write(
        cfg_dir / "rates.yaml",
        {
            "runpod": {"SECURE": {"L40S": 3.5}},
            "other": {"SECURE": {"L40S": 1.0, "NVIDIA L40S": 2.0}},
        },
    )
    assert load_runpod_rate_overrides() == {
        "SECURE": {resolve_gpu_type_id("L40S"): 3.5},
    }
    all_rates = load_rate_overrides()
    assert set(all_rates["other"]["SECURE"]) == {"L40S", "NVIDIA L40S"}


def test_cli_config_rejects_unknown_global_option_before_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--bogus-flag", "config", "list"])
    assert exc_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_secret_key_detection_treats_dots_as_separators() -> None:
    redacted = redact_config_for_display(
        {
            "model": {
                "id": "m",
                "hf.token": "dot_secret_one",
                "api.key": "dot_secret_two",
            },
            "serving": {
                "vllm": {
                    "env": {"safe.name": "env_secret"},
                    "extra_args": ["--api.key", "arg_secret", "--max-model-len", "4096"],
                }
            },
            "nested": {"a.b.secret": "dot_secret_three"},
            "plain.name": "ok",
        }
    )
    assert redacted["model"]["hf.token"] == "***"
    assert redacted["model"]["api.key"] == "***"
    assert redacted["serving"]["vllm"]["env"]["safe.name"] == "***"
    assert redacted["serving"]["vllm"]["extra_args"] == [
        "--api.key",
        "***",
        "--max-model-len",
        "4096",
    ]
    assert redacted["nested"]["a.b.secret"] == "***"
    assert redacted["plain.name"] == "ok"


def test_config_show_does_not_import_provider_modules(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parent.parent / "src"
    env = {
        **os.environ,
        "COMMANDINFER_CONFIG_DIR": str(tmp_path / "cfg-show"),
        "PYTHONPATH": str(repo_src),
    }
    code = (
        "import sys\n"
        "from commandinfer import cli\n"
        "rc = cli.main(['config', 'show', 'qwen3.8-27b'])\n"
        "imported = any(\n"
        "    name == 'commandinfer.providers' or name.startswith('commandinfer.providers.')\n"
        "    for name in sys.modules\n"
        ")\n"
        "print('PROVIDER_IMPORTED=' + str(imported))\n"
        "raise SystemExit(rc)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PROVIDER_IMPORTED=False" in result.stdout
    assert "source=bundled" in result.stdout


def test_home_config_paths_are_displayed_with_tilde(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("COMMANDINFER_CONFIG_DIR", raising=False)
    home_configs = Path.home() / ".config" / "commandinfer" / "configs"
    _write(
        home_configs / "qwen3.8-27b.yaml",
        _new_format_from_raw(_bundled_raw("qwen3.8-27b")),
    )
    expected_path = "~/.config/commandinfer/configs/qwen3.8-27b.yaml"
    home_abs = str(Path.home())

    rc_list = cli.main(["config", "list"])
    out_list = capsys.readouterr()
    assert rc_list == 0
    assert "qwen3.8-27b | source=user" in out_list.out
    assert expected_path in out_list.out
    assert home_abs not in out_list.out

    rc_show = cli.main(["config", "show", "qwen3.8-27b"])
    out_show = capsys.readouterr()
    assert rc_show == 0
    assert expected_path in out_show.out
    assert home_abs not in out_show.out

    _patch_batch_no_network(monkeypatch)
    fake = _FakeProvider()
    rc_exec = cli.main(
        ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    out_exec = capsys.readouterr()
    assert rc_exec == 0
    assert expected_path in out_exec.err
    assert home_abs not in out_exec.err

    tasks_file = _write_tasks(tmp_path / "tasks.jsonl")
    out_dir = tmp_path / "out_tilde"
    rc_batch = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    out_batch = capsys.readouterr()
    assert rc_batch == 0
    assert expected_path in out_batch.err
    assert home_abs not in out_batch.err
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["config_source"]["path"] == expected_path


def test_missing_dir_spec_prefers_user_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg-missing-dir"
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(cfg_dir))
    monkeypatch.chdir(tmp_path)
    _write(
        cfg_dir / "configs" / "qwen3.8-27b.yaml",
        {"model": {"id": "user/missing-dir"}},
    )
    cfg, source = load_model_config_with_source("missing-dir/qwen3.8-27b.yaml")
    assert source.kind == "user"
    assert source.overrides_bundled is True
    assert cfg["model"]["id"] == "user/missing-dir"
