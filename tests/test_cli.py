"""Unit tests for commandinfer.cli (up / status / down / bench)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.providers.base import HealthCheckTimeoutError, InstanceInfo, InstanceStatus


class FakeRunPodProvider:
    """In-memory stub implementing the RunPodProvider methods used by cli.py."""

    def __init__(
        self,
        *,
        fail_wait: bool = False,
        cost_usd: float = 0.25,
    ) -> None:
        self.fail_wait = fail_wait
        self.cost_usd = cost_usd
        self.provision_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: dict[str, Any] | None = None,
    ) -> InstanceInfo:
        call: dict[str, Any] = {
            "gpu_type": gpu_type,
            "model_config": model_config,
            "volume_id": volume_id,
        }
        if vllm_overrides:
            call["vllm_overrides"] = dict(vllm_overrides)
        self.provision_calls.append(call)
        return InstanceInfo(
            instance_id="pod_cli_123",
            endpoint_url="https://pod_cli_123-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=1.09,
            created_at=datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc),
            volume_id=volume_id,
            api_key="ci-test-secret",
            status=InstanceStatus.STARTING,
            metadata={"vllm_overrides": dict(vllm_overrides)} if vllm_overrides else {},
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        if self.fail_wait:
            raise HealthCheckTimeoutError("timed out")
        return f"https://{instance_id}-8000.proxy.runpod.net"

    def get_cost_estimate(self, instance_id: str) -> float:
        return self.cost_usd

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


def test_cli_up_status_down_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider(cost_usd=0.3633)

    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b",
            "--volume-id",
            "tg8ssv0gya",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.provision_calls == [
        {
            "gpu_type": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "model_config": "qwen3.8-27b",
            "volume_id": "tg8ssv0gya",
        }
    ]
    out = capsys.readouterr().out
    assert "pod_cli_123" in out
    assert "https://pod_cli_123-8000.proxy.runpod.net/v1" in out
    assert "ci-test-secret" in out

    saved = cli.load_state(state_file)
    assert "pod_cli_123" in saved
    assert saved["pod_cli_123"]["api_key"] == "ci-test-secret"

    # status reads tracked instances and prints cost estimate
    rc_status = cli.main(
        ["--state-file", str(state_file), "status"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert "pod_cli_123" in status_out
    assert "$0.3633" in status_out

    # down without explicit ID terminates the single tracked instance
    rc_down = cli.main(
        ["--state-file", str(state_file), "down"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_down == 0
    assert fake.terminated_ids == ["pod_cli_123"]
    assert cli.load_state(state_file) == {}


def test_cli_up_terminates_pod_if_health_check_fails(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider(fail_wait=True)

    with pytest.raises(HealthCheckTimeoutError):
        cli.main(
            ["--state-file", str(state_file), "up", "--config", "qwen3.8-27b"],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )

    assert fake.terminated_ids == ["pod_cli_123"]
    assert not state_file.exists()


def test_cli_down_all_terminates_multiple_instances(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_a": {"instance_id": "pod_a"},
            "pod_b": {"instance_id": "pod_b"},
        },
    )
    fake = FakeRunPodProvider()

    rc = cli.main(
        ["--state-file", str(state_file), "down", "--all"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_a", "pod_b"]
    assert cli.load_state(state_file) == {}


def test_cli_bench_reports_missing_benchmark_module(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_missing(name: str) -> Any:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(cli.importlib, "import_module", _raise_missing)
    rc = cli.main(["bench"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "commandinfer.benchmarks.eval_throughput" in err


def test_cli_exec_injects_env_redacts_secrets_and_terminates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_super_secret")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret")

    out_json = tmp_path / "captured_env.json"
    fake = FakeRunPodProvider(cost_usd=0.1234)
    captured_factory_kwargs: dict[str, Any] = {}

    def _factory(**kwargs: Any) -> FakeRunPodProvider:
        captured_factory_kwargs.update(kwargs)
        return fake

    child_script = (
        "import json, os, sys; "
        f"open({str(out_json)!r}, 'w').write(json.dumps({{"
        "'args': sys.argv[1:], "
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL'), "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'model': os.environ.get('COMMANDINFER_MODEL'), "
        "'budget': os.environ.get('COMMANDINFER_CONTEXT_BUDGET'), "
        "'has_runpod': 'RUNPOD_API_KEY' in os.environ, "
        "'has_hf': 'HF_TOKEN' in os.environ"
        "}))"
    )

    import sys as _sys

    rc = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--volume-id",
            "tg8ssv0gya",
            "--idle-timeout",
            "300",
            "--",
            _sys.executable,
            "-c",
            child_script,
            "--preset",
            "commandinfer",
            "--doctor",
        ],
        provider_factory=_factory,  # type: ignore[arg-type]
    )

    assert rc == 0
    assert captured_factory_kwargs["idle_timeout_seconds"] == 300
    assert fake.terminated_ids == ["pod_cli_123"]

    import json

    env_dump = json.loads(out_json.read_text(encoding="utf-8"))
    assert env_dump["args"] == ["--preset", "commandinfer", "--doctor"]
    assert env_dump["base_url"] == "https://pod_cli_123-8000.proxy.runpod.net/v1"
    assert env_dump["api_key"] == "ci-test-secret"
    assert env_dump["model"] == "qwen3.8-27b"
    assert env_dump["budget"] == "36864"  # 40960 - 4096
    assert env_dump["has_runpod"] is False
    assert env_dump["has_hf"] is False

    err = capsys.readouterr().err
    assert "$0.1234" in err


def test_cli_exec_nonzero_exit_still_terminates_and_propagates_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys as _sys

    fake = FakeRunPodProvider(cost_usd=0.05)
    rc = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--context-reserve",
            "8192",
            "--",
            _sys.executable,
            "-c",
            "import os, sys; assert os.environ['COMMANDINFER_CONTEXT_BUDGET'] == '32768'; sys.exit(42)",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 42
    assert fake.terminated_ids == ["pod_cli_123"]
    assert "$0.0500" in capsys.readouterr().err


def test_cli_exec_reuse_and_instance_id_do_not_terminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import sys as _sys

    monkeypatch.setenv("RUNPOD_API_KEY", "rp_secret")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")

    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_existing": {
                "instance_id": "pod_existing",
                "openai_base_url": "https://pod_existing-8000.proxy.runpod.net/v1",
                "api_key": "ci-existing-key",
                "model_config": "llm-jp-4.1-33b",
                "hourly_cost_usd": 1.09,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        },
    )
    out_json = tmp_path / "reuse_env.json"
    fake = FakeRunPodProvider()

    child_script = (
        "import json, os; "
        f"open({str(out_json)!r}, 'w').write(json.dumps({{"
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL'), "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'model': os.environ.get('COMMANDINFER_MODEL'), "
        "'budget': os.environ.get('COMMANDINFER_CONTEXT_BUDGET'), "
        "'has_runpod': 'RUNPOD_API_KEY' in os.environ, "
        "'has_hf': 'HF_TOKEN' in os.environ"
        "}))"
    )

    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--reuse",
            "--",
            _sys.executable,
            "-c",
            child_script,
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == []
    assert fake.provision_calls == []

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["base_url"] == "https://pod_existing-8000.proxy.runpod.net/v1"
    assert data["api_key"] == "ci-existing-key"
    assert data["model"] == "llm-jp-4.1-33b-thinking"
    assert data["budget"] == "28672"  # 32768 - 4096
    assert data["has_runpod"] is False
    assert data["has_hf"] is False

    # --instance-id with unknown ID returns exit code 2
    rc_missing = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--instance-id",
            "pod_unknown",
            "--",
            _sys.executable,
            "-c",
            "pass",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_missing == 2


def test_cli_exec_reuse_errors_when_zero_or_multiple_tracked(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys as _sys

    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider()

    # 0 tracked instances
    rc_zero = cli.main(
        ["--state-file", str(state_file), "exec", "--reuse", "--", _sys.executable, "-c", "pass"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_zero == 2
    assert "found 0" in capsys.readouterr().err

    # 2 tracked instances
    cli.save_state(
        state_file,
        {
            "pod_1": {"instance_id": "pod_1", "openai_base_url": "https://p1/v1"},
            "pod_2": {"instance_id": "pod_2", "openai_base_url": "https://p2/v1"},
        },
    )
    rc_multi = cli.main(
        ["--state-file", str(state_file), "exec", "--reuse", "--", _sys.executable, "-c", "pass"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_multi == 2
    assert "found 2" in capsys.readouterr().err


def test_commandagent_preset_template_matches_exec_env_contract() -> None:
    import tomllib

    template_path = (
        Path(__file__).resolve().parent.parent / "examples" / "commandagent" / "config.toml"
    )
    data = tomllib.loads(template_path.read_text(encoding="utf-8"))
    presets = data["preset"]

    base = presets["commandinfer"]
    assert base["provider"] == "openai-compatible"
    assert base["base_url"] == "${COMMANDINFER_BASE_URL}"
    assert base["api_key_env"] == "COMMANDINFER_API_KEY"
    assert base["model"] == "${COMMANDINFER_MODEL}"
    assert base["context_budget"] == "${COMMANDINFER_CONTEXT_BUDGET}"
    assert base["api"] == "chat_completions"
    assert base["tool_protocol"] == "native"
    assert base["stream"] == "on"
    assert base["classifier_disable_thinking"] is True
    assert base["chat_timeout_secs"] >= 300

    assert presets["commandinfer-nvfp4"]["extends"] == "commandinfer"
    assert presets["commandinfer-nvfp4"]["model"] == "qwen3.8-27b-nvfp4"
    assert presets["commandinfer-nvfp4"]["context_budget"] == 32768
    assert presets["commandinfer-nvfp4"]["stream"] == "on"
    assert presets["commandinfer-nvfp4"]["classifier_disable_thinking"] is True
    assert presets["commandinfer-nvfp4"]["chat_timeout_secs"] == 600
    assert presets["commandinfer-nvfp4-131k"]["extends"] == "commandinfer"
    assert presets["commandinfer-nvfp4-131k"]["model"] == "qwen3.8-27b-nvfp4"
    assert presets["commandinfer-nvfp4-131k"]["context_budget"] == 65536
    assert presets["commandinfer-nvfp4-131k"]["stream"] == "on"
    assert presets["commandinfer-nvfp4-131k"]["classifier_disable_thinking"] is True
    assert presets["commandinfer-nvfp4-131k"]["chat_timeout_secs"] == 600
    assert presets["commandinfer-qwen38"]["extends"] == "commandinfer"
    assert presets["commandinfer-qwen38"]["model"] == "qwen3.8-27b"
    assert presets["commandinfer-qwen38"]["context_budget"] == 36864
    assert presets["commandinfer-llmjp"]["extends"] == "commandinfer"
    assert presets["commandinfer-llmjp"]["model"] == "llm-jp-4.1-33b-thinking"
    assert presets["commandinfer-llmjp"]["context_budget"] == 28672


def test_cli_up_and_exec_vllm_overrides_docker_args_and_context_budget(
    tmp_path: Path,
) -> None:
    import json
    import sys as _sys

    import httpx

    from commandinfer.providers.runpod import RunPodProvider

    captured_docker_args: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                captured_docker_args.append(body["variables"]["input"]["dockerArgs"])
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_override_131k",
                                "name": body["variables"]["input"]["name"],
                                "desiredStatus": "RUNNING",
                                "costPerHr": 2.69,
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
                                "id": "pod_override_131k",
                                "costPerHr": 2.69,
                                "runtime": {"uptimeInSeconds": 60},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected GraphQL query: {query}")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b-nvfp4"}]})
        raise AssertionError(f"Unexpected URL: {request.url}")

    def _factory(**kwargs: Any) -> RunPodProvider:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        return RunPodProvider(
            api_key="test-key",
            poll_interval=0.01,
            max_runtime_seconds=kwargs.get("max_runtime_seconds"),
            idle_timeout_seconds=kwargs.get("idle_timeout_seconds"),
            cloud_type=kwargs.get("cloud_type", "SECURE"),
            vllm_api_key=kwargs.get("vllm_api_key"),
            terminate_on_exit=False,
            http_client=client,
        )

    state_file = tmp_path / "instances.json"
    out_reuse = tmp_path / "reuse_budget.json"
    out_exec = tmp_path / "exec_budget.json"

    # 1) commandinfer up with --max-model-len and --max-num-seqs overrides dockerArgs & saves state
    rc_up = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b-nvfp4",
            "--max-model-len",
            "131072",
            "--max-num-seqs",
            "32",
        ],
        provider_factory=_factory,
    )
    assert rc_up == 0
    assert "--max-model-len 131072" in captured_docker_args[0]
    assert "--max-num-seqs 32" in captured_docker_args[0]
    assert "--max-model-len 40960" not in captured_docker_args[0]
    assert "--max-num-seqs 128" not in captured_docker_args[0]

    # 2) commandinfer exec --reuse inherits saved max_model_len for COMMANDINFER_CONTEXT_BUDGET
    rc_reuse = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--reuse",
            "--",
            _sys.executable,
            "-c",
            f"import json, os; open({str(out_reuse)!r}, 'w').write(json.dumps({{'budget': os.environ['COMMANDINFER_CONTEXT_BUDGET']}}))",
        ],
        provider_factory=_factory,
    )
    assert rc_reuse == 0
    assert json.loads(out_reuse.read_text(encoding="utf-8"))["budget"] == "126976"  # 131072 - 4096

    # 3) commandinfer exec on-demand applies overrides to both RunPod dockerArgs and COMMANDINFER_CONTEXT_BUDGET
    rc_exec = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b-nvfp4",
            "--max-model-len",
            "131072",
            "--max-num-seqs",
            "32",
            "--context-reserve",
            "65536",
            "--",
            _sys.executable,
            "-c",
            f"import json, os; open({str(out_exec)!r}, 'w').write(json.dumps({{'budget': os.environ['COMMANDINFER_CONTEXT_BUDGET'], 'model': os.environ['COMMANDINFER_MODEL']}}))",
        ],
        provider_factory=_factory,
    )
    assert rc_exec == 0
    assert "--max-model-len 131072" in captured_docker_args[1]
    assert "--max-num-seqs 32" in captured_docker_args[1]
    exec_data = json.loads(out_exec.read_text(encoding="utf-8"))
    assert exec_data["budget"] == "65536"  # 131072 - 65536
    assert exec_data["model"] == "qwen3.8-27b-nvfp4"


def test_cli_exec_does_not_consume_provider_in_child_argv(tmp_path: Path) -> None:
    import json

    import sys as _sys

    out_json = tmp_path / "child_args.json"
    fake = FakeRunPodProvider(cost_usd=0.0)
    child_script = f"import json, sys; open({str(out_json)!r}, 'w').write(json.dumps(sys.argv[1:]))"
    rc = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--",
            _sys.executable,
            "-c",
            child_script,
            "--provider",
            "unknown",
            "--provider=fake",
            "--provider",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8")) == [
        "--provider",
        "unknown",
        "--provider=fake",
        "--provider",
    ]
    assert fake.terminated_ids == ["pod_cli_123"]


@pytest.mark.parametrize(
    "argv",
    [
        ["exec", "--config", "qwen3.8-27b", "/bin/echo", "--provider", "unknown"],
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--provider",
            "runpod",
            "/bin/echo",
            "--provider",
            "child",
        ],
    ],
)
def test_cli_exec_without_separator_keeps_child_provider_args(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    captured_cmds: list[list[str]] = []
    providers: list[Any] = []
    real_create = cli._create_provider

    def _recording_create(provider_cls, args, subcommand, provider_factory, **common):  # type: ignore[no-untyped-def]
        providers.append(provider_cls)
        return real_create(provider_cls, args, subcommand, provider_factory, **common)

    monkeypatch.setattr(cli, "_create_provider", _recording_create)
    monkeypatch.setattr(
        cli, "_run_child_process", lambda cmd, env: captured_cmds.append(list(cmd)) or 0
    )
    fake = FakeRunPodProvider()
    rc = cli.main(argv, provider_factory=lambda **_: fake)  # type: ignore[arg-type]
    assert rc == 0
    assert providers == [RunPodProvider]
    assert captured_cmds == [["/bin/echo", "--provider", argv[-1]]]
    assert fake.terminated_ids == ["pod_cli_123"]


def test_cli_exec_without_separator_skips_option_values_before_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_cmds: list[list[str]] = []
    monkeypatch.setattr(
        cli, "_run_child_process", lambda cmd, env: captured_cmds.append(list(cmd)) or 0
    )
    fake = FakeRunPodProvider()
    rc = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--gpu",
            "NVIDIA L40S",
            "--volume-id",
            "tg8ssv0gya",
            "--cloud-type",
            "SECURE",
            "--max-runtime",
            "1200",
            "--idle-timeout",
            "60",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--context-reserve",
            "1024",
            "--vllm-api-key",
            "test-key",
            "--provider",
            "runpod",
            "/bin/echo",
            "--provider",
            "child",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert captured_cmds == [["/bin/echo", "--provider", "child"]]
    assert fake.terminated_ids == ["pod_cli_123"]


@pytest.mark.parametrize(
    "argv",
    [
        ["up", "--provider="],
        ["up", "--provider", ""],
        ["exec", "--provider=", "/bin/echo"],
        ["exec", "--provider", "", "/bin/echo"],
        ["batch", "--provider=", "--tasks", "missing.jsonl"],
        ["status", "--provider="],
        ["down", "--provider="],
    ],
)
def test_cli_empty_provider_exits_2_before_provider_creation(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    def _no_provider(**_kw: Any) -> Any:
        raise AssertionError("provider must not be created")

    rc = cli.main(argv, provider_factory=_no_provider)
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider ''" in err
    assert "runpod" in err


def test_cli_up_terminates_pod_if_state_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRunPodProvider()

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "save_state", _boom)
    with pytest.raises(OSError, match="disk full"):
        cli.main(
            [
                "--state-file",
                str(tmp_path / "instances.json"),
                "up",
                "--config",
                "qwen3.8-27b",
            ],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )
    assert fake.terminated_ids == ["pod_cli_123"]


def test_cli_up_terminates_pod_if_state_load_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRunPodProvider()

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("state unreadable")

    monkeypatch.setattr(cli, "load_state", _boom)
    with pytest.raises(OSError, match="state unreadable"):
        cli.main(
            [
                "--state-file",
                str(tmp_path / "instances.json"),
                "up",
                "--config",
                "qwen3.8-27b",
            ],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )
    assert fake.terminated_ids == ["pod_cli_123"]


def test_cli_up_terminates_pod_if_collision_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {"pod_cli_123": {"instance_id": "pod_cli_123", "provider": "runpod"}},
    )
    fake = FakeRunPodProvider()

    def _boom(_record: Any) -> str:
        raise RuntimeError("corrupt record")

    monkeypatch.setattr(cli, "_record_provider_name", _boom)
    with pytest.raises(RuntimeError, match="corrupt record"):
        cli.main(
            ["--state-file", str(state_file), "up", "--config", "qwen3.8-27b"],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )
    assert fake.terminated_ids == ["pod_cli_123"]


def test_cli_up_status_down_disable_provider_atexit_termination(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider()
    captured: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeRunPodProvider:
        captured.append(dict(kwargs))
        return fake

    assert (
        cli.main(
            ["--state-file", str(state_file), "up", "--config", "qwen3.8-27b"],
            provider_factory=factory,  # type: ignore[arg-type]
        )
        == 0
    )
    assert (
        cli.main(
            ["--state-file", str(state_file), "status"],
            provider_factory=factory,  # type: ignore[arg-type]
        )
        == 0
    )
    assert (
        cli.main(
            ["--state-file", str(state_file), "down"],
            provider_factory=factory,  # type: ignore[arg-type]
        )
        == 0
    )
    assert len(captured) == 3
    assert all(kwargs.get("terminate_on_exit") is False for kwargs in captured)


def test_cli_up_from_cli_args_does_not_register_atexit_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import httpx

    from commandinfer.providers import runpod as runpod_module

    monkeypatch.setenv("RUNPOD_API_KEY", "test-key")
    registered: list[Any] = []
    monkeypatch.setattr(
        runpod_module.atexit,
        "register",
        lambda func, *_args, **_kwargs: registered.append(func),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            assert "podFindAndDeployOnDemand" in body["query"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_up_atexit",
                            "name": body["variables"]["input"]["name"],
                            "desiredStatus": "RUNNING",
                            "costPerHr": 2.69,
                        }
                    }
                },
            )
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})
        raise AssertionError(f"Unexpected request: {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(
        runpod_module.httpx,
        "Client",
        lambda *_args, **_kwargs: real_client(transport=httpx.MockTransport(handler)),
    )

    state_file = tmp_path / "instances.json"
    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b",
        ]
    )
    assert rc == 0
    assert registered == []
    assert "pod_up_atexit" in cli.load_state(state_file)


def test_cli_provider_equals_syntax_selects_provider(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider()
    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--provider=runpod",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert cli.load_state(state_file)["pod_cli_123"]["provider"] == "runpod"


def test_cli_provider_abbreviation_mismatch_exits_2_without_provider_creation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _no_provider(**_kwargs: Any) -> Any:
        raise AssertionError("provider must not be created")

    rc = cli.main(["up", "--prov", "nonexistent"], provider_factory=_no_provider)
    assert rc == 2
    err = capsys.readouterr().err
    assert "does not match" in err
    assert "runpod" in err


def test_cli_provider_abbreviation_to_default_still_works(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider()
    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--prov",
            "runpod",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert cli.load_state(state_file)["pod_cli_123"]["provider"] == "runpod"


def test_cli_global_option_abbreviation_still_runs_batch_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RUNPOD_VOLUME_ID", raising=False)
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        '{"id": "t1", "cmd": ["/bin/true"]}\n',
        encoding="utf-8",
    )

    def _no_provider(**_kwargs: Any) -> Any:
        raise AssertionError("provider must not be created")

    rc = cli.main(
        [
            "--state-f",
            str(tmp_path / "instances.json"),
            "batch",
            "--tasks",
            str(tasks_file),
            "--cloud",
            "community",
            "--volume-id",
            "vol_123",
        ],
        provider_factory=_no_provider,
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "COMMUNITY" in err
    assert "Network Volume" in err


def test_cli_exec_double_dash_after_value_option_is_not_skipped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["exec", "--config", "--", "--provider", "unknown", "echo", "hi"])
    assert exc_info.value.code == 2
    assert "expected one argument" in capsys.readouterr().err


def test_cli_accepts_max_runtime_seconds_alias_on_up_and_exec() -> None:
    parser = cli.build_parser()
    up_args = parser.parse_args(
        ["up", "--config", "qwen3.8-27b-nvfp4-131k", "--max-runtime-seconds", "5400"]
    )
    assert up_args.max_runtime == 5400

    exec_args = parser.parse_args(
        [
            "exec",
            "--config",
            "qwen3.8-27b-nvfp4-131k",
            "--max-runtime-seconds",
            "7200",
            "--",
            "echo",
            "ok",
        ]
    )
    assert exec_args.max_runtime == 7200


@pytest.mark.parametrize(
    "extra",
    [
        ["--resume-mode", "success"],
        ["--resume-mode", "completed"],
        ["--resume-completed-exit-codes", "1,3"],
        ["--resume", "--resume-completed-exit-codes", "1,3"],
        ["--resume", "--resume-mode", "success", "--resume-completed-exit-codes", "1"],
    ],
)
def test_cli_batch_resume_mode_options_need_resume_and_completed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    # Issue #24 AC 2b / AC 3: misuse is a config error (exit 2) before anything starts.
    def _no_provider(**_kw: Any) -> Any:
        raise AssertionError("provider must not be created")

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tmp_path / "missing.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            *extra,
        ],
        provider_factory=_no_provider,
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--resume" in err and "ERROR" in err
