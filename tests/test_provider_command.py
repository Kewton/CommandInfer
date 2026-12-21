"""End-to-end tests for YAML-defined command providers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from commandinfer import cli
from commandinfer import config as config_module
from commandinfer.providers import command as command_module
from commandinfer.providers.base import ProviderCapabilities

_UNSET = object()

FAKE_CLOUD_SCRIPT = textwrap.dedent(
    r"""
    #!/usr/bin/env python3
    import json
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time
    from pathlib import Path


    def state_dir():
        return Path(os.environ["FAKE_CLOUD_STATE_DIR"])


    def log(record):
        raw = os.environ.get("FAKE_CLOUD_LOG")
        if not raw:
            return
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


    def env_check():
        raw = os.environ.get("FAKE_CLOUD_CHECK_ENV", "")
        names = [name.strip() for name in raw.split(",") if name.strip()]
        return {name: name in os.environ for name in names}


    def read_state(instance_id):
        path = state_dir() / f"{instance_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None


    def write_state(instance_id, data):
        directory = state_dir()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{instance_id}.json").write_text(
            json.dumps(data), encoding="utf-8"
        )


    def stop_server(state):
        pid = state.get("server_pid") if state else None
        if isinstance(pid, int):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


    def free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]


    def start_server(port, model):
        script = str(Path(__file__).resolve())
        proc = subprocess.Popen(
            [sys.executable, script, "serve", str(port), model],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return proc.pid
            except OSError:
                time.sleep(0.02)
        raise SystemExit("server did not start")


    def serve(port, model):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body=b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                mode = os.environ.get("FAKE_CLOUD_SERVER_MODE", "normal")
                if self.path == "/v1/models":
                    if mode == "redirect":
                        self.send_response(302)
                        self.send_header("Location", "/v1/models2")
                        self.end_headers()
                        return
                    if mode == "never_ready":
                        self._send(503, b"starting", "text/plain")
                        return
                    body = json.dumps(
                        {"object": "list", "data": [{"id": model}]}
                    ).encode()
                    self._send(200, body)
                    return
                if self.path == "/metrics":
                    self._send(200, b"vllm:generation_tokens_total 0\n", "text/plain")
                    return
                self._send(404, b"not found", "text/plain")

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.serve_forever()


    def parse_option(argv, name, default=None):
        if name in argv:
            index = argv.index(name)
            if index + 1 < len(argv):
                return argv[index + 1]
        return default


    def provision(argv):
        prefix = os.environ.get("FAKE_CLOUD_INSTANCE_PREFIX", "inst")
        instance_id = os.environ.get("FAKE_CLOUD_INSTANCE_ID") or (
            f"{prefix}-{os.getpid()}-{int(time.monotonic_ns() % 1000000)}"
        )
        mode = os.environ.get("FAKE_CLOUD_PROVISION_MODE", "normal")
        served = parse_option(argv, "--served-model-name", "qwen3.8-27b")
        log({"kind": "provision", "instance_id": instance_id, "argv": argv, "env": env_check()})
        if mode == "no_id_silent":
            write_state(instance_id, {"instance_id": instance_id, "status": "running"})
            return 1
        if mode == "invalid_json":
            print("not-json", flush=True)
            return 0
        if mode == "invalid_id_empty":
            print(json.dumps({"instance_id": "", "endpoint_url": "http://127.0.0.1:1/v1"}))
            return 0
        if mode == "invalid_id_dash":
            print(json.dumps({"instance_id": "-bad", "endpoint_url": "http://127.0.0.1:1/v1"}))
            return 0
        if mode == "invalid_id_control":
            print(
                json.dumps(
                    {"instance_id": "bad\x01id", "endpoint_url": "http://127.0.0.1:1/v1"}
                )
            )
            return 0
        if mode == "no_id_json":
            print(json.dumps({"endpoint_url": "http://127.0.0.1:1/v1"}))
            return 0
        if mode == "delayed_no_id":
            time.sleep(float(os.environ.get("FAKE_CLOUD_SLEEP_SECONDS", "0.4")))
            return 0
        if mode == "block_no_id":
            ready = os.environ.get("FAKE_CLOUD_READY_FILE")
            if ready:
                Path(ready).write_text("ready", encoding="utf-8")
            fifo = os.environ.get("FAKE_CLOUD_FIFO", "")
            if fifo:
                with open(fifo, "r", encoding="utf-8") as handle:
                    handle.readline()
            return 0
        if mode == "wait_fifo_id":
            ready = os.environ.get("FAKE_CLOUD_READY_FILE")
            if ready:
                Path(ready).write_text("ready", encoding="utf-8")
            fifo = os.environ.get("FAKE_CLOUD_FIFO", "")
            if fifo:
                with open(fifo, "r", encoding="utf-8") as handle:
                    handle.readline()
            print(
                json.dumps(
                    {
                        "instance_id": instance_id,
                        "endpoint_url": "http://127.0.0.1:1/v1",
                    }
                ),
                flush=True,
            )
            return 0
        if mode == "print_id_then_block":
            print(
                json.dumps(
                    {
                        "instance_id": instance_id,
                        "endpoint_url": "http://127.0.0.1:1/v1",
                    }
                ),
                flush=True,
            )
            ready = os.environ.get("FAKE_CLOUD_READY_FILE")
            if ready:
                Path(ready).write_text("ready", encoding="utf-8")
            fifo = os.environ.get("FAKE_CLOUD_FIFO", "")
            if fifo:
                with open(fifo, "r", encoding="utf-8") as handle:
                    handle.readline()
            return 0
        if mode in ("grandchild_stdout", "overflow_output"):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            pid_file = os.environ.get("FAKE_CLOUD_CHILD_PID_FILE")
            if pid_file:
                Path(pid_file).write_text(str(child.pid), encoding="utf-8")
            if mode == "grandchild_stdout":
                print(
                    json.dumps(
                        {
                            "instance_id": instance_id,
                            "endpoint_url": "http://example.com/v1",
                        }
                    ),
                    flush=True,
                )
                return 0
            try:
                sys.stdout.write("x" * (2 * 1024 * 1024))
                sys.stdout.flush()
            except BrokenPipeError:
                pass
            return 0
        port = free_port()
        server_pid = start_server(port, served)
        state = {
            "instance_id": instance_id,
            "status": "running",
            "server_pid": server_pid,
            "port": port,
            "argv": argv,
        }
        write_state(instance_id, state)
        endpoint = f"http://127.0.0.1:{port}/v1"
        if mode == "delayed_id":
            time.sleep(float(os.environ.get("FAKE_CLOUD_SLEEP_SECONDS", "0.4")))
        response_env = os.environ.get("FAKE_CLOUD_RESPONSE_JSON")
        if response_env:
            line = response_env.replace("__INSTANCE_ID__", instance_id).replace(
                "__ENDPOINT_URL__", endpoint
            )
        else:
            parts = [
                f'"instance_id": {json.dumps(instance_id)}',
                f'"endpoint_url": {json.dumps(endpoint)}',
            ]
            hourly = os.environ.get("FAKE_CLOUD_HOURLY_JSON")
            if hourly and hourly != "__OMIT__":
                parts.append(f'"hourly_cost_usd": {hourly}')
            key_env = os.environ.get("FAKE_CLOUD_RESPONSE_API_KEY_ENV")
            if key_env:
                parts.append(f'"api_key_env": {json.dumps(key_env)}')
            line = "{" + ", ".join(parts) + "}"
        print(line, flush=True)
        blanks = int(os.environ.get("FAKE_CLOUD_TRAILING_BLANK_LINES", "0"))
        for _ in range(blanks):
            print("", flush=True)
        if mode == "nonzero_with_id":
            return 3
        if mode == "timeout_with_id":
            time.sleep(30)
            return 0
        return int(os.environ.get("FAKE_CLOUD_PROVISION_EXIT", "0"))


    def status(argv):
        instance_id = argv[-1] if argv else ""
        log({"kind": "status", "instance_id": instance_id, "argv": argv, "env": env_check()})
        mode = os.environ.get("FAKE_CLOUD_STATUS_MODE", "normal")
        marker = state_dir() / f"{instance_id}.status_mode"
        if marker.exists():
            mode = marker.read_text(encoding="utf-8").strip()
        if mode == "fail":
            return 1
        if mode == "invalid_json":
            print("not-json", flush=True)
            return 0
        if mode == "invalid_status":
            print(json.dumps({"status": 123}), flush=True)
            return 0
        if mode == "always_running":
            print(json.dumps({"status": "running"}), flush=True)
            return 0
        if mode == "not_found":
            print(json.dumps({"status": "not_found"}), flush=True)
            return 0
        state = read_state(instance_id)
        if state is None:
            print(json.dumps({"status": "not_found"}), flush=True)
            return 0
        print(json.dumps({"status": state.get("status", "running")}), flush=True)
        return 0


    def terminate(argv):
        instance_id = argv[-1] if argv else ""
        log(
            {
                "kind": "terminate",
                "instance_id": instance_id,
                "argv": argv,
                "env": env_check(),
            }
        )
        mode = os.environ.get("FAKE_CLOUD_TERMINATE_MODE", "normal")
        marker = state_dir() / f"{instance_id}.terminate_mode"
        if marker.exists():
            mode = marker.read_text(encoding="utf-8").strip()
        if mode == "timeout":
            time.sleep(30)
            return 0
        if mode == "fail":
            return 1
        if mode == "noop":
            return 0
        state = read_state(instance_id)
        if mode == "nonzero_ok":
            stop_server(state)
            if state is not None:
                state["status"] = "terminated"
                write_state(instance_id, state)
            return 1
        if mode == "delete_nonzero":
            stop_server(state)
            path = state_dir() / f"{instance_id}.json"
            if path.exists():
                path.unlink()
            return 1
        if state is not None:
            stop_server(state)
            state["status"] = "terminated"
            write_state(instance_id, state)
        return 0


    def main():
        if len(sys.argv) < 2:
            return 2
        command = sys.argv[1]
        argv = sys.argv[2:]
        if command == "provision":
            return provision(argv)
        if command == "status":
            return status(argv)
        if command == "terminate":
            return terminate(argv)
        if command == "serve":
            serve(int(argv[0]), argv[1])
            return 0
        return 2


    if __name__ == "__main__":
        raise SystemExit(main())
"""
).lstrip()


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        config_dir: Path,
        script: Path,
        state_dir: Path,
        log_path: Path,
    ) -> None:
        self.tmp_path = tmp_path
        self.config_dir = config_dir
        self.providers_dir = config_module.get_user_providers_dir()
        self.providers_dir.mkdir(parents=True, exist_ok=True)
        self.script = script
        self.state_dir = state_dir
        self.log_path = log_path
        self.state_file = tmp_path / "state" / "instances.json"
        self.output_dir = tmp_path / "batch_out"

    def definition_data(
        self,
        *,
        env: dict[str, Any] | None = None,
        hourly_cost_usd: Any = _UNSET,
        api_key_env: Any = None,
        secret_env: Any = None,
        timeout_seconds: dict[str, float] | None = None,
        provision_args: list[str] | None = None,
        status_args: list[str] | None = None,
        terminate_args: list[str] | None = None,
        kind: Any = None,
    ) -> dict[str, Any]:
        definition_env = {
            "FAKE_CLOUD_STATE_DIR": str(self.state_dir),
            "FAKE_CLOUD_LOG": str(self.log_path),
        }
        for key, value in (env or {}).items():
            definition_env[key] = str(value)
        data: dict[str, Any] = {
            "kind": "command" if kind is None else kind,
            "provision": [
                sys.executable,
                str(self.script),
                "provision",
                "--gpu-type",
                "{gpu_type}",
                "--model-id",
                "{model_id}",
                "--served-model-name",
                "{served_model_name}",
                "--max-runtime-seconds",
                "{max_runtime_seconds}",
                "--vllm-args-json",
                "{vllm_args_json}",
                *(provision_args or []),
            ],
            "status": [
                sys.executable,
                str(self.script),
                "status",
                *(status_args if status_args is not None else ["{instance_id}"]),
            ],
            "terminate": [
                sys.executable,
                str(self.script),
                "terminate",
                *(terminate_args if terminate_args is not None else ["{instance_id}"]),
            ],
            "timeout_seconds": timeout_seconds
            or {"provision": 5.0, "status": 5.0, "terminate": 5.0},
            "env": definition_env,
        }
        if hourly_cost_usd is not _UNSET:
            data["hourly_cost_usd"] = hourly_cost_usd
        if api_key_env is not None:
            data["api_key_env"] = api_key_env
        if secret_env is not None:
            data["secret_env"] = secret_env
        return data

    def write_definition(
        self,
        name: str = "fake-cloud",
        *,
        raw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Path:
        data = self.definition_data(**kwargs)
        if raw:
            data.update(raw)
        path = self.providers_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return path

    def calls(self, kind: str | None = None) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        entries = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if kind is not None:
            entries = [entry for entry in entries if entry.get("kind") == kind]
        return entries

    def state(self) -> dict[str, dict[str, Any]]:
        return cli.load_state(self.state_file)

    def run(self, argv: list[str], **kwargs: Any) -> int:
        return cli.main(
            ["--state-file", str(self.state_file), *argv],
            **kwargs,
        )


@pytest.fixture
def harness(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    monkeypatch.setattr(command_module, "DEFAULT_TERMINATE_RETRY_DELAY_SECONDS", 0.0)
    script = tmp_path / "fake_cloud.py"
    script.write_text(FAKE_CLOUD_SCRIPT, encoding="utf-8")
    state_dir = tmp_path / "cloud_state"
    state_dir.mkdir()
    log_path = tmp_path / "calls.jsonl"
    value = Harness(tmp_path, isolate_commandinfer_config_dir, script, state_dir, log_path)
    yield value
    _stop_fake_servers(state_dir)


def _write_tasks(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return path


def test_definition_validation_rejects_bad_names_rates_and_fields(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    harness.write_definition("good")
    assert harness.run(["provider", "check", "good"]) == 0
    for name in ("../evil", "a/b", "BadName", "..", "bad\\name", "x" * 65):
        rc = harness.run(["provider", "check", name])
        assert rc == 2, name
        capsys.readouterr()
        rc_up = harness.run(["up", "--provider", name])
        assert rc_up == 2, name
        capsys.readouterr()

    for rate in (-1, "nan", "inf", True, "not-a-number", "-inf"):
        harness.write_definition("bad-rate", hourly_cost_usd=rate)
        rc = harness.run(["provider", "check", "bad-rate"])
        assert rc == 2, rate
        assert harness.calls("provision") == []
        capsys.readouterr()

    harness.write_definition("bad-kind", raw={"kind": "python"}, hourly_cost_usd=1.0)
    assert harness.run(["provider", "check", "bad-kind"]) == 2
    harness.write_definition("bad-key", raw={"unexpected_key": 1}, hourly_cost_usd=1.0)
    assert harness.run(["provider", "check", "bad-key"]) == 2
    harness.write_definition(
        "bad-placeholder",
        status_args=["{instance_id}", "{gpu_type}"],
        hourly_cost_usd=1.0,
    )
    assert harness.run(["provider", "check", "bad-placeholder"]) == 2
    harness.write_definition(
        "missing-terminate",
        raw={"terminate": None},
        hourly_cost_usd=1.0,
    )
    assert harness.run(["provider", "check", "missing-terminate"]) == 2
    harness.providers_dir.joinpath("only-yml.yml").write_text("kind: command\n", encoding="utf-8")
    assert harness.run(["provider", "check", "only-yml"]) == 2
    assert harness.calls("provision") == []


def test_provider_check_dry_run_redacts_and_never_executes(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "secret-check",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_CHECK_ENV": "FAKE_CLOUD_SECRET,OTHER_DEF_SECRET",
            "HIDDEN_ENV_VALUE": "super-hidden-env-secret",
        },
        secret_env=["FAKE_CLOUD_SECRET", "HIDDEN_ENV_VALUE"],
        provision_args=[
            "--token",
            "super-secret-flag-value",
            "--api-key=another-secret-value",
            "--filter",
            '{"a": {"b": 1}}',
        ],
    )
    rc = harness.run(["provider", "check", "secret-check", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "super-secret-flag-value" not in out
    assert "another-secret-value" not in out
    assert "super-hidden-env-secret" not in out
    assert "***" in out
    assert "example-instance-id" in out
    assert "NVIDIA L40S" in out
    assert "HIDDEN_ENV_VALUE=***" in out
    assert harness.calls() == []
    assert not harness.log_path.exists()


def test_up_status_down_lifecycle_and_record_shape(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_CLOUD_INFER_KEY", "infer-secret-value")
    monkeypatch.setenv("RUNPOD_API_KEY", "management-secret")
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.5,
        api_key_env="FAKE_CLOUD_INFER_KEY",
        env={"FAKE_CLOUD_TRAILING_BLANK_LINES": "3", "FAKE_CLOUD_HOURLY_JSON": "1.5"},
    )
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 0
    out = capsys.readouterr()
    assert "infer-secret-value" not in out.out
    assert "infer-secret-value" not in out.err
    state = harness.state()
    assert len(state) == 1
    instance_id, record = next(iter(state.items()))
    assert record["provider"] == "command:fake-cloud"
    assert record["api_key"] is None
    assert record["api_key_env"] == "FAKE_CLOUD_INFER_KEY"
    assert "infer-secret-value" not in json.dumps(record)
    assert harness.state_file.exists()
    assert (harness.state_file.stat().st_mode & 0o777) == 0o600
    provision_record = harness.calls("provision")[0]
    assert (
        '"--model-id", "Qwen/Qwen3.8-27B-FP8"' in json.dumps(provision_record["argv"])
        or "Qwen/Qwen3.8-27B-FP8" in provision_record["argv"]
    )
    assert any("--model" in arg for arg in provision_record["argv"])

    monkeypatch.delenv("FAKE_CLOUD_INFER_KEY", raising=False)
    rc_status = harness.run(["status", instance_id])
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert instance_id in status_out
    assert "in_use" not in status_out

    rc_down = harness.run(["down", instance_id])
    assert rc_down == 0
    assert harness.state() == {}
    assert [call["instance_id"] for call in harness.calls("terminate")] == [instance_id]
    status_ids = [call["instance_id"] for call in harness.calls("status")]
    assert status_ids.count(instance_id) >= 1
    assert not harness.state_file.exists()


def test_control_commands_strip_management_and_other_definition_secrets(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    monkeypatch.setenv("OWN_CLOUD_SECRET", "own-secret")
    monkeypatch.setenv("OWN_INFER_KEY", "own-infer")
    monkeypatch.setenv("OTHER_CLOUD_SECRET", "other-secret")
    monkeypatch.setenv("OTHER_INFER_KEY", "other-infer")
    check_env = (
        "RUNPOD_API_KEY,HF_TOKEN,OWN_CLOUD_SECRET,OWN_INFER_KEY,OTHER_CLOUD_SECRET,OTHER_INFER_KEY"
    )
    harness.write_definition(
        "other-cloud",
        hourly_cost_usd=1.0,
        secret_env=["OTHER_CLOUD_SECRET"],
        api_key_env="OTHER_INFER_KEY",
        raw={
            "provision": [sys.executable, str(harness.script), "provision"],
            "status": [sys.executable, str(harness.script), "status", "{instance_id}"],
            "terminate": [
                sys.executable,
                str(harness.script),
                "terminate",
                "{instance_id}",
            ],
        },
        env={"FAKE_CLOUD_CHECK_ENV": check_env},
    )
    harness.write_definition(
        "own-cloud",
        hourly_cost_usd=1.0,
        secret_env=["OWN_CLOUD_SECRET"],
        api_key_env="OWN_INFER_KEY",
        env={"FAKE_CLOUD_CHECK_ENV": check_env},
    )
    rc = harness.run(["up", "--provider", "own-cloud"])
    assert rc == 0
    provision_env = harness.calls("provision")[0]["env"]
    assert provision_env["RUNPOD_API_KEY"] is False
    assert provision_env["HF_TOKEN"] is False
    assert provision_env["OTHER_CLOUD_SECRET"] is False
    assert provision_env["OTHER_INFER_KEY"] is False
    assert provision_env["OWN_CLOUD_SECRET"] is True
    assert provision_env["OWN_INFER_KEY"] is False
    instance_id = next(iter(harness.state()))
    assert harness.run(["down", instance_id]) == 0
    terminate_env = harness.calls("terminate")[0]["env"]
    assert terminate_env["RUNPOD_API_KEY"] is False
    assert terminate_env["OWN_CLOUD_SECRET"] is True
    assert terminate_env["OWN_INFER_KEY"] is False


def test_up_cleans_up_after_invalid_response_and_missing_key(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("APPROVED_INFER_KEY", "approved-secret-value")
    monkeypatch.delenv("MISSING_INFER_KEY", raising=False)
    cases = [
        (
            "bad-endpoint",
            {},
            {
                "FAKE_CLOUD_RESPONSE_JSON": '{"instance_id":"__INSTANCE_ID__","endpoint_url":"http://example.com/v1"}'
            },
            "api_key_env" not in "",
        ),
        (
            "bad-rate",
            {},
            {"FAKE_CLOUD_HOURLY_JSON": "-1"},
            None,
        ),
        (
            "nan-rate",
            {},
            {"FAKE_CLOUD_HOURLY_JSON": "NaN"},
            None,
        ),
        (
            "bool-rate",
            {},
            {"FAKE_CLOUD_HOURLY_JSON": "true"},
            None,
        ),
        (
            "higher-rate",
            {"hourly_cost_usd": 1.0},
            {"FAKE_CLOUD_HOURLY_JSON": "2.0"},
            None,
        ),
        (
            "billing-change",
            {"hourly_cost_usd": 1.0},
            {"FAKE_CLOUD_HOURLY_JSON": "0"},
            None,
        ),
        (
            "unapproved-key",
            {"api_key_env": "APPROVED_INFER_KEY"},
            {"FAKE_CLOUD_RESPONSE_API_KEY_ENV": "OTHER_KEY"},
            None,
        ),
        (
            "missing-key",
            {"api_key_env": "MISSING_INFER_KEY"},
            {"FAKE_CLOUD_RESPONSE_API_KEY_ENV": "MISSING_INFER_KEY"},
            None,
        ),
    ]
    for name, kwargs, env, _extra in cases:
        harness.write_definition(f"{name}", env=env, **kwargs)
        rc = harness.run(["up", "--provider", name])
        assert rc == 1, name
        captured = capsys.readouterr()
        assert "approved-secret-value" not in captured.out + captured.err, name
        assert harness.state() == {}, name
        terminate_calls = harness.calls("terminate")
        assert terminate_calls, f"{name}: terminate must be called"
        status_calls = harness.calls("status")
        assert status_calls, f"{name}: status must be called"
        # Reset the call log between cases.
        harness.log_path.unlink()
        # Clean server state for the next case.
        for path in harness.state_dir.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            pid = data.get("server_pid")
            if isinstance(pid, int):
                try:
                    os.kill(pid, 15)
                except OSError:
                    pass
            path.unlink()


def test_invalid_or_missing_id_is_not_retried_and_advises_manual_check(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for mode in (
        "invalid_id_empty",
        "invalid_id_dash",
        "invalid_id_control",
        "no_id_json",
        "invalid_json",
        "no_id_silent",
    ):
        harness.write_definition(
            "fake-cloud",
            env={"FAKE_CLOUD_PROVISION_MODE": mode},
            hourly_cost_usd=1.0,
        )
        rc = harness.run(["up", "--provider", "fake-cloud"])
        assert rc == 1, mode
        err = capsys.readouterr().err
        assert "manually" in err or "manual" in err, mode
        assert harness.state() == {}, mode
        provisions = harness.calls("provision")
        assert len(provisions) == 1, mode
        assert harness.calls("terminate") == [], mode
        assert harness.calls("status") == [], mode
        harness.log_path.unlink()
        for path in harness.state_dir.glob("*.json"):
            path.unlink()


def test_provision_nonzero_and_timeout_with_id_still_clean_up(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "nonzero",
        env={"FAKE_CLOUD_PROVISION_MODE": "nonzero_with_id"},
        hourly_cost_usd=1.0,
    )
    rc = harness.run(["up", "--provider", "nonzero"])
    assert rc == 1
    capsys.readouterr()
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}
    harness.log_path.unlink()

    harness.write_definition(
        "timeout",
        env={
            "FAKE_CLOUD_PROVISION_MODE": "timeout_with_id",
            "FAKE_CLOUD_PROVISION_EXIT": "0",
        },
        hourly_cost_usd=1.0,
        timeout_seconds={"provision": 0.2, "status": 2.0, "terminate": 2.0},
    )
    rc = harness.run(["up", "--provider", "timeout"])
    assert rc == 1
    capsys.readouterr()
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_state_save_failure_still_confirms_termination(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "save_state", _boom)
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "disk full" in err
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_wait_failure_removes_record_when_cleanup_confirmed(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_SERVER_MODE": "never_ready"},
    )

    def _interrupt_wait(self: Any, instance_id: str, timeout: int = 180) -> str:
        raise KeyboardInterrupt()

    monkeypatch.setattr(command_module.CommandProvider, "wait_until_ready", _interrupt_wait)
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fake-cloud", "--timeout", "1"])
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_wait_failure_keeps_record_and_exits_1_when_cleanup_unconfirmed(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.base import HealthCheckTimeoutError

    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_STATUS_MODE": "always_running"},
    )

    def _timeout_wait(self: Any, instance_id: str, timeout: int = 180) -> str:
        raise HealthCheckTimeoutError("wait timed out")

    monkeypatch.setattr(command_module.CommandProvider, "wait_until_ready", _timeout_wait)
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "manual" in err.lower() or "manually" in err.lower()
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.calls("status")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.state()) == 1


def test_provision_interrupt_waits_for_id_then_confirms_cleanup(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready = tmp_path / "provision.ready"
    fifo = _make_fifo(tmp_path)
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_PROVISION_MODE": "wait_fifo_id",
            "FAKE_CLOUD_READY_FILE": str(ready),
            "FAKE_CLOUD_FIFO": str(fifo),
        },
    )
    real_sleep = time.sleep
    phase = {"value": 0}

    def _controlled_sleep(seconds: float) -> None:
        if phase["value"] == 0:
            if not ready.exists():
                real_sleep(0.01)
                return
            phase["value"] = 1
            raise KeyboardInterrupt()
        if phase["value"] == 1:
            phase["value"] = 2
            _release_fifo(fifo)
            real_sleep(seconds)
            return
        real_sleep(seconds)

    monkeypatch.setattr(command_module.time, "sleep", _controlled_sleep)
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fake-cloud"])
    assert harness.calls("provision")
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_provision_second_interrupt_stops_without_retry_or_cleanup(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ready = tmp_path / "provision.ready"
    fifo = _make_fifo(tmp_path)
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_PROVISION_MODE": "block_no_id",
            "FAKE_CLOUD_READY_FILE": str(ready),
            "FAKE_CLOUD_FIFO": str(fifo),
        },
    )
    real_sleep = time.sleep
    phase = {"value": 0}

    def _double_interrupt(seconds: float) -> None:
        if phase["value"] == 0:
            if not ready.exists():
                real_sleep(0.01)
                return
            phase["value"] = 1
            raise KeyboardInterrupt()
        if phase["value"] == 1:
            phase["value"] = 2
            raise KeyboardInterrupt()
        real_sleep(seconds)

    monkeypatch.setattr(command_module.time, "sleep", _double_interrupt)
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "manual" in err.lower() or "manually" in err.lower()
    assert len(harness.calls("provision")) == 1
    assert harness.calls("terminate") == []
    assert harness.calls("status") == []


def test_corrupt_state_file_blocks_command_provider_and_is_not_overwritten(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    harness.state_file.parent.mkdir(parents=True, exist_ok=True)
    harness.state_file.write_text("{broken json", encoding="utf-8")
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert harness.calls("provision") == []
    assert harness.state_file.read_text(encoding="utf-8") == "{broken json"


def test_stale_in_use_pid_is_treated_as_normal_record(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess

    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    stale_pid = proc.pid
    old_state = {
        "inst_stale": {
            "instance_id": "inst_stale",
            "provider": "command:fake-cloud",
            "openai_base_url": "http://127.0.0.1:1/v1",
            "api_key": None,
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
            "created_at": "2026-12-20T00:00:00+00:00",
            "in_use_by": "exec",
            "in_use_pid": stale_pid,
        }
    }
    # Seed the fake cloud state as terminated so terminating the stale record succeeds.
    cli.save_state(harness.state_file, old_state)
    (harness.state_dir / "inst_stale.json").write_text(
        json.dumps({"instance_id": "inst_stale", "status": "terminated"}),
        encoding="utf-8",
    )
    rc = harness.run(["down", "--all"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Skipping in-use" not in out.err
    assert harness.calls("terminate")
    assert harness.state() == {}


def test_terminate_retries_and_exits_1_when_status_stays_running(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_STATUS_MODE": "always_running"},
    )
    assert harness.run(["up", "--provider", "fake-cloud"]) == 0
    capsys.readouterr()
    instance_id = next(iter(harness.state()))
    harness.log_path.unlink()
    rc = harness.run(["down", instance_id])
    assert rc == 1
    err = capsys.readouterr().err
    assert instance_id in err
    assert "manual" in err.lower() or "manually" in err.lower()
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.calls("status")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert instance_id in harness.state()


def test_terminate_idempotent_nonzero_and_not_found_are_confirmed(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for mode in ("nonzero_ok", "delete_nonzero"):
        harness.write_definition(
            "fake-cloud",
            hourly_cost_usd=1.0,
            env={"FAKE_CLOUD_TERMINATE_MODE": "nonzero_ok"},
        )
        assert harness.run(["up", "--provider", "fake-cloud"]) == 0
        capsys.readouterr()
        instance_id = next(iter(harness.state()))
        marker = harness.state_dir / f"{instance_id}.terminate_mode"
        marker.write_text(mode, encoding="utf-8")
        rc = harness.run(["down", instance_id])
        assert rc == 0, mode
        assert harness.state() == {}
        assert len(harness.calls("terminate")) >= 1
        harness.log_path.unlink()


def test_exec_and_batch_run_fake_scripts_and_strip_secrets(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOUD_APPROVED_KEY", "infer-key-value")
    monkeypatch.setenv("CLOUD_SECRET", "cloud-secret-value")
    monkeypatch.setenv("OTHER_SECRET", "other-secret-value")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    harness.write_definition(
        "other",
        hourly_cost_usd=1.0,
        secret_env=["OTHER_SECRET"],
        api_key_env="OTHER_KEY_ENV",
        raw={
            "provision": [sys.executable, str(harness.script), "provision"],
            "status": [sys.executable, str(harness.script), "status", "{instance_id}"],
            "terminate": [sys.executable, str(harness.script), "terminate", "{instance_id}"],
        },
    )
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        secret_env=["CLOUD_SECRET"],
        api_key_env="CLOUD_APPROVED_KEY",
        env={"FAKE_CLOUD_RESPONSE_API_KEY_ENV": "CLOUD_APPROVED_KEY"},
    )
    probe = tmp_path / "probe.json"
    state_probe = tmp_path / "state_probe.json"
    child_path = tmp_path / "child_probe.py"
    child_path.write_text(
        textwrap.dedent(
            f"""
            import json
            import os

            names = [
                "CLOUD_SECRET",
                "CLOUD_APPROVED_KEY",
                "OTHER_SECRET",
                "RUNPOD_API_KEY",
                "HF_TOKEN",
            ]
            payload = {{
                "base_url": os.environ.get("COMMANDINFER_BASE_URL"),
                "api_key": os.environ.get("COMMANDINFER_API_KEY"),
                "secrets": {{name: name in os.environ for name in names}},
            }}
            open({str(probe)!r}, "w", encoding="utf-8").write(json.dumps(payload))
            open({str(state_probe)!r}, "w", encoding="utf-8").write(
                open({str(harness.state_file)!r}, encoding="utf-8").read()
            )
            """
        ).lstrip(),
        encoding="utf-8",
    )
    rc = harness.run(["exec", "--provider", "fake-cloud", "--", sys.executable, str(child_path)])
    assert rc == 0
    data = json.loads(probe.read_text(encoding="utf-8"))
    assert data["base_url"].endswith("/v1")
    assert data["api_key"] == "infer-key-value"
    assert data["secrets"] == {name: False for name in data["secrets"]}
    recorded = json.loads(state_probe.read_text(encoding="utf-8"))
    assert len(recorded) == 1
    active_record = next(iter(recorded.values()))
    assert active_record["in_use_by"] == "exec"
    assert active_record["in_use_pid"] == os.getpid()
    assert harness.state() == {}

    log_before = len(harness.calls())
    tasks_file = _write_tasks(
        tmp_path,
        [
            {
                "id": "t1",
                "cmd": [
                    sys.executable,
                    "-c",
                    "import os; assert os.environ['COMMANDINFER_API_KEY']",
                ],
            }
        ],
    )
    rc_batch = harness.run(
        [
            "batch",
            "--provider",
            "fake-cloud",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(harness.output_dir),
            "--concurrency",
            "1",
        ]
    )
    assert rc_batch == 0
    assert harness.state() == {}
    assert len(harness.calls()) > log_before


def test_reuse_resolves_api_key_env_and_command_provider_rejects_vllm_api_key(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("REUSE_KEY", "reuse-secret-value")
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        api_key_env="REUSE_KEY",
    )
    assert harness.run(["up", "--provider", "fake-cloud"]) == 0
    capsys.readouterr()
    instance_id = next(iter(harness.state()))
    probe = tmp_path / "reuse_probe.json"
    script = (
        "import json, os; "
        f"open({str(probe)!r}, 'w').write(json.dumps({{"
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'has_key_env': 'REUSE_KEY' in os.environ}))"
    )
    rc = harness.run(
        [
            "exec",
            "--instance-id",
            instance_id,
            "--",
            sys.executable,
            "-c",
            script,
        ]
    )
    assert rc == 0
    data = json.loads(probe.read_text(encoding="utf-8"))
    assert data["api_key"] == "reuse-secret-value"
    assert data["has_key_env"] is False
    monkeypatch.delenv("REUSE_KEY", raising=False)
    rc_missing = harness.run(
        [
            "exec",
            "--instance-id",
            instance_id,
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc_missing == 2
    err = capsys.readouterr().err
    assert "REUSE_KEY" in err
    assert "reuse-secret-value" not in err
    rc_reject = harness.run(
        [
            "up",
            "--provider",
            "fake-cloud",
            "--vllm-api-key",
            "explicit-secret",
        ]
    )
    assert rc_reject == 2
    err = capsys.readouterr().err
    assert "vllm-api-key" in err
    assert "explicit-secret" not in err


def test_invalid_provider_names_and_path_traversal_exit_2(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    for argv in (
        ["up", "--provider", "../evil"],
        ["up", "--provider", "command:../evil"],
        ["exec", "--provider", "a/b", "--", sys.executable, "-c", "pass"],
        ["batch", "--provider", "bad\\name", "--tasks", "missing.jsonl"],
        ["status", "--provider", "command:../evil"],
        ["down", "--provider", "bad..name"],
    ):
        rc = harness.run(argv)
        assert rc == 2, argv
        capsys.readouterr()
    assert harness.calls() == []


def test_command_provider_definition_errors_exit_2_before_provision(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [
        {"hourly_cost_usd": -0.1},
        {"hourly_cost_usd": "NaN"},
        {"hourly_cost_usd": "Infinity"},
        {"hourly_cost_usd": True},
        {"kind": "python"},
        {"unknown": 1},
    ]
    for index, raw in enumerate(cases):
        name = f"bad-{index}"
        harness.write_definition(name, hourly_cost_usd=1.0, raw=raw)
        rc = harness.run(["up", "--provider", name])
        assert rc == 2, raw
        capsys.readouterr()
    assert harness.calls("provision") == []


def test_json_and_jq_braces_are_not_misinterpreted_and_escapes_work(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "braces",
        hourly_cost_usd=1.0,
        provision_args=[
            "--filter",
            '{"a": {"b": 1}, "value": "{gpu_type:.name}"}',
            "--escaped",
            "{{gpu_type}}",
            "--literal",
            "{unknown_placeholder}",
        ],
    )
    rc = harness.run(["up", "--provider", "braces"])
    assert rc == 0
    capsys.readouterr()
    argv = harness.calls("provision")[0]["argv"]
    assert '{"a": {"b": 1}, "value": "{gpu_type:.name}"}' in argv
    assert "{gpu_type}" in argv
    assert "{unknown_placeholder}" in argv
    assert "NVIDIA RTX PRO 6000 Blackwell Server Edition" in argv
    assert harness.state() != {}

    # Substitute values are not re-scanned for placeholders.
    rendered = command_module.render_provision_argv(
        command_module.parse_command_definition(
            "nested",
            {
                "provision": ["tool", "{gpu_type}", "{model_id}"],
                "status": ["tool", "{instance_id}"],
                "terminate": ["tool", "{instance_id}"],
            },
        ),
        gpu_type="{model_id}",
        model_id="M",
        served_model_name="S",
        max_runtime_seconds="1",
        vllm_args_json="[]",
    )
    assert rendered[1] == "{model_id}"


def test_max_budget_unknown_rate_and_rates_yaml_warning(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("priced", hourly_cost_usd=1.0)
    rates_path = config_module.get_user_rates_path()
    rates_path.parent.mkdir(parents=True, exist_ok=True)
    rates_path.write_text(yaml.safe_dump({"priced": {"SECURE": {"l40s": 9.99}}}), encoding="utf-8")
    tasks_file = _write_tasks(tmp_path, [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}])
    rc = harness.run(
        [
            "batch",
            "--provider",
            "priced",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(harness.output_dir),
            "--max-budget-usd",
            "1",
            "--concurrency",
            "1",
        ]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "rates.yaml" in err
    assert "ignored" in err

    harness.write_definition("unpriced", hourly_cost_usd=_UNSET)
    harness.log_path.unlink()
    rc_unpriced = harness.run(
        [
            "batch",
            "--provider",
            "unpriced",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out2"),
            "--max-budget-usd",
            "1",
        ]
    )
    assert rc_unpriced == 2
    err = capsys.readouterr().err
    assert "hourly_cost_usd" in err
    assert harness.calls("provision") == []

    rc_no_budget = harness.run(["up", "--provider", "unpriced"])
    assert rc_no_budget == 0
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "hourly_cost_usd" in err


def test_down_all_partial_failure_keeps_failed_record_and_exits_1(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    assert harness.run(["up", "--provider", "fake-cloud"]) == 0
    assert harness.run(["up", "--provider", "fake-cloud"]) == 0
    capsys.readouterr()
    state = harness.state()
    assert len(state) == 2
    good_id, bad_id = sorted(state.keys())
    marker = harness.state_dir / f"{bad_id}.terminate_mode"
    marker.write_text("noop", encoding="utf-8")
    status_marker = harness.state_dir / f"{bad_id}.status_mode"
    status_marker.write_text("always_running", encoding="utf-8")
    harness.log_path.unlink()
    rc = harness.run(["down", "--all"])
    assert rc == 1
    err = capsys.readouterr().err
    assert bad_id in err
    assert "manual" in err.lower() or "manually" in err.lower()
    remaining = harness.state()
    assert good_id not in remaining
    assert bad_id in remaining
    terminate_ids = [call["instance_id"] for call in harness.calls("terminate")]
    assert terminate_ids.count(bad_id) == command_module.MAX_TERMINATE_ATTEMPTS
    assert good_id in terminate_ids


def test_in_use_records_are_skipped_unless_id_is_explicit(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LIVE_SECRET", "live-secret")
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    old_state = {
        "inst_in_use": {
            "instance_id": "inst_in_use",
            "provider": "command:fake-cloud",
            "openai_base_url": "http://127.0.0.1:1/v1",
            "api_key": None,
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
            "created_at": "2026-12-20T00:00:00+00:00",
            "in_use_by": "exec",
            "in_use_pid": os.getpid(),
        },
        "inst_other": {
            "instance_id": "inst_other",
            "provider": "command:fake-cloud",
            "openai_base_url": "http://127.0.0.1:1/v1",
            "api_key": None,
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
            "created_at": "2026-12-20T00:00:00+00:00",
        },
    }
    cli.save_state(harness.state_file, old_state)
    rc_status = harness.run(["status"])
    assert rc_status == 0
    out = capsys.readouterr().out
    assert "in_use=yes" in out
    assert "inst_in_use" in out

    probe = tmp_path / "probe_marker"
    rc_reuse = harness.run(
        [
            "exec",
            "--reuse",
            "--",
            sys.executable,
            "-c",
            f"open({str(probe)!r}, 'w').write('ran')",
        ]
    )
    assert rc_reuse == 0
    err = capsys.readouterr().err
    assert "inst_in_use" in err
    assert probe.exists()

    rc_down_all = harness.run(["down", "--all"])
    assert rc_down_all == 0
    err = capsys.readouterr().err
    assert "inst_in_use" in err
    state = harness.state()
    assert "inst_in_use" in state
    assert "inst_other" not in state

    rc_explicit = harness.run(["down", "inst_in_use"])
    assert rc_explicit == 0
    assert harness.state() == {}


def test_concurrent_state_updates_preserve_other_ids_and_lock_times_out(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "concurrent.json"
    cli.save_state(state_file, {"keep": {"instance_id": "keep"}})

    def _update(instance_id: str) -> None:
        cli.update_state(
            state_file,
            lambda state: state.__setitem__(
                instance_id, {"instance_id": instance_id, "in_use_by": "batch"}
            ),
        )

    import threading

    threads = [threading.Thread(target=_update, args=(f"id-{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state = cli.load_state(state_file)
    assert "keep" in state
    assert {f"id-{i}" for i in range(4)} <= set(state)

    # A corrupt state file is never treated as empty and overwritten.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(cli.StateFileError):
        cli.update_state(corrupt, lambda state: state.update({"x": {"instance_id": "x"}}))
    assert corrupt.read_text(encoding="utf-8") == "{not json"


def test_command_provider_contract_and_hooks(
    tmp_path: Path,
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTRACT_KEY", "contract-key-value")
    definition = command_module.parse_command_definition(
        "contract-cmd",
        harness.definition_data(
            hourly_cost_usd=1.5,
            api_key_env="CONTRACT_KEY",
            env={"FAKE_CLOUD_HOURLY_JSON": "1.5"},
        ),
    )
    provider_cls = command_module.command_provider_class(definition)
    provider = provider_cls(
        max_runtime_seconds=None,
        terminate_on_exit=False,
        terminate_retry_delay_seconds=0,
        poll_interval=0.01,
    )
    order: list[str] = []

    def on_provisioned(instance: Any) -> None:
        order.append(f"provisioned:{instance.instance_id}")

    def on_terminated(instance: Any) -> None:
        order.append(f"terminated:{instance.instance_id}")

    with pytest.raises(RuntimeError, match="body failed"):
        with provider.managed_instance(
            "NVIDIA L40S",
            "qwen3.8-27b",
            timeout=5,
            on_provisioned=on_provisioned,
            on_terminated=on_terminated,
        ) as instance:
            assert order == [f"provisioned:{instance.instance_id}"]
            raise RuntimeError("body failed")
    assert len(order) == 2
    assert order[0].startswith("provisioned:")
    assert order[1] == order[0].replace("provisioned:", "terminated:")
    terminate_calls = harness.calls("terminate")
    assert len(terminate_calls) == 1
    assert harness.calls("status")

    # Wait timeout propagates ProviderError after termination.
    provider2 = provider_cls(
        max_runtime_seconds=None,
        terminate_on_exit=False,
        terminate_retry_delay_seconds=0,
        poll_interval=0.01,
    )
    monkeypatch.setenv("FAKE_CLOUD_SERVER_MODE", "never_ready")
    from commandinfer.providers.base import ProviderError

    with pytest.raises(ProviderError):
        with provider2.managed_instance("NVIDIA L40S", "qwen3.8-27b", timeout=0.05):
            pass


def test_capabilities_for_free_and_unknown_rate_definitions(harness: Harness) -> None:
    free_def = command_module.parse_command_definition(
        "free", harness.definition_data(hourly_cost_usd=0)
    )
    free_cls = command_module.command_provider_class(free_def)
    assert free_cls.capabilities.billing is False
    assert free_cls.capabilities.managed_lifecycle is True
    assert free_cls.hourly_rate("any") == 0.0

    unknown_def = command_module.parse_command_definition(
        "unknown", harness.definition_data(hourly_cost_usd=_UNSET)
    )
    unknown_cls = command_module.command_provider_class(unknown_def)
    assert unknown_cls.capabilities.billing is True
    assert unknown_cls.capabilities.managed_lifecycle is True
    assert unknown_cls.hourly_rate("any") == 0.0
    assert isinstance(unknown_cls.capabilities, ProviderCapabilities)


def test_broken_definition_warns_when_scanning_secret_env(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (harness.providers_dir / "broken.yaml").write_text("provision: [\n", encoding="utf-8")
    (harness.providers_dir / "incomplete.yaml").write_text(
        "kind: command\nsecret_env: [INCOMPLETE_SECRET]\n", encoding="utf-8"
    )
    cli.build_exec_env(
        {"model": {"id": "m"}, "vllm": {"max_model_len": 1024}},
        openai_base_url="https://example.invalid/v1",
        api_key="ci-key",
    )
    err = capsys.readouterr().err
    assert "broken" in err
    assert "incomplete" in err
    assert "WARNING" in err


def test_bench_provision_uses_command_provider_and_zero_rate_is_kept(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.benchmarks import eval_throughput
    from commandinfer.benchmarks.eval_throughput import BenchmarkReport

    monkeypatch.setenv("BENCH_KEY", "bench-secret")
    harness.write_definition(
        "zero-cloud",
        hourly_cost_usd=0,
        api_key_env="BENCH_KEY",
    )
    captured: dict[str, Any] = {}

    async def _fake_run_benchmark(**kwargs: Any) -> BenchmarkReport:
        captured.update(kwargs)
        return BenchmarkReport(
            model=kwargs["model"],
            base_url=kwargs["base_url"],
            concurrency=kwargs["concurrency"],
            num_requests=kwargs["num_requests"],
            succeeded=kwargs["num_requests"],
            failed=0,
            wall_time_s=0.1,
            cold_start_s=kwargs.get("cold_start_s"),
            total_prompt_tokens=10,
            total_completion_tokens=5,
            completion_tps=50.0,
            total_tps=150.0,
            latency_p50_s=0.1,
            latency_p95_s=0.1,
            latency_max_s=0.1,
            apc_hit_rate=None,
            apc_cache_hit_tokens=None,
            hourly_rate_usd=kwargs["hourly_rate_usd"],
            batch_cost_usd=0.0,
            cost_per_completed_task_usd=0.0,
        )

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    rc = eval_throughput.main(
        [
            "--provision",
            "--provider",
            "zero-cloud",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
        ]
    )
    assert rc == 0
    assert captured["hourly_rate_usd"] == 0.0
    assert harness.calls("provision")
    assert harness.calls("terminate")


def test_bench_rejects_broken_command_definition_with_exit_2(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    from commandinfer.benchmarks import eval_throughput

    harness.write_definition("broken-bench", hourly_cost_usd=-1)
    rc = eval_throughput.main(["--provision", "--provider", "broken-bench"])
    assert rc == 2
    capsys.readouterr()


def test_runpod_state_format_and_reuse_unchanged(tmp_path: Path) -> None:
    state_file = tmp_path / "runpod_state.json"
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
        from commandinfer.providers.base import InstanceInfo, InstanceStatus
        from datetime import datetime, timezone
        from contextlib import contextmanager

        class FakeProvider:
            def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
                return InstanceInfo(
                    instance_id="pod_runpod_shape",
                    endpoint_url="https://pod_runpod_shape.invalid",
                    provider="runpod",
                    gpu_type=gpu_type,
                    model_config=model_config,
                    hourly_cost_usd=1.09,
                    created_at=datetime(2026, 12, 20, tzinfo=timezone.utc),
                    volume_id=volume_id,
                    api_key="runpod-key",
                    status=InstanceStatus.STARTING,
                )

            def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
                return "https://pod_runpod_shape.invalid"

            def get_cost_estimate(self, instance_id: str) -> float:
                return 0.1

            def terminate(self, instance_id: str) -> None:
                pass

            @contextmanager
            def managed_instance(
                self,
                gpu_type,
                model_config,
                volume_id=None,
                timeout=180,
                vllm_overrides=None,
            ):
                inst = self.provision(gpu_type, model_config, volume_id, vllm_overrides)
                yield inst
                self.terminate(inst.instance_id)

        fake = FakeProvider()
        rc = cli.main(
            [
                "--state-file",
                str(state_file),
                "up",
                "--provider",
                "runpod",
                "--config",
                "qwen3.8-27b",
            ],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )
        assert rc == 0
        record = cli.load_state(state_file)["pod_runpod_shape"]
        assert record["provider"] == "runpod"
        assert record["api_key"] == "runpod-key"
        assert "api_key_env" not in record
        assert "in_use_by" not in record
        rc_reuse = cli.main(
            [
                "--state-file",
                str(state_file),
                "exec",
                "--reuse",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
        assert rc_reuse == 0
        reused_record = cli.load_state(state_file)["pod_runpod_shape"]
        assert reused_record["provider"] == "runpod"
        assert reused_record["api_key"] == "runpod-key"
        assert "in_use_by" not in reused_record
        assert "in_use_pid" not in reused_record
    finally:
        monkeypatch.undo()


def _stop_fake_servers(state_dir: Path) -> None:
    for path in state_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        pid = data.get("server_pid")
        if isinstance(pid, int):
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        path.unlink()


def test_instance_id_collision_does_not_overwrite_or_terminate(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_INSTANCE_ID": "fixed-collision"},
    )
    original = {
        "fixed-collision": {
            "instance_id": "fixed-collision",
            "provider": "runpod",
            "openai_base_url": "https://other.invalid/v1",
            "api_key": "other-key",
        }
    }
    cli.save_state(harness.state_file, original)

    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "already tracked" in err
    assert "manually" in err.lower()
    assert harness.calls("terminate") == []
    assert harness.state() == original
    _stop_fake_servers(harness.state_dir)

    probe = harness.tmp_path / "exec_should_not_run"
    rc_exec = harness.run(
        [
            "exec",
            "--provider",
            "fake-cloud",
            "--",
            sys.executable,
            "-c",
            f"open({str(probe)!r}, 'w').write('ran')",
        ]
    )
    assert rc_exec == 2
    assert not probe.exists()
    assert harness.calls("terminate") == []
    assert harness.state() == original
    _stop_fake_servers(harness.state_dir)


def test_example_cloud_provider_definition_and_script(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import signal
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    example_yaml = repo_root / "examples" / "providers" / "example-cloud.yaml"
    example_script = repo_root / "examples" / "providers" / "example-cloud.sh"
    readme = (repo_root / "examples" / "providers" / "README.md").read_text(encoding="utf-8")
    assert "~/.local/bin/example-cloud.sh" in readme
    assert "PATH" in readme or "absolute path" in readme
    providers_dir = config_module.get_user_providers_dir()
    providers_dir.mkdir(parents=True, exist_ok=True)
    (providers_dir / "example-cloud.yaml").write_bytes(example_yaml.read_bytes())
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    original_cwd = Path.cwd()
    os.chdir(other_cwd)
    try:
        rc = cli.main(["provider", "check", "example-cloud", "--dry-run"])
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    out = capsys.readouterr().out
    assert "example-cloud.sh provision" in out
    assert "{gpu_type}" not in out
    assert "env: EXAMPLE_CLOUD_STATE_DIR=***" in out

    example_state = tmp_path / "example_state"
    env = dict(os.environ)
    env["EXAMPLE_CLOUD_STATE_DIR"] = str(example_state)
    instance_id: str | None = None
    try:
        provision = subprocess.run(
            [
                str(example_script),
                "provision",
                "--gpu-type",
                "NVIDIA L40S",
                "--model-id",
                "Qwen/Qwen3.8-27B-FP8",
                "--served-model-name",
                "qwen3.8-27b",
                "--max-runtime-seconds",
                "60",
                "--vllm-args-json",
                "[]",
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert provision.returncode == 0, provision.stderr
        payload = json.loads(provision.stdout.strip().splitlines()[-1])
        instance_id = payload["instance_id"]
        assert payload["endpoint_url"].startswith("http://127.0.0.1:")

        for bad_id in ("../evil", "bad/id", "..", "-bad"):
            status_bad = subprocess.run(
                [str(example_script), "status", bad_id],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert status_bad.returncode == 2, bad_id
            terminate_bad = subprocess.run(
                [str(example_script), "terminate", bad_id],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert terminate_bad.returncode == 2, bad_id
        assert not (tmp_path / "evil.json").exists()

        status_call = subprocess.run(
            [str(example_script), "status", instance_id],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert status_call.returncode == 0
        assert json.loads(status_call.stdout.strip())["status"] == "running"
        terminate_call = subprocess.run(
            [str(example_script), "terminate", instance_id],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert terminate_call.returncode == 0
        after = subprocess.run(
            [str(example_script), "status", instance_id],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert json.loads(after.stdout.strip())["status"] == "terminated"
    finally:
        if instance_id:
            subprocess.run(
                [str(example_script), "terminate", instance_id],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        if example_state.exists():
            for state_path in example_state.glob("*.json"):
                try:
                    data = json.loads(state_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                pid = data.get("server_pid")
                if isinstance(pid, int):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass


def test_missing_or_broken_definition_keeps_record_and_exits_2(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    original = {
        "inst_missing": {
            "instance_id": "inst_missing",
            "provider": "command:fake-cloud",
            "openai_base_url": "http://127.0.0.1:1/v1",
            "api_key": None,
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
        }
    }
    cli.save_state(harness.state_file, original)
    (harness.providers_dir / "fake-cloud.yaml").unlink()

    for argv in (
        ["status"],
        ["down", "--all"],
        ["exec", "--reuse", "--", sys.executable, "-c", "pass"],
    ):
        rc = harness.run(argv)
        assert rc == 2, argv
        err = capsys.readouterr().err
        assert "manual" in err.lower() or "manually" in err.lower(), argv
        assert "Restore" in err or "restore" in err, argv
        assert harness.state() == original, argv

    (harness.providers_dir / "fake-cloud.yaml").write_text("provision: [\n", encoding="utf-8")
    rc = harness.run(["status"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Restore" in err or "restore" in err
    assert "manual" in err.lower() or "manually" in err.lower()
    assert harness.state() == original


def test_builtin_precedence_and_command_prefix_override(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from commandinfer.providers.registry import get_provider_class
    from commandinfer.providers.runpod import RunPodProvider

    harness.write_definition("runpod", hourly_cost_usd=1.0)
    assert get_provider_class("runpod") is RunPodProvider
    command_cls = get_provider_class("command:runpod")
    assert command_cls.provider_kind == "command"
    assert command_cls.name == "runpod"

    rc = harness.run(["provider", "check", "command:runpod"])
    assert rc == 0
    harness.write_definition("runpod", hourly_cost_usd=1.0, raw={"kind": "python"})
    rc_invalid = harness.run(["provider", "check", "command:runpod"])
    assert rc_invalid == 2


def test_state_lock_timeout_is_configurable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    state_file = tmp_path / "locked.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_file.with_name(state_file.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(cli, "STATE_LOCK_TIMEOUT_SECONDS", 0.05)
        with pytest.raises(TimeoutError):
            with cli._state_lock(state_file):
                pass
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_state_file_concurrent_processes_preserve_all_ids(tmp_path: Path) -> None:
    import subprocess

    worker = tmp_path / "state_worker.py"
    worker.write_text(
        textwrap.dedent(
            """
            import sys
            from pathlib import Path
            from commandinfer import cli

            state_file = Path(sys.argv[1])
            instance_id = sys.argv[2]

            def _mutate(state):
                state[instance_id] = {
                    "instance_id": instance_id,
                    "provider": "runpod",
                }

            sys.stdout.write("ready\\n")
            sys.stdout.flush()
            sys.stdin.readline()
            cli.update_state(state_file, _mutate)
            """
        ).lstrip(),
        encoding="utf-8",
    )
    state_file = tmp_path / "multi_process.json"
    cli.save_state(state_file, {"existing": {"instance_id": "existing", "provider": "runpod"}})

    for round_index in range(3):
        ids = [f"proc-{round_index}-a", f"proc-{round_index}-b"]
        procs = [
            subprocess.Popen(
                [sys.executable, str(worker), str(state_file), instance_id],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for instance_id in ids
        ]
        try:
            for proc in procs:
                ready = proc.stdout.readline() if proc.stdout is not None else ""
                assert ready == "ready\n", proc.stderr.read() if proc.stderr else ""
            assert all(proc.stdin is not None for proc in procs)
            for proc in procs:
                proc.stdin.write("go\n")
                proc.stdin.flush()
                proc.stdin.close()
            for proc in procs:
                rc = proc.wait(timeout=30)
                stderr = proc.stderr.read() if proc.stderr is not None else ""
                assert rc == 0, stderr
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    state = cli.load_state(state_file)
    expected = {"existing", "proc-0-a", "proc-0-b", "proc-1-a", "proc-1-b", "proc-2-a", "proc-2-b"}
    assert set(state) == expected


def test_status_and_down_work_when_definition_api_key_env_is_unset(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("UNAVAILABLE_INFER_KEY", raising=False)
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        api_key_env="UNAVAILABLE_INFER_KEY",
    )
    instance_id = "inst-without-infer-key"
    record = {
        "instance_id": instance_id,
        "provider": "command:fake-cloud",
        "openai_base_url": "http://127.0.0.1:1/v1",
        "api_key": None,
        "api_key_env": "UNAVAILABLE_INFER_KEY",
        "model_config": "qwen3.8-27b",
        "hourly_cost_usd": 1.0,
        "created_at": "2026-12-20T00:00:00+00:00",
    }
    cli.save_state(harness.state_file, {instance_id: record})
    (harness.state_dir / f"{instance_id}.json").write_text(
        json.dumps({"instance_id": instance_id, "status": "running"}),
        encoding="utf-8",
    )
    rc_status = harness.run(["status"])
    assert rc_status == 0
    out = capsys.readouterr().out
    assert instance_id in out

    rc_down = harness.run(["down", instance_id])
    assert rc_down == 0
    err = capsys.readouterr().err
    assert "UNAVAILABLE_INFER_KEY" not in err
    assert harness.state() == {}
    assert not harness.state_file.exists()
    assert [call["instance_id"] for call in harness.calls("terminate")] == [instance_id]
    assert any(call["instance_id"] == instance_id for call in harness.calls("status"))


def _wait_for_path(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for marker {path.name}")
        time.sleep(0.01)


def _wait_until_process_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not cli._pid_is_alive(pid):
            return True
        time.sleep(0.01)
    return not cli._pid_is_alive(pid)


def _make_fifo(tmp_path: Path, name: str = "control.fifo") -> Path:
    path = tmp_path / name
    os.mkfifo(path)
    return path


def _release_fifo(path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("go\n")


def _command_record(
    instance_id: str,
    *,
    provider: str = "command:fake-cloud",
    hourly_cost_usd: float | None = 1.0,
    created_at: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "instance_id": instance_id,
        "endpoint_url": "http://127.0.0.1:1/v1",
        "openai_base_url": "http://127.0.0.1:1/v1",
        "provider": provider,
        "gpu_type": "NVIDIA L40S",
        "model_config": "qwen3.8-27b",
        "hourly_cost_usd": hourly_cost_usd,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "volume_id": None,
        "api_key": None,
    }
    record.update(extra)
    return record


def _make_command_provider(
    name: str = "fake-cloud",
    *,
    max_runtime_seconds: float | None = None,
    terminate_on_exit: bool = False,
) -> command_module.CommandProvider:
    definition = command_module.load_command_definition(name)
    assert definition is not None
    provider_cls = command_module.command_provider_class(definition)
    return provider_cls(
        max_runtime_seconds=max_runtime_seconds,
        terminate_on_exit=terminate_on_exit,
        terminate_retry_delay_seconds=0.0,
        poll_interval=0.01,
    )


def _invalid_endpoint_response(instance_id: str) -> str:
    return json.dumps(
        {
            "instance_id": instance_id,
            "endpoint_url": "http://example.com/v1",
            "hourly_cost_usd": 1.0,
        }
    )


def _run_cli_process(
    argv: list[str],
    *,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        src_path if not existing_pythonpath else f"{src_path}{os.pathsep}{existing_pythonpath}"
    )
    runner = "import sys\nfrom commandinfer import cli\nraise SystemExit(cli.main(sys.argv[1:]))\n"
    return subprocess.run(
        [sys.executable, "-c", runner, *argv],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_post_id_failure_records_remain_when_cleanup_unconfirmed(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = [
        ("fail-up", "fail-up-id"),
        ("fail-exec", "fail-exec-id"),
        ("fail-batch", "fail-batch-id"),
    ]
    for name, instance_id in cases:
        harness.write_definition(
            name,
            hourly_cost_usd=1.0,
            env={
                "FAKE_CLOUD_STATUS_MODE": "always_running",
                "FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response(instance_id),
            },
        )

    assert harness.run(["up", "--provider", "fail-up"]) == 1
    out = capsys.readouterr()
    assert "fail-up-id" in out.err
    assert "--provider command:fail-up" in out.err
    assert "fail-up-id" in harness.state()
    assert harness.state()["fail-up-id"]["provider"] == "command:fail-up"
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.calls("status")) == command_module.MAX_TERMINATE_ATTEMPTS

    harness.log_path.unlink()
    exec_marker = tmp_path / "exec-should-not-run"
    rc_exec = harness.run(
        [
            "exec",
            "--provider",
            "fail-exec",
            "--",
            sys.executable,
            "-c",
            f"open({str(exec_marker)!r}, 'w').write('ran')",
        ]
    )
    assert rc_exec == 1
    out = capsys.readouterr()
    assert "fail-exec-id" in out.err
    assert not exec_marker.exists()
    assert "fail-exec-id" in harness.state()
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.calls("status")) == command_module.MAX_TERMINATE_ATTEMPTS

    harness.log_path.unlink()
    batch_marker = tmp_path / "batch-should-not-run"
    tasks_file = _write_tasks(
        tmp_path,
        [
            {
                "id": "t1",
                "cmd": [
                    sys.executable,
                    "-c",
                    f"open({str(batch_marker)!r}, 'w').write('ran')",
                ],
            }
        ],
    )
    rc_batch = harness.run(
        [
            "batch",
            "--provider",
            "fail-batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "batch_out_fail"),
        ]
    )
    assert rc_batch == 1
    out = capsys.readouterr()
    assert "fail-batch-id" in out.err
    assert not batch_marker.exists()
    assert "fail-batch-id" in harness.state()
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    assert len(harness.calls("status")) == command_module.MAX_TERMINATE_ATTEMPTS


def test_interrupt_during_stop_confirmation_keeps_record(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instance_id = "interrupt-cleanup-id"
    harness.write_definition(
        "fail-cleanup",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response(instance_id)},
    )

    def _interrupt(self: Any, requested_id: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(command_module.CommandProvider, "terminate", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fail-cleanup"])
    capsys.readouterr()
    assert instance_id in harness.state()
    assert harness.state()[instance_id]["provider"] == "command:fail-cleanup"


def test_bench_provision_failure_is_short_error_with_id_and_manual_cleanup(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.benchmarks import eval_throughput

    instance_id = "bench-fail-id"
    harness.write_definition(
        "bench-fail",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response(instance_id)},
    )
    rc = eval_throughput.main(
        [
            "--provision",
            "--provider",
            "bench-fail",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "[bench] ERROR:" in err
    assert instance_id in err
    assert "manually" in err.lower()
    assert "Traceback" not in err
    assert not harness.state_file.exists()


def test_collision_in_subprocess_does_not_overwrite_or_terminate(
    harness: Harness,
    tmp_path: Path,
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_INSTANCE_ID": "fixed-collision",
            "FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response("fixed-collision"),
        },
    )
    original = {
        "fixed-collision": {
            "instance_id": "fixed-collision",
            "provider": "runpod",
            "openai_base_url": "https://other.invalid/v1",
            "api_key": "other-key",
        }
    }
    cli.save_state(harness.state_file, original)
    marker = tmp_path / "collision-exec-probe"
    result = _run_cli_process(
        [
            "--state-file",
            str(harness.state_file),
            "exec",
            "--provider",
            "fake-cloud",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        ]
    )
    _stop_fake_servers(harness.state_dir)
    assert result.returncode == 2, result.stderr
    assert "already tracked" in result.stderr
    assert not marker.exists()
    assert harness.calls("terminate") == []
    assert harness.state() == original

    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_INSTANCE_ID": "fixed-collision",
            "FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response("fixed-collision"),
        },
    )
    marker2 = tmp_path / "collision-exec-probe2"
    result2 = _run_cli_process(
        [
            "--state-file",
            str(harness.state_file),
            "exec",
            "--provider",
            "fake-cloud",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker2)!r}, 'w').write('ran')",
        ]
    )
    _stop_fake_servers(harness.state_dir)
    assert result2.returncode == 2, result2.stderr
    assert not marker2.exists()
    assert harness.calls("terminate") == []
    assert harness.state() == original


def test_on_provisioned_collision_discards_registration_and_timers(
    harness: Harness,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    provider = _make_command_provider(max_runtime_seconds=60.0, terminate_on_exit=False)

    class Collision(RuntimeError):
        skip_termination = True

    def _raise_collision(instance: Any) -> None:
        raise Collision(instance.instance_id)

    try:
        with pytest.raises(Collision):
            with provider.managed_instance(
                gpu_type="NVIDIA L40S",
                model_config="qwen3.8-27b",
                on_provisioned=_raise_collision,
            ):
                pass
        assert provider._instances == {}
        assert provider._max_runtime_timers == {}
        provider.terminate_all()
        assert harness.calls("terminate") == []
    finally:
        _stop_fake_servers(harness.state_dir)


def test_provision_arguments_keep_inline_placeholders_in_one_argv(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        provision_args=[
            "--gpu={gpu_type}",
            "--pair={gpu_type}:{served_model_name}",
        ],
    )
    rc = harness.run(["up", "--provider", "fake-cloud", "--gpu", "NVIDIA Test GPU"])
    assert rc == 0
    argv = harness.calls("provision")[0]["argv"]
    assert "--gpu=NVIDIA Test GPU" in argv
    assert "--pair=NVIDIA Test GPU:qwen3.8-27b" in argv
    assert "--gpu=" not in argv
    instance_id = next(iter(harness.state()))
    assert harness.run(["down", instance_id]) == 0
    capsys.readouterr()


def test_idless_down_excludes_in_use_before_counting(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    pid = os.getpid()
    in_use_record = _command_record(
        "inst_in_use",
        in_use_by="exec",
        in_use_pid=pid,
    )
    normal_record = _command_record("inst_normal")
    cli.save_state(
        harness.state_file,
        {"inst_in_use": in_use_record, "inst_normal": normal_record},
    )
    rc = harness.run(["down"])
    out = capsys.readouterr()
    assert rc == 0
    assert "inst_in_use" in out.err
    assert [entry["instance_id"] for entry in harness.calls("terminate")] == ["inst_normal"]
    assert set(harness.state()) == {"inst_in_use"}

    harness.log_path.unlink()
    all_in_use = {
        "inst_in_use": in_use_record,
        "inst_in_use_2": _command_record(
            "inst_in_use_2",
            in_use_by="batch",
            in_use_pid=pid,
        ),
    }
    cli.save_state(harness.state_file, all_in_use)
    rc2 = harness.run(["down"])
    out2 = capsys.readouterr()
    assert rc2 == 0
    assert "inst_in_use" in out2.err
    assert "inst_in_use_2" in out2.err
    assert harness.calls("terminate") == []
    assert harness.state() == all_in_use


def test_batch_reuse_applies_command_connection_rules_but_not_runpod(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import batch as batch_module

    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    tasks_file = _write_tasks(
        tmp_path,
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    captured: dict[str, Any] = {}

    def _health(url: str, key: str | None, **kwargs: Any) -> bool:
        captured["health"] = (url, key, dict(kwargs))
        return True

    def _metrics(url: str, key: str | None, **kwargs: Any) -> str | None:
        captured["metrics"] = (url, key, dict(kwargs))
        return None

    def _pool(tasks: list[Any], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        captured["pool"] = dict(kwargs)
        kwargs["health_check_fn"]()
        kwargs["metrics_fetch_fn"]()
        return 0, {"tasks_total": len(tasks)}

    monkeypatch.setattr(batch_module, "check_vllm_health", _health)
    monkeypatch.setattr(batch_module, "fetch_vllm_metrics", _metrics)
    monkeypatch.setattr(batch_module, "run_batch_pool", _pool)

    local_record = _command_record("reuse-local")
    cli.save_state(harness.state_file, {"reuse-local": local_record})
    rc = harness.run(
        [
            "--state-file",
            str(harness.state_file),
            "batch",
            "--provider",
            "fake-cloud",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_cmd"),
        ]
    )
    assert rc == 0
    assert captured["health"][2]["trust_env"] is False
    assert captured["health"][2]["follow_redirects"] is False
    assert captured["metrics"][2]["trust_env"] is False
    assert captured["metrics"][2]["follow_redirects"] is False
    assert captured["metrics"][2]["include_exception_detail"] is False
    assert captured["pool"]["allow_local_upstream"] is True

    harness.log_path.unlink(missing_ok=True)
    captured.clear()
    runpod_record = {
        "instance_id": "runpod-local",
        "endpoint_url": "https://other.invalid/v1",
        "openai_base_url": "http://127.0.0.1:9/v1",
        "provider": "runpod",
        "gpu_type": "NVIDIA L40S",
        "model_config": "qwen3.8-27b",
        "hourly_cost_usd": 1.0,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "volume_id": None,
        "api_key": None,
    }
    cli.save_state(harness.state_file, {"runpod-local": runpod_record})
    rc_runpod = harness.run(
        [
            "--state-file",
            str(harness.state_file),
            "batch",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_runpod"),
        ]
    )
    assert rc_runpod == 0
    assert captured["health"][2] == {}
    assert captured["metrics"][2] == {}
    assert captured["pool"]["allow_local_upstream"] is False


def test_definition_unknown_rate_rejects_free_response_after_id(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "unknown-rate",
        env={"FAKE_CLOUD_HOURLY_JSON": "0"},
    )
    rc = harness.run(["up", "--provider", "unknown-rate"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "billing" in err.lower()
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_second_interrupt_with_valid_id_keeps_record_and_shows_id(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ready = tmp_path / "forced.ready"
    fifo = _make_fifo(tmp_path, "forced.fifo")
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_PROVISION_MODE": "print_id_then_block",
            "FAKE_CLOUD_INSTANCE_ID": "forced-valid-id",
            "FAKE_CLOUD_READY_FILE": str(ready),
            "FAKE_CLOUD_FIFO": str(fifo),
        },
    )
    real_sleep = time.sleep
    phase = {"value": 0}

    def _double_interrupt(seconds: float) -> None:
        if phase["value"] == 0:
            if not ready.exists():
                real_sleep(0.01)
                return
            phase["value"] = 1
            raise KeyboardInterrupt()
        if phase["value"] == 1:
            phase["value"] = 2
            raise KeyboardInterrupt()
        real_sleep(seconds)

    monkeypatch.setattr(command_module.time, "sleep", _double_interrupt)
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "forced-valid-id" in err
    assert "--provider command:fake-cloud" in err
    assert "manually" in err.lower()
    state = harness.state()
    assert "forced-valid-id" in state
    assert state["forced-valid-id"]["provider"] == "command:fake-cloud"
    assert harness.calls("terminate") == []
    assert harness.calls("status") == []


def test_first_interrupt_during_validation_confirms_cleanup(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    original = command_module.CommandProvider._validate_provision_endpoint
    interrupted = {"done": False}

    def _interrupt_once(self: Any, raw: Any) -> Any:
        if not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt()
        return original(self, raw)

    monkeypatch.setattr(
        command_module.CommandProvider, "_validate_provision_endpoint", _interrupt_once
    )
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fake-cloud"])
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_first_interrupt_during_response_parsing_confirms_cleanup(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    original = command_module._last_nonempty_line
    interrupted = {"done": False}

    def _interrupt_once(text: str) -> str:
        if not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt()
        return original(text)

    monkeypatch.setattr(command_module, "_last_nonempty_line", _interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fake-cloud"])
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_parent_exit_with_grandchild_holding_stdout_stops_group_bounded(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pid_file = tmp_path / "grandchild.pid"
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_PROVISION_MODE": "grandchild_stdout",
            "FAKE_CLOUD_CHILD_PID_FILE": str(pid_file),
            "FAKE_CLOUD_INSTANCE_ID": "grandchild-id",
        },
    )
    started = time.monotonic()
    rc = harness.run(["up", "--provider", "fake-cloud"])
    elapsed = time.monotonic() - started
    assert rc == 1
    err = capsys.readouterr().err
    assert "grandchild-id" in err
    assert elapsed < 5.0
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_until_process_gone(child_pid)
    assert harness.state() == {}


def test_output_limit_stops_process_group_and_fails(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pid_file = tmp_path / "overflow-child.pid"
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_PROVISION_MODE": "overflow_output",
            "FAKE_CLOUD_CHILD_PID_FILE": str(pid_file),
        },
    )
    started = time.monotonic()
    rc = harness.run(["up", "--provider", "fake-cloud"])
    elapsed = time.monotonic() - started
    assert rc == 1
    err = capsys.readouterr().err
    assert "output limit" in err.lower()
    assert elapsed < 5.0
    assert harness.calls("terminate") == []
    assert harness.calls("status") == []
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_until_process_gone(child_pid)
    assert harness.state() == {}


def test_up_wait_redirect_returns_short_error_exit_1_and_removes_record(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_SERVER_MODE": "redirect"},
    )
    rc = harness.run(["up", "--provider", "fake-cloud", "--timeout", "5"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "[up] ERROR:" in captured.err
    assert "redirect" in captured.err or "302" in captured.err
    assert "Traceback" not in captured.err
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_up_success_releases_local_timers(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    released: list[tuple[Any, str]] = []
    original = command_module.CommandProvider.release_handed_off_instance

    def _release(self: Any, instance_id: str) -> None:
        released.append((self, instance_id))
        original(self, instance_id)

    monkeypatch.setattr(command_module.CommandProvider, "release_handed_off_instance", _release)
    rc = harness.run(["up", "--provider", "fake-cloud"])
    assert rc == 0
    capsys.readouterr()
    assert len(released) == 1
    provider, instance_id = released[0]
    assert provider._max_runtime_timers == {}
    assert provider._idle_timers == {}
    assert instance_id in harness.state()
    assert harness.run(["down", instance_id]) == 0
    capsys.readouterr()


def test_concurrent_terminate_and_timer_single_flight_per_id(
    harness: Harness,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    provider = _make_command_provider(terminate_on_exit=False)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _run(action: Any) -> None:
        try:
            barrier.wait(timeout=5)
            action()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [
        threading.Thread(target=_run, args=(lambda: provider.terminate("same-id"),)),
        threading.Thread(
            target=_run,
            args=(lambda: provider._force_terminate("same-id", "timer test"),),
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert len(harness.calls("terminate")) == 1


def test_failed_three_attempts_are_not_retried_by_terminate_all(
    harness: Harness,
) -> None:
    from commandinfer.providers.base import TerminationError

    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_STATUS_MODE": "always_running"},
    )
    provider = _make_command_provider(max_runtime_seconds=None, terminate_on_exit=False)
    instance = provider.provision("NVIDIA L40S", "qwen3.8-27b")
    with pytest.raises(TerminationError):
        provider.terminate(instance.instance_id)
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS
    provider.terminate_all()
    with pytest.raises(TerminationError):
        provider.terminate(instance.instance_id)
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS


def test_timer_termination_failure_prints_id_and_manual_guidance(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "fake-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_STATUS_MODE": "always_running"},
    )
    provider = _make_command_provider(terminate_on_exit=False)
    provider._force_terminate("timer-id-1", "max_runtime_seconds exceeded")
    err = capsys.readouterr().err
    assert "timer-id-1" in err
    assert "commandinfer down timer-id-1 --provider command:fake-cloud" in err
    assert "Manually delete" in err
    assert len(harness.calls("terminate")) == command_module.MAX_TERMINATE_ATTEMPTS


def test_state_write_error_does_not_close_fd_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_file = tmp_path / "state" / "instances.json"
    close_calls: list[int] = []
    real_close = os.close

    def _spy_close(fd: int) -> None:
        close_calls.append(fd)
        real_close(fd)

    monkeypatch.setattr(cli.os, "close", _spy_close)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("dump failed")

    monkeypatch.setattr(cli.json, "dump", _boom)
    with pytest.raises(RuntimeError, match="dump failed"):
        cli.save_state(state_file, {"inst": {"instance_id": "inst"}})
    assert len(close_calls) == 1
    assert not list(state_file.parent.glob(f".{state_file.name}.*.tmp"))


def test_lock_timeout_status_down_and_reuse_return_2_short(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import fcntl

    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    cli.save_state(
        harness.state_file,
        {"inst_locked": _command_record("inst_locked")},
    )
    tasks_file = _write_tasks(
        tmp_path,
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    monkeypatch.setattr(cli, "STATE_LOCK_TIMEOUT_SECONDS", 0.05)
    lock_path = harness.state_file.with_name(harness.state_file.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    commands = [
        ["status"],
        ["down", "--all"],
        ["exec", "--reuse", "--", sys.executable, "-c", "pass"],
        [
            "batch",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "locked_out"),
        ],
    ]
    try:
        for argv in commands:
            rc = harness.run(argv)
            err = capsys.readouterr().err
            assert rc == 2, argv
            assert "Traceback" not in err, argv
            assert "Timed out waiting for the state file lock" in err, argv
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_status_reads_readonly_folder_but_down_and_reuse_exit_2(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("permission test requires a non-root user")
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    cli.save_state(
        harness.state_file,
        {"inst_view": _command_record("inst_view")},
    )
    state_dir = harness.state_file.parent
    lock_path = harness.state_file.with_name(harness.state_file.name + ".lock")
    lock_path.unlink(missing_ok=True)
    os.chmod(state_dir, 0o555)
    try:
        rc = harness.run(["status"])
        captured = capsys.readouterr()
        assert rc == 0
        assert "inst_view" in captured.out
        assert "Traceback" not in captured.err

        rc_down = harness.run(["down", "--all"])
        err_down = capsys.readouterr().err
        assert rc_down == 2
        assert "Cannot create state lock file" in err_down
        assert "Traceback" not in err_down
        assert "inst_view" in json.loads(harness.state_file.read_text(encoding="utf-8"))

        rc_reuse = harness.run(["exec", "--reuse", "--", sys.executable, "-c", "pass"])
        err_reuse = capsys.readouterr().err
        assert rc_reuse == 2
        assert "Cannot create state lock file" in err_reuse
        assert "Traceback" not in err_reuse
    finally:
        os.chmod(state_dir, 0o755)


def test_status_command_cost_uses_record_time_and_rate_or_unknown(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    created_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    cli.save_state(
        harness.state_file,
        {
            "cost_known": _command_record("cost_known", hourly_cost_usd=1.0, created_at=created_at),
            "cost_unknown": _command_record(
                "cost_unknown", hourly_cost_usd=None, created_at=created_at
            ),
        },
    )
    rc = harness.run(["status"])
    assert rc == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("- ")]
    known_line = next(line for line in lines if "cost_known" in line)
    unknown_line = next(line for line in lines if "cost_unknown" in line)
    match = re.search(r"est_cost=\$([0-9.]+)", known_line)
    assert match is not None
    assert 1.9 <= float(match.group(1)) <= 2.1
    assert "est_cost=unknown" in unknown_line


def test_explicit_reuse_of_in_use_record_warns_without_overwriting(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        record = _command_record(
            "held_inst",
            in_use_by="batch",
            in_use_pid=holder.pid,
        )
        original = {"held_inst": record}
        cli.save_state(harness.state_file, original)
        rc = harness.run(["exec", "--instance-id", "held_inst", "--", sys.executable, "-c", "pass"])
        out = capsys.readouterr()
        assert rc == 0
        assert "already in use" in out.err.lower()
        assert "batch" in out.err
        assert str(holder.pid) in out.err
        assert harness.state() == original
    finally:
        holder.terminate()
        holder.wait(timeout=5)


def test_reuse_claim_marks_and_clears_in_same_operation(
    harness: Harness,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    cli.save_state(
        harness.state_file,
        {"reuse_marked": _command_record("reuse_marked")},
    )
    snapshot_path = tmp_path / "state_snapshot.json"
    child_code = (
        "from pathlib import Path; "
        f"Path({str(snapshot_path)!r}).write_text("
        f"Path({str(harness.state_file)!r}).read_text(encoding='utf-8'), encoding='utf-8')"
    )
    rc = harness.run(["exec", "--reuse", "--", sys.executable, "-c", child_code])
    assert rc == 0
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    marked = snapshot["reuse_marked"]
    assert marked["in_use_by"] == "exec"
    assert marked["in_use_pid"] == os.getpid()
    after = harness.state()["reuse_marked"]
    assert "in_use_by" not in after
    assert "in_use_pid" not in after
    capsys.readouterr()


def test_batch_reuse_unknown_command_record_rate_with_budget_exits_2(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer import batch as batch_module

    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    tasks_file = _write_tasks(
        tmp_path,
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    record = _command_record("unknown_rate", hourly_cost_usd=None)
    original = {"unknown_rate": record}
    called = {"count": 0}

    def _pool(*args: Any, **kwargs: Any) -> tuple[int, dict[str, Any]]:
        called["count"] += 1
        return 0, {}

    monkeypatch.setattr(batch_module, "run_batch_pool", _pool)
    for extra_args in (
        ["--instance-id", "unknown_rate"],
        ["--reuse"],
    ):
        cli.save_state(harness.state_file, original)
        rc = harness.run(
            [
                "batch",
                "--provider",
                "fake-cloud",
                *extra_args,
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "budget_out"),
                "--max-budget-usd",
                "1",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 2, extra_args
        assert "--max-budget-usd" in err
        assert "hourly" in err.lower()
        assert "Traceback" not in err
        assert called["count"] == 0
        assert harness.state() == original


def test_batch_reuse_unknown_runpod_record_rate_with_budget_still_runs(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import batch as batch_module

    tasks_file = _write_tasks(
        tmp_path,
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    record = {
        "instance_id": "runpod-unknown",
        "endpoint_url": "https://other.invalid/v1",
        "openai_base_url": "https://other.invalid/v1",
        "provider": "runpod",
        "gpu_type": "NVIDIA L40S",
        "model_config": "qwen3.8-27b",
        "hourly_cost_usd": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "volume_id": None,
        "api_key": "runpod-key-value",
    }
    cli.save_state(harness.state_file, {"runpod-unknown": record})
    called = {"count": 0}

    def _pool(*args: Any, **kwargs: Any) -> tuple[int, dict[str, Any]]:
        called["count"] += 1
        return 0, {"tasks_total": 1}

    monkeypatch.setattr(batch_module, "run_batch_pool", _pool)
    rc = harness.run(
        [
            "batch",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "runpod_budget_out"),
            "--max-budget-usd",
            "1",
        ]
    )
    assert rc == 0
    assert called["count"] == 1


def test_definition_overlap_secret_and_api_key_env_exits_2(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness.write_definition(
        "overlap-cloud",
        hourly_cost_usd=1.0,
        secret_env=["SHARED_KEY"],
        api_key_env="SHARED_KEY",
    )
    rc = harness.run(["provider", "check", "overlap-cloud"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "overlap" in err.lower()
    assert harness.calls() == []


def test_control_commands_strip_definition_own_api_key_env(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OWN_CONTROL_KEY", "parent-infer-secret")
    monkeypatch.setenv("RUNPOD_API_KEY", "management-secret")
    harness.write_definition(
        "own-key-cloud",
        hourly_cost_usd=1.0,
        api_key_env="OWN_CONTROL_KEY",
        env={
            "OWN_CONTROL_KEY": "injected-own-secret",
            "FAKE_CLOUD_CHECK_ENV": "OWN_CONTROL_KEY,RUNPOD_API_KEY",
        },
    )
    rc = harness.run(["up", "--provider", "own-key-cloud"])
    assert rc == 0
    provision = harness.calls("provision")[0]
    assert provision["env"] == {"OWN_CONTROL_KEY": False, "RUNPOD_API_KEY": False}
    instance_id = next(iter(harness.state()))
    assert harness.run(["down", instance_id]) == 0
    for entry in harness.calls("terminate"):
        assert entry["env"]["OWN_CONTROL_KEY"] is False
        assert entry["env"]["RUNPOD_API_KEY"] is False
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "parent-infer-secret" not in combined
    assert "injected-own-secret" not in combined
    assert "management-secret" not in combined


def test_command_provider_rejects_invalid_status_and_terminate_ids(
    harness: Harness,
) -> None:
    from commandinfer.providers.base import ProviderConfigError

    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    provider = _make_command_provider(terminate_on_exit=False)
    for bad_id in ("", "-leading", "line\nbreak", "tab\tid", "del\x7fid", " leading"):
        with pytest.raises(ProviderConfigError):
            provider.terminate(bad_id)
        with pytest.raises(ProviderConfigError):
            provider._status_confirmation(bad_id)
    assert harness.calls("terminate") == []
    assert harness.calls("status") == []


def test_manual_guidance_includes_provider_and_endpoint_error_has_no_flag(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instance_id = "guidance-id"
    harness.write_definition(
        "guide-cloud",
        hourly_cost_usd=1.0,
        env={
            "FAKE_CLOUD_STATUS_MODE": "always_running",
            "FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response(instance_id),
        },
    )
    rc = harness.run(["up", "--provider", "guide-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert instance_id in err
    assert "commandinfer down guidance-id --provider command:guide-cloud" in err
    assert "--endpoint-url" not in err


def test_invalid_command_endpoint_message_does_not_mention_endpoint_url_flag(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instance_id = "endpoint-flag-id"
    harness.write_definition(
        "endpoint-flag-cloud",
        hourly_cost_usd=1.0,
        env={"FAKE_CLOUD_RESPONSE_JSON": _invalid_endpoint_response(instance_id)},
    )
    rc = harness.run(["up", "--provider", "endpoint-flag-cloud"])
    assert rc == 1
    err = capsys.readouterr().err
    assert instance_id in err
    assert "--endpoint-url" not in err
    assert "endpoint_url" in err
    assert harness.state() == {}


def test_broken_definition_warning_once_per_cli_run(
    harness: Harness,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (harness.providers_dir / "broken-warning.yaml").write_text(
        "kind: command\nprovision: [\n", encoding="utf-8"
    )
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    rc = harness.run(["exec", "--provider", "fake-cloud", "--", sys.executable, "-c", "pass"])
    assert rc == 0
    err = capsys.readouterr().err
    assert err.count("broken-warning") == 1


def test_isolated_command_run_without_key_ignores_parent_openai_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import batch as batch_module
    from commandinfer import vllm_proxy

    started: list[dict[str, Any]] = []
    torn_down: list[str] = []

    def _start(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started.append(dict(kwargs))
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-command",
            container_name="ci-proxy-command",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _teardown(handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        torn_down.append(handle.network_name)
        return {"container_removed": True, "network_removed": True}

    def _cleanup(batch_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"batch_id": batch_id}

    monkeypatch.setattr(batch_module, "start_isolated_proxy", _start)
    monkeypatch.setattr(batch_module, "teardown_isolated_proxy", _teardown)
    monkeypatch.setattr(batch_module, "cleanup_batch_docker_containers", _cleanup)
    monkeypatch.setattr(batch_module, "check_vllm_health", lambda *a, **k: True)
    monkeypatch.setattr(batch_module, "fetch_vllm_metrics", lambda *a, **k: None)

    tasks_file = _write_tasks(
        tmp_path,
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    tasks = batch_module.load_batch_tasks(tasks_file)
    base_env = {
        "PATH": os.environ.get("PATH", ""),
        "OPENAI_API_KEY": "parent-openai-secret",
        "COMMANDINFER_API_KEY": "",
        "COMMANDINFER_BASE_URL": "https://upstream.invalid/v1",
        "COMMANDINFER_MODEL": "m",
        "COMMANDINFER_CONTEXT_BUDGET": "1024",
    }
    rc, _summary = batch_module.run_batch_pool(
        tasks,
        base_exec_env=base_env,
        output_dir=tmp_path / "isolated_command_out",
        concurrency=1,
        isolate_network=True,
        provider="command:fake-cloud",
        health_check_fn=lambda: True,
        metrics_fetch_fn=lambda: None,
        progress_interval=1.0,
        health_check_interval=0.01,
        budget_check_interval=0.01,
    )
    assert rc == 0
    assert len(started) == 1
    assert started[0]["api_key"] == ""
    assert "parent-openai-secret" not in json.dumps(started, default=str)
    assert torn_down == ["ci-net-command"]


def test_state_lock_contention_across_processes_preserves_records(
    tmp_path: Path,
) -> None:
    import fcntl

    state_file = tmp_path / "state" / "instances.json"
    cli.save_state(state_file, {"pre": {"instance_id": "pre"}})
    lock_path = state_file.with_name(state_file.name + ".lock")
    started = tmp_path / "worker.started"
    timed_out = tmp_path / "worker.timed_out"
    worker_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from commandinfer import cli\n"
        f"Path({str(started)!r}).write_text('started', encoding='utf-8')\n"
        "cli.STATE_LOCK_TIMEOUT_SECONDS = 0.05\n"
        "try:\n"
        f"    cli.update_state(Path({str(state_file)!r}), lambda state: state.setdefault('added', {{'instance_id': 'added'}}))\n"
        "except TimeoutError as exc:\n"
        f"    Path({str(timed_out)!r}).write_text(str(exc), encoding='utf-8')\n"
        "    raise SystemExit(7)\n"
    )
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        src_path if not existing_pythonpath else f"{src_path}{os.pathsep}{existing_pythonpath}"
    )
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_path(started)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 7, (stdout, stderr)
        assert "Timed out waiting for the state file lock" in timed_out.read_text(encoding="utf-8")
        assert json.loads(state_file.read_text(encoding="utf-8")) == {"pre": {"instance_id": "pre"}}
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    success_code = (
        "from pathlib import Path\n"
        "from commandinfer import cli\n"
        f"cli.update_state(Path({str(state_file)!r}), lambda state: state.setdefault('added', {{'instance_id': 'added'}}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", success_code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert set(cli.load_state(state_file)) == {"pre", "added"}


def test_first_interrupt_during_record_hook_confirms_cleanup(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    original = command_module.CommandProvider._record_provision_instance
    interrupted = {"done": False}

    def _interrupt_once(self: Any, *args: Any, **kwargs: Any) -> bool:
        if not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt()
        return bool(original(self, *args, **kwargs))

    monkeypatch.setattr(
        command_module.CommandProvider, "_record_provision_instance", _interrupt_once
    )
    with pytest.raises(KeyboardInterrupt):
        harness.run(["up", "--provider", "fake-cloud"])
    assert harness.calls("terminate")
    assert harness.calls("status")
    assert harness.state() == {}


def test_down_rejects_invalid_tracked_id_without_running_terminate(
    harness: Harness,
) -> None:
    harness.write_definition("fake-cloud", hourly_cost_usd=1.0)
    bad_id = "bad\x01id"
    record = _command_record(bad_id)
    cli.save_state(harness.state_file, {bad_id: record})
    rc = harness.run(["down", "--all"])
    assert rc == 2
    assert harness.calls("terminate") == []
    assert harness.state() == {bad_id: record}
