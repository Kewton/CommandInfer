"""Unit and vertical tests for queue drain Docker isolation wiring (Issue #92)."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.contracts.agent_result import (
    RESULT_SCHEMA_VERSION,
    AgentReport,
    MeasuredOutcome,
    build_result,
)
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.drain import DrainExecutionError, run_drain
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.runners.base import (
    AttemptOutcome,
    AttemptRequest,
    RunnerUnavailableError,
)
from commandinfer.runners.docker_base import (
    DockerAttemptExecutor,
    DockerIsolationConfig,
    IsolationPreflight,
    PinnedImage,
)
from commandinfer.runners.local_repo import LocalRepoRunner
from test_docker_runner import (
    DIGEST_A,
    PASS_PROBE,
    FakeProxySession,
    read_state,
    write_fake_docker,
)

DEST_URL = "http://127.0.0.1:8000"


def install_fake_docker(
    tmp_path: Path,
    *,
    images: dict[str, dict[str, Any]] | None = None,
    gateway_supported: bool = True,
    probe: dict[str, Any] | None = None,
    fail: dict[str, Any] | None = None,
) -> tuple[str, Path, Path]:
    fake, state_path, record_path = write_fake_docker(
        tmp_path / "fake-docker",
        images=images,
        gateway_supported=gateway_supported,
        probe=probe,
        fail=fail,
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    link = bin_dir / "docker"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(fake)
    return str(link), state_path, record_path


def write_destinations(
    config_dir: Path,
    *,
    url: str = DEST_URL,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "version": 1,
        "destinations": {
            "local-inference": {
                "url": url,
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    if extra:
        payload["destinations"].update(extra)
    (config_dir / "destinations.yaml").write_text(json.dumps(payload), encoding="utf-8")


def init_repo(path: Path) -> str:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_"):
            env.pop(key, None)

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(path),
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if completed.returncode != 0:
            raise AssertionError(completed.stderr)
        return completed.stdout.strip()

    path.mkdir(parents=True)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "Test Author")
    git("config", "user.email", "test@example.com")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "--no-verify", "-m", "base")
    return git("rev-parse", "HEAD")


def make_job(
    tmp_path: Path,
    *,
    base_sha: str = "a" * 40,
    data_policy: str = "local_only",
    docker_image: str | None = None,
    image_digest: str | None = None,
    agent_bin_mode: str = "auto",
    agent_bin_host_path: str | None = None,
    agent_bin_path: str | None = None,
    priority: int = 0,
) -> tuple[Any, SqliteQueueStore, int]:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    store = SqliteQueueStore(paths.db_path)
    job_id = store.create_job(
        target_mode="repo",
        repo_path=str(tmp_path / "repo"),
        base_ref="HEAD",
        base_sha=base_sha,
        docker_image=docker_image,
        image_digest=image_digest,
        data_policy=data_policy,
        prompt="fix the bug",
        agent_harness="commandagent",
        agent_bin_mode=agent_bin_mode,
        agent_bin_host_path=agent_bin_host_path,
        agent_bin_path=agent_bin_path,
        priority=priority,
        verify_cmd=None,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    return paths, store, job_id


class RecordingProvider:
    name = "endpoint"
    capabilities = SimpleNamespace(billing=False, managed_lifecycle=False)

    def __init__(self, *, fail_in_provision: bool = False) -> None:
        self.fail_in_provision = fail_in_provision
        self.provision_calls: list[tuple[Any, ...]] = []
        self.ready_calls: list[tuple[Any, ...]] = []
        self.secret_names: tuple[str, ...] = ()

    def secret_env_names(self) -> tuple[str, ...]:
        return self.secret_names

    def provision(self, gpu_type: str, model_config: str, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        self.provision_calls.append((gpu_type, model_config))
        if self.fail_in_provision:
            raise RuntimeError("provision refused for test")
        return SimpleNamespace(instance_id="endpoint")

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        self.ready_calls.append((instance_id, timeout))
        return DEST_URL


class FailingRunner:
    runner_name = "failing"
    target_modes = frozenset({"repo"})

    def is_available(self) -> bool:
        return True

    def prepare(self, request: AttemptRequest) -> Any:
        raise NotImplementedError

    def edit(self, prepared: Any) -> Any:
        raise NotImplementedError

    def collect_candidates(self, prepared: Any) -> bytes:
        raise NotImplementedError

    def verify(self, prepared: Any, edit: Any) -> Any:
        raise NotImplementedError

    def collect_verify(self, prepared: Any, edit: Any, patch: bytes, verify: Any) -> Any:
        raise NotImplementedError

    def cleanup(self, prepared: Any) -> None:
        raise NotImplementedError

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        del request
        raise RuntimeError("intentional attempt failure for test")


class RecordingDrainSession(FakeProxySession):
    created: list[RecordingDrainSession] = []
    record_path_override: Path

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(self.__class__.record_path_override)
        self.init_kwargs = dict(kwargs)
        self.config = kwargs.get("config")
        self.extra_secret_envs = tuple(kwargs.get("extra_secret_envs") or ())
        self.proxy_container_name = "ci-proxy-test"
        self.proxy_url = "http://ci-vllm-proxy:8080/v1"
        self.started = False
        self.stopped = False
        self.__class__.created.append(self)

    def start(self) -> Any:
        self.started = True
        return SimpleNamespace(container_name=self.proxy_container_name)

    def stop(self) -> dict[str, Any]:
        self.stopped = True
        return {"container_removed": True, "network_removed": True, "dirs_removed": True}

    def add_extra_secret_envs(self, names: Any) -> None:
        combined = list(self.extra_secret_envs)
        for name in names:
            if isinstance(name, str) and name and name not in combined:
                combined.append(name)
        self.extra_secret_envs = tuple(combined)


def configure_recording_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recording = tmp_path / "proxy-record.jsonl"
    recording.write_text("", encoding="utf-8")
    RecordingDrainSession.created = []
    RecordingDrainSession.record_path_override = recording
    monkeypatch.setattr(drain_module, "DrainProxySession", RecordingDrainSession)


def test_drain_rejects_missing_docker_before_provider_and_claim(
    tmp_path: Path, isolate_commandinfer_config_dir: Path
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    try:
        provider_calls: list[Any] = []
        config = DockerIsolationConfig(docker_bin=str(tmp_path / "missing-docker"))
        with pytest.raises(RunnerUnavailableError) as excinfo:
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider_calls.append("built"),
                endpoint_url=DEST_URL,
                docker_config=config,
            )
        assert excinfo.value.exit_code == 2
        assert provider_calls == []
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.image_digest is None
        assert store.list_attempts(job_id) == []
    finally:
        store.close()


def test_drain_rejects_missing_local_image_before_provider_and_claim(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, _, _ = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    paths, store, job_id = make_job(tmp_path)
    try:
        provider_calls: list[Any] = []
        with pytest.raises(RunnerUnavailableError) as excinfo:
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider_calls.append("built"),
                endpoint_url=DEST_URL,
                task_image="missing:tag",
            )
        assert excinfo.value.exit_code == 2
        assert provider_calls == []
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.image_digest is None
    finally:
        store.close()


def test_drain_failed_isolation_preflight_exits_2_before_provider_and_stops_proxy(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    failing_probe = dict(PASS_PROBE, host_gateway_reachable=True)
    docker_bin, state_path, _ = install_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(failing_probe) + "\n", "stderr": ""},
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    try:
        provider_calls: list[Any] = []
        with pytest.raises(RunnerUnavailableError) as excinfo:
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider_calls.append("built"),
                endpoint_url=DEST_URL,
                task_image="test-image:tag",
            )
        assert excinfo.value.exit_code == 2
        assert provider_calls == []
        assert RecordingDrainSession.created
        assert all(session.stopped for session in RecordingDrainSession.created)
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.image_digest is None
        state = read_state(state_path)
        # No preflight container/network resources are left behind.
        assert state["containers"] == {}
        assert all("preflight" not in name for name in state["networks"])
    finally:
        store.close()


def test_drain_fallback_probe_configures_executor_without_pinning_a_stopped_drain(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, state_path, _ = install_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: ("127.0.0.1",) if host == "127.0.0.1" else (),
    )
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    runner = LocalRepoRunner(docker_config=DockerIsolationConfig(docker_bin=docker_bin))
    provider = RecordingProvider(fail_in_provision=True)
    try:
        with pytest.raises(DrainExecutionError):
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider,
                runner_factory=lambda mode: runner,
                endpoint_url=DEST_URL,
                task_image="test-image:tag",
            )
        assert provider.provision_calls == [("endpoint", "")]
        assert isinstance(runner.executor, DockerAttemptExecutor)
        assert runner.executor.config.gateway_mode_ipv4_isolated is False
        # The provider failed, so this drain never proceeded: the job stays unpinned.
        assert store.get_job(job_id).image_digest is None
        assert RecordingDrainSession.created
        session = RecordingDrainSession.created[-1]
        assert session.config.gateway_mode_ipv4_isolated is False
        assert session.stopped is True
        assert session.init_kwargs["allow_local_upstream"] is True
        assert session.init_kwargs["upstream_url"] == "http://127.0.0.1:8000/v1"
        state = read_state(state_path)
        assert state["containers"] == {}
        assert state["networks"] == {}
    finally:
        store.close()


def test_drain_rejects_non_elf_host_binary_before_preflight_provider_and_claim(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    macho = tmp_path / "agent-macho"
    macho.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 60)
    paths, store, job_id = make_job(
        tmp_path,
        docker_image="test-image:tag",
        agent_bin_mode="mount",
        agent_bin_host_path=str(macho),
    )
    pinned = PinnedImage(
        image_ref="test-image:tag",
        image_id=DIGEST_A,
        architecture="amd64",
        os="linux",
    )
    calls: list[str] = []
    monkeypatch.setattr(
        drain_module,
        "inspect_and_pin_image",
        lambda *args, **kwargs: (calls.append("inspect"), pinned)[1],
    )
    monkeypatch.setattr(
        drain_module,
        "preflight_strict_isolation",
        lambda **kwargs: calls.append("preflight"),
    )
    try:
        with pytest.raises(RunnerUnavailableError) as excinfo:
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: calls.append("provider"),
                endpoint_url=DEST_URL,
                task_image="test-image:tag",
            )
        assert excinfo.value.exit_code == 2
        assert calls == ["inspect"]
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.image_digest is None
    finally:
        store.close()


def test_drain_pins_approved_destination_and_kev_addresses_into_session(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(
        isolate_commandinfer_config_dir,
        url="http://127.0.0.1:8000",
        extra={
            "local-kev": {
                "url": "http://host.docker.internal:9100",
                "kind": "kev",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    )
    configure_recording_session(monkeypatch, tmp_path)
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: (
            ("127.0.0.1",)
            if host == "127.0.0.1"
            else ("192.168.65.254",)
            if host == "host.docker.internal"
            else ()
        ),
    )
    pinned = PinnedImage(
        image_ref="test-image:tag",
        image_id=DIGEST_A,
        architecture="amd64",
        os="linux",
    )
    monkeypatch.setattr(drain_module, "inspect_and_pin_image", lambda *a, **k: pinned)
    monkeypatch.setattr(
        drain_module,
        "preflight_strict_isolation",
        lambda **kwargs: IsolationPreflight(
            method="gateway_mode_ipv4_isolated",
            gateway_mode_ipv4_isolated=True,
        ),
    )
    paths, store, _ = make_job(tmp_path, docker_image="test-image:tag")
    provider = RecordingProvider(fail_in_provision=True)
    try:
        with pytest.raises(DrainExecutionError):
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider,
                endpoint_url=DEST_URL,
                task_image="test-image:tag",
                kev_enabled=True,
            )
        session = RecordingDrainSession.created[-1]
        assert session.init_kwargs["allow_local_upstream"] is True
        assert session.init_kwargs["approved_upstream_addrs"] is None
        assert session.init_kwargs["kev_upstream_url"] == "http://host.docker.internal:9100/v1"
        assert session.init_kwargs["approved_kev_upstream_addrs"] == ("192.168.65.254:9100",)
    finally:
        store.close()


def test_drain_records_audit_counters_and_preserves_runtime_defaults(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    paths, store, job_id = make_job(tmp_path)
    patch = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+hello audit\n"
    ).encode("utf-8")
    patch_sha = hashlib.sha256(patch).hexdigest()
    counters: dict[str, int] = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "allowed_requests": 2,
        "inference_requests": 1,
        "rejected_403": 3,
        "rejected_redirect": 0,
        "upstream_timeout": 0,
        "upstream_error": 0,
        "client_disconnect": 0,
        "kev_requests": 0,
        "bytes_in": 11,
        "bytes_out": 22,
    }

    class RuntimeUpdateRunner:
        runner_name = "runtime_update"
        target_modes = frozenset({"repo"})

        def is_available(self) -> bool:
            return True

        def prepare(self, request: AttemptRequest) -> Any:
            raise NotImplementedError

        def edit(self, prepared: Any) -> Any:
            raise NotImplementedError

        def collect_candidates(self, prepared: Any) -> bytes:
            raise NotImplementedError

        def verify(self, prepared: Any, edit: Any) -> Any:
            raise NotImplementedError

        def collect_verify(self, prepared: Any, edit: Any, patch: bytes, verify: Any) -> Any:
            raise NotImplementedError

        def cleanup(self, prepared: Any) -> None:
            raise NotImplementedError

        def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
            store.update_attempt_runtime(
                request.job.id,
                request.attempt.attempt_no,
                proxy_token_id=f"{request.job.id}:{request.attempt.attempt_no}",
                container_owned=True,
            )
            attempt_dir = (
                request.paths.state_root
                / "jobs"
                / str(request.job.id)
                / f"attempt-{request.attempt.attempt_no}"
            )
            attempt_dir.mkdir(parents=True, exist_ok=True)
            patch_path = attempt_dir / "patch.diff"
            patch_path.write_bytes(patch)
            result_path = attempt_dir / "result.json"
            report = AgentReport(schema_version=RESULT_SCHEMA_VERSION, stop_reason="completed")
            measured = MeasuredOutcome(
                exit_code=0,
                patch_extracted=True,
                patch_bytes=len(patch),
                patch_sha256=patch_sha,
                verify_executed=False,
                verify_passed=None,
                verify_exit_code=None,
                security_passed=True,
                security_violations=(),
                inference_requests=1,
                agent_executed_after_last_edit=True,
            )
            result = build_result(report, measured)
            result_path.write_text(result.to_json(), encoding="utf-8")
            return AttemptOutcome(
                result=result,
                result_path=result_path.relative_to(request.paths.state_root).as_posix(),
                patch_path=patch_path.relative_to(request.paths.state_root).as_posix(),
                patch_sha256=patch_sha,
                patch_bytes=len(patch),
                patch_safety_passed=True,
                proxy_token_id=None,
                container_owned=False,
                inference_requests=1,
                prompt_tokens=10,
                completion_tokens=5,
                allowed_requests=2,
                rejected_403=3,
                rejected_redirect=0,
                upstream_timeout=0,
                upstream_error=0,
                client_disconnect=0,
                kev_requests=0,
                bytes_in=11,
                bytes_out=22,
                audit_counters=counters,
            )

    provider = RecordingProvider()
    try:
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=lambda: provider,
            runner_factory=lambda mode: RuntimeUpdateRunner(),
            endpoint_url=DEST_URL,
        )
        assert outcome.exit_code == 0
        attempt = store.get_attempt(job_id, 1)
        assert attempt.proxy_token_id == f"{job_id}:1"
        assert attempt.container_owned == 1
        assert attempt.rejected_403 == 3
        assert attempt.allowed_requests == 2
        assert attempt.inference_requests == 1
        assert attempt.prompt_tokens == 10
        assert attempt.completion_tokens == 5
        assert attempt.bytes_in == 11
        assert attempt.bytes_out == 22
    finally:
        store.close()


def test_build_proxy_targets_pins_resolved_cloud_address_and_rejects_tls_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.jobqueue.policy import Destination, TLSIdentity

    destination = Destination(
        id="cloud-inference",
        url="https://api.example.com/v1",
        scheme="https",
        host="api.example.com",
        port=443,
        kind="inference",
        locality="cloud",
        owner="admin",
        route="provider",
        admin_verified_local=False,
        allowed_ips=("203.0.113.0/24",),
    )
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: ("203.0.113.5",),
    )
    targets = drain_module._build_proxy_targets(
        [destination],
        [],
        endpoint_url="https://api.example.com/v1",
        endpoint_port=443,
        effective_kev=False,
        check_cache={},
    )
    assert targets.approved_upstream_addrs == ("203.0.113.5:443",)
    assert targets.allow_local_upstream is False

    tls_destination = Destination(
        id="tls-inference",
        url="https://api.example.com/v1",
        scheme="https",
        host="api.example.com",
        port=443,
        kind="inference",
        locality="cloud",
        owner="admin",
        route="provider",
        admin_verified_local=False,
        allowed_ips=("203.0.113.0/24",),
        tls_identity=TLSIdentity(server_name="api.example.com", spki_sha256="expected-spki"),
    )
    monkeypatch.setattr(
        drain_module,
        "_probe_tls_spki_identity",
        lambda destination_arg, addresses: (False, "TLS spki_sha256 does not match"),
    )
    allowed, reason, _ = drain_module._check_destination_target(
        tls_destination,
        url="https://api.example.com/v1",
        port=443,
        kev_enabled=False,
    )
    assert allowed is False
    assert reason == "TLS spki_sha256 does not match"


def test_preflight_runners_keeps_default_runner_unavailable_until_configured(
    tmp_path: Path,
) -> None:
    paths, store, _ = make_job(tmp_path)
    try:
        from commandinfer.jobqueue.drain import preflight_runners

        with pytest.raises(RunnerUnavailableError):
            preflight_runners(store, None)
    finally:
        store.close()


def test_drain_reconcile_hook_binds_workspaces_dir_and_disconnects_old_proxy(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    paths, store, job_id = make_job(tmp_path)
    try:
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None and attempt.job_id == job_id
        metadata = {
            "host": socket.gethostname(),
            "pid": 999999,
            "start_time": "Mon Jan  1 00:00:00 2026",
            "ownership": "owner-92",
            "drain_id": drain_id,
            "edit_container": "ci-edit-92",
            "verify_container": "ci-verify-92",
            "network_name": "ci-net-92",
            "proxy_container": "ci-proxy-92",
            "workspaces": [str(paths.workspaces_dir / "1-a1")],
        }
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json=metadata,
            container_owned=True,
        )
        calls: list[str] = []
        reclaim_kwargs: list[dict[str, Any]] = []

        def fake_disconnect(network_name: str, container_name: str, **kwargs: Any) -> bool:
            calls.append(f"disconnect:{network_name}:{container_name}")
            return True

        def fake_reclaim(metadata_arg: Any, **kwargs: Any) -> bool:
            calls.append("reclaim")
            reclaim_kwargs.append(dict(kwargs))
            return True

        monkeypatch.setattr(
            drain_module.vllm_proxy, "disconnect_container_from_network", fake_disconnect
        )
        monkeypatch.setattr(drain_module, "reclaim_owned_docker_resources", fake_reclaim)
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=lambda: (_ for _ in ()).throw(AssertionError("provider started")),
            endpoint_url=DEST_URL,
            reconcile_policy="fail",
        )
        assert outcome.no_candidates is True
        assert calls == ["disconnect:ci-net-92:ci-proxy-92", "reclaim"]
        assert reclaim_kwargs[0]["workspaces_dir"] == paths.workspaces_dir
        assert reclaim_kwargs[0]["docker_bin"] == "docker"
    finally:
        store.close()


def test_drain_partial_failure_preserves_runtime_proxy_token_and_ownership(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, state_path, _ = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: ("127.0.0.1",) if host == "127.0.0.1" else (),
    )

    configure_recording_session(monkeypatch, tmp_path)

    class NotLoadedSession(RecordingDrainSession):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.loaded = False

    monkeypatch.setattr(drain_module, "DrainProxySession", NotLoadedSession)
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    paths, store, job_id = make_job(tmp_path, base_sha=base_sha, docker_image="test-image:tag")
    provider = RecordingProvider()
    try:
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=lambda: provider,
            endpoint_url=DEST_URL,
            task_image="test-image:tag",
        )
        assert outcome.exit_code == 1
        attempt = store.get_attempt(job_id, 1)
        assert attempt.status == "failed"
        assert attempt.proxy_token_id == f"{job_id}:1"
        assert attempt.container_owned == 1
        assert store.get_job(job_id).status == "failed"
        state = read_state(state_path)
        assert state["containers"] == {}
        assert state["networks"] == {}
    finally:
        store.close()


def test_drain_missing_proxy_image_exits_2_before_preflight_provider_and_pin(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, state_path, _ = install_fake_docker(
        tmp_path,
        images={
            "test-image:tag": {
                "Id": DIGEST_A,
                "Architecture": "amd64",
                "Os": "linux",
            }
        },
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    provider_calls: list[Any] = []
    try:
        with pytest.raises(RunnerUnavailableError) as excinfo:
            run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=lambda: provider_calls.append("built"),
                endpoint_url=DEST_URL,
                task_image="test-image:tag",
                proxy_image="missing-proxy:tag",
            )
        assert excinfo.value.exit_code == 2
        assert provider_calls == []
        assert RecordingDrainSession.created == []
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.image_digest is None
        state = read_state(state_path)
        assert state["containers"] == {}
        assert state["networks"] == {}
    finally:
        store.close()


@pytest.mark.parametrize("resolved_host_docker", [("198.51.100.10",), ("127.0.1.1",)])
def test_build_proxy_targets_does_not_resolve_host_docker_for_loopback_destination(
    monkeypatch: pytest.MonkeyPatch,
    resolved_host_docker: tuple[str, ...],
) -> None:
    from commandinfer.jobqueue.policy import Destination

    destination = Destination(
        id="local-inference",
        url="http://127.0.0.1:8000/v1",
        scheme="http",
        host="127.0.0.1",
        port=8000,
        kind="inference",
        locality="local",
        owner="admin",
        route="direct",
        admin_verified_local=True,
        allowed_ips=("127.0.0.1/32",),
    )

    queried: list[str] = []

    def fake_resolve(host: str, port: int) -> tuple[str, ...]:
        queried.append(host)
        del port
        if host == "127.0.0.1":
            return ("127.0.0.1",)
        if host == "host.docker.internal":
            return resolved_host_docker
        return ()

    monkeypatch.setattr(drain_module, "_resolve_host_addresses", fake_resolve)
    targets = drain_module._build_proxy_targets(
        [destination],
        [],
        endpoint_url="http://127.0.0.1:8000/v1",
        endpoint_port=8000,
        effective_kev=False,
        check_cache={},
    )
    assert targets.allow_local_upstream is True
    assert targets.approved_upstream_addrs is None
    assert "host.docker.internal" not in queried


def test_build_proxy_targets_excludes_all_loopback_for_host_docker_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.jobqueue.policy import Destination

    destination = Destination(
        id="host-docker-inference",
        url="https://host.docker.internal/v1",
        scheme="https",
        host="host.docker.internal",
        port=443,
        kind="inference",
        locality="local",
        owner="admin",
        route="direct",
        admin_verified_local=True,
    )
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: ("127.0.1.1", "198.51.100.10"),
    )
    targets = drain_module._build_proxy_targets(
        [destination],
        [],
        endpoint_url="https://host.docker.internal/v1",
        endpoint_port=443,
        effective_kev=False,
        check_cache={},
    )
    assert targets.approved_upstream_addrs == ("198.51.100.10:443",)


def test_drain_kev_destination_binding_prevents_cross_policy_claim(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(
        isolate_commandinfer_config_dir,
        extra={
            "a-cloud-kev": {
                "url": "https://kev.cloud.example:443",
                "kind": "kev",
                "locality": "cloud",
                "owner": "admin",
                "route": "provider",
                "admin_verified_local": False,
            },
            "z-local-kev": {
                "url": "http://127.0.0.1:9100",
                "kind": "kev",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            },
        },
    )

    def fake_resolve(host: str, port: int) -> tuple[str, ...]:
        del port
        if host == "127.0.0.1":
            return ("127.0.0.1",)
        if host == "kev.cloud.example":
            return ("203.0.113.5",)
        return ()

    monkeypatch.setattr(drain_module, "_resolve_host_addresses", fake_resolve)

    # Cloud-allowed job first: a-cloud-kev is chosen for the drain, so the
    # local_only job (which cannot authorize that cloud Kev) stays queued.
    case1 = tmp_path / "case1"
    case1.mkdir()
    paths, store, cloud_id = make_job(case1, data_policy="cloud_allowed", priority=10)
    local_id = store.create_job(
        target_mode="repo",
        repo_path=str(case1 / "repo"),
        base_ref="HEAD",
        base_sha="a" * 40,
        data_policy="local_only",
        prompt="local job",
        agent_harness="commandagent",
        priority=5,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    try:
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=lambda: RecordingProvider(),
            runner_factory=lambda mode: FailingRunner(),
            endpoint_url=DEST_URL,
            kev_enabled=True,
        )
        assert outcome.exit_code == 1
        observed = json.loads(store.get_attempt(cloud_id, 1).destination_ids_json or "[]")
        assert observed == ["local-inference", "a-cloud-kev"]
        local_job = store.get_job(local_id)
        assert local_job.status == "queued"
        assert local_job.attempt_count == 0
        assert store.list_attempts(local_id) == []
    finally:
        store.close()

    # Local-only job first: z-local-kev is chosen and both jobs are authorized.
    case2 = tmp_path / "case2"
    case2.mkdir()
    paths2, store2, local_id2 = make_job(case2, data_policy="local_only", priority=10)
    cloud_id2 = store2.create_job(
        target_mode="repo",
        repo_path=str(case2 / "repo"),
        base_ref="HEAD",
        base_sha="a" * 40,
        data_policy="cloud_allowed",
        prompt="cloud job",
        agent_harness="commandagent",
        priority=5,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    try:
        outcome2 = run_drain(
            paths=paths2,
            store=store2,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=lambda: RecordingProvider(),
            runner_factory=lambda mode: FailingRunner(),
            endpoint_url=DEST_URL,
            kev_enabled=True,
        )
        assert outcome2.exit_code == 1
        assert outcome2.processed == 2
        for job_id in (local_id2, cloud_id2):
            observed = json.loads(store2.get_attempt(job_id, 1).destination_ids_json or "[]")
            assert observed == ["local-inference", "z-local-kev"]
    finally:
        store2.close()


def _tls_destination(server_name: str = "api.example.com") -> Any:
    from commandinfer.jobqueue.policy import Destination, TLSIdentity

    return Destination(
        id="tls-inference",
        url="https://api.example.com/v1",
        scheme="https",
        host="api.example.com",
        port=443,
        kind="inference",
        locality="cloud",
        owner="admin",
        route="provider",
        admin_verified_local=False,
        tls_identity=TLSIdentity(server_name=server_name, spki_sha256="expected-spki"),
    )


class _FakeTlsContext:
    """Stands in for ssl.SSLContext; the certificate is the peer address."""

    def __init__(self, protocol: Any) -> None:
        del protocol

    def wrap_socket(self, raw_sock: Any, *, server_hostname: str) -> Any:
        assert server_hostname == "api.example.com"
        return raw_sock


class _FakeTlsSocket:
    def __init__(self, address: str) -> None:
        self.address = address

    def __enter__(self) -> _FakeTlsSocket:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def getpeercert(self, *, binary_form: bool) -> bytes:
        assert binary_form is True
        return self.address.encode("ascii")


@pytest.mark.parametrize(
    ("addresses", "unreachable", "mismatched", "expected"),
    [
        (("203.0.113.5", "203.0.113.6"), (), (), True),
        (("203.0.113.5", "203.0.113.6"), ("203.0.113.6",), (), False),
        (("203.0.113.5", "203.0.113.6"), ("203.0.113.5",), (), False),
        (("203.0.113.5", "203.0.113.6"), (), ("203.0.113.6",), False),
    ],
)
def test_tls_identity_requires_every_resolved_address_to_match(
    monkeypatch: pytest.MonkeyPatch,
    addresses: tuple[str, ...],
    unreachable: tuple[str, ...],
    mismatched: tuple[str, ...],
    expected: bool,
) -> None:
    def connect(target: tuple[str, int], timeout: float) -> _FakeTlsSocket:
        del timeout
        if target[0] in unreachable:
            raise OSError("unreachable")
        return _FakeTlsSocket(target[0])

    monkeypatch.setattr(drain_module.ssl, "SSLContext", _FakeTlsContext)
    monkeypatch.setattr(drain_module.socket, "create_connection", connect)
    monkeypatch.setattr(
        drain_module,
        "_spki_sha256_matches",
        lambda spki, certificate: certificate.decode("ascii") not in mismatched,
    )
    allowed, reason, pinned = drain_module._check_destination_target(
        _tls_destination(),
        url="https://api.example.com/v1",
        port=443,
        kev_enabled=False,
        resolver=lambda host: addresses,
    )
    assert allowed is expected
    assert pinned == (addresses if expected else ())
    assert (reason is None) is expected


def test_tls_identity_server_name_must_be_the_destination_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[Any] = []
    monkeypatch.setattr(
        drain_module,
        "_probe_tls_spki_identity",
        lambda *args: (probes.append(args), (True, None))[1],
    )
    result = drain_module._check_destination_target(
        _tls_destination("other.example.com"),
        url="https://api.example.com/v1",
        port=443,
        kev_enabled=False,
        resolver=lambda host: ("203.0.113.5",),
    )
    assert result == (False, "TLS server_name does not match", ())
    assert probes == []


def test_queue_drain_strips_endpoint_key_env_from_every_docker_child(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import cli

    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, _, record_path = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("UPSTREAM_AUTH", "upstream-auth-value")
    monkeypatch.setenv("RUNPOD_API_KEY", "runpod-value")
    monkeypatch.setenv("HF_TOKEN", "hf-value")
    images = read_state(tmp_path / "fake-docker" / "fake-docker-state.json")["images"]
    assert "test-image:tag" in images
    configure_recording_session(monkeypatch, tmp_path)
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    provider = RecordingProvider(fail_in_provision=True)
    try:
        # A drain that died left an attempt whose containers must be reclaimed.
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        store.claim_next_job(
            drain_id=drain_id, policy_checker=lambda job: (True, ("local-inference",))
        )
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json={
                "host": socket.gethostname(),
                "pid": 999999,
                "start_time": "Mon Jan  1 00:00:00 2026",
                "ownership": "owner-98",
                "drain_id": drain_id,
                "edit_container": "ci-edit-98",
                "network_name": "ci-net-98",
                "proxy_container": "ci-proxy-98",
            },
            container_owned=True,
        )
    finally:
        store.close()
    rc = cli.main(
        [
            "queue",
            "drain",
            "--db",
            str(paths.db_path),
            "--provider",
            "endpoint",
            "--endpoint-url",
            DEST_URL,
            "--served-model-name",
            "test-model",
            "--endpoint-api-key-env",
            "UPSTREAM_AUTH",
            "--proxy-image",
            "test-image:tag",
        ],
        provider_factory=lambda: provider,
    )
    assert rc == 1
    assert provider.provision_calls
    records = [
        json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines() if line
    ]
    argvs = [entry["argv"] for entry in records if entry["kind"] == "docker"]
    for prefix in (["network", "disconnect"], ["image", "inspect"], ["info"]):
        assert any(argv[: len(prefix)] == prefix for argv in argvs)
    recorded = record_path.read_text(encoding="utf-8")
    for value in ("upstream-auth-value", "runpod-value", "hf-value"):
        assert value not in recorded
    # The name is known before preflight, so one proxy session is enough.
    assert len(RecordingDrainSession.created) == 1
    assert "UPSTREAM_AUTH" in RecordingDrainSession.created[0].extra_secret_envs


def test_drain_pins_image_digest_once_the_provider_is_ready(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, _, _ = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    paths, store, job_id = make_job(tmp_path, docker_image="test-image:tag")
    seen: list[str | None] = []

    class ObservingProvider(RecordingProvider):
        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            seen.append(store.get_job(job_id).image_digest)
            return super().wait_until_ready(instance_id, timeout)

    try:
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=ObservingProvider,
            endpoint_url=DEST_URL,
            proxy_image="test-image:tag",
        )
        assert outcome.claimed == 1
        assert seen == [None]
        assert store.get_job(job_id).image_digest == DIGEST_A
    finally:
        store.close()


def test_kev_destination_choice_is_documented(capsys: pytest.CaptureFixture[str]) -> None:
    from commandinfer import cli

    assert cli.main(["queue", "drain", "--help"]) == 0
    for text in (capsys.readouterr().out, run_drain.__doc__ or ""):
        normalized = " ".join(text.replace("``", "").split())
        assert "priority DESC, id ASC order" in normalized
        assert "used for the whole drain" in normalized
        assert "queued / retry_pending for a later drain" in normalized
