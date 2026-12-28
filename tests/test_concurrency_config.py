"""``concurrency.yaml``: concurrency per destination and model (Issue #108)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from commandinfer.config import ConfigError
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.concurrency import (
    ConcurrencyConfig,
    decide_concurrency,
    load_concurrency_config,
    lookup_concurrency,
    memory_warning,
    model_config_name,
    parse_memory_bytes,
)
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.policy import load_destination_registry
from commandinfer.jobqueue.store import SqliteQueueStore
from commandinfer.runners.base import AttemptOutcome, AttemptRequest
from test_docker_runner import read_state
from test_drain import (
    DEST_URL,
    RecordingProvider,
    configure_recording_session,
    init_repo,
    install_fake_docker,
    write_destinations,
)
from test_drain_concurrency import (
    GUARD,
    CallbackRunner,
    ServedModelProvider,
    add_jobs,
    read_summary,
    success,
)

URL_B = "http://127.0.0.1:8001"
GIB = 1024**3
EXAMPLE = """\
version: 1
docker_concurrency: 10
destinations:
  mac-studio:
    default: 2
    models:
      qwen4: 3
  models-only:
    models:
      qwen4: 7
providers:
  runpod:
    default: 4
    models:
      qwen4: 8
    gpus:
      "RTX PRO 6000 Blackwell":
        models:
          qwen4: 10
      b200:
        default: 12
"""


def write_config(config_dir: Path, text: str) -> None:
    (config_dir / "concurrency.yaml").write_text(text, encoding="utf-8")


def destination(url: str) -> dict[str, Any]:
    return {
        "url": url,
        "kind": "inference",
        "locality": "local",
        "owner": "admin",
        "route": "direct",
        "admin_verified_local": True,
    }


@pytest.fixture
def config_dir(isolate_commandinfer_config_dir: Path) -> Path:
    write_destinations(
        isolate_commandinfer_config_dir,
        extra={"machine-b": destination(URL_B)},
    )
    return isolate_commandinfer_config_dir


@pytest.fixture
def queue(tmp_path: Path, config_dir: Path) -> Any:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        yield paths, store


def drain(queue: Any, runner: Any, *options: str, url: str = DEST_URL) -> int:
    paths, _ = queue
    return cmd_queue(
        ["drain", "--db", str(paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", url, "--served-model-name", "served-model", *options],
        runner_factory=lambda mode: runner,
        provider_factory=ServedModelProvider,
    )


def last_summary(queue: Any) -> dict[str, Any]:
    paths, store = queue
    return read_summary(paths, max(record.id for record in store.list_drain_runs()))


# Lookup order


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            {"destination_ids": ["mac-studio"], "config_name": "qwen4"},
            (3, "destinations.mac-studio.models.qwen4"),
        ),
        (
            {"destination_ids": ["mac-studio"], "config_name": "other"},
            (2, "destinations.mac-studio.default"),
        ),
        # A destination comes before the provider, and falls through without a match.
        (
            {"destination_ids": ["mac-studio"], "provider": "runpod", "gpu_type": "b200"},
            (2, "destinations.mac-studio.default"),
        ),
        (
            {"destination_ids": ["models-only"], "provider": "runpod", "config_name": "other"},
            (4, "providers.runpod.default"),
        ),
        # The GPU is matched by alias and by RunPod id.
        (
            {"provider": "runpod", "gpu_type": "rtx pro 6000", "config_name": "qwen4"},
            (10, "providers.runpod.gpus.RTX PRO 6000 Blackwell.models.qwen4"),
        ),
        (
            {"provider": "runpod", "gpu_type": "NVIDIA B200", "config_name": "qwen4"},
            (12, "providers.runpod.gpus.b200.default"),
        ),
        # Looking again after the GPU changed gives the provider's own values.
        (
            {"provider": "runpod", "gpu_type": "l40s", "config_name": "qwen4"},
            (8, "providers.runpod.models.qwen4"),
        ),
        (
            {"provider": "runpod", "gpu_type": "rtx pro 6000", "config_name": "other"},
            (4, "providers.runpod.default"),
        ),
        ({"provider": "runpod"}, (4, "providers.runpod.default")),
        # The smallest value of several destinations.
        (
            {"destination_ids": ["models-only", "mac-studio"], "config_name": "qwen4"},
            (3, "destinations.mac-studio.models.qwen4"),
        ),
        (
            {"destination_ids": ["unknown", "models-only"], "config_name": "qwen4"},
            (7, "destinations.models-only.models.qwen4"),
        ),
        ({"destination_ids": ["models-only"], "config_name": "other"}, None),
        ({"destination_ids": ["unknown"], "provider": "endpoint"}, None),
        ({}, None),
    ],
)
def test_lookup_order(config_dir: Path, query: dict[str, Any], expected: Any) -> None:
    write_config(config_dir, EXAMPLE)
    assert lookup_concurrency(load_concurrency_config(), **query) == expected


def test_config_name_is_matched_before_the_served_name(config_dir: Path) -> None:
    write_config(
        config_dir,
        "version: 1\ndestinations:\n  a:\n    default: 1\n    models: {config: 5, served: 6}\n",
    )
    config = load_concurrency_config()

    def look(config_name: str | None, served: str | None) -> int:
        match = lookup_concurrency(
            config, destination_ids=["a"], config_name=config_name, served_model_name=served
        )
        assert match is not None
        return match[0]

    assert look("config", "served") == 5
    assert look("other", "served") == 6
    assert look(None, "served") == 6
    assert look("other", None) == 1


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("qwen3.8-27b", "qwen3.8-27b"),
        ("some/dir/qwen4.yaml", "qwen4"),
        ("qwen4.YML", "qwen4"),
        ("  ", None),
        (None, None),
    ],
)
def test_model_config_name(spec: str | None, expected: str | None) -> None:
    assert model_config_name(spec) == expected


# Precedence and warnings


@pytest.mark.parametrize(
    ("configured", "options", "expected", "warned"),
    [
        (None, (None, None, None), (1, "default"), False),
        ((3, "k"), (None, None, None), (3, "concurrency.yaml: k"), False),
        ((3, "k"), (2, None, None), (2, "--concurrency"), False),
        ((3, "k"), (3, None, None), (3, "--concurrency"), False),
        ((3, "k"), (5, None, None), (5, "--concurrency"), True),
        (None, (5, None, None), (5, "--concurrency"), False),
        ((8, "k"), (None, None, 4), (4, "concurrency.yaml: docker_concurrency"), False),
        ((8, "k"), (None, 6, 4), (6, "--docker-concurrency"), False),
        ((8, "k"), (None, 9, 4), (8, "concurrency.yaml: k"), False),
        ((3, "k"), (None, None, 3), (3, "concurrency.yaml: k"), False),
        (None, (None, None, 4), (1, "default"), False),
    ],
)
def test_precedence(configured: Any, options: Any, expected: Any, warned: bool) -> None:
    jobs, docker, configured_docker = options
    decision = decide_concurrency(
        configured,
        concurrency=jobs,
        docker_concurrency=docker,
        configured_docker_concurrency=configured_docker,
    )
    assert (decision.limit, decision.source) == expected
    assert bool(decision.warnings) is warned


def test_memory_warning() -> None:
    assert parse_memory_bytes("4g") == parse_memory_bytes("4096M") == 4 * GIB
    assert parse_memory_bytes("1.5GiB") == GIB * 3 // 2
    assert parse_memory_bytes("1000") == parse_memory_bytes("1000b") == 1000
    assert parse_memory_bytes("lots") is None
    assert memory_warning(4, "4g", 16 * GIB) is None
    assert "20.0 GiB" in (memory_warning(5, "4g", 16 * GIB) or "")
    assert memory_warning(5, "4g", None) is None
    assert memory_warning(5, "lots", 16 * GIB) is None


# Errors


INVALID = [
    ("", "must be a mapping"),
    ("- 1\n", "must be a mapping"),
    ("version: [\n", "YAML syntax error"),
    ("docker_concurrency: 1\n", "version must be 1"),
    ("version: 2\n", "version must be 1"),
    ("version: true\n", "version must be 1"),
    ("version: 1\ndestination: {}\n", "unknown keys"),
    ("version: 1\ndocker_concurrency: 0\n", "docker_concurrency must be an integer"),
    ("version: 1\ndocker_concurrency:\n", "docker_concurrency must be an integer"),
    ("version: 1\ndestinations: [a]\n", "destinations must be a mapping"),
    ("version: 1\ndestinations: {a: 3}\n", "destinations.a must be a mapping"),
    ("version: 1\ndestinations: {a: }\n", "destinations.a must be a mapping"),
    ("version: 1\ndestinations: {a: {model: {q: 1}}}\n", "unknown keys"),
    ("version: 1\ndestinations: {a: {gpus: {}}}\n", "unknown keys"),
    ("version: 1\ndestinations: {a: {default: 0}}\n", "a.default must be an integer"),
    ("version: 1\ndestinations: {a: {default: true}}\n", "a.default must be an integer"),
    ("version: 1\ndestinations: {a: {models: {q: 1.5}}}\n", "models.q must be an integer"),
    ("version: 1\ndestinations: {a: {models: {q: '3'}}}\n", "models.q must be an integer"),
    ("version: 1\ndestinations: {a: {models: {4: 3}}}\n", "invalid name 4"),
    ("version: 1\ndestinations: {a: {models: {q: 1, q: 9}}}\n", "duplicate key 'q'"),
    ("version: 1\nproviders: {runpod: {gpu: {}}}\n", "unknown keys"),
    ("version: 1\nproviders: {runpod: {gpus: {b200: {default: -1}}}}\n", "b200.default must be"),
    (
        "version: 1\nproviders: {runpod: {gpus: {b200: {default: 1}, NVIDIA B200: {default: 2}}}}\n",
        "same GPU twice",
    ),
]


@pytest.mark.parametrize(("text", "message"), INVALID)
def test_invalid_file_is_refused(config_dir: Path, text: str, message: str) -> None:
    write_config(config_dir, text)
    with pytest.raises(ConfigError, match=message) as excinfo:
        load_concurrency_config()
    assert "concurrency.yaml" in str(excinfo.value)


def test_missing_file_and_empty_sections_configure_nothing(config_dir: Path) -> None:
    assert load_concurrency_config() == ConcurrencyConfig()
    write_config(config_dir, "version: 1\ndestinations:\nproviders:\n")
    assert load_concurrency_config() == ConcurrencyConfig()
    (config_dir / "concurrency.yaml").unlink()
    (config_dir / "concurrency.yaml").symlink_to(config_dir / "absent.yaml")
    with pytest.raises(ConfigError, match="no target"):
        load_concurrency_config()


def test_invalid_file_stops_the_drain_before_provider_and_claim(
    queue: Any, config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths, store = queue
    (job_id,) = add_jobs(store, 1)
    write_config(config_dir, "version: 1\ndocker_concurrency: 0\n")
    built: list[Any] = []

    def provider_factory() -> Any:
        built.append(True)
        return RecordingProvider()

    # Even an option that wins over the file does not hide the mistake.
    rc = cmd_queue(
        ["drain", "--db", str(paths.db_path), "--provider", "endpoint", "--concurrency", "2"]
        + ["--endpoint-url", DEST_URL, "--served-model-name", "m", "--docker-concurrency", "2"],
        runner_factory=lambda mode: CallbackRunner(success),
        provider_factory=provider_factory,
    )
    assert rc == 2
    assert "docker_concurrency must be an integer" in capsys.readouterr().err
    assert built == []
    assert (store.get_job(job_id).status, store.get_job(job_id).attempt_count) == ("queued", 0)
    assert store.list_drain_runs() == []


# The drain


def test_each_destination_runs_its_own_number_of_attempts(
    queue: Any, config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_config(
        config_dir,
        "version: 1\ndestinations:\n"
        "  local-inference: {models: {qwen4: 10}}\n"
        "  machine-b: {models: {qwen4: 3}}\n",
    )
    (config_dir / "configs").mkdir()
    (config_dir / "configs" / "qwen4.yaml").write_text("model: {id: m}\n", encoding="utf-8")
    options = ["--config", "qwen4", "--context-length", "65536"]
    _, store = queue
    for name, url, expected in (("local-inference", DEST_URL, 10), ("machine-b", URL_B, 3)):
        add_jobs(store, expected * 2)
        # Passes only if `expected` attempts are inside the runner together.
        barrier = threading.Barrier(expected)

        def body(request: AttemptRequest) -> AttemptOutcome:
            barrier.wait(GUARD)
            return success(request)

        runner = CallbackRunner(body)
        assert drain(queue, runner, *options, url=url) == 0
        assert (len(runner.keys), runner.max_active) == (expected * 2, expected)
        summary = last_summary(queue)
        assert summary["concurrency"] == expected
        assert summary["concurrency_source"] == (
            f"concurrency.yaml: destinations.{name}.models.qwen4"
        )
        stored = store.get_drain_run(summary["drain_id"]).summary_json
        assert json.loads(stored)["concurrency"] == expected
    assert "WARNING" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "expected", "source"),
    [
        ([], 2, "concurrency.yaml: destinations.local-inference.models.served-model"),
        (["--concurrency", "3"], 3, "--concurrency"),
        (["--concurrency", "9"], 4, "concurrency.yaml: docker_concurrency"),
        (["--concurrency", "9", "--docker-concurrency", "5"], 5, "--docker-concurrency"),
    ],
)
def test_options_win_over_the_file(
    queue: Any,
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    expected: int,
    source: str,
) -> None:
    write_config(
        config_dir,
        "version: 1\ndocker_concurrency: 4\n"
        "destinations: {local-inference: {models: {served-model: 2}}}\n",
    )
    add_jobs(queue[1], 1)
    assert drain(queue, CallbackRunner(success), *options) == 0
    summary = last_summary(queue)
    assert (summary["concurrency"], summary["concurrency_source"]) == (expected, source)
    warned = "is higher than 2 from concurrency.yaml" in capsys.readouterr().err
    assert warned is bool(options)


def test_without_the_file_the_source_is_the_default(queue: Any) -> None:
    add_jobs(queue[1], 1)
    assert drain(queue, CallbackRunner(success)) == 0
    summary = last_summary(queue)
    assert (summary["concurrency"], summary["concurrency_source"]) == (1, "default")


def test_ids_that_share_the_url_use_the_smallest_value(queue: Any, config_dir: Path) -> None:
    write_destinations(config_dir, extra={"same-url": destination(DEST_URL)})
    write_config(
        config_dir,
        "version: 1\ndestinations: {local-inference: {default: 6}, same-url: {default: 2}}\n",
    )
    _, store = queue
    for options, expected in (([], 2), (["--destination-id", "local-inference"], 6)):
        add_jobs(store, 1)
        assert drain(queue, CallbackRunner(success), *options) == 0
        assert last_summary(queue)["concurrency"] == expected


def test_adding_the_file_keeps_approved_jobs_runnable(queue: Any, config_dir: Path) -> None:
    _, store = queue
    approved = load_destination_registry().approval_version
    (job_id,) = add_jobs(
        store,
        1,
        data_policy="approved_endpoints",
        approved_destination_ids_json=["local-inference"],
        destination_policy_version=approved,
    )
    write_config(config_dir, "version: 1\ndestinations: {local-inference: {default: 5}}\n")
    assert load_destination_registry().approval_version == approved
    runner = CallbackRunner(success)
    assert drain(queue, runner) == 0
    assert runner.keys == [(job_id, 1)]
    assert last_summary(queue)["concurrency"] == 5


@pytest.mark.parametrize(
    ("info", "warned"),
    [
        ({"MemTotal": 11 * GIB}, True),
        ({"MemTotal": 12 * GIB}, False),
        ({}, False),
        ({"MemTotal": "unknown"}, False),
        ([], False),
    ],
)
def test_drain_warns_when_docker_has_too_little_memory(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    info: Any,
    warned: bool,
) -> None:
    write_config(config_dir, "version: 1\ndestinations: {local-inference: {default: 3}}\n")
    docker_bin, state_path, _ = install_fake_docker(tmp_path)
    state_path.write_text(json.dumps(read_state(state_path) | {"info": info}), encoding="utf-8")
    monkeypatch.setenv("PATH", str(Path(docker_bin).parent), prepend=":")
    configure_recording_session(monkeypatch, tmp_path)
    init_repo(tmp_path / "repo")
    db = str(tmp_path / "queue.db")
    harness = ["--harness", "generic", "--harness-option"]
    assert (
        cmd_queue(
            ["add", "--db", db, "--repo", str(tmp_path / "repo"), "--prompt", "p"]
            + ["--image", "test-image:tag", *harness, 'command=["sh", "-c", "echo x >> README.md"]']
        )
        == 0
    )
    rc = cmd_queue(
        ["drain", "--db", db, "--provider", "endpoint", "--endpoint-url", DEST_URL]
        + ["--served-model-name", "served-model", "--proxy-image", "test-image:tag"],
        provider_factory=ServedModelProvider,
    )
    err = capsys.readouterr().err
    assert rc == 0, err
    assert ("3 containers of 4g may need 12.0 GiB" in err) is warned


def test_unreadable_docker_memory_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    def undecodable(*args: Any, **kwargs: Any) -> Any:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    config = drain_module.DockerIsolationConfig(docker_bin="/nonexistent/docker")
    assert drain_module._docker_total_memory(config, ()) is None
    monkeypatch.setattr(drain_module._docker_base, "_run_docker_text", undecodable)
    assert drain_module._docker_total_memory(config, ()) is None


def test_task_memory_warning() -> None:
    from commandinfer.jobqueue.concurrency import task_memory_warning

    tasks = [6 * GIB, 2 * GIB, 5 * GIB]
    # The largest tasks may run together.
    assert task_memory_warning(1, tasks, 8 * GIB) is None
    message = task_memory_warning(2, tasks, 8 * GIB) or ""
    assert "2 tasks at once may need 11.0 GiB" in message
    assert "largest task 6.0 GiB" in message and "Docker has 8.0 GiB" in message
    assert task_memory_warning(3, tasks, 13 * GIB) is None
    assert task_memory_warning(5, tasks, None) is None
    assert task_memory_warning(5, [], 1) is None


def test_task_memory_warning_skips_a_value_too_large_to_show() -> None:
    from commandinfer.jobqueue.concurrency import task_memory_warning

    assert task_memory_warning(2, [10**400 * GIB, GIB], 10 * GIB) is None
