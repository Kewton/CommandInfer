"""Opt-in Docker E2E for Harbor tasks in ``queue drain`` (Issues #134 and #135).

Run explicitly by the maintainer, with Harbor 0.31.0 on ``PATH`` or in
``COMMANDINFER_HARBOR_BIN``:

    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_queue_harbor_e2e.py

The tasks are synthetic, the model server is a fake one on this host, and Harbor is the real
one; without it the tests are skipped.  Only local images are used and nothing is pulled:
the test commits a small agent to a throwaway image that is based on a local image with
``/bin/sh``, ``bash``, ``python3`` and ``git`` (``COMMANDINFER_E2E_TASK_IMAGE`` selects it),
and removes that image afterwards.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli, package_proxy, vllm_proxy
from commandinfer.jobqueue.lock import QueuePaths, resolve_queue_paths
from commandinfer.jobqueue.store import QueueStoreError, SqliteQueueStore
from commandinfer.runners import RunnerUnavailableError, docker_base
from commandinfer.runners.base import RunnerExecutionError
from commandinfer.runners.harbor import HarborAttemptExecutor, find_harbor
from test_image_runner_e2e import _docker
from test_package_proxy import FakeRegistry, registry  # noqa: F401  (fixture)
from test_queue_isolation_e2e import (
    _e2e_leftover_guard,  # noqa: F401  (autouse: no container or network is left)
    _pick_local_image,
    _record_environment,
    _start_session,
    _write_destinations,
)
from test_queue_swebench_e2e import AGENT_PATH, agent_elf

pytestmark = pytest.mark.skipif(
    os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") != "1",
    reason="Set COMMANDINFER_RUN_DOCKER_E2E=1 to run real Docker isolation E2E",
)

SENTINEL = "SENTINEL-7f3a"
SOLUTION = f"SOLUTION-{SENTINEL}"
TESTS = f"TESTS-{SENTINEL}"
GRADING = f"GRADING-{SENTINEL}"
WAIT_SECONDS = 180.0
# The agent prints what it can see and reach; the test looks at that.
AGENT_SCRIPT = """#!/usr/bin/env python3
import json, os, socket, sys, urllib.request

os.chdir(sys.argv[sys.argv.index("--cwd") + 1])
print("ARGV=" + json.dumps(sys.argv))
print("ENV=" + json.dumps(dict(os.environ)))
print("MOUNTS=" + json.dumps(open("/proc/self/mountinfo").read()))

# In two parts, so that this script does not find itself.
needle = b"SENTINEL" + b"-7f3a"
found = [path for path in ("/tests", "/solution") if os.path.lexists(path)]
for folder, folders, files in os.walk("/"):
    skipped = ("proc", "sys", "dev", "usr") if folder == "/" else ("miniconda3",)
    folders[:] = [name for name in folders if name not in skipped]
    for name in files:
        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and os.path.getsize(path) < 1000000:
                if needle in open(path, "rb").read():
                    found.append(path)
        except OSError:
            pass
print("FOUND=" + json.dumps(found))


def reaches(host, port):
    try:
        socket.create_connection((host, port), 3).close()
        return True
    except OSError:
        return False


def resolves(name):
    try:
        return bool(socket.getaddrinfo(name, 443))
    except OSError:
        return False


print("REACHED=" + json.dumps({
    "address": reaches("1.1.1.1", 443),
    "name": resolves("example.com"),
    "host": reaches("host.docker.internal", UPSTREAM_PORT),
}))
print("SERVICE=" + json.dumps(resolves("api") and reaches("api", 8000)))
request = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"] + "/chat/completions",
    data=json.dumps({"model": "mock-model", "messages": []}).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    },
)
with urllib.request.urlopen(request, timeout=300) as response:
    assert response.status == 200
    response.read()
open("answer.txt", "w").write("done")
open(os.environ["COMMANDAGENT_EVAL_EVENTS"], "w").write(
    '{"event":"run_stop","stop_reason":"completed"}\\n'
)
"""
TASK_TOML = f"""
version = "1.0"
[metadata]
note = "{GRADING}"
[verifier]
timeout_sec = 120.0
[agent]
timeout_sec = 600.0
[environment]
docker_image = "IMAGE"
workdir = "/work"
"""
TEST_SCRIPT = f"""#!/bin/bash
# {TESTS}
mkdir -p /logs/verifier
if [ "$(cat /work/answer.txt)" = "EXPECTED" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

# A task with a service and a verifier of its own.  The service notes who connects to it.
SERVICE_SCRIPT = """
import pathlib, socket
server = socket.create_server(("0.0.0.0", 8000))
pathlib.Path("/srv/ready").touch()
while True:
    server.accept()[0].close()
    pathlib.Path("/srv/visits.log").write_text("visited")
"""
COMPOSE = {
    "services": {
        "main": {"build": ".", "depends_on": {"api": {"condition": "service_healthy"}}},
        "api": {
            "build": ".",
            "entrypoint": ["python3", "-c", SERVICE_SCRIPT],
            "command": [],
            "expose": ["8000"],
            "healthcheck": {
                "test": ["CMD-SHELL", "test -e /srv/ready"],
                "interval": "1s",
                "retries": 60,
            },
        },
    }
}
SEPARATE_TOML = (
    'artifacts = ["/work/answer.txt", { source = "/srv/visits.log", service = "api" }]\n'
    + TASK_TOML.replace('docker_image = "IMAGE"\n', "").replace(
        "[verifier]", '[verifier]\nenvironment_mode = "separate"'
    )
)
SEPARATE_TEST_SCRIPT = f"""#!/bin/bash
# {TESTS}
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
# Nothing but the declared files came here.
if [ "$(cat /srv/visits.log)" = visited ] && [ ! -e /srv/ready ]; then
  if [ "$(cat /work/answer.txt)" = done ]; then echo 1 > /logs/verifier/reward.txt; fi
fi
"""


class FakeModel:
    """A model server on this host.  ``before_answer`` runs in each request's thread."""

    def __init__(self, before_answer: Callable[[], object]) -> None:
        self.hits: list[str] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def _reply(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._reply(200, {"object": "list", "data": [{"id": "mock-model"}]})

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length") or "0"))
                parent.hits.append(self.path)
                try:
                    before_answer()
                except threading.BrokenBarrierError:
                    self._reply(500, {"error": "the attempts did not run at the same time"})
                    return
                message = {"role": "assistant", "content": "ok"}
                choice = {"index": 0, "message": message, "finish_reason": "stop"}
                try:
                    self._reply(
                        200, {"id": "e2e", "object": "chat.completion", "choices": [choice]}
                    )
                except OSError:
                    pass  # the client was killed

        self._server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> FakeModel:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


@dataclass
class Bench:
    tmp_path: Path
    paths: QueuePaths
    config_dir: Path
    source: str
    image: str = ""
    platform: str = ""
    endpoint_url: str = ""

    def build_image(self, port: int) -> None:
        """Commit the agent to a throwaway image; it also declares an anonymous volume."""
        container = f"ci-e2e-build-{secrets.token_hex(6)}"
        script = AGENT_SCRIPT.replace("UPSTREAM_PORT", str(port))
        setup = f"printf '%s' \"$AGENT_SCRIPT\" > {AGENT_PATH} && chmod 755 {AGENT_PATH} && "
        try:
            _docker(
                *("run", "--pull=never", "--network", "none", "--name", container),
                *("--label", "managed_by=commandinfer", "--entrypoint", "/bin/sh"),
                *("--env", f"AGENT_SCRIPT={script}", self.source, "-c", setup + "mkdir -p /work"),
            )
            changes = (
                'ENTRYPOINT ["/usr/bin/env"]',
                'CMD ["sh"]',
                "ENV AGENT_SCRIPT=",
                "VOLUME /data",
            )
            options = [part for change in changes for part in ("--change", change)]
            # A label of the container would mark everything that runs the image.
            options += ["--change", "LABEL managed_by="]
            _docker("commit", *options, container, self.image)
        finally:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
        system, architecture = _docker(
            "image", "inspect", "--format", "{{.Os}} {{.Architecture}}", self.image
        ).split()
        self.platform = f"{system}/{architecture}"
        binary = self.tmp_path / "commandagent"
        binary.write_bytes(agent_elf(architecture))
        binary.chmod(0o755)

    def serve(self, model: FakeModel) -> None:
        self.build_image(model.port)
        self.endpoint_url = f"http://127.0.0.1:{model.port}"
        _write_destinations(self.config_dir, self.endpoint_url)
        # Skips the test where strict isolation is not available.
        session, _config = _start_session(
            self.source, f"http://host.docker.internal:{model.port}/v1", "e2e-harbor"
        )
        session.stop()

    def add_task(self, name: str, expected: str) -> None:
        folder = self.tmp_path / "tasks" / name
        files = {
            "task.toml": TASK_TOML.replace("IMAGE", self.image),
            "instruction.md": f"Write the answer of {name}.\n",
            "solution/solve.sh": f"#!/bin/bash\n# {SOLUTION}\necho {expected} > /work/answer.txt\n",
            "tests/test.sh": TEST_SCRIPT.replace("EXPECTED", expected),
            "environment/Dockerfile": f"FROM {self.image}\n",
        }
        for relative, text in files.items():
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / relative).write_text(text, encoding="utf-8")
        (folder / "tests/test.sh").chmod(0o755)
        info = {"benchmark": "terminal-bench", "version": "2.1", "task": name}
        code = cli.main(
            ["queue", "add", "--db", str(self.paths.db_path), "--container", str(folder)]
            + ["--prompt", "not used", "--allow-empty-patch", "--harness", "commandagent"]
            + ["--harness-option", f"harbor={json.dumps(info)}"]
            + ["--agent-bin-mode", "mount"]
            + ["--agent-bin-host-path", str(self.tmp_path / "commandagent")]
            + ["--docker-platform", self.platform]
        )
        assert not code

    def build_verifier(self) -> str:
        """Commit the tests to a second throwaway image, as ``tests/Dockerfile`` would."""
        name, container = f"{self.image}-verifier", f"ci-e2e-build-{secrets.token_hex(6)}"
        setup = "mkdir -p /tests && printf '%s' \"$SCRIPT\" > /tests/test.sh && chmod 755 /tests/*"
        try:
            _docker(
                *("run", "--pull=never", "--network", "none", "--name", container),
                *("--label", "managed_by=commandinfer", "--entrypoint", "/bin/sh"),
                *("--env", f"SCRIPT={SEPARATE_TEST_SCRIPT}", self.image, "-c", setup),
            )
            changes = ('ENTRYPOINT ["/usr/bin/env"]', 'CMD ["sh"]', "ENV SCRIPT=")
            options = [part for change in changes for part in ("--change", change)]
            _docker("commit", *options, "--change", "LABEL managed_by=", container, name)
        finally:
            subprocess.run(
                ["docker", "rm", "-f", "-v", container], capture_output=True, check=False
            )
        return name

    def add_separate_task(self, name: str, *, shared: bool = False, **fields: Any) -> None:
        """Add a 4.1 job with its images, as the import of these tasks will record them."""
        compose = json.loads(json.dumps(COMPOSE))
        if shared:
            compose["services"]["main"]["network_mode"] = "service:api"
        folder = self.tmp_path / "tasks" / name
        files = {
            "task.toml": SEPARATE_TOML,
            "instruction.md": f"Write the answer of {name}.\n",
            "solution/solve.sh": f"#!/bin/bash\n# {SOLUTION}\n",
            "tests/test.sh": SEPARATE_TEST_SCRIPT,
            "tests/Dockerfile": "FROM scratch\n",
            "environment/Dockerfile": "FROM scratch\n",
            "environment/docker-compose.yaml": json.dumps(compose),
        }
        for relative, text in files.items():
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / relative).write_text(text, encoding="utf-8")
        main, verifier = (
            _docker("image", "inspect", "--format", "{{.Id}}", image).strip()
            for image in (self.image, f"{self.image}-verifier")
        )
        images = {"services": {"api": main}, "verifier": verifier}
        info = {"benchmark": "terminal-bench", "version": "4.1", "task": name, "images": images}
        code = cli.main(
            ["queue", "add", "--db", str(self.paths.db_path), "--container", str(folder)]
            + ["--prompt", "not used", "--allow-empty-patch", "--harness", "commandagent"]
            + ["--harness-option", f"harbor={json.dumps(info)}"]
            + ["--agent-bin-mode", "mount"]
            + ["--agent-bin-host-path", str(self.tmp_path / "commandagent")]
            + ["--docker-platform", self.platform]
        )
        assert not code
        with SqliteQueueStore(self.paths.db_path) as store:
            job_id = store.list_jobs()[-1].id
            store.update_job(job_id, docker_image=self.image, image_digest=main, **fields)

    def drain_argv(self, concurrency: int) -> list[str]:
        return (
            ["queue", "drain", "--db", str(self.paths.db_path), "--provider", "endpoint"]
            + ["--endpoint-url", self.endpoint_url, "--served-model-name", "mock-model"]
            + ["--proxy-image", self.source, "--concurrency", str(concurrency)]
        )

    def metadata(self, job_id: int, attempt_no: int = 1) -> dict[str, Any]:
        with SqliteQueueStore(self.paths.db_path) as store:
            return json.loads(store.get_attempt(job_id, attempt_no).runner_metadata_json or "{}")

    def agent_log(self, job_id: int, attempt_no: int = 1) -> str:
        folder = self.paths.jobs_dir / str(job_id) / f"attempt-{attempt_no}"
        return (folder / "agent.log").read_text(encoding="utf-8")

    def assert_isolated(self, job_id: int, attempt_no: int = 1) -> None:
        """The agent saw no grading material and reached nothing but the proxy."""
        log = self.agent_log(job_id, attempt_no)
        seen = dict(line.split("=", 1) for line in log.splitlines() if "=" in line)
        assert json.loads(seen["FOUND"]) == []
        assert json.loads(seen["REACHED"]) == {"address": False, "name": False, "host": False}
        assert SENTINEL not in log and "must-not-leak" not in log
        assert "Write the answer of" in seen["ARGV"]

    def assert_nothing_leaked_or_left(self, volumes: set[str]) -> None:
        files = [path for path in self.paths.state_root.rglob("*") if path.is_file()]
        files += [path for path in self.tmp_path.glob("queue.db*") if path.is_file()]
        assert files
        leaks = [str(path) for path in files if SENTINEL.encode() in path.read_bytes()]
        assert leaks == []
        assert list(self.paths.workspaces_dir.iterdir()) == []
        assert volumes and not volumes & set(_docker("volume", "ls", "-q").split())
        left = _docker("ps", "-aq", "--filter", f"ancestor={self.image}")
        assert left == ""


def volumes_of(container: str) -> set[str]:
    mounts = json.loads(_docker("inspect", "--format", "{{json .Mounts}}", container))
    return {mount["Name"] for mount in mounts if mount.get("Type") == "volume"}


@pytest.fixture
def bench(
    tmp_path: Path, isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Bench]:
    try:
        find_harbor()
    except RunnerUnavailableError as exc:
        pytest.skip(str(exc))
    _record_environment()
    for name in ("RUNPOD_API_KEY", "HF_TOKEN", "KEV_BASE_URL"):
        monkeypatch.setenv(name, "must-not-leak")
    paths = resolve_queue_paths(tmp_path / "queue.db")
    result = Bench(tmp_path, paths, isolate_commandinfer_config_dir, _pick_local_image())
    result.image = f"commandinfer-e2e-harbor:{secrets.token_hex(6)}"
    try:
        yield result
    finally:
        verifier = f"{result.image}-verifier"
        subprocess.run(["docker", "image", "rm", verifier], capture_output=True, check=False)
        subprocess.run(["docker", "image", "rm", result.image], capture_output=True, check=False)


def test_two_tasks_run_in_parallel_and_are_graded(
    bench: Bench, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    volumes: set[str] = set()
    before_grading: dict[int, dict[str, Any]] = {}
    original = HarborAttemptExecutor._grade

    def grade(self: HarborAttemptExecutor, run: Any) -> None:
        """Look at the token and the container right before Harbor may grade."""
        container, token_id = run.state.edit_container, run.state.token_id
        table = vllm_proxy.read_proxy_tokens(self._proxy.tokens_file)
        stats = self._proxy._read_stats_payload() or {}
        listed = subprocess.run(
            ["docker", "exec", container, "ls", "/tests/test.sh"], capture_output=True, check=False
        )
        volumes.update(volumes_of(container))
        before_grading[run.state.key[0]] = {
            "registered": token_id in {entry.token_id for entry in table.tokens.values()},
            "finalized": stats["attempts"][token_id]["finalized"],
            "tests": listed.returncode == 0,
        }
        original(self, run)

    monkeypatch.setattr(HarborAttemptExecutor, "_grade", grade)
    # Each answer waits for the request of the other attempt.
    barrier = threading.Barrier(2)
    with FakeModel(lambda: barrier.wait(WAIT_SECONDS)) as model:
        bench.serve(model)
        bench.add_task("right", "done")
        bench.add_task("wrong", "something else")
        code = cli.main(bench.drain_argv(2))
    output = "".join(capfd.readouterr())
    with SqliteQueueStore(bench.paths.db_path) as store:
        jobs = store.list_jobs()
        attempts = [store.get_attempt(job.id, 1) for job in jobs]
    assert [job.status for job in jobs] == ["review_ready", "failed"], (
        output,
        [job.last_error for job in jobs],
    )
    # One of the two answers is wrong.
    assert code == 1
    assert len(model.hits) == 2
    assert before_grading == {
        job.id: {"registered": False, "finalized": True, "tests": False} for job in jobs
    }
    for job, attempt, outcome in zip(jobs, attempts, ("correct", "incorrect")):
        facts = bench.metadata(job.id)["harbor"]
        assert (facts["outcome"], facts["isolated"]) == (outcome, True)
        assert facts["cleanup_confirmed"] is True and facts["harbor_version"] == "0.31.0"
        assert (attempt.inference_requests, attempt.upstream_error) == (1, 0)
        bench.assert_isolated(job.id)
    assert SENTINEL not in output and "must-not-leak" not in output
    assert len(volumes) == 2
    bench.assert_nothing_leaked_or_left(volumes)


def test_the_next_drain_collects_what_a_killed_drain_left(
    bench: Bench, capfd: pytest.CaptureFixture[str]
) -> None:
    release = threading.Event()
    with FakeModel(lambda: release.wait(WAIT_SECONDS)) as model:
        bench.serve(model)
        bench.add_task("right", "done")
        program = "import sys; from commandinfer.cli import main; sys.exit(main(sys.argv[1:]))"
        log = bench.tmp_path / "killed-drain.log"
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-c", program, *bench.drain_argv(1)],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        harbor = 0
        try:
            deadline = time.monotonic() + WAIT_SECONDS
            while not model.hits:
                assert process.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.2)
            metadata = bench.metadata(1)
            harbor = metadata["harbor_process"]["pid"]
            # Harbor would clean up by itself when its parent is gone.
            os.killpg(harbor, signal.SIGSTOP)
            process.kill()
            process.wait(30)
            volumes = volumes_of(metadata["edit_container"])
            for name in (metadata["edit_container"], metadata["proxy_container"]):
                assert _docker("inspect", "--format", "{{.State.Running}}", name) == "true"
            release.set()
            code = cli.main(bench.drain_argv(1))
            with pytest.raises(ProcessLookupError):
                os.killpg(harbor, 0)
            harbor = 0
        finally:
            release.set()
            if process.poll() is None:
                if not harbor:
                    with contextlib.suppress(QueueStoreError, KeyError):
                        harbor = bench.metadata(1)["harbor_process"]["pid"]
                process.kill()
                process.wait(30)
            if harbor:
                # Stopped or not, no Harbor of the killed drain outlives this test.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(harbor, signal.SIGKILL)
        captured = "".join(capfd.readouterr())
    assert code == 0, captured
    assert "not confirmed" not in captured
    with SqliteQueueStore(bench.paths.db_path) as store:
        (job,) = store.list_jobs()
        killed = store.get_attempt(1, 1)
    assert (job.status, job.attempt_count) == ("review_ready", 2)
    assert killed.status == "failed"
    bench.assert_isolated(1, 2)
    assert SENTINEL not in captured
    # The guard asserts that no container and no network of either drain is left.
    bench.assert_nothing_leaked_or_left(volumes)


@pytest.mark.parametrize("shared", [False, True])
def test_a_task_with_a_service_is_graded_in_another_container(
    bench: Bench,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    shared: bool,
) -> None:
    volumes: set[str] = set()
    networks: list[dict[str, Any]] = []
    original = HarborAttemptExecutor._connect_proxy

    def connect(self: HarborAttemptExecutor, run: Any) -> None:
        """Look at the containers before the agent starts."""
        volumes.update(volumes_of(run.state.edit_container))
        network = json.loads(_docker("network", "inspect", run.state.network_name))[0]
        networks.append({"internal": network["Internal"], "members": len(network["Containers"])})
        original(self, run)

    monkeypatch.setattr(HarborAttemptExecutor, "_connect_proxy", connect)
    with FakeModel(lambda: None) as model:
        bench.serve(model)
        bench.build_verifier()
        bench.add_separate_task("separate", shared=shared)
        code = cli.main(bench.drain_argv(1))
    output = "".join(capfd.readouterr())
    facts = bench.metadata(1)["harbor"]
    assert (code, facts["outcome"], facts["isolated"]) == (0, "correct", True), output
    assert facts["cleanup_confirmed"] is True and facts["verifier_environment"] == "separate"
    # Sharing the network of the service leaves one member.
    assert networks == [{"internal": True, "members": 1 if shared else 2}]
    assert "SERVICE=true" in bench.agent_log(1)
    bench.assert_isolated(1)
    assert SENTINEL not in output and "must-not-leak" not in output
    bench.assert_nothing_leaked_or_left(volumes)


def test_a_timed_out_task_with_a_service_is_graded(
    bench: Bench, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    volumes: set[str] = set()
    running: list[str] = []
    original = HarborAttemptExecutor._grade

    def grade(self: HarborAttemptExecutor, run: Any) -> None:
        volumes.update(volumes_of(run.state.edit_container))
        listed = _docker(
            *("ps", "--filter", f"label=com.docker.compose.project={run.project}"),
            *("--format", '{{.Label "com.docker.compose.service"}}'),
        )
        running.extend(sorted(listed.split()))
        original(self, run)

    monkeypatch.setattr(HarborAttemptExecutor, "_grade", grade)
    with FakeModel(lambda: release.wait(WAIT_SECONDS)) as model:
        bench.serve(model)
        bench.build_verifier()
        bench.add_separate_task("late", timeout_seconds=30, max_attempts=1)
        try:
            cli.main(bench.drain_argv(1))
        finally:
            release.set()
    output = "".join(capfd.readouterr())
    facts = bench.metadata(1)["harbor"]
    # The answer was never written, and that is what the verifier found.
    assert (facts["agent_timed_out"], facts["outcome"]) == (True, "incorrect"), output
    assert running == ["api", "main"]
    assert facts["cleanup_confirmed"] is True
    bench.assert_nothing_leaked_or_left(volumes)


def test_the_next_drain_collects_the_services_of_a_killed_drain(
    bench: Bench, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def add(name: str, _expected: str) -> None:
        bench.build_verifier()
        bench.add_separate_task(name)

    monkeypatch.setattr(bench, "add_task", add)
    test_the_next_drain_collects_what_a_killed_drain_left(bench, capfd)


# --- the package registries (Issue #147) -----------------------------------------------------

# Takes the place of package_proxy.py in the container.  Every registry is the fake one on this
# host; the relay itself has no option for that.
RELAY_START = """
import socket
import relay

HOST, PORT = "host.docker.internal", REGISTRY_PORT


def dialer(_context):
    def dial(target, _addresses, timeout, connection):
        pinned = ((socket.gethostbyname(HOST), PORT),)
        return relay._vp._PinnedHTTPConnection(
            target.host, target.port, pinned_addrs=pinned, timeout=timeout, lease=connection
        )

    return dial


relay._system_resolve = lambda _host, _port: ["93.184.216.34"]
relay._pinned_dialer = dialer
raise SystemExit(relay.main())
"""
DEB_URL = "http://deb.debian.org/debian/pool/main/d/demo/demo_1%2b2%7e1_all.deb"
FETCH_SCRIPT = f"""
import http.client, subprocess
relay = os.environ["http_proxy"][len("http://"):]


def fetch(method, url):
    connection = http.client.HTTPConnection(relay, timeout=20)
    connection.request(method, url)
    response = connection.getresponse()
    response.read()
    return response.status


print("FETCHED=" + json.dumps({{
    "deb": fetch("GET", {DEB_URL!r}),
    "index": fetch("GET", "/pypi/simple/demo/"),
    "other": fetch("GET", "http://example.com/"),
    "connect": fetch("CONNECT", "pypi.org:443"),
    "post": fetch("POST", {DEB_URL!r}),
}}))
if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode:
    print("PIP=null")
else:
    command = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", "/tmp/demo"]
    # The version is named because the fake registry has only a yanked one.
    done = subprocess.run([*command, "demo==1.0"], capture_output=True, text=True)
    print("PIP=" + json.dumps(done.returncode))
    print("PIP_OUTPUT=" + json.dumps((done.stdout + done.stderr).splitlines()[-8:]))
# A program that outlives the agent and keeps its connection to the relay.
holder = "import socket, time; s = socket.create_connection((%r, %d)); time.sleep(600)"
host, port = relay.split(":")
subprocess.Popen([sys.executable, "-c", holder % (host, int(port))], start_new_session=True)
"""


def select_registries(bench: Bench, job_id: int) -> None:
    """Record what ``import-terminal-bench --agent-network package-registries`` does."""
    with SqliteQueueStore(bench.paths.db_path) as store:
        options = json.loads(store.get_job(job_id).harness_options_json or "{}")
        version = package_proxy.REGISTRY_LIST_VERSION
        network = {"policy": "package-registries", "list_version": version}
        options["harbor"]["agent_network"] = network
        store.update_job(
            job_id,
            harness_options_json=options,
            tags_json=[f"terminal-bench:agent-network=package-registries@{version}"],
            data_policy="cloud_allowed",
        )


@pytest.mark.parametrize("version", ["2.1", "4.1"])
def test_an_agent_fetches_from_the_registries_and_from_nothing_else(
    bench: Bench,
    registry: FakeRegistry,  # noqa: F811
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    version: str,
) -> None:
    start = bench.tmp_path / "relay_start.py"
    start.write_text(RELAY_START.replace("REGISTRY_PORT", str(registry.port)), encoding="utf-8")
    files = docker_base._package_proxy_files()
    files = {**files, "relay.py": files["package_proxy.py"], "package_proxy.py": start}
    monkeypatch.setattr(docker_base, "_package_proxy_files", lambda: files)
    marker = "request = urllib.request.Request("
    assert AGENT_SCRIPT.count(marker) == 1
    script = AGENT_SCRIPT.replace(marker, FETCH_SCRIPT + marker)
    monkeypatch.setitem(globals(), "AGENT_SCRIPT", script)

    volumes: set[str] = set()
    before_grading: list[dict[str, Any]] = []
    original = HarborAttemptExecutor._grade

    def grade(self: HarborAttemptExecutor, run: Any) -> None:
        """Look at the relay right before Harbor may grade."""
        volumes.update(volumes_of(run.state.edit_container))
        session = self._package
        status = package_proxy.read_package_proxy_status(session.status_dir) or {}
        (row,) = status["attempts"]
        template = "{{json .NetworkSettings.Networks}}"
        networks = json.loads(
            _docker("inspect", "--format", template, session.proxy_container_name)
        )
        before_grading.append(
            {
                "state": row["state"],
                "connections": row["open_connections"],
                "networks": sorted(networks),
            }
        )
        original(self, run)

    monkeypatch.setattr(HarborAttemptExecutor, "_grade", grade)
    with FakeModel(lambda: None) as model:
        bench.serve(model)
        if version == "4.1":
            bench.build_verifier()
            # The relay then sees the address of the other service.
            bench.add_separate_task("fetch", shared=True)
        else:
            bench.add_task("fetch", "done")
        select_registries(bench, 1)
        code = cli.main(bench.drain_argv(1))
    output = "".join(capfd.readouterr())
    facts = bench.metadata(1).get("harbor", {})
    assert (code, facts.get("outcome"), facts.get("isolated")) == (0, "correct", False), output
    assert facts["cleanup_confirmed"] is True
    assert before_grading == [{"state": "revoked", "connections": 0, "networks": ["bridge"]}]
    log = bench.agent_log(1)
    seen = dict(line.split("=", 1) for line in log.splitlines() if "=" in line)
    fetched = json.loads(seen["FETCHED"])
    assert (fetched["deb"], fetched["index"]) == (200, 200)
    assert {fetched[name] // 100 for name in ("other", "connect", "post")} == {4}
    assert json.loads(seen["PIP"]) in (0, None), seen.get("PIP_OUTPUT")
    # Nothing outside is reached without the relay.
    bench.assert_isolated(1)
    network = facts["agent_network"]
    assert network["allowed"] >= 2 and network["refused"] >= 3
    folder = bench.paths.jobs_dir / "1" / "attempt-1"
    lines = (folder / "package_requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == network["requests"]
    assert {hit["key"].split("/")[0] for hit in registry.hits} <= {
        "deb.debian.org",
        "pypi.org",
        "files.pythonhosted.org",
    }
    assert SENTINEL not in output and "must-not-leak" not in output
    # The guard asserts that no container and no network is left.
    bench.assert_nothing_leaked_or_left(volumes)


def test_a_failed_attempt_leaves_nothing_of_the_relay(
    bench: Bench, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    volumes: set[str] = set()

    def stop_agent(self: HarborAttemptExecutor, run: Any) -> None:
        volumes.update(volumes_of(run.state.edit_container))
        raise RunnerExecutionError("the test breaks this attempt")

    monkeypatch.setattr(HarborAttemptExecutor, "_stop_agent", stop_agent)
    with FakeModel(lambda: None) as model:
        bench.serve(model)
        bench.add_task("broken", "done")
        select_registries(bench, 1)
        assert cli.main(bench.drain_argv(1)) == 1
    output = "".join(capfd.readouterr())
    facts = bench.metadata(1)["harbor"]
    assert (facts["outcome"], facts["cleanup_confirmed"]) == ("failed", True), output
    bench.assert_nothing_leaked_or_left(volumes)


def test_an_interrupted_drain_leaves_nothing_of_the_relay(bench: Bench) -> None:
    release = threading.Event()
    with FakeModel(lambda: release.wait(WAIT_SECONDS)) as model:
        bench.serve(model)
        bench.add_task("cut", "done")
        select_registries(bench, 1)
        program = (
            "import signal, sys; from commandinfer.cli import main; "
            "signal.signal(signal.SIGINT, signal.default_int_handler); sys.exit(main(sys.argv[1:]))"
        )
        log = bench.tmp_path / "interrupted-drain.log"
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-c", program, *bench.drain_argv(1)],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + WAIT_SECONDS
            while not model.hits:
                assert process.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.2)
            metadata = bench.metadata(1)
            relay = metadata["package_proxy_container"]
            assert _docker("inspect", "--format", "{{.State.Running}}", relay) == "true"
            volumes = volumes_of(metadata["edit_container"])
            process.send_signal(signal.SIGINT)
            assert process.wait(WAIT_SECONDS) != 0
        finally:
            release.set()
            if process.poll() is None:
                process.kill()
                process.wait(30)
    left = subprocess.run(["docker", "inspect", relay], capture_output=True, check=False)
    assert left.returncode != 0
    bench.assert_nothing_leaked_or_left(volumes)


def test_the_next_drain_collects_the_relay_of_a_killed_drain(
    bench: Bench, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    add_task = bench.add_task

    def add(name: str, expected: str) -> None:
        add_task(name, expected)
        select_registries(bench, 1)

    monkeypatch.setattr(bench, "add_task", add)
    test_the_next_drain_collects_what_a_killed_drain_left(bench, capfd)
    facts = bench.metadata(1, 2)
    assert "package_proxy_container" in facts and facts["harbor"]["isolated"] is False
