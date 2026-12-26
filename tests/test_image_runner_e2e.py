"""Opt-in Docker E2E for ``image`` jobs (Issue #109).

Run explicitly by the maintainer:

    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_image_runner_e2e.py

Only local images are used and nothing is pulled.  The test commits a small synthetic
repository into a throwaway image that is based on a local image with ``/bin/sh``,
``python3`` and ``git`` (``COMMANDINFER_E2E_TASK_IMAGE`` selects it), and removes that
image afterwards.  The model server is a fake one on this host.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from test_queue_isolation_e2e import (
    _DummyUpstream,
    _e2e_leftover_guard,  # noqa: F401  (autouse: no container or network is left)
    _pick_local_image,
    _record_environment,
    _start_session,
    _write_destinations,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") != "1",
    reason="Set COMMANDINFER_RUN_DOCKER_E2E=1 to run real Docker isolation E2E",
)

SENTINEL = "FUTURE-SENTINEL"
SETUP_SCRIPT = f"""
set -e
mkdir -p /e2e/task && cd /e2e/task
git init -q .
git config user.name E2E
git config user.email e2e@example.com
echo base > README.md
git add -A && git commit -q -m base
git rev-parse HEAD
git checkout -q -b future
echo {SENTINEL} > fix.py
git add -A && git commit -q -m '{SENTINEL} commit'
git tag -a v9 -m '{SENTINEL} tag'
git update-ref refs/remotes/origin/main HEAD
git remote add origin https://example.invalid/{SENTINEL}.git
git checkout -q -
git branch -q -D future
echo old > leftover.txt
"""
AGENT_SCRIPT = f"""
import json, os, subprocess, time, urllib.request

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout

seen = b"".join([
    git("log", "--all"), git("log", "-g", "--all"), git("remote", "-v"), git("for-each-ref"),
    git("cat-file", "--batch-all-objects", "--batch"),
])
print("LEAKED=" + str({SENTINEL!r}.encode() in seen))
print("SECRETS=" + str(sorted(
    name for name in os.environ
    if name in ("RUNPOD_API_KEY", "HF_TOKEN") or name.startswith("KEV_")
)))
request = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"] + "/chat/completions",
    data=json.dumps({{"model": "mock-model", "messages": []}}).encode(),
    headers={{
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    }},
)
with urllib.request.urlopen(request, timeout=60) as response:
    assert response.status == 200
open("README.md", "a").write("image e2e\\n")
open("new.py", "w").write("new = 1\\n")
# Git settings of the agent must not change how the patch is taken.
git("config", "diff.noprefix", "true")
os.makedirs(".git/info", exist_ok=True)
for name in (".git/info/attributes", ".gitattributes"):
    open(name, "w").write("* binary\\n")
# Neither must programs that it puts on the PATH.
for name in ("git", "find", "chmod"):
    path = "/usr/local/bin/" + name
    if os.access("/usr/local/bin", os.W_OK) and not os.path.lexists(path):
        open(path, "w").write("#!/bin/sh\\nexit 1\\n")
        os.chmod(path, 0o755)
open("/out/events.jsonl", "w").write('{{"event":"stop","stop_reason":"completed"}}\\n')
os.chmod("/out/events.jsonl", 0o600)
if os.environ.get("HANG"):
    subprocess.Popen(["sh", "-c", "while :; do echo late >> README.md; sleep 0.1; done"])
    time.sleep(600)
"""


def _docker(*args: str) -> str:
    completed = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


@pytest.fixture
def task_image() -> Iterator[tuple[str, str, str]]:
    """Yield a throwaway image with ``/e2e/task``, its base commit and the source image."""
    _record_environment()
    source = _pick_local_image()
    name = f"commandinfer-e2e-image:{secrets.token_hex(6)}"
    container = f"ci-e2e-build-{secrets.token_hex(6)}"
    try:
        output = _docker(
            *("run", "--pull=never", "--network", "none", "--name", container),
            *("--label", "managed_by=commandinfer", "--entrypoint", "/bin/sh"),
            *(source, "-c", SETUP_SCRIPT),
        )
        _docker("commit", container, name)
        yield name, output.splitlines()[-1].strip(), source
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
        subprocess.run(["docker", "image", "rm", name], capture_output=True, check=False)


def test_image_jobs_against_a_fake_upstream(
    tmp_path: Path,
    task_image: tuple[str, str, str],
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, base_sha, source = task_image
    for name in ("RUNPOD_API_KEY", "HF_TOKEN", "KEV_BASE_URL"):
        monkeypatch.setenv(name, "must-not-leak")
    platform = _docker("image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", image)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    common: dict[str, Any] = {
        "target_mode": "image",
        "docker_image": image,
        "docker_platform": platform,
        "workdir_in_container": "/e2e/task",
        "base_sha": base_sha,
        "data_policy": "local_only",
        "prompt": "image e2e",
        "agent_harness": "generic",
        "max_attempts": 1,
    }
    # Unbuffered: the timed-out agent is killed before Python would flush its output.
    command = ["python3", "-u", "-c", AGENT_SCRIPT]
    with _DummyUpstream() as upstream, SqliteQueueStore(paths.db_path) as store:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        # Skips the test where strict isolation is not available.
        session, _config = _start_session(
            source, f"http://host.docker.internal:{upstream.port}/v1", "e2e-image"
        )
        session.stop()

        def add(**overrides: Any) -> int:
            now = utc_now()
            return store.create_job(**{**common, **overrides}, created_at=now, updated_at=now)

        finished = add(harness_options_json={"command": command})
        timed_out = add(
            harness_options_json={"command": command, "include_untracked": False},
            extra_env_json={"HANG": "1"},
            timeout_seconds=30,
        )
        mismatch = add(harness_options_json={"command": command}, base_sha="a" * 40)
        no_git = add(
            harness_options_json={"command": ["sh", "-c", "pwd; test ! -e .git"]},
            base_sha=None,
            workdir_in_container="/srv",
        )
        cli.main(
            ["queue", "drain", "--db", str(paths.db_path), "--provider", "endpoint"]
            + ["--endpoint-url", endpoint_url, "--served-model-name", "mock-model"]
            + ["--proxy-image", source, "--concurrency", "2"]
        )
        errors = capsys.readouterr().err

        def read(job_id: int, name: str) -> str:
            folder = paths.jobs_dir / str(job_id) / "attempt-1"
            return (folder / name).read_text(encoding="utf-8")

        assert store.get_job(finished).status == "review_ready", (
            errors,
            store.get_job(finished).last_error,
        )
        for job_id in (finished, timed_out):
            log = read(job_id, "agent.log")
            assert "LEAKED=False" in log, log
            assert "SECRETS=[]" in log, log
            assert json.loads(read(job_id, "events.jsonl"))["stop_reason"] == "completed"
            assert "+image e2e" in read(job_id, "patch.diff")
            assert "leftover.txt" not in read(job_id, "patch.diff")
        assert "+++ b/new.py" in read(finished, "patch.diff")
        assert "+++ b/.gitattributes" in read(finished, "patch.diff")
        assert "new.py" not in read(timed_out, "patch.diff")
        assert store.get_attempt(timed_out, 1).status == "timed_out"
        assert "is not base_sha" in str(store.get_job(mismatch).last_error)
        assert store.get_attempt(mismatch, 1).proxy_token_id is None
        assert read(no_git, "agent.log").strip() == "/srv"
        assert store.get_attempt(no_git, 1).exit_code == 0
        assert len(upstream.hits) == 2
    assert list(paths.workspaces_dir.iterdir()) == []
