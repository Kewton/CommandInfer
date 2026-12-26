"""Opt-in Docker E2E for ``import-swebench`` and ``export-swebench`` (Issue #55).

Run explicitly by the maintainer:

    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_queue_swebench_e2e.py

Two synthetic problems go from a dataset through ``queue drain --concurrency 2`` to the
scoring scripts.  Only local images are used and nothing is pulled: the test commits a small
repository to a throwaway image that is based on a local image with ``/bin/sh``, ``python3``
and ``git`` (``COMMANDINFER_E2E_TASK_IMAGE`` selects it), and removes that image afterwards.
The model server is a fake one on this host.
"""

from __future__ import annotations

import json
import os
import secrets
import struct
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from commandinfer import cli
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore
from scripts import swebench_analyze, swebench_eval
from test_image_runner_e2e import _docker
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

GOLD = "GOLD-SENTINEL"
IDS = ["e2e__problem-1", "e2e__Problem-2"]
AGENT_PATH = "/usr/local/bin/e2e-agent"
# The agent prints all that it can see; the test looks for the sentinel in that.
AGENT_SCRIPT = """#!/usr/bin/env python3
import json, os, sys, urllib.request

os.chdir(sys.argv[sys.argv.index("--cwd") + 1])
print("ARGV=" + json.dumps(sys.argv))
print("ENV=" + json.dumps(dict(os.environ)))
print("MOUNTS=" + json.dumps(open("/proc/self/mountinfo").read()))
print("CONFIG=" + json.dumps(open(".commandagent/config.toml").read()))
request = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"] + "/chat/completions",
    data=json.dumps({"model": "mock-model", "messages": []}).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    },
)
with urllib.request.urlopen(request, timeout=60) as response:
    assert response.status == 200
open("README.md", "a").write("fixed\\n")
open("scratch.py", "w").write("untracked = 1\\n")
open(os.environ["COMMANDAGENT_EVAL_EVENTS"], "w").write(
    '{"event":"run_stop","stop_reason":"completed"}\\n'
)
"""
SETUP_SCRIPT = f"""
set -e
printf '%s' "$AGENT_SCRIPT" > {AGENT_PATH}
chmod 755 {AGENT_PATH}
rm -rf /testbed && mkdir /testbed && cd /testbed
git init -q .
git config user.name E2E
git config user.email e2e@example.com
echo base > README.md
git add -A && git commit -q -m base
git rev-parse HEAD
echo setup > setup.cfg
git add -A && git commit -q -m SWE-bench
git rev-parse HEAD
"""


def agent_elf(architecture: str) -> bytes:
    """A static ELF program that executes ``AGENT_PATH`` with its own arguments.

    ``--commandagent-bin`` takes only an ELF binary, and no compiler is assumed.
    """
    path = AGENT_PATH.encode() + b"\0"
    if architecture == "amd64":
        machine = 62
        code = bytes.fromhex(
            "488b0424"  # mov rax, [rsp]             argc
            "488d742408"  # lea rsi, [rsp+8]           argv
            "488d54c410"  # lea rdx, [rsp+rax*8+16]    envp
            "488d3d13000000"  # lea rdi, [rip+19]          path
            "b83b0000000f05"  # execve
            "bf7f000000b83c0000000f05"  # exit(127)
        )
    elif architecture == "arm64":
        machine = 183
        words = [
            0xF94003E9,  # ldr x9, [sp]               argc
            0x910023E1,  # add x1, sp, #8             argv
            0x8B090C22,  # add x2, x1, x9, lsl #3
            0x91002042,  # add x2, x2, #8             envp
            0x100000C0,  # adr x0, #24                path
            *(0xD2801BA8, 0xD4000001),  # execve
            *(0xD2800FE0, 0xD2800BA8, 0xD4000001),  # exit(127)
        ]
        code = struct.pack(f"<{len(words)}I", *words)
    else:
        pytest.skip(f"no agent binary for {architecture}")
    base, headers = 0x400000, 64 + 56
    size = headers + len(code) + len(path)
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack(
        "<HHIQQQIHHHHHH", 2, machine, 1, base + headers, 64, 0, 0, 64, 56, 1, 64, 0, 0
    )
    segment = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, size, size, 0x10000)
    return ident + header + segment + code + path


@pytest.fixture
def task_image() -> Iterator[tuple[str, str, str, str]]:
    """Yield a throwaway image, its base commit, its HEAD and the source image."""
    _record_environment()
    source = _pick_local_image()
    name = f"commandinfer-e2e-swebench:{secrets.token_hex(6)}"
    container = f"ci-e2e-build-{secrets.token_hex(6)}"
    try:
        output = _docker(
            *("run", "--pull=never", "--network", "none", "--name", container),
            *("--label", "managed_by=commandinfer", "--entrypoint", "/bin/sh"),
            *("--env", f"AGENT_SCRIPT={AGENT_SCRIPT}", source, "-c", SETUP_SCRIPT),
        )
        _docker("commit", container, name)
        base, head = output.split()[-2:]
        yield name, base, head, source
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
        subprocess.run(["docker", "image", "rm", name], capture_output=True, check=False)


def test_two_problems_from_the_dataset_to_the_scoring_scripts(
    tmp_path: Path,
    task_image: tuple[str, str, str, str],
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, base, head, source = task_image
    for name in ("RUNPOD_API_KEY", "HF_TOKEN", "KEV_BASE_URL"):
        monkeypatch.setenv(name, "must-not-leak")
    system, architecture = _docker(
        "image", "inspect", "--format", "{{.Os}} {{.Architecture}}", image
    ).split()
    binary = tmp_path / "commandagent"
    binary.write_bytes(agent_elf(architecture))
    binary.chmod(0o755)
    dataset = tmp_path / "dataset-folder" / "tasks.jsonl"
    dataset.parent.mkdir()
    records = [
        {
            "instance_id": instance_id,
            "repo": "e2e/project",
            "base_commit": base,
            "problem_statement": f"Bug of {instance_id}",
            "image": image,
            "patch": f"{GOLD}-patch",
            "test_patch": f"{GOLD}-tests",
            "FAIL_TO_PASS": [f"{GOLD}-f2p"],
            "hints_text": f"{GOLD}-hints",
            "unknown": {"deep": f"{GOLD}-unknown"},
        }
        for instance_id in IDS
    ]
    dataset.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
    paths = resolve_queue_paths(tmp_path / "queue.db")
    out = tmp_path / "export"
    db = ["--db", str(paths.db_path)]
    with _DummyUpstream() as upstream:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        # Skips the test where strict isolation is not available.
        session, _config = _start_session(
            source, f"http://host.docker.internal:{upstream.port}/v1", "e2e-swebench"
        )
        session.stop()
        code = cli.main(
            ["queue", "import-swebench", *db, "--dataset", str(dataset), "--run-name", "e2e"]
            + ["--commandagent-bin", str(binary), "--docker-platform", f"{system}/{architecture}"]
        )
        assert not code, capsys.readouterr().err
        cli.main(
            ["queue", "drain", *db, "--provider", "endpoint", "--endpoint-url", endpoint_url]
            + ["--served-model-name", "mock-model", "--proxy-image", source, "--concurrency", "2"]
        )
        assert len(upstream.hits) == 2, capsys.readouterr().err
    code = cli.main(["queue", "export-swebench", *db, "--run-name", "e2e", "--out", str(out)])
    assert not code, capsys.readouterr().err

    with SqliteQueueStore(paths.db_path) as store:
        jobs = store.list_jobs()
    assert [(job.status, job.base_sha) for job in jobs] == [("review_ready", head)] * 2
    for job in jobs:
        log = (paths.jobs_dir / str(job.id) / "attempt-1" / "agent.log").read_text("utf-8")
        assert "commandinfer-swebench" in log and "CONFIG=" in log
        assert "must-not-leak" not in log and "dataset-folder" not in log

    items = swebench_eval.load_dataset_items(dataset)
    info = swebench_eval.build_predictions_jsonl(
        items,
        patches_dir=out / "patches",
        predictions_path=tmp_path / "predictions.jsonl",
        model_name="m",
    )
    assert info["non_empty_ids"] == IDS
    spec = f"label=e2e,batch={out / 'batch'},runs={out / 'runs'}"
    data = swebench_analyze.load_run(swebench_analyze.parse_run_spec(spec))
    assert data.finished == set(IDS) and data.status_counts == {"ok": 2}
    for instance_id in IDS:
        patch = (out / "patches" / f"{instance_id}.patch").read_text(encoding="utf-8")
        assert "+fixed" in patch
        assert "scratch.py" not in patch and "setup.cfg" not in patch

    files = [path for folder in (paths.state_root, out) for path in folder.rglob("*")]
    files += [path for path in tmp_path.glob("queue.db*") if path.is_file()]
    leaks = [str(path) for path in files if path.is_file() and GOLD.encode() in path.read_bytes()]
    assert leaks == []
    captured = capsys.readouterr()
    assert GOLD not in captured.out + captured.err
    assert list(paths.workspaces_dir.iterdir()) == []
