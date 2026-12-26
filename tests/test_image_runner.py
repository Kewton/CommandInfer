"""Tests for ImageRunner with a fake Docker and temporary Git repositories (Issue #109)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.drain import run_drain
from commandinfer.jobqueue.lock import QueuePaths, resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.runners import ImageRunner, LocalRepoRunner, default_runner_registry
from commandinfer.runners import image as image_module
from commandinfer.runners.base import AttemptOutcome, RunnerExecutionError, RunnerUnavailableError
from commandinfer.runners.docker_base import AttemptInterruptedError, DockerIsolationConfig
from test_docker_runner import (
    DIGEST_A,
    DIGEST_B,
    RAW_TOKEN,
    FakeProxySession,
    docker_argvs,
    find_create,
    init_repo,
    make_elf,
    read_records,
    read_state,
    run_git,
    write_fake_docker,
    write_state,
)
from test_drain import (
    DEST_URL,
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
    install_fake_docker,
    write_destinations,
)

SENTINEL = "FUTURE-SENTINEL"
EVENTS = '{"event":"stop","stop_reason":"completed"}'


def add_rootfs(docker_bin: Path, state_path: Path, folder: Path, workdir: str) -> None:
    """Let the fake container see ``folder`` as ``workdir`` without a mount."""
    script = docker_bin.read_text(encoding="utf-8")
    needle = 'mounts = {m["container"]: m["host"] for m in container.get("mounts", [])}\n'
    assert script.count(needle) == 1
    docker_bin.write_text(
        script.replace(needle, needle + '        mounts.update(state.get("rootfs", {}))\n'),
        encoding="utf-8",
    )
    write_state(state_path, {**read_state(state_path), "rootfs": {workdir: str(folder)}})


@dataclass
class Env:
    """One fake image with a working folder, and the runner under test."""

    folder: Path
    paths: QueuePaths
    runner: ImageRunner
    session: FakeProxySession
    state_path: Path
    record_path: Path
    base_sha: str | None
    workdir: str = "/testbed"
    metadata: list[dict[str, Any]] = field(default_factory=list)

    def job(self, script: str = "true", **overrides: Any) -> SimpleNamespace:
        options = {"command": ["sh", "-c", script], **overrides.pop("options", {})}
        values: dict[str, Any] = {
            "id": 1,
            "target_mode": "image",
            "repo_path": None,
            "base_sha": self.base_sha,
            "docker_image": "test-image:tag",
            "image_digest": DIGEST_A,
            "docker_platform": "linux/amd64",
            "workdir_in_container": self.workdir,
            "isolation_policy": "strict",
            "prompt": "fix the bug",
            "verify_cmd": None,
            "agent_harness": "generic",
            "agent_bin_mode": "image",
            "agent_bin_path": None,
            "agent_bin_host_path": None,
            "agent_config_mode": "inject",
            "harness_options_json": json.dumps(options),
            "extra_env_json": None,
            "max_iterations": None,
            "retry_meta_prompt": None,
            "timeout_seconds": None,
        }
        return SimpleNamespace(**{**values, **overrides})

    def run(self, script: str = "true", **overrides: Any) -> AttemptOutcome:
        attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
        request = SimpleNamespace(
            job=self.job(script, **overrides), attempt=attempt, paths=self.paths
        )
        return self.runner.run_attempt(request)  # type: ignore[arg-type]

    def patch(self, outcome: AttemptOutcome) -> str:
        assert outcome.patch_path is not None, outcome.last_error
        return (self.paths.state_root / outcome.patch_path).read_text(encoding="utf-8")

    def artifact(self, name: str) -> Path:
        return self.paths.jobs_dir / "1" / "attempt-1" / name

    def agent_started(self) -> bool:
        return bool(self.session.registered)

    def assert_nothing_left(self) -> None:
        state = read_state(self.state_path)
        assert state["containers"] == {}
        assert state["networks"] == {}
        assert list(self.paths.workspaces_dir.iterdir()) == []
        assert self.session.revoked == [reg.token_id for reg in self.session.registered]


def make_env(tmp_path: Path, *, git: bool = True, fail: dict[str, Any] | None = None) -> Env:
    folder = tmp_path / "container" / "files"
    base_sha = init_repo(folder) if git else None
    if not git:
        folder.mkdir(parents=True)
    docker_bin, state_path, record_path = write_fake_docker(tmp_path / "docker", fail=fail)
    workdir = "/testbed" if git else "/srv/task"
    add_rootfs(docker_bin, state_path, folder, workdir)
    session = FakeProxySession(record_path)
    updates: list[dict[str, Any]] = []
    runner = ImageRunner(
        proxy_session=session,
        docker_config=DockerIsolationConfig(
            docker_bin=str(docker_bin),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=10.0,
            edit_timeout_s=20.0,
            git_timeout_s=20.0,
            default_task_image="default-image:tag",
        ),
        on_runtime_update=lambda _request, update: updates.append(dict(update)),
    )
    return Env(
        folder=folder,
        paths=resolve_queue_paths(tmp_path / "queue.db"),
        runner=runner,
        session=session,
        state_path=state_path,
        record_path=record_path,
        base_sha=base_sha,
        workdir=workdir,
        metadata=updates,
    )


def add_future(env: Env) -> list[str]:
    """Put sentinels after the base in every place Git keeps history; return their SHAs."""
    repo = env.folder
    names: list[str] = []

    def commit(label: str) -> str:
        (repo / "fix.py").write_text(f"{SENTINEL} {label}\n", encoding="utf-8")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-q", "--no-verify", "-m", f"{SENTINEL} {label}")
        sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()
        names.extend([sha, run_git(repo, "rev-parse", "HEAD:fix.py").stdout.strip()])
        return sha

    base = env.base_sha
    assert base is not None
    run_git(repo, "tag", "old-release", base)
    run_git(repo, "tag", "-a", "old-annotated", "-m", "release", base)
    run_git(repo, "checkout", "-q", "-b", "future")
    commit("branch")
    run_git(repo, "tag", "-a", "v9.9", "-m", f"{SENTINEL} tag")
    names.append(run_git(repo, "rev-parse", "v9.9").stdout.strip())
    remote_sha = commit("remote")
    run_git(repo, "remote", "add", "origin", f"https://example.invalid/{SENTINEL}.git")
    run_git(repo, "update-ref", "refs/remotes/origin/main", remote_sha)
    run_git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    run_git(repo, "repack", "-a", "-d", "-q")
    run_git(repo, "commit-graph", "write", "--reachable")
    commit("reflog")
    run_git(repo, "reset", "-q", "--hard", remote_sha)
    (repo / "README.md").write_text(f"{SENTINEL} stash\n", encoding="utf-8")
    run_git(repo, "stash")
    names.append(run_git(repo, "rev-parse", "refs/stash").stdout.strip())
    run_git(repo, "checkout", "-q", "main")
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=repo,
        input=f"{SENTINEL} blob\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    names.append(blob)
    # The index alone names this blob.
    run_git(repo, "update-index", "--cacheinfo", f"100644,{blob},README.md")
    (repo / ".git" / "FETCH_HEAD").write_text(f"{remote_sha}\t\t{SENTINEL}\n", encoding="utf-8")
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "post-commit").write_text(f"#!/bin/sh\n# {SENTINEL}\n", encoding="utf-8")
    return names


def test_registry_serves_image_jobs_without_changing_repo_jobs() -> None:
    registry = default_runner_registry()
    runner = registry.resolve("image")
    assert isinstance(runner, ImageRunner)
    assert runner.requires_docker and not runner.is_available()
    assert type(registry.resolve("repo")) is LocalRepoRunner


def test_container_uses_the_pinned_local_image_and_only_the_allowed_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    for name in ("RUNPOD_API_KEY", "HF_TOKEN", "KEV_BASE_URL", "KEV_SESSION_ID"):
        monkeypatch.setenv(name, f"secret-{name}")
    monkeypatch.setenv("KEV_ENABLED", "true")
    # A rootful Linux engine is what gives repo jobs their --user.
    monkeypatch.setattr("commandinfer.runners.docker_base.sys.platform", "linux")
    seen: dict[str, tuple[int, int]] = {}
    original = env.runner.executor._start_container  # type: ignore[union-attr]

    def start(name: str) -> Any:
        (container,) = read_state(env.state_path)["containers"].values()
        for mount in container["mounts"]:
            path = Path(mount["host"])
            seen[mount["container"]] = (
                stat.S_IMODE(path.stat().st_mode),
                stat.S_IMODE(path.parent.stat().st_mode),
            )
        config = Path(
            next(m["host"] for m in container["mounts"] if m["container"].endswith("/config"))
        )
        for path in (config / ".commandagent", config / ".commandagent" / "config.toml"):
            seen[path.name] = (stat.S_IMODE(path.stat().st_mode), 0)
        return original(name)

    monkeypatch.setattr(env.runner.executor, "_start_container", start)
    binary = tmp_path / "commandagent"
    binary.write_bytes(make_elf())
    binary.chmod(0o700)
    outcome = env.run(
        agent_harness="commandagent",
        agent_bin_mode="mount",
        agent_bin_host_path=str(binary),
        options={"config_toml": "[preset.commandinfer]\n"},
        extra_env_json=json.dumps({"JOB_VALUE": "yes"}),
    )
    # The fake ELF file cannot run on the host; the container is what matters here.
    assert outcome.result.measured.exit_code != 0

    argvs = docker_argvs(env.record_path)
    assert not any("pull" in argv[:2] for argv in argvs)
    create = find_create(read_records(env.record_path), "edit")
    for flag in ("--pull=never", "--platform=linux/amd64", "--cap-drop=ALL", DIGEST_A):
        assert flag in create
    assert create[create.index("--security-opt") + 1] == "no-new-privileges:true"
    assert "--user" not in create
    assert "test-image:tag" not in create
    mounts = [create[i + 1] for i, item in enumerate(create) if item == "-v"]
    workspace = env.paths.workspaces_dir / "1-a1"
    assert mounts == [
        f"{workspace}/out:/out",
        f"{workspace}/config:/run/commandinfer/config:ro",
        f"{workspace}/bin/commandagent:/opt/commandinfer/agent/commandagent:ro",
    ]
    assert seen == {
        "/out": (0o777, 0o700),
        "/run/commandinfer/config": (0o755, 0o700),
        "/opt/commandinfer/agent/commandagent": (0o755, 0o755),
        ".commandagent": (0o755, 0),
        "config.toml": (0o644, 0),
    }
    assert stat.S_IMODE(binary.stat().st_mode) == 0o700

    text = json.dumps(argvs)
    assert "secret-" not in text and "KEV_" not in text and RAW_TOKEN not in text
    assert "JOB_VALUE=yes" in text
    for entry in read_records(env.record_path):
        assert not {"RUNPOD_API_KEY", "HF_TOKEN"} & set(entry.get("env", {}))
    (metadata,) = [u["runner_metadata_json"] for u in env.metadata if "runner_metadata_json" in u]
    assert str(workspace.resolve()) in metadata["workspaces"]
    env.assert_nothing_left()


def test_a_runnable_agent_binary_is_mounted_as_it_is(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    binary = tmp_path / "commandagent"
    binary.write_bytes(make_elf())
    binary.chmod(0o755)
    env.run(agent_bin_mode="mount", agent_bin_host_path=str(binary))
    create = find_create(read_records(env.record_path), "edit")
    assert f"{binary.resolve()}:/opt/commandinfer/agent/commandagent:ro" in create


def test_secrets_do_not_reach_the_agent_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    for name in ("RUNPOD_API_KEY", "HF_TOKEN", "KEV_ENABLED", "KEV_BASE_URL"):
        monkeypatch.setenv(name, "true")
    env.run("env", extra_env_json={"HF_TOKEN_NAME": "ok", "MY_TOKEN": "dropped"})
    names = {
        line.split("=", 1)[0]
        for line in env.artifact("agent.log").read_text(encoding="utf-8").splitlines()
    }
    assert "HF_TOKEN_NAME" in names
    assert not {"RUNPOD_API_KEY", "HF_TOKEN", "MY_TOKEN"} & names
    assert not any(name.startswith("KEV_") for name in names)


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_digest": DIGEST_B},
        {"docker_platform": "linux/arm64"},
        {"docker_image": "missing:tag"},
        {"docker_image": None},
    ],
)
def test_wrong_or_missing_images_are_refused_before_a_container(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    env = make_env(tmp_path)
    with pytest.raises(RunnerUnavailableError):
        env.run(**overrides)
    assert {argv[0] for argv in docker_argvs(env.record_path)} <= {"image"}
    env.assert_nothing_left()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"verify_cmd": "pytest"}, "verify_cmd"),
        ({"isolation_policy": "proxy_only"}, "strict"),
        ({"target_mode": "repo"}, "target_mode"),
        ({"base_sha": "HEAD"}, "base_sha"),
        ({"workdir_in_container": None}, "workdir_in_container"),
        ({"workdir_in_container": "testbed"}, "absolute"),
        ({"workdir_in_container": "/a/../out"}, "absolute"),
        ({"workdir_in_container": "/out/x"}, "/out"),
        ({"options": {"include_untracked": "no"}}, "include_untracked"),
    ],
)
def test_unsupported_jobs_are_refused_without_docker(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    env = make_env(tmp_path)
    with pytest.raises((RunnerUnavailableError, RunnerExecutionError), match=message):
        ImageRunner.check_job(env.job(**overrides))
    with pytest.raises((RunnerUnavailableError, RunnerExecutionError), match=message):
        env.run(**overrides)
    assert docker_argvs(env.record_path) == []
    assert list(env.paths.workspaces_dir.iterdir()) == []


def test_the_agent_is_not_started_when_head_is_not_the_base(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    run_git(env.folder, "commit", "-q", "--no-verify", "--allow-empty", "-m", "later")
    with pytest.raises(RunnerExecutionError, match="is not base_sha"):
        env.run("touch started")
    assert not env.agent_started()
    assert not (env.folder / "started").exists()
    env.assert_nothing_left()


def test_a_base_without_a_repository_is_refused(tmp_path: Path) -> None:
    env = make_env(tmp_path, git=False)
    with pytest.raises(RunnerExecutionError, match="HEAD lookup"):
        env.run(base_sha="a" * 40)
    assert not env.agent_started()
    env.assert_nothing_left()


def test_future_history_is_unreadable_for_the_agent(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    names = add_future(env)
    before = run_git(env.folder, "cat-file", "--batch-all-objects", "--batch-check").stdout
    assert all(name in before for name in names)

    outcome = env.run(
        "git log --all --format='%H %s'; echo; git log -g --all --format=%H; git reflog;"
        "git for-each-ref; git remote -v; git stash list; git status --short;"
        "git cat-file --batch-all-objects --batch"
    )
    log = env.artifact("agent.log").read_bytes().decode("utf-8", errors="replace")
    assert outcome.result.measured.exit_code == 0, log
    assert log.startswith(f"{env.base_sha} base\n")
    assert SENTINEL not in log
    assert not [name for name in names if name in log]
    # History before the base stays usable.
    assert "refs/tags/old-release" in log and "refs/tags/old-annotated" in log
    assert "refs/heads/main" in log
    left = [
        str(path.relative_to(env.folder))
        for path in (env.folder / ".git").rglob("*")
        if path.is_file()
        and (
            SENTINEL.encode() in path.read_bytes()
            or any(name.encode() in path.read_bytes() for name in names)
        )
    ]
    assert left == []
    assert not (env.folder / ".git" / "hooks").exists()
    assert (env.folder / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert outcome.patch_path is None and outcome.patch_bytes == 0


def test_only_an_unreachable_object_is_enough_to_clean(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    git_dir = env.folder / ".git"
    # Nothing to remove besides the object itself: no reflog, remote or extra ref.
    for path in sorted((git_dir / "logs").rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    (git_dir / "logs").rmdir()
    sha = run_git(env.folder, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", SENTINEL)
    name = sha.stdout.strip()
    env.run(f"git cat-file -t {name} && echo READABLE")
    assert "READABLE" not in env.artifact("agent.log").read_text(encoding="utf-8")


def test_a_clean_repository_is_not_repacked(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.run()
    first = len([argv for argv in docker_argvs(env.record_path) if "repack" in argv])
    env.run()
    assert first == 1
    assert len([argv for argv in docker_argvs(env.record_path) if "repack" in argv]) == 1


def test_the_agent_is_not_started_when_an_object_cannot_be_removed(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    add_future(env)
    # Git never drops the content of a pack that has a .keep file.
    (pack,) = (env.folder / ".git" / "objects" / "pack").glob("pack-*.pack")
    pack.with_suffix(".keep").touch()
    with pytest.raises(RunnerExecutionError, match="still readable"):
        env.run()
    assert not env.agent_started()
    env.assert_nothing_left()


def test_a_folder_without_git_runs_and_yields_no_patch(tmp_path: Path) -> None:
    env = make_env(tmp_path, git=False)
    outcome = env.run('pwd; echo done > result.txt; echo "$EXTRA"', extra_env_json={"EXTRA": "e1"})
    assert outcome.result.measured.exit_code == 0
    assert outcome.patch_extracted and outcome.patch_bytes == 0 and outcome.patch_path is None
    assert (env.folder / "result.txt").read_text(encoding="utf-8") == "done\n"
    assert env.artifact("agent.log").read_text(encoding="utf-8").endswith("e1\n")
    assert not any("git" in argv for argv in docker_argvs(env.record_path))
    env.assert_nothing_left()


CHANGES = r"""
printf 'changed\n' > README.md
printf 'new\n' > new.py
printf 'new\n' > '[a] b.py'
printf 'staged\n' > staged.py
git add staged.py
printf 'a\000b' > binary.dat
ln -s README.md link
printf 'edited\n' > existing.txt
: > .gitignore
mkdir -p build pkg.egg-info __pycache__ .commandagent
printf 'x\n' | tee build/out.txt pkg.egg-info/PKG-INFO __pycache__/a.pyc .commandagent/log lib.so
git -c user.name=T -c user.email=t@example.com commit -qm work README.md
"""


@pytest.mark.parametrize("include", [None, True, False])
def test_untracked_files_in_the_patch(tmp_path: Path, include: bool | None) -> None:
    env = make_env(tmp_path)
    (env.folder / "existing.txt").write_text("before the agent\n", encoding="utf-8")
    (env.folder / "ignored.log").write_text("before the agent\n", encoding="utf-8")
    (env.folder / ".git" / "info").mkdir(exist_ok=True)
    options = {} if include is None else {"include_untracked": include}
    outcome = env.run(CHANGES, options=options)
    assert outcome.patch_safety_passed is True, outcome.last_error
    headers = {
        line.removeprefix("+++ b/").strip()
        for line in env.patch(outcome).splitlines()
        if line.startswith("+++ ")
    }
    expected = {"README.md"}
    if include is not False:
        expected |= {"new.py", "[a] b.py", "staged.py"}
    assert headers == expected
    # The patch applies to a clean checkout of the base.
    clean = tmp_path / "clean"
    run_git(tmp_path, "clone", "-q", str(env.folder), str(clean))
    run_git(clean, "checkout", "-q", str(env.base_sha))
    run_git(clean, "apply", str(env.paths.state_root / str(outcome.patch_path)))
    assert (clean / "README.md").read_text(encoding="utf-8") == "changed\n"
    env.assert_nothing_left()


def test_the_config_file_is_placed_in_the_folder_and_left_out_of_the_patch(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    seen: list[str] = []
    executor = env.runner.executor
    original = executor._exec_agent  # type: ignore[union-attr]

    def exec_agent(*args: Any) -> Any:
        seen.append((env.folder / ".commandagent/config.toml").read_text(encoding="utf-8"))
        return original(*args)

    executor._exec_agent = exec_agent  # type: ignore[union-attr,method-assign]
    outcome = env.run(
        agent_harness="commandagent",
        options={"config_toml": 'model = "${COMMANDINFER_MODEL}"\n', "bin": "true"},
    )
    assert seen == ['model = "${COMMANDINFER_MODEL}"\n']
    assert outcome.result.measured.exit_code == 0
    assert outcome.patch_bytes == 0


def test_a_timed_out_attempt_keeps_its_patch_and_events(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    outcome = env.run(
        f"echo partial > README.md; echo '{EVENTS}' > /out/events.jsonl; sleep 4",
        timeout_seconds=2,
    )
    assert outcome.result.measured.deadline_exceeded is True
    assert outcome.result.measured.exit_code == 124
    assert outcome.patch_safety_passed is True
    assert "+partial" in env.patch(outcome)
    assert env.artifact("events.jsonl").read_text(encoding="utf-8") == EVENTS + "\n"
    # Every process of the agent is stopped before the patch is read.
    argvs = docker_argvs(env.record_path)
    stop = next(i for i, argv in enumerate(argvs) if argv[0] == "stop")
    diff = next(i for i, argv in enumerate(argvs) if "diff" in argv)
    assert stop < diff and argvs[stop + 1][0] == "start"
    env.assert_nothing_left()


def test_an_unsafe_patch_of_a_failed_attempt_is_not_saved(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    outcome = env.run("rm README.md; ln -s /etc/passwd README.md; exit 3")
    assert outcome.result.measured.exit_code == 3
    assert outcome.patch_safety_passed is False and outcome.patch_path is None
    assert not env.artifact("patch.diff").exists()


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "folder"])
def test_events_that_are_not_a_plain_file_are_not_saved(tmp_path: Path, kind: str) -> None:
    env = make_env(tmp_path)
    secret = tmp_path / "host-secret"
    secret.write_text("host secret\n", encoding="utf-8")
    command = {
        "symlink": f"ln -s {secret} /out/events.jsonl",
        "hardlink": f"ln {secret} /out/events.jsonl",
        "fifo": "mkfifo /out/events.jsonl",
        "folder": "mkdir /out/events.jsonl",
    }[kind]
    outcome = env.run(command)
    assert outcome.result.measured.exit_code == 0
    assert not os.path.lexists(env.artifact("events.jsonl"))
    env.assert_nothing_left()


def test_large_events_are_cut_after_a_whole_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(image_module, "MAX_EVENTS_BYTES", 10)
    env = make_env(tmp_path)
    env.run('printf \'{"a":1}\\n{"b":2}\\n\' > /out/events.jsonl')
    assert env.artifact("events.jsonl").read_text(encoding="utf-8") == '{"a":1}\n'
    assert stat.S_IMODE(env.artifact("events.jsonl").stat().st_mode) == 0o600
    assert "events.jsonl truncated" in env.artifact("agent.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("step", ["create", "start", "exec", "token", "settle", "interrupt"])
def test_failures_leave_no_container_network_or_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    fail = {step: ["edit"]} if step in ("create", "start", "exec") else None
    env = make_env(tmp_path, fail=fail)
    executor = env.runner.executor
    expected: type[BaseException] = RunnerExecutionError
    if step == "token":
        env.session.loaded = False
    elif step == "settle":
        expected = KeyboardInterrupt

        def interrupted(_state: Any) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(executor, "_settle_edit_container", interrupted)
    elif step == "interrupt":
        expected = AttemptInterruptedError
        original = executor._exec_agent  # type: ignore[union-attr]

        def exec_agent(*args: Any) -> Any:
            executor.request_stop()  # type: ignore[union-attr]
            return original(*args)

        monkeypatch.setattr(executor, "_exec_agent", exec_agent)
    with pytest.raises(expected):
        env.run()
    state = read_state(env.state_path)
    assert state["containers"] == {}
    assert state["networks"] == {}
    assert list(env.paths.workspaces_dir.iterdir()) == []


def test_no_patch_is_taken_while_the_agent_may_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    executor = env.runner.executor
    original = executor._start_container  # type: ignore[union-attr]
    calls: list[str] = []

    def start(name: str) -> Any:
        calls.append(name)
        return original(name if len(calls) == 1 else "missing")

    monkeypatch.setattr(executor, "_start_container", start)
    outcome = env.run("echo changed > README.md")
    assert outcome.patch_extracted is False
    assert "could not be stopped" in str(outcome.last_error)
    env.assert_nothing_left()


def test_drain_runs_an_image_job(
    tmp_path: Path, isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "container" / "files"
    base_sha = init_repo(folder)
    docker_link, state_path, record_path = install_fake_docker(tmp_path)
    add_rootfs(Path(docker_link).resolve(), state_path, folder, "/testbed")
    monkeypatch.setenv("PATH", f"{Path(docker_link).parent}:{os.environ['PATH']}")
    write_destinations(isolate_commandinfer_config_dir)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    configure_recording_session(monkeypatch, tmp_path)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="image",
            docker_image="test-image:tag",
            docker_platform="linux/amd64",
            workdir_in_container="/testbed",
            base_sha=base_sha,
            data_policy="local_only",
            prompt="fix the bug",
            agent_harness="generic",
            harness_options_json={"command": ["sh", "-c", "echo changed > README.md"]},
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=RecordingProvider,
            endpoint_url=DEST_URL,
            proxy_image="test-image:tag",
        )
        job = store.get_job(job_id)
        assert outcome.exit_code == 0, job.last_error
        assert job.status == "review_ready"
        assert job.image_digest == DIGEST_A
        attempt = store.get_attempt(job_id, 1)
        assert "+changed" in (paths.state_root / attempt.patch_path).read_text(encoding="utf-8")
    assert RecordingDrainSession.created
    assert find_create(read_records(record_path), "edit")
    state = read_state(state_path)
    assert state["containers"] == {} and state["networks"] == {}
