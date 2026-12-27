"""Tests for ImageRunner with a fake Docker and temporary Git repositories (Issue #109)."""

from __future__ import annotations

import json
import os
import shutil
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


def commit_files(folder: Path, files: dict[str, bytes]) -> str:
    """Commit files byte for byte, then check them out as their attributes demand."""
    for relative, content in files.items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(content)
        name = run_git(folder, "hash-object", "-w", "--no-filters", relative).stdout.strip()
        run_git(folder, "update-index", "--add", "--cacheinfo", f"100644,{name},{relative}")
    run_git(folder, "commit", "-q", "--no-verify", "-m", "files")
    for relative in files:
        (folder / relative).unlink()
    run_git(folder, "checkout", "-q", "--", ".")
    return run_git(folder, "rev-parse", "HEAD").stdout.strip()


def make_env(
    tmp_path: Path,
    *,
    git: bool = True,
    fail: dict[str, Any] | None = None,
    files: dict[str, bytes] | None = None,
) -> Env:
    folder = tmp_path / "container" / "files"
    base_sha = init_repo(folder) if git else None
    if files:
        base_sha = commit_files(folder, files)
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
    return add_future_to(env.folder, env.base_sha)


def add_future_to(repo: Path, base: str | None) -> list[str]:
    git_dir = Path(run_git(repo, "rev-parse", "--absolute-git-dir").stdout.strip())
    names: list[str] = []

    def commit(label: str) -> str:
        (repo / "fix.py").write_text(f"{SENTINEL} {label}\n", encoding="utf-8")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-q", "--no-verify", "-m", f"{SENTINEL} {label}")
        sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()
        names.extend([sha, run_git(repo, "rev-parse", "HEAD:fix.py").stdout.strip()])
        return sha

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
    for name, value in (
        ("branch.future.description", SENTINEL),
        ("branch.fut.ure/x.merge", f"refs/heads/{SENTINEL}"),
        ("branch.main.description", "kept"),
        (f"url.https://example.invalid/{SENTINEL}/.insteadOf", "up:"),
        ("lfs.url", f"https://example.invalid/{SENTINEL}/lfs"),
        (f"lfs.https://example.invalid/{SENTINEL}/lfs.access", "basic"),
    ):
        run_git(repo, "config", name, value)
    # These lead to the base only, but their names tell what came later.
    for ref in ("refs/notes", "refs/pull/7", "refs/original/refs/heads"):
        run_git(repo, "update-ref", f"{ref}/{SENTINEL}", base)
    for name in ("BISECT_START", "BISECT_NAMES", "NOTES_MERGE_REF"):
        (git_dir / name).write_text(SENTINEL + "\n", encoding="utf-8")
    (git_dir / "NOTES_MERGE_WORKTREE").mkdir()
    (git_dir / "NOTES_MERGE_WORKTREE" / "note").write_text(SENTINEL, encoding="utf-8")
    (git_dir / "FETCH_HEAD").write_text(f"{remote_sha}\t\t{SENTINEL}\n", encoding="utf-8")
    hooks = git_dir / "hooks"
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
    paths = [str(path) for path in (env.folder / ".git").rglob("*")]
    assert not [path for path in paths if SENTINEL in path or "NOTES_MERGE" in path]
    config = (env.folder / ".git" / "config").read_text(encoding="utf-8")
    assert "future" not in config and "fut.ure" not in config
    assert "description = kept" in config and "name = Test Author" in config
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


ATTRIBUTE_FILES = {
    ".gitattributes": b"* text=auto\n*.svg binary\n*.bat text eol=crlf\n*.up filter=up\n",
    "sub/.gitattributes": b"*.dat -text\r\n*.txt text\r\n",
    "sub/a.txt": b"one\ntwo\n",
    "sub/raw.dat": b"one\r\ntwo\n",
    "run.bat": b"echo one\necho two\n",
    "old-crlf.md": b"one\r\ntwo\r\n",
    "image.svg": b"<svg>\r\n</svg>\n",
    "word.up": b"lower\n",
}
EDITS = r"""
printf 'one\nchanged\n' > sub/a.txt
printf 'echo one\r\necho changed\r\n' > run.bat
printf '<svg>binary by attribute</svg>\n' > new.svg
printf 'one\r\nchanged\r\n' > old-crlf.md
printf 'CHANGED\n' > word.up
printf 'new\n' > new.py
printf '# changed\n' >> tests/test_old.py
chmod +x README.md
"""
TOUCH = "touch MARKER; cat"
# Every way to change what Git does, and the .gitattributes files it leaves in the patch.
TAMPERING: dict[str, tuple[str, set[str]]] = {
    "config-filter": (
        f"git config filter.evil.clean '{TOUCH}'; git config filter.up.clean '{TOUCH}';"
        "echo '* filter=evil' > .git/info/attributes",
        set(),
    ),
    "config-commands": (
        f"git config core.fsmonitor '{TOUCH}'; git config diff.external '{TOUCH}';"
        f"git config diff.evil.textconv '{TOUCH}'; git config diff.evil.command '{TOUCH}';"
        "echo '* diff=evil' > .git/info/attributes",
        set(),
    ),
    "config-format": (
        "git config diff.noprefix true; git config diff.mnemonicPrefix true;"
        "git config diff.srcPrefix x/; git config diff.dstPrefix y/;"
        "git config diff.context 0; git config color.ui always; git config diff.relative true",
        set(),
    ),
    "config-files": (
        "git config core.fileMode false; git config core.autocrlf true;"
        "git config core.excludesFile .git/all; echo '*' > .git/all;"
        "git config core.attributesFile .git/attr; echo '* binary' > .git/attr",
        set(),
    ),
    "config-worktree": ("git config core.worktree /; git config core.bare true", set()),
    "config-broken": ("echo '[broken' > .git/config", set()),
    "info-attributes": ("echo '* binary' > .git/info/attributes", set()),
    "info-exclude": ("echo '*' > .git/info/exclude", set()),
    "gitignore": ("echo '*' > .gitignore", set()),
    "user-config": (
        f"git config --global filter.up.clean '{TOUCH}';"
        "git config --global diff.noprefix true; git config --global core.attributesFile $PWD/.git/a;"
        "echo '* binary' > .git/a; mkdir -p ~/.config/git; echo '*' > ~/.config/git/ignore",
        set(),
    ),
    "system-config": (
        "git config --system diff.noprefix true; git config --system core.attributesFile $PWD/.git/a;"
        "echo '* binary' > .git/a",
        set(),
    ),
    "new-attributes": (
        f"git config filter.evil.clean '{TOUCH}'; mkdir -p deep/er;"
        "echo '* filter=evil' > deep/er/.gitattributes; echo '* binary' > tests/.gitattributes",
        {"deep/er/.gitattributes", "tests/.gitattributes"},
    ),
    "linked-attributes": ("ln -s /dev/zero tests/.gitattributes", set()),
    "changed-attributes": (
        "echo '* binary' > .gitattributes; echo '* binary' >> sub/.gitattributes",
        {".gitattributes", "sub/.gitattributes"},
    ),
    "deleted-attributes": (
        "rm .gitattributes sub/.gitattributes",
        {".gitattributes", "sub/.gitattributes"},
    ),
    "attributes-folder": ("rm .gitattributes; mkdir .gitattributes", {".gitattributes"}),
}


def split_patch(patch: str) -> dict[str, str]:
    sections = ("\n" + patch).split("\ndiff --git ")
    assert sections[0] == ""
    return {part.split("\n", 1)[0].split(" b/", 1)[1]: part.rstrip("\n") for part in sections[1:]}


def attributes_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    """An image with attributes, a filter of its own, and a private user and system config."""
    home = tmp_path / "container-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    real = shutil.which("git")
    wrapper = tmp_path / "bin" / "git"
    wrapper.parent.mkdir()
    wrapper.write_text(
        f'#!/bin/sh\nGIT_CONFIG_SYSTEM="{tmp_path}/system" exec {real} "$@"\n', encoding="utf-8"
    )
    wrapper.chmod(0o755)
    (tmp_path / "system").touch()
    monkeypatch.setenv("PATH", f"{wrapper.parent}:{os.environ['PATH']}")
    env = make_env(tmp_path, files=ATTRIBUTE_FILES)
    run_git(env.folder, "config", "filter.up.clean", "tr 'A-Z' \"a-z\"")
    run_git(env.folder, "config", "filter.up.smudge", "tr a-z A-Z")
    (env.folder / "word.up").unlink()
    run_git(env.folder, "checkout", "-q", "--", "word.up")
    assert (env.folder / "word.up").read_bytes() == b"LOWER\n"
    assert (env.folder / "run.bat").read_bytes() == b"echo one\r\necho two\r\n"
    return env


@pytest.mark.parametrize("name", [None, *TAMPERING])
def test_the_agents_git_settings_do_not_shape_the_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str | None
) -> None:
    env = attributes_env(tmp_path, monkeypatch)
    reference = tmp_path / "reference"
    shutil.copytree(env.folder, reference, symlinks=True)
    subprocess.run(["sh", "-ec", EDITS], cwd=reference, check=True)
    run_git(reference, "add", "-N", "new.py")
    plain = run_git(reference, "diff", "--binary", str(env.base_sha)).stdout
    assert "echo changed\n" in plain and "+changed\n" in plain and "new mode 100755" in plain

    marker = tmp_path / "marker"
    script, attribute_files = TAMPERING[name] if name else ("true", set())
    outcome = env.run(EDITS + script.replace("MARKER", str(marker)))
    assert outcome.result.measured.exit_code == 0, env.artifact("agent.log").read_text()
    marker.unlink(missing_ok=True)  # the agent's own Git commands may run its filter
    assert outcome.patch_safety_passed is True, outcome.last_error
    patch = env.patch(outcome)
    sections = split_patch(patch)
    assert {path for path in sections if path.endswith(".gitattributes")} == attribute_files
    assert sections.pop(".gitignore", None) is None or name == "gitignore"
    for path in attribute_files:
        del sections[path]
    assert sections == split_patch(plain)
    if name is None:
        assert patch == plain
    clean = tmp_path / "clean"
    run_git(tmp_path, "clone", "-q", "--no-checkout", str(reference), str(clean))
    run_git(clean, "read-tree", str(env.base_sha))
    run_git(clean, "apply", "--cached", str(env.paths.state_root / str(outcome.patch_path)))
    if name == "changed-attributes":
        assert run_git(clean, "show", ":.gitattributes").stdout == "* binary\n"
    env.assert_nothing_left()


def test_the_agents_commands_do_not_run_while_the_patch_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = attributes_env(tmp_path, monkeypatch)
    marker = tmp_path / "marker"
    # Written without Git, so nothing runs the filter before the patch is taken.
    outcome = env.run(
        f'printf \'[filter "evil"]\\n\\tclean = "touch {marker}; cat"\\n\' >> .git/config;'
        f'printf \'[filter "up"]\\n\\tclean = "touch {marker}; cat"\\n\' >> ~/.gitconfig;'
        "echo '* filter=evil' > .gitattributes; echo '* filter=evil' > .git/info/attributes;"
        "echo changed > sub/a.txt; echo NEW > new.up"
    )
    assert outcome.result.measured.exit_code == 0
    assert set(split_patch(env.patch(outcome))) == {".gitattributes", "new.up", "sub/a.txt"}
    assert "+new\n" in env.patch(outcome)
    assert not marker.exists()


@pytest.mark.parametrize("attributes", ["", "eol=crlf", "text"])
def test_an_unchanged_folder_with_attributes_has_no_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attributes: str
) -> None:
    env = attributes_env(tmp_path, monkeypatch)
    if attributes:
        (env.folder / ".git" / "info" / "attributes").write_text(f"*.txt {attributes}\n")
        (env.folder / "sub" / "a.txt").unlink()
        run_git(env.folder, "checkout", "-q", "--", "sub/a.txt")
    crlf = b"\r\n" in (env.folder / "sub" / "a.txt").read_bytes()
    assert crlf is (attributes == "eol=crlf")
    outcome = env.run("rm -f .git/info/attributes; git config --remove-section filter.up")
    assert outcome.patch_extracted and outcome.patch_bytes == 0, outcome.last_error


def test_rule_files_that_existed_before_the_agent_stay_in_force(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    venv = env.folder / "venv"
    venv.mkdir()
    (venv / ".gitignore").write_text("*\n", encoding="utf-8")
    (env.folder / "docs:x").mkdir()
    (env.folder / "docs:x" / ".gitattributes").write_text("*.txt -diff\n", encoding="utf-8")
    outcome = env.run(
        "rm venv/.gitignore docs:x/.gitattributes; echo x > venv/a.py; echo x > docs:x/a.txt;"
        "echo x > docs:x/a.py; echo x > ':(top)b.py'"
    )
    assert set(split_patch(env.patch(outcome))) == {"docs:x/a.py", ":(top)b.py"}


@pytest.mark.parametrize("kind", ["folder", "file", "submodule", "absorbed"])
def test_other_repositories_around_the_folder_are_refused(tmp_path: Path, kind: str) -> None:
    env = make_env(tmp_path)
    if kind == "folder":
        init_repo(env.folder / "vendor" / "lib")
    elif kind == "file":
        (env.folder / "vendor").mkdir()
        (env.folder / "vendor" / ".git").write_text("gitdir: ../elsewhere\n", encoding="utf-8")
    else:
        outer = env.folder.parent
        run_git(outer, "init", "-q")
        run_git(outer, "-c", "advice.addEmbeddedRepo=false", "add", "files")
        if kind == "absorbed":
            (outer / ".gitmodules").write_text(
                '[submodule "files"]\n\tpath = files\n\turl = ./files\n', encoding="utf-8"
            )
            run_git(outer, "submodule", "absorbgitdirs", "files")
            assert (env.folder / ".git").is_file()
    message = "contains another repository" if kind in ("folder", "file") else "is a submodule"
    with pytest.raises(RunnerExecutionError, match=message):
        env.run()
    assert not env.agent_started()
    env.assert_nothing_left()


SUBMODULE = "vendor/lib"


def add_submodule(repo: Path, upstream: Path) -> tuple[str, str]:
    """Commit a submodule whose upstream went on; return the new HEAD and its commit."""
    pinned = init_repo(upstream, extra_files={".gitattributes": "*.x text\n"})
    (upstream / "fix.py").write_text(f"{SENTINEL} upstream\n", encoding="utf-8")
    run_git(upstream, "add", "-A")
    run_git(upstream, "commit", "-q", "--no-verify", "-m", f"{SENTINEL} upstream")
    allow = ("-c", "protocol.file.allow=always")
    run_git(repo, *allow, "submodule", "--quiet", "add", str(upstream), SUBMODULE)
    folder = repo / SUBMODULE
    run_git(folder, "checkout", "-q", "-B", "main", pinned)
    for name, value in (("user.name", "Test Author"), ("user.email", "test@example.com")):
        run_git(folder, "config", name, value)
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "--no-verify", "-m", "submodule")
    assert (folder / ".git").read_text() == f"gitdir: ../../.git/modules/{SUBMODULE}\n"
    return run_git(repo, "rev-parse", "HEAD").stdout.strip(), pinned


@pytest.fixture(scope="module")
def submodule_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, str]:
    root = tmp_path_factory.mktemp("submodule")
    init_repo(root / "repo")
    return root / "repo", *add_submodule(root / "repo", root / "upstream")


@pytest.fixture
def submodule_env(
    tmp_path: Path, submodule_template: tuple[Path, str, str]
) -> tuple[Env, Path, Path, str]:
    """Return the environment, the submodule, its Git folder and its commit."""
    template, base_sha, pinned = submodule_template
    env = make_env(tmp_path)
    shutil.rmtree(env.folder)
    shutil.copytree(template, env.folder)
    env.base_sha = base_sha
    return env, env.folder / SUBMODULE, env.folder / ".git" / "modules" / SUBMODULE, pinned


def files_with(folder: Path, names: list[str]) -> list[str]:
    wanted = [SENTINEL.encode(), *(name.encode() for name in names)]
    return [
        str(path.relative_to(folder))
        for path in folder.rglob("*")
        if SENTINEL in path.name
        or (path.is_file() and any(item in path.read_bytes() for item in wanted))
    ]


def test_future_history_of_a_submodule_is_unreadable_for_the_agent(
    submodule_env: tuple[Env, Path, Path, str],
) -> None:
    env, folder, store, pinned = submodule_env
    run_git(folder, "remote", "rename", "origin", "upstream")
    names = [run_git(folder, "rev-parse", "upstream/main").stdout.strip()]
    names += add_future_to(folder, pinned)
    before = run_git(folder, "cat-file", "--batch-all-objects", "--batch-check").stdout
    assert all(name in before for name in names)
    # Git folders that no submodule in the working folder uses, next to, above and inside.
    modules = env.folder / ".git" / "modules"
    for unused in (modules / "old", store.parent / "other", store / "modules" / "inner"):
        shutil.copytree(store, unused, ignore=shutil.ignore_patterns("modules"))
    (modules / "vendor" / "notes").write_text(SENTINEL, encoding="utf-8")

    outcome = env.run(
        f"git log --all -g --format=%H; cd {SUBMODULE}; git log --all --format='%H %s'; echo;"
        "git log -g --all --format=%H; git for-each-ref; git remote -v; git stash list;"
        'echo "status[$(git status --short; git -C ../.. status --short)]";'
        "git cat-file --batch-all-objects --batch; git symbolic-ref -q HEAD"
    )
    log = env.artifact("agent.log").read_bytes().decode("utf-8", errors="replace")
    assert outcome.result.measured.exit_code == 1, log  # HEAD is detached
    assert log.startswith(f"{pinned} base\n") and "refs/heads/main" in log
    assert SENTINEL not in log
    assert not [name for name in names if name in log]
    assert files_with(env.folder / ".git", names) == []
    # Git's own view: the raw files are compressed.
    objects = run_git(folder, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)")
    reachable = run_git(folder, "rev-list", "--objects", "--no-object-names", pinned, "--tags")
    assert set(objects.stdout.split()) == set(reachable.stdout.split())
    assert [path.name for path in modules.iterdir()] == ["vendor"]
    assert [path.name for path in store.parent.iterdir()] == ["lib"]
    assert not (store / "modules").exists() and not (store / "logs").exists()
    # The working files are as before, and so is the superproject.
    assert "status[]\n" in log
    assert (folder / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert outcome.patch_extracted and outcome.patch_bytes == 0
    env.assert_nothing_left()


def test_the_git_folder_of_an_absent_submodule_is_removed(
    submodule_env: tuple[Env, Path, Path, str],
) -> None:
    env, folder, _store, _pinned = submodule_env
    run_git(env.folder, "submodule", "--quiet", "deinit", "--force", SUBMODULE)
    assert folder.is_dir() and not any(folder.iterdir())
    outcome = env.run("echo changed > README.md")
    assert outcome.result.measured.exit_code == 0
    assert not (env.folder / ".git" / "modules").exists()
    assert set(split_patch(env.patch(outcome))) == {"README.md"}


@pytest.mark.parametrize("step", ["_has_foreign_objects", "_present"])
def test_the_agent_is_not_started_when_a_submodule_is_not_clean(
    submodule_env: tuple[Env, Path, Path, str], monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    env, _folder, _store, _pinned = submodule_env
    original = getattr(env.runner.executor, step)

    def check(state: Any, where: Any, *args: Any) -> bool:
        first = where if isinstance(where, str) else where[0]
        return SUBMODULE in first or original(state, where, *args)

    monkeypatch.setattr(env.runner.executor, step, check)
    with pytest.raises(RunnerExecutionError, match="the agent was not started"):
        env.run()
    assert not env.agent_started()
    env.assert_nothing_left()


def run_here(argv: Any, label: str) -> bytes:
    result = subprocess.run(argv, capture_output=True, check=False)
    if result.returncode:
        raise RunnerExecutionError(f"{label}: {result.stderr.decode()}")
    return result.stdout


def _later_head(repo: Path, folder: Path, store: Path) -> None:
    run_git(folder, "checkout", "-q", "origin/main")


def _not_recorded(repo: Path, folder: Path, store: Path) -> None:
    folder.rename(repo / "vendor" / "moved")


def _own_git_folder(repo: Path, folder: Path, store: Path) -> None:
    run_git(folder, "config", "--unset", "core.worktree")
    (folder / ".git").unlink()
    shutil.move(store, folder / ".git")


def _git_folder_elsewhere(repo: Path, folder: Path, store: Path) -> None:
    run_git(folder, "config", "core.worktree", str(folder))
    shutil.move(store, repo.parent / "elsewhere")
    (folder / ".git").write_text(f"gitdir: {repo.parent}/elsewhere\n")


def _linked_store(repo: Path, folder: Path, store: Path) -> None:
    shutil.move(store, repo.parent / "elsewhere")
    store.symlink_to(repo.parent / "elsewhere")


def _linked_way_to_the_store(repo: Path, folder: Path, store: Path) -> None:
    (repo / "way").symlink_to(".git/modules/vendor")
    (folder / ".git").write_text("gitdir: ../../way/lib\n")


def _linked_git_file(repo: Path, folder: Path, store: Path) -> None:
    (folder / ".git").rename(folder / "git-file")
    (folder / ".git").symlink_to("git-file")


def _linked_objects(repo: Path, folder: Path, store: Path) -> None:
    shutil.move(store / "objects", repo.parent / "elsewhere")
    (store / "objects").symlink_to(repo.parent / "elsewhere")


def _broken_git_file(repo: Path, folder: Path, store: Path) -> None:
    (folder / ".git").write_text("gitdir: ../missing\n")


def _other_worktree(repo: Path, folder: Path, store: Path) -> None:
    run_git(folder, "config", "core.worktree", str(repo / "tests"))


def _inside_another(repo: Path, folder: Path, store: Path) -> None:
    init_repo(folder / "deeper")


def _kept_pack(repo: Path, folder: Path, store: Path) -> None:
    run_git(folder, "repack", "-a", "-d", "-q")
    (pack,) = (store / "objects" / "pack").glob("*.pack")
    pack.with_suffix(".keep").touch()


def _git_file(name: str) -> Any:
    def add(repo: Path, folder: Path, store: Path) -> None:
        (store / name).parent.mkdir(exist_ok=True)
        (store / name).touch()

    return add


def _shared_store(repo: Path, folder: Path, store: Path) -> None:
    """A second recorded submodule that uses the first one's Git folder."""
    second = repo / "vendor" / "second"
    shutil.copytree(folder, second)
    (second / ".git").write_text("gitdir: ../../.git/modules/vendor/lib\n")
    commit = run_git(folder, "rev-parse", "HEAD").stdout.strip()
    run_git(repo, "update-index", "--add", "--cacheinfo", f"160000,{commit},vendor/second")
    run_git(repo, "commit", "-q", "--no-verify", "-m", "second")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_later_head, "HEAD is not the commit"),
        (_not_recorded, "does not record"),
        (_own_git_folder, "not a plain file"),
        (_git_folder_elsewhere, "not below .git/modules"),
        (_linked_store, "not below .git/modules"),
        (_linked_way_to_the_store, "behind a symbolic link"),
        (_linked_git_file, "not a plain file"),
        (_linked_objects, "symbolic links"),
        (_broken_git_file, "Git folder is missing"),
        (_other_worktree, "another working folder"),
        (_inside_another, "inside another one"),
        (_kept_pack, "packs that are kept"),
        (_git_file("commondir"), "commondir"),
        (_git_file("shallow"), "shallow"),
        (_git_file("objects/info/alternates"), "info/alternates"),
        (_git_file("objects/info/http-alternates"), "http-alternates"),
        # One of the two has the wrong working folder, whatever core.worktree says.
        (_shared_store, "another working folder"),
    ],
)
def test_a_repository_that_is_no_plain_submodule_is_refused(
    tmp_path: Path, submodule_template: tuple[Path, str, str], change: Any, reason: str
) -> None:
    template, base_sha, _pinned = submodule_template
    repo = tmp_path.resolve() / "repo"
    shutil.copytree(template, repo, symlinks=True)
    inspect = image_module.ImageAttemptExecutor.inspect_repositories
    _git_dir, (submodule,) = inspect(run_here, str(repo), base_sha)
    assert (submodule.path, submodule.name) == (SUBMODULE, SUBMODULE)
    change(repo, repo / SUBMODULE, repo / ".git" / "modules" / SUBMODULE)
    if change is _shared_store:
        base_sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    with pytest.raises(RunnerExecutionError, match="contains another repository") as refused:
        inspect(run_here, str(repo), base_sha)
    assert reason in str(refused.value)


def test_changes_in_a_submodule_do_not_reach_the_patch(
    submodule_env: tuple[Env, Path, Path, str],
) -> None:
    env, folder, _store, _pinned = submodule_env
    outcome = env.run(
        "echo changed > README.md; echo new > new.py; "
        f"cd {SUBMODULE}; echo changed > README.md; echo new > new.py; rm tests/test_old.py;"
        "echo '* binary' > .gitattributes; git add -A"
    )
    assert outcome.result.measured.exit_code == 0
    assert outcome.patch_safety_passed is True, outcome.last_error
    sections = split_patch(env.patch(outcome))
    assert set(sections) == {"README.md", "new.py"}
    plain = run_git(env.folder, "diff", "--ignore-submodules=all", "README.md").stdout
    assert sections["README.md"] == split_patch(plain)["README.md"]


def test_new_files_that_are_not_text_are_left_out(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    outcome = env.run(
        "echo text > good.py; ln -s good.py link; ln -s /dev/zero endless; mkfifo pipe;"
        "python3 -c \"import socket; socket.socket(socket.AF_UNIX).bind('sock')\";"
        # Git itself looks for a NUL byte in the first 8000 bytes only.
        "{ yes | head -c 9000; printf 'a\\000b\\n'; } > late-nul.txt; echo dash > ./-"
    )
    assert outcome.result.measured.exit_code == 0
    assert set(split_patch(env.patch(outcome))) == {"good.py", "-"}


COMMIT = "git -C {} -c user.name=T -c user.email=t@example.com commit -q --allow-empty -m x"


@pytest.mark.parametrize("include", [True, False])
@pytest.mark.parametrize(
    ("script", "deleted", "added"),
    [
        ("rm a; mkdir a; echo x > a/new.py", {"a"}, {"a/new.py"}),
        ("rm a; mkdir a; printf 'x\\000' > a/bin", {"a"}, set()),
        ("rm -r d; echo x > d", {"d/one", "d/two"}, {"d"}),
        ("rm -r d; ln -s a d", {"d/one", "d/two"}, set()),
        ("rm a; mkfifo a", {"a"}, set()),
        ("rm a; mkdir a; echo '*.x text' > a/.gitattributes", {"a"}, {"a/.gitattributes"}),
        (
            "rm a; mkdir a; echo x > a/n.py; echo '*.x text' > a/.gitattributes",
            {"a"},
            {"a/n.py", "a/.gitattributes"},
        ),
        ("rm -r e; echo x > e", {"e/.gitattributes"}, {"e"}),
        ("rm a; git init -q a; " + COMMIT.format("a"), {"a"}, set()),
        (
            "git init -q d; " + COMMIT.format("d") + "; rm d/one; echo x > d/n.py",
            {"d/one"},
            {"d/n.py"},
        ),
    ],
)
def test_a_file_and_a_folder_can_change_places(
    tmp_path: Path, script: str, deleted: set[str], added: set[str], include: bool
) -> None:
    files = {
        "e/.gitattributes": b"*.e text\n",
        "a": b"a file\n",
        "d/one": b"1\n1\n",
        "d/two": b"2\n2\n",
    }
    env = make_env(tmp_path, files=files)
    outcome = env.run(script, options={"include_untracked": include})
    sections = split_patch(env.patch(outcome))
    assert {path for path, text in sections.items() if "\ndeleted file" in text} == deleted
    assert {path for path, text in sections.items() if "\nnew file" in text} == (
        added if include else set()
    )
    assert len(sections) == len(deleted) + (len(added) if include else 0)
    assert env.patch(outcome).count("diff --git ") == len(sections)
    clean = tmp_path / "clean"
    run_git(tmp_path, "clone", "-q", "--no-checkout", str(env.folder), str(clean))
    run_git(clean, "reset", "-q", "--hard", str(env.base_sha))
    run_git(clean, "apply", str(env.paths.state_root / str(outcome.patch_path)))


@pytest.mark.parametrize("linked", [".commandagent", ".commandagent/config.toml"])
def test_the_config_file_is_not_written_through_a_link(tmp_path: Path, linked: str) -> None:
    env = make_env(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "config.toml"
    target.write_text("untouched\n", encoding="utf-8")
    link = env.folder / linked
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(outside if linked == ".commandagent" else target)
    with pytest.raises(RunnerExecutionError, match="symbolic link"):
        env.run(
            agent_harness="commandagent", options={"config_toml": "[preset.x]\n", "bin": "true"}
        )
    assert target.read_text(encoding="utf-8") == "untouched\n"
    assert not env.agent_started()
    env.assert_nothing_left()


def assert_no_state(env: Env) -> None:
    executor: Any = env.runner.executor
    assert executor._image_attempts == {} and executor._states == {}
    assert executor._active_tokens == {} and executor._attempt_info == {}
    env.assert_nothing_left()


@pytest.mark.parametrize("git", [True, False])
@pytest.mark.parametrize("step", ["prepare", "settle", "extract"])
def test_an_interrupted_attempt_stops_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, git: bool
) -> None:
    env = make_env(tmp_path, git=git)
    executor: Any = env.runner.executor
    name = {
        "prepare": "_start_container",
        "settle": "_inspect_oom",
        "extract": "_settle_edit_container",
    }[step]
    original = getattr(executor, name)

    def stop_after(*args: Any) -> Any:
        result = original(*args)
        executor.request_stop()
        return result

    monkeypatch.setattr(executor, name, stop_after)
    with pytest.raises(AttemptInterruptedError):
        env.run("echo changed > README.md")
    assert env.agent_started() is (step != "prepare")
    stopped = any(argv[0] == "stop" for argv in docker_argvs(env.record_path))
    assert stopped is (step == "extract")
    # Tokens may also be revoked by the thread that request_stop() starts.
    env.session.revoked[:] = sorted(set(env.session.revoked))
    assert_no_state(env)


def test_a_failed_extraction_leaves_nothing(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    outcome = env.run("rm -rf .git")
    assert outcome.patch_extracted is False
    assert "folder check failed" in str(outcome.last_error)
    assert_no_state(env)


PLANTED = "git sh find cat chmod mv rm tr wc mkdir dirname readlink sleep".split()


def test_programs_that_the_agent_puts_on_the_path_are_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    early, conda = tmp_path / "early", tmp_path / "conda"
    early.mkdir()
    conda.mkdir()
    calls = tmp_path / "git-calls"
    real = shutil.which("git")
    # Git may live outside the system folders; its own path keeps working.
    (conda / "git").write_text(f'#!/bin/sh\necho x >> "{calls}"\nexec {real} "$@"\n')
    (conda / "git").chmod(0o755)
    env = make_env(tmp_path, files={".gitattributes": b"*.md text\n"})
    monkeypatch.setenv("PATH", f"{early}:{conda}:{os.environ['PATH']}")
    marker = tmp_path / "marker"
    outcome = env.run(
        f"cd {early}; for p in {' '.join(PLANTED)}; do "
        f"printf '#!/bin/sh\\necho \"$0\" >> {marker}\\nexit 1\\n' > new-$p; done; "
        "/bin/chmod +x new-*; for p in new-*; do /bin/mv $p ${p#new-}; done; cd - > /dev/null;"
        "echo changed > README.md; echo new > new.py; echo '*.py text' > .gitattributes;"
        f": > {calls}"
    )
    assert outcome.result.measured.exit_code == 0, env.artifact("agent.log").read_text()
    assert sorted(path.name for path in early.iterdir()) == sorted(PLANTED)
    assert set(split_patch(env.patch(outcome))) == {"README.md", "new.py", ".gitattributes"}
    assert not marker.exists(), marker.read_text(encoding="utf-8")
    assert calls.read_text(encoding="utf-8")

    argvs = docker_argvs(env.record_path)
    stop = next(i for i, argv in enumerate(argvs) if argv[0] == "stop")
    after = [argv for argv in argvs[stop:] if argv[0] == "exec"]
    for argv in after:
        assert "PATH=/usr/sbin:/usr/bin:/sbin:/bin" in argv
        container = next(i for i, item in enumerate(argv) if item.startswith("ci-edit-"))
        assert argv[container + 1] in ("/bin/sh", str(conda / "git"))
    # The restarted container runs its first command again.
    create = find_create(read_records(env.record_path), "edit")
    assert create[-1].startswith("PATH=/usr/sbin:/usr/bin:/sbin:/bin; ")
    env.assert_nothing_left()


@pytest.mark.parametrize(
    "script",
    [
        "cd ..; mv files moved; ln -s moved files",
        "cd ../..; mv container moved; ln -s moved container",
        "mv .git ../moved; ln -s ../moved .git",
        "mv .git/objects ../moved; ln -s ../../moved .git/objects",
        "rm -rf .git/objects; echo x > .git/objects",
    ],
)
def test_no_patch_is_taken_through_a_link_of_the_agent(tmp_path: Path, script: str) -> None:
    env = make_env(tmp_path)
    outcome = env.run(f"echo changed > README.md; {script}")
    assert outcome.result.measured.exit_code == 0
    assert outcome.patch_extracted is False and outcome.patch_path is None
    assert "is missing or a symbolic link" in str(outcome.last_error)
    assert_no_state(env)


def test_a_folder_below_a_link_of_the_image_is_accepted(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    (tmp_path / "link").symlink_to(env.folder.parent)
    state = read_state(env.state_path)
    state["rootfs"] = {env.workdir: str(tmp_path / "link" / env.folder.name)}
    write_state(env.state_path, state)
    outcome = env.run("echo changed > README.md")
    assert "+changed" in env.patch(outcome)


def test_attribute_files_of_a_nested_repository_are_left_out(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    outcome = env.run(
        "for d in vendor deep/lib; do git init -q $d; mkdir $d/sub; echo x > $d/a.py;"
        "echo '* text' > $d/.gitattributes; echo '* text' > $d/sub/.gitattributes; done;"
        "echo '* text' > deep/.gitattributes; echo x > deep/a.py"
    )
    assert set(split_patch(env.patch(outcome))) == {"deep/.gitattributes", "deep/a.py"}


def test_a_container_that_cannot_be_stopped_is_reported_without_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path, git=False)
    executor: Any = env.runner.executor
    original = executor._start_container
    calls: list[str] = []

    def start(name: str) -> Any:
        calls.append(name)
        return original(name if len(calls) == 1 else "missing")

    monkeypatch.setattr(executor, "_start_container", start)
    outcome = env.run()
    assert outcome.patch_extracted is False
    assert "could not be stopped" in str(outcome.last_error)
    assert_no_state(env)
