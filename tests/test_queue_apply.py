"""Tests for patch inspection and safe apply (Issue #50)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.jobqueue import apply as apply_module
from commandinfer.jobqueue.apply import (
    MAX_PATCH_BYTES,
    ApplyAfterWriteError,
    ApplyDeniedError,
    ApplyError,
    ApplyPreconditionError,
    PatchInspectionError,
    apply_job,
    apply_prepared_patch,
    git_environment,
    inspect_patch_bytes,
    read_artifact_bytes,
)
from commandinfer.jobqueue.lock import QueueLock, QueueLockError, resolve_queue_paths
from commandinfer.jobqueue.store import (
    ConflictError,
    InvalidTransitionError,
    QueueStoreError,
    SqliteQueueStore,
)

NOW = "2026-01-01T00:00:00Z"
SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64
PATCH_SHA = "c" * 64
PATCH_BYTES = 12


def ts(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def run_git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    if check and completed.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {completed.stderr}")
    return completed


def init_repo(path: Path, *, configure_author: bool = True) -> str:
    path.mkdir(parents=True)
    run_git(path, "init", "-q", "-b", "main")
    if configure_author:
        run_git(path, "config", "user.name", "Test Author")
        run_git(path, "config", "user.email", "test@example.com")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    run_git(path, "add", "README.md")
    run_git(path, "commit", "-q", "--no-verify", "-m", "base")
    return run_git(path, "rev-parse", "HEAD").stdout.strip()


def modify_readme_patch(new_line: str = "hello world") -> bytes:
    return (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        f"+{new_line}\n"
    ).encode("utf-8")


def new_file_patch(path: str = "new.txt", lines: tuple[str, ...] = ("line1", "line2")) -> bytes:
    body = "".join(f"+{line}\n" for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n"
        f"{body}"
    ).encode("utf-8")


def rename_patch(old: str, new: str) -> bytes:
    return (
        f"diff --git a/{old} b/{new}\nsimilarity index 100%\nrename from {old}\nrename to {new}\n"
    ).encode("utf-8")


def write_registry(config_dir: Path) -> Path:
    payload = {
        "version": 1,
        "destinations": {
            "local-inference": {
                "url": "http://127.0.0.1:8000",
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    path = config_dir / "destinations.yaml"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def result_doc(**trusted_overrides: Any) -> dict[str, Any]:
    trusted: dict[str, Any] = {
        "exit_code": 0,
        "patch_extracted": True,
        "patch_bytes": PATCH_BYTES,
        "patch_sha256": PATCH_SHA,
        "verify_executed": True,
        "verify_passed": True,
        "verify_exit_code": 0,
        "verify_start_failed": False,
        "security_passed": True,
        "security_violations": [],
        "inference_requests": 1,
        "agent_executed_after_last_edit": True,
        "interrupted": False,
        "deadline_exceeded": False,
        "config_error": False,
        "oom": False,
    }
    trusted.update(trusted_overrides)
    return {
        "schema_version": "1.0",
        "stop_reason": "completed",
        "stop_class": "completed",
        "summary": "ok",
        "notes": [],
        "trusted": trusted,
    }


@dataclass
class ApplyEnv:
    tmp_path: Path
    repo: Path
    base_sha: str
    store: SqliteQueueStore
    paths: Any
    lock: QueueLock
    drain_id: int
    counter: int = field(default=0)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "git-home"
    home.mkdir(exist_ok=True)
    xdg = tmp_path / "git-xdg"
    xdg.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv("KEV_ENABLED", raising=False)


@pytest.fixture
def env(tmp_path: Path, isolate_commandinfer_config_dir: Path) -> ApplyEnv:
    write_registry(isolate_commandinfer_config_dir)
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "queue.db"
    store = SqliteQueueStore(db_path)
    paths = resolve_queue_paths(db_path)
    lock = QueueLock(paths)
    lock.acquire()
    drain_id = store.record_drain_run(status="running", resource_status="none", started_at=NOW)
    environment = ApplyEnv(
        tmp_path=tmp_path,
        repo=repo,
        base_sha=base_sha,
        store=store,
        paths=paths,
        lock=lock,
        drain_id=drain_id,
    )
    try:
        yield environment
    finally:
        lock.release()
        store.close()


def prepare_job(
    env: ApplyEnv,
    patch_data: bytes,
    target_status: str = "verified_ready",
    *,
    result_overrides: dict[str, Any] | None = None,
    job_overrides: dict[str, Any] | None = None,
) -> SimpleNamespace:
    env.counter += 1
    patch_ref = f"drains/patch-{env.counter}.diff"
    patch_path = env.paths.state_root / patch_ref
    patch_path.write_bytes(patch_data)
    patch_sha = hashlib.sha256(patch_data).hexdigest()
    measured: dict[str, Any] = {
        "patch_bytes": len(patch_data),
        "patch_sha256": patch_sha,
    }
    if target_status != "verified_ready":
        measured.update(
            {
                "verify_executed": False,
                "verify_passed": None,
                "verify_exit_code": None,
            }
        )
    if result_overrides:
        measured.update(result_overrides)
    job_fields: dict[str, Any] = {
        "target_mode": "repo",
        "repo_path": str(env.repo),
        "prompt": "fix the bug",
        "agent_harness": "cmd",
        "base_sha": env.base_sha,
        "image_digest": DIGEST,
        "verify_cmd": "pytest -q",
        "created_at": NOW,
        "updated_at": NOW,
    }
    if job_overrides:
        job_fields.update(job_overrides)
    job_id = env.store.create_job(**job_fields)
    attempt = env.store.claim_next_job(drain_id=env.drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    env.store.complete_attempt(
        job_id,
        1,
        target_status=target_status,
        result=result_doc(**measured),
        patch_path=patch_ref,
        now=ts(2),
    )
    job = env.store.get_job(job_id)
    return SimpleNamespace(
        job_id=job_id,
        attempt_no=1,
        patch_ref=patch_ref,
        patch_path=patch_path,
        patch_sha=job.patch_sha256,
        patch_bytes=job.patch_bytes,
        data=patch_data,
    )


def test_inspect_patch_bytes_valid_patches_and_quoted_rename() -> None:
    patch = new_file_patch("new.txt", ("one", "two"))
    inspected = inspect_patch_bytes(patch)
    assert inspected.data == patch
    assert inspected.sha256 == hashlib.sha256(patch).hexdigest()
    assert inspected.size == len(patch)
    assert set(inspected.paths) == {"new.txt"}

    renamed = rename_patch("old name.txt", "new name.txt")
    inspected_rename = inspect_patch_bytes(renamed)
    assert set(inspected_rename.paths) == {"old name.txt", "new name.txt"}

    quoted = (
        'diff --git "a/quote\\"d.txt" "b/quote\\"d.txt"\n'
        "new file mode 100644\n"
        "--- /dev/null\n"
        '+++ "b/quote\\"d.txt"\n'
        "@@ -0,0 +1 @@\n"
        "+quoted\n"
    ).encode("utf-8")
    inspected_quoted = inspect_patch_bytes(quoted)
    assert 'quote"d.txt' in inspected_quoted.paths

    octal = (
        'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
        "new file mode 100644\n"
        '--- "a/caf\\303\\251.txt"\n'
        '+++ "b/caf\\303\\251.txt"\n'
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    ).encode("utf-8")
    inspected_octal = inspect_patch_bytes(octal)
    assert "café.txt" in inspected_octal.paths


def test_inspect_patch_bytes_rejects_unsafe_content() -> None:
    prefix = b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
    bad_patches = [
        b"",
        b"  \n\t\n",
        b"diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n",
        b"GIT binary patch\nliteral 0\n",
        prefix + b"GIT binary patch\n",
        b"Binary files a/x and b/x differ\n",
        b"diff --cc x\nindex a,b..c\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\x00b\n+c\n",
        b"diff --git a/../evil b/../evil\n--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n",
        b"diff --git a/x/../../evil b/x/../../evil\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
        b"diff --git a/.git/config b/.git/config\n--- a/.git/config\n+++ b/.git/config\n@@ -1 +1 @@\n-a\n+b\n",
        b"diff --git a/.GIT/hooks/pre-commit b/.GIT/hooks/pre-commit\n--- a/.GIT/hooks/pre-commit\n+++ b/.GIT/hooks/pre-commit\n@@ -1 +1 @@\n-a\n+b\n",
        b"diff --git a/.GiT/config b/.GiT/config\n--- a/.GiT/config\n+++ b/.GiT/config\n@@ -1 +1 @@\n-a\n+b\n",
        b"diff --git a/x b/x\n--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n",
        b'diff --git "a/\\056git/config" "b/\\056git/config"\n--- "a/\\056git/config"\n+++ "b/\\056git/config"\n@@ -1 +1 @@\n-a\n+b\n',
        b'diff --git "a/../evil" "b/../evil"\n--- "a/../evil"\n+++ "b/../evil"\n@@ -1 +1 @@\n-a\n+b\n',
        b"diff --git a/x b/x\nnew file mode 120000\n--- /dev/null\n+++ b/x\n@@ -0,0 +1 @@\n+target\n",
        b"diff --git a/x b/x\nold mode 100644\nnew mode 120000\n",
        b"diff --git a/x b/x\nnew file mode 160000\n",
        b"diff --git a/x b/x\nindex 1111111..2222222 120000\n",
        b"diff --git a/old b/new\nsimilarity index 100%\nrename from ../old\nrename to new\n",
        b"diff --git a/old b/new\nsimilarity index 100%\nrename from old\nrename to .GIT/config\n",
        b"diff --git a/old b/new\nsimilarity index 100%\ncopy from old\ncopy to ../new\n",
        b"diff --git a/back\\slash b/back\\slash\n--- a/back\\slash\n+++ b/back\\slash\n@@ -1 +1 @@\n-a\n+b\n",
    ]
    for patch in bad_patches:
        with pytest.raises(PatchInspectionError):
            inspect_patch_bytes(patch)


def test_read_artifact_bytes_rejects_links_and_limits(tmp_path: Path) -> None:
    root = tmp_path / "root"
    drains = root / "drains"
    drains.mkdir(parents=True)
    patch = new_file_patch("file.txt", ("data",))
    path = drains / "patch.diff"
    path.write_bytes(patch)

    artifact = read_artifact_bytes(root, "drains/patch.diff")
    assert artifact.data == patch
    assert artifact.sha256 == hashlib.sha256(patch).hexdigest()
    assert artifact.size == len(patch)
    exact = read_artifact_bytes(root, "drains/patch.diff", max_bytes=len(patch))
    assert exact.sha256 == artifact.sha256
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root, "drains/patch.diff", max_bytes=len(patch) - 1)

    for bad_ref in (
        str(path),
        "../patch.diff",
        "drains/../drains/patch.diff",
        "drains//patch.diff",
        "drains/./patch.diff",
        "drains/",
        "",
        "drains",
        "drains\\patch.diff",
    ):
        with pytest.raises(PatchInspectionError):
            read_artifact_bytes(root, bad_ref)

    link = drains / "link.diff"
    link.symlink_to(path)
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root, "drains/link.diff")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.diff").write_bytes(patch)
    root2 = tmp_path / "root2"
    root2.mkdir()
    (root2 / "drains").symlink_to(outside)
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root2, "drains/x.diff")

    root_link = tmp_path / "root_link"
    root_link.symlink_to(root)
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root_link, "drains/patch.diff")

    fifo = drains / "fifo.diff"
    os.mkfifo(fifo)
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root, "drains/fifo.diff")

    directory = drains / "dir.diff"
    directory.mkdir()
    with pytest.raises(PatchInspectionError):
        read_artifact_bytes(root, "drains/dir.diff")

    artifact_before = read_artifact_bytes(root, "drains/patch.diff")
    path.write_bytes(new_file_patch("swapped.txt", ("other",)))
    assert artifact_before.data == patch
    assert read_artifact_bytes(root, "drains/patch.diff").data != patch


def test_apply_prepared_patch_uses_same_inspected_bytes_after_swap(
    env: ApplyEnv,
) -> None:
    patch = new_file_patch("first.txt", ("one",))
    ref = "drains/swap.diff"
    patch_path = env.paths.state_root / ref
    patch_path.write_bytes(patch)
    artifact = read_artifact_bytes(env.paths.state_root, ref)
    inspected = inspect_patch_bytes(artifact.data)
    patch_path.write_bytes(new_file_patch("second.txt", ("two",)))
    target = apply_prepared_patch(
        inspected,
        repo_path=env.repo,
        base_sha=env.base_sha,
        in_place=True,
    )
    assert target.target_mode == "in_place"
    assert (env.repo / "first.txt").read_text(encoding="utf-8") == "one\n"
    assert not (env.repo / "second.txt").exists()
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha


def test_apply_verified_ready_create_branch_keeps_origin_clean(env: ApplyEnv) -> None:
    hook_marker = env.tmp_path / "hook-ran.marker"
    hooks_dir = Path(run_git(env.repo, "rev-parse", "--git-path", "hooks").stdout.strip())
    if not hooks_dir.is_absolute():
        hooks_dir = env.repo / hooks_dir
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook = hooks_dir / "pre-commit"
    hook.write_text(f"#!/bin/sh\necho ran > {hook_marker}\n", encoding="utf-8")
    os.chmod(hook, 0o755)

    prepared = prepare_job(env, new_file_patch("new.txt", ("added",)), "verified_ready")
    result = apply_job(
        env.store,
        env.lock,
        prepared.job_id,
        create_branch="feature/apply-job",
        now=ts(3),
    )
    assert result.target_mode == "branch"
    assert result.target == "branch:feature/apply-job"
    assert result.applied_commit is not None
    assert result.job.status == "applied"
    assert result.job.applied_at == ts(3)
    assert result.job.applied_commit == result.applied_commit

    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert run_git(env.repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "main"
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""
    assert not (env.repo / "new.txt").exists()
    assert not hook_marker.exists()
    commit = run_git(env.repo, "rev-parse", "feature/apply-job").stdout.strip()
    assert commit == result.applied_commit
    assert run_git(env.repo, "rev-parse", "feature/apply-job^").stdout.strip() == env.base_sha
    assert run_git(env.repo, "show", "feature/apply-job:new.txt").stdout == "added\n"
    assert run_git(env.repo, "log", "-1", "--format=%an", "feature/apply-job").stdout.strip() == (
        "Test Author"
    )
    worktree_list = run_git(env.repo, "worktree", "list", "--porcelain").stdout
    assert str(env.paths.workspaces_dir) not in worktree_list
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert env.store.get_job(prepared.job_id).status == "applied"


def test_apply_verified_ready_worktree_does_not_commit(env: ApplyEnv) -> None:
    prepared = prepare_job(env, new_file_patch("new.txt", ("added",)), "verified_ready")
    target = env.tmp_path / "worktree-out"
    result = apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    assert result.target_mode == "worktree"
    assert result.target == str(target)
    assert result.applied_commit is None
    assert result.job.status == "applied"
    assert result.job.applied_commit is None
    assert (target / "new.txt").read_text(encoding="utf-8") == "added\n"
    assert run_git(target, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    target_status = run_git(target, "status", "--porcelain", "--untracked-files=all").stdout
    assert target_status == "?? new.txt\n"
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""
    assert not (env.repo / "new.txt").exists()


def test_apply_in_place_requires_explicit_clean_base_head(env: ApplyEnv) -> None:
    prepared = prepare_job(env, modify_readme_patch(), "verified_ready")
    with pytest.raises(ApplyPreconditionError):
        apply_job(env.store, env.lock, prepared.job_id, now=ts(3))
    with pytest.raises(ApplyPreconditionError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            in_place=True,
            worktree=env.tmp_path / "both",
            now=ts(3),
        )
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"

    (env.repo / "untracked.txt").write_text("dirty", encoding="utf-8")
    with pytest.raises(ApplyPreconditionError):
        apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"
    (env.repo / "untracked.txt").unlink()

    run_git(env.repo, "commit", "-q", "--allow-empty", "--no-verify", "-m", "advance")
    with pytest.raises(ApplyPreconditionError):
        apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    run_git(env.repo, "reset", "--hard", env.base_sha)

    result = apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert result.target_mode == "in_place"
    assert result.applied_commit is None
    assert result.job.status == "applied"
    assert result.job.applied_commit is None
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello world\n"
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == (
        " M README.md\n"
    )


def test_apply_review_ready_requires_accept_unverified(env: ApplyEnv) -> None:
    prepared = prepare_job(env, modify_readme_patch(), "review_ready")
    with pytest.raises(ApplyDeniedError):
        apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "review_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"
    result = apply_job(
        env.store,
        env.lock,
        prepared.job_id,
        accept_unverified=True,
        in_place=True,
        now=ts(3),
    )
    assert result.job.status == "applied"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello world\n"


def test_apply_failed_requires_force(env: ApplyEnv) -> None:
    prepared = prepare_job(env, new_file_patch("forced.txt", ("forced",)), "failed")
    target = env.tmp_path / "forced-worktree"
    with pytest.raises(ApplyDeniedError):
        apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "failed"
    assert not target.exists()
    result = apply_job(
        env.store,
        env.lock,
        prepared.job_id,
        force=True,
        worktree=target,
        now=ts(3),
    )
    assert result.job.status == "applied"
    assert (target / "forced.txt").read_text(encoding="utf-8") == "forced\n"


def test_apply_rejects_modified_missing_empty_and_symlink_patches(env: ApplyEnv) -> None:
    prepared = prepare_job(env, modify_readme_patch(), "verified_ready")
    prepared.patch_path.write_bytes(new_file_patch("evil.txt", ("bad",)))
    with pytest.raises(ApplyDeniedError):
        apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert not (env.repo / "evil.txt").exists()

    unrecorded = prepare_job(
        env,
        new_file_patch("unrecorded.txt", ("x",)),
        "review_ready",
        result_overrides={"patch_sha256": None, "patch_bytes": 10},
    )
    with pytest.raises(ApplyDeniedError):
        apply_job(
            env.store,
            env.lock,
            unrecorded.job_id,
            accept_unverified=True,
            in_place=True,
            now=ts(3),
        )
    assert env.store.get_job(unrecorded.job_id).status == "review_ready"
    assert not (env.repo / "unrecorded.txt").exists()

    empty = prepare_job(
        env,
        b"",
        "review_ready",
        result_overrides={"patch_sha256": None, "patch_bytes": 0},
    )
    with pytest.raises(ApplyDeniedError):
        apply_job(
            env.store,
            env.lock,
            empty.job_id,
            accept_unverified=True,
            in_place=True,
            now=ts(3),
        )
    blank = prepare_job(
        env,
        b"\n",
        "failed",
        result_overrides={"patch_bytes": 1, "patch_sha256": hashlib.sha256(b"\n").hexdigest()},
    )
    with pytest.raises(PatchInspectionError):
        apply_job(
            env.store,
            env.lock,
            blank.job_id,
            force=True,
            in_place=True,
            now=ts(3),
        )
    assert env.store.get_job(blank.job_id).status == "failed"
    assert not (env.repo / "new.txt").exists()

    empty_failed = prepare_job(
        env,
        b"",
        "failed",
        result_overrides={"patch_sha256": None, "patch_bytes": 0},
    )
    with pytest.raises(ApplyDeniedError):
        apply_job(
            env.store,
            env.lock,
            empty_failed.job_id,
            force=True,
            in_place=True,
            now=ts(3),
        )
    assert env.store.get_job(empty_failed.job_id).status == "failed"
    assert not (env.repo / "new.txt").exists()

    tampered_attempt = prepare_job(env, modify_readme_patch(), "verified_ready")
    with env.store.write_transaction() as conn:
        conn.execute(
            "UPDATE job_attempts SET patch_sha256 = ? WHERE job_id = ? AND attempt_no = 1",
            ("0" * 64, tampered_attempt.job_id),
        )
    with pytest.raises(ApplyDeniedError):
        apply_job(
            env.store,
            env.lock,
            tampered_attempt.job_id,
            in_place=True,
            now=ts(3),
        )
    assert env.store.get_job(tampered_attempt.job_id).status == "verified_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"

    symlink_job = prepare_job(env, modify_readme_patch(), "verified_ready")
    other_patch = env.tmp_path / "other.patch"
    other_patch.write_bytes(new_file_patch("linked.txt", ("x",)))
    symlink_job.patch_path.unlink()
    symlink_job.patch_path.symlink_to(other_patch)
    with pytest.raises(PatchInspectionError):
        apply_job(env.store, env.lock, symlink_job.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(symlink_job.job_id).status == "verified_ready"
    assert not (env.repo / "linked.txt").exists()


def test_apply_rejects_malicious_patches_even_with_force(env: ApplyEnv) -> None:
    malicious = [
        (
            "verified_ready",
            {},
            b"diff --git a/../evil b/../evil\n--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n",
        ),
        (
            "review_ready",
            {"accept_unverified": True},
            b"diff --git a/.GIT/hooks/pre-commit b/.GIT/hooks/pre-commit\n"
            b"--- a/.GIT/hooks/pre-commit\n+++ b/.GIT/hooks/pre-commit\n@@ -1 +1 @@\n-a\n+b\n",
        ),
        (
            "failed",
            {"force": True},
            b"diff --git a/x b/x\nGIT binary patch\nliteral 4\n",
        ),
        (
            "failed",
            {"force": True},
            b"diff --git a/x b/x\nnew file mode 120000\n--- /dev/null\n+++ b/x\n"
            b"@@ -0,0 +1 @@\n+target\n",
        ),
    ]
    for target_status, flags, patch in malicious:
        prepared = prepare_job(env, patch, target_status)
        with pytest.raises(PatchInspectionError):
            apply_job(
                env.store,
                env.lock,
                prepared.job_id,
                in_place=True,
                now=ts(3),
                **flags,
            )
        assert env.store.get_job(prepared.job_id).status == target_status
        assert env.store.get_job(prepared.job_id).applied_at is None
        assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
        assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""


def test_apply_double_apply_is_rejected_without_touching_repo(env: ApplyEnv) -> None:
    prepared = prepare_job(env, modify_readme_patch(), "verified_ready")
    first = apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert first.job.status == "applied"
    applied_at = first.job.applied_at
    second_target = env.tmp_path / "second-worktree"
    with pytest.raises(ApplyDeniedError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            worktree=second_target,
            now=ts(4),
        )
    assert not second_target.exists()
    job = env.store.get_job(prepared.job_id)
    assert job.status == "applied"
    assert job.applied_at == applied_at
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello world\n"


def test_apply_and_retry_are_exclusive_on_the_same_job(env: ApplyEnv) -> None:
    prepared = prepare_job(env, new_file_patch("race.txt", ("race",)), "failed")
    barrier = threading.Barrier(2)
    apply_outcome: dict[str, Any] = {}
    retry_outcome: dict[str, Any] = {}

    def apply_worker() -> None:
        barrier.wait(timeout=10)
        try:
            apply_outcome["result"] = apply_job(
                env.store,
                env.lock,
                prepared.job_id,
                force=True,
                in_place=True,
                now=ts(3),
            )
        except BaseException as exc:
            apply_outcome["error"] = exc

    def retry_worker() -> None:
        barrier.wait(timeout=10)
        try:
            retry_outcome["result"] = env.store.retry_job(prepared.job_id, now=ts(3))
        except BaseException as exc:
            retry_outcome["error"] = exc

    apply_thread = threading.Thread(target=apply_worker)
    retry_thread = threading.Thread(target=retry_worker)
    apply_thread.start()
    retry_thread.start()
    apply_thread.join(timeout=30)
    retry_thread.join(timeout=30)
    assert not apply_thread.is_alive()
    assert not retry_thread.is_alive()

    job = env.store.get_job(prepared.job_id)
    patch_applied = (env.repo / "race.txt").exists()
    if job.status == "applied":
        assert "result" in apply_outcome and "error" not in apply_outcome
        assert "error" in retry_outcome
        assert isinstance(retry_outcome["error"], (InvalidTransitionError, ConflictError))
        assert patch_applied
        assert job.applied_at is not None
        with pytest.raises(InvalidTransitionError):
            env.store.retry_job(prepared.job_id, now=ts(4))
    else:
        assert job.status == "queued"
        assert "error" in apply_outcome
        assert isinstance(apply_outcome["error"], ApplyDeniedError)
        assert "result" in retry_outcome and "error" not in retry_outcome
        assert not patch_applied
        assert job.applied_at is None
        with pytest.raises(ApplyDeniedError):
            apply_job(
                env.store,
                env.lock,
                prepared.job_id,
                force=True,
                in_place=True,
                now=ts(4),
            )
        assert not patch_applied


def test_apply_db_update_failure_reports_reconciliation_without_retry(
    env: ApplyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = prepare_job(env, new_file_patch("db-fail.txt", ("x",)), "verified_ready")
    target = env.tmp_path / "db-fail-worktree"
    calls: list[int] = []

    def failing_mark_applied(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        raise QueueStoreError("simulated database failure")

    monkeypatch.setattr(env.store, "mark_applied", failing_mark_applied)
    with pytest.raises(ApplyAfterWriteError) as excinfo:
        apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    error = excinfo.value
    assert error.job_id == prepared.job_id
    assert error.attempt_no == 1
    assert error.patch_sha256 == prepared.patch_sha
    assert error.target == str(target)
    assert error.applied_commit is None
    assert "Do not retry automatically" in str(error)
    assert "reconcile" in str(error).lower() or "Reconcile" in str(error)
    assert error.reconcile_steps
    assert len(calls) == 1
    assert (target / "db-fail.txt").read_text(encoding="utf-8") == "x\n"
    job = env.store.get_job(prepared.job_id)
    assert job.status == "verified_ready"
    assert job.applied_at is None


def test_apply_git_check_failure_cleans_new_worktree_and_branch(env: ApplyEnv) -> None:
    bad_context = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-not the current line\n"
        "+replacement\n"
    ).encode("utf-8")
    prepared = prepare_job(env, bad_context, "verified_ready")
    with pytest.raises(ApplyError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            create_branch="feature/bad-patch",
            now=ts(3),
        )
    assert (
        run_git(
            env.repo, "show-ref", "--verify", "--quiet", "refs/heads/feature/bad-patch", check=False
        ).returncode
        != 0
    )
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""

    target = env.tmp_path / "bad-worktree"
    with pytest.raises(ApplyError):
        apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    assert not target.exists()
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""


def test_apply_requires_lock_author_config_and_valid_new_branch(
    env: ApplyEnv, tmp_path: Path
) -> None:
    prepared = prepare_job(env, new_file_patch("auth.txt", ("x",)), "verified_ready")
    unheld = QueueLock(env.paths)
    with pytest.raises(QueueLockError) as excinfo:
        apply_job(env.store, unheld, prepared.job_id, in_place=True, now=ts(3))
    assert excinfo.value.exit_code == 3
    assert env.store.get_job(prepared.job_id).status == "verified_ready"

    run_git(env.repo, "config", "--local", "user.name", "Test Author")
    run_git(env.repo, "config", "--local", "user.email", "test@example.com")
    run_git(env.repo, "branch", "existing-branch", env.base_sha)
    with pytest.raises(ApplyPreconditionError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            create_branch="existing-branch",
            now=ts(3),
        )
    with pytest.raises(ApplyPreconditionError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            create_branch="-bad-branch",
            now=ts(3),
        )
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert list(env.paths.workspaces_dir.iterdir()) == []

    run_git(env.repo, "config", "--local", "user.name", "")
    run_git(env.repo, "config", "--local", "user.email", "")
    with pytest.raises(ApplyPreconditionError):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            create_branch="feature/no-author",
            now=ts(3),
        )
    assert (
        run_git(
            env.repo, "show-ref", "--verify", "--quiet", "refs/heads/feature/no-author", check=False
        ).returncode
        != 0
    )
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""


def test_apply_accepts_quoted_paths_and_renames(env: ApplyEnv) -> None:
    quoted = (
        'diff --git "a/quote\\"d.txt" "b/quote\\"d.txt"\n'
        "new file mode 100644\n"
        "--- /dev/null\n"
        '+++ "b/quote\\"d.txt"\n'
        "@@ -0,0 +1 @@\n"
        "+quoted\n"
    ).encode("utf-8")
    prepared = prepare_job(env, quoted, "verified_ready")
    target = env.tmp_path / "quoted-worktree"
    apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    assert (target / 'quote"d.txt').read_text(encoding="utf-8") == "quoted\n"

    renamed = prepare_job(env, rename_patch("README.md", "RENAMED.md"), "verified_ready")
    target2 = env.tmp_path / "rename-worktree"
    apply_job(env.store, env.lock, renamed.job_id, worktree=target2, now=ts(3))
    assert not (target2 / "README.md").exists()
    assert (target2 / "RENAMED.md").read_text(encoding="utf-8") == "hello\n"
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha


def test_git_environment_strips_secrets_and_git_overrides() -> None:
    cleaned = git_environment(
        {
            "PATH": "/bin",
            "RUNPOD_API_KEY": "secret",
            "HF_TOKEN": "token",
            "GIT_DIR": "/bad",
            "GIT_WORK_TREE": "/bad",
            "GIT_AUTHOR_NAME": "bad",
            "HOME": "/tmp/home",
        }
    )
    assert cleaned == {"PATH": "/bin", "HOME": "/tmp/home"}


def test_run_git_uses_shell_false_stdin_and_sanitized_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["cmd"] = cmd
        captured.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(apply_module.subprocess, "run", fake_run)
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    monkeypatch.setenv("HF_TOKEN", "token")
    monkeypatch.setenv("GIT_DIR", "/bad")
    monkeypatch.setenv("GIT_WORK_TREE", "/bad")
    result = apply_module._run_git(
        ["apply", "--check", "-"], cwd=tmp_path, input_bytes=b"diff-bytes"
    )
    assert result.returncode == 0
    assert captured["cmd"] == ["git", "apply", "--check", "-"]
    assert captured["shell"] is False
    assert captured["input"] == b"diff-bytes"
    env = captured["env"]
    assert "RUNPOD_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert "GIT_DIR" not in env
    assert "GIT_WORK_TREE" not in env
    assert env["HOME"] == os.environ["HOME"]


@pytest.mark.parametrize(
    "separator",
    ["\x0c", "\x0b", "\r", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"],
)
def test_inspect_patch_bytes_rejects_control_and_unicode_line_separators(
    separator: str,
) -> None:
    patch = (
        f"diff --git a/x b/x\n--- a/x\n+++ b/ok{separator}/../../evil.txt\n@@ -1 +1 @@\n-a\n+b\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(patch)


def test_inspect_patch_bytes_handles_hunk_body_that_looks_like_headers() -> None:
    patch = (
        "diff --git a/tricky.txt b/tricky.txt\n"
        "--- a/tricky.txt\n"
        "+++ b/tricky.txt\n"
        "@@ -1 +1 @@\n"
        "--- ../../evil\n"
        "+++ ../../evil\n"
    ).encode("utf-8")
    inspected = inspect_patch_bytes(patch)
    assert set(inspected.paths) == {"tricky.txt"}

    with_nested = (
        "diff --git a/ok.txt b/ok.txt\n"
        "--- a/ok.txt\n"
        "+++ b/ok.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "--- /etc/passwd\n"
        "+++ /etc/passwd\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(with_nested)


def test_inspect_patch_bytes_rejects_hunk_count_mismatch() -> None:
    missing_new_line = ("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n").encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(missing_new_line)
    extra_line = ("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n+extra\n").encode(
        "utf-8"
    )
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(extra_line)


def test_inspect_patch_bytes_accepts_mixed_quoted_rename_and_timestamps() -> None:
    mixed = (
        'diff --git a/README.md "b/caf\\303\\251.md"\n'
        "similarity index 100%\n"
        "rename from README.md\n"
        'rename to "caf\\303\\251.md"\n'
    ).encode("utf-8")
    inspected = inspect_patch_bytes(mixed)
    assert set(inspected.paths) == {"README.md", "café.md"}

    timestamped = (
        'diff --git "a/caf\\303\\251.md" "b/caf\\303\\251.md"\n'
        '--- "a/caf\\303\\251.md"\t2026-01-01 00:00:00 +0000\n'
        '+++ "b/caf\\303\\251.md"\t2026-01-01 00:00:00 +0000\n'
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    ).encode("utf-8")
    inspected_ts = inspect_patch_bytes(timestamped)
    assert "café.md" in inspected_ts.paths

    crlf = new_file_patch("crlf.txt", ("x",)).replace(b"\n", b"\r\n")
    assert inspect_patch_bytes(crlf).sha256 == hashlib.sha256(crlf).hexdigest()


@pytest.mark.parametrize(
    "index_line",
    [
        "index 1111111..2222222 100644 extra",
        "index 1111111..2222222 10064",
        "index 1111111..2222222 120000",
        "index 1111111..2222222 100644x",
        "index badref 100644",
        "index 1111111..2222222 extra extra",
        "index 1111111..2222222 100644 x",
    ],
)
def test_inspect_patch_bytes_rejects_unexpected_index_mode_shape(index_line: str) -> None:
    patch = (f"diff --git a/x b/x\n{index_line}\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n").encode(
        "utf-8"
    )
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(patch)


def test_inspect_patch_bytes_accepts_index_line_with_and_without_safe_mode() -> None:
    for index_line in ("index 1111111..2222222", "index 1111111..2222222 100644"):
        patch = (
            f"diff --git a/x b/x\n{index_line}\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        ).encode("utf-8")
        assert inspect_patch_bytes(patch).paths


def test_apply_verified_ready_requires_succeeded_attempt(env: ApplyEnv) -> None:
    prepared = prepare_job(env, modify_readme_patch(), "verified_ready")
    with env.store.write_transaction() as conn:
        conn.execute(
            "UPDATE job_attempts SET status = 'failed' WHERE job_id = ? AND attempt_no = 1",
            (prepared.job_id,),
        )
    with pytest.raises(ApplyDeniedError):
        apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
    assert env.store.get_job(prepared.job_id).status == "verified_ready"
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_create_branch_default_temp_root_is_cleaned(
    env: ApplyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_mkdtemp = apply_module.tempfile.mkdtemp

    def mkdtemp_under_tmp(*args: Any, **kwargs: Any) -> str:
        kwargs.setdefault("dir", str(env.tmp_path))
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(apply_module.tempfile, "mkdtemp", mkdtemp_under_tmp)
    inspected = inspect_patch_bytes(new_file_patch("temp.txt", ("x",)))
    result = apply_prepared_patch(
        inspected,
        repo_path=env.repo,
        base_sha=env.base_sha,
        create_branch="feature/temp-clean",
    )
    assert result.applied_commit is not None
    assert (
        run_git(
            env.repo,
            "show-ref",
            "--verify",
            "--quiet",
            "refs/heads/feature/temp-clean",
            check=False,
        ).returncode
        == 0
    )
    assert list(env.tmp_path.glob("commandinfer-apply-*")) == []

    bad_context = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-not here\n"
        "+bad\n"
    ).encode("utf-8")
    bad_inspected = inspect_patch_bytes(bad_context)
    with pytest.raises(ApplyError):
        apply_prepared_patch(
            bad_inspected,
            repo_path=env.repo,
            base_sha=env.base_sha,
            create_branch="feature/temp-fail",
        )
    assert list(env.tmp_path.glob("commandinfer-apply-*")) == []
    assert (
        run_git(
            env.repo,
            "show-ref",
            "--verify",
            "--quiet",
            "refs/heads/feature/temp-fail",
            check=False,
        ).returncode
        != 0
    )
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""


def test_create_branch_cleans_up_when_git_call_raises(
    env: ApplyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = prepare_job(env, new_file_patch("exception.txt", ("x",)), "verified_ready")
    real_run_git = apply_module._run_git
    seen: list[list[str]] = []

    def raising_on_apply(args: list[str], **kwargs: Any) -> Any:
        seen.append(list(args))
        if args == ["apply", "-"]:
            raise ApplyError("simulated git timeout")
        return real_run_git(args, **kwargs)

    monkeypatch.setattr(apply_module, "_run_git", raising_on_apply)
    with pytest.raises(ApplyError, match="simulated git timeout"):
        apply_job(
            env.store,
            env.lock,
            prepared.job_id,
            create_branch="feature/exc-apply",
            now=ts(3),
        )
    assert ["apply", "-"] in seen
    assert (
        run_git(
            env.repo,
            "show-ref",
            "--verify",
            "--quiet",
            "refs/heads/feature/exc-apply",
            check=False,
        ).returncode
        != 0
    )
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert env.store.get_job(prepared.job_id).status == "verified_ready"

    def raising_on_commit(args: list[str], **kwargs: Any) -> Any:
        if args and args[0] == "commit":
            raise ApplyError("simulated commit timeout")
        return real_run_git(args, **kwargs)

    second = prepare_job(env, new_file_patch("exception2.txt", ("y",)), "verified_ready")
    monkeypatch.setattr(apply_module, "_run_git", raising_on_commit)
    with pytest.raises(ApplyError, match="simulated commit timeout"):
        apply_job(
            env.store,
            env.lock,
            second.job_id,
            create_branch="feature/exc-commit",
            now=ts(3),
        )
    assert (
        run_git(
            env.repo,
            "show-ref",
            "--verify",
            "--quiet",
            "refs/heads/feature/exc-commit",
            check=False,
        ).returncode
        != 0
    )
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""
    assert env.store.get_job(second.job_id).status == "verified_ready"


def test_worktree_cleans_up_when_git_call_raises(
    env: ApplyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = prepare_job(env, new_file_patch("exception-wt.txt", ("x",)), "verified_ready")
    target = env.tmp_path / "exception-worktree"
    real_run_git = apply_module._run_git

    def raising_on_apply(args: list[str], **kwargs: Any) -> Any:
        if args == ["apply", "-"]:
            raise ApplyError("simulated worktree git failure")
        return real_run_git(args, **kwargs)

    monkeypatch.setattr(apply_module, "_run_git", raising_on_apply)
    with pytest.raises(ApplyError, match="simulated worktree git failure"):
        apply_job(env.store, env.lock, prepared.job_id, worktree=target, now=ts(3))
    assert not target.exists()
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == ""
    assert run_git(env.repo, "rev-parse", "HEAD").stdout.strip() == env.base_sha
    assert env.store.get_job(prepared.job_id).status == "verified_ready"


def test_concurrent_double_apply_is_exclusive(env: ApplyEnv) -> None:
    prepared = prepare_job(env, new_file_patch("double-race.txt", ("once",)), "verified_ready")
    barrier = threading.Barrier(2)
    outcomes: list[tuple[str, Any]] = []
    guard = threading.Lock()

    def worker() -> None:
        barrier.wait(timeout=10)
        try:
            result = apply_job(env.store, env.lock, prepared.job_id, in_place=True, now=ts(3))
        except BaseException as exc:
            with guard:
                outcomes.append(("error", exc))
        else:
            with guard:
                outcomes.append(("ok", result))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(not thread.is_alive() for thread in threads)
    assert len(outcomes) == 2
    successes = [value for tag, value in outcomes if tag == "ok"]
    errors = [value for tag, value in outcomes if tag == "error"]
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], ApplyDeniedError)
    job = env.store.get_job(prepared.job_id)
    assert job.status == "applied"
    assert (env.repo / "double-race.txt").read_text(encoding="utf-8") == "once\n"
    assert run_git(env.repo, "status", "--porcelain", "--untracked-files=all").stdout == (
        "?? double-race.txt\n"
    )


@pytest.mark.parametrize("suffix", ["\x0c", "\u2028", "\r\r"])
def test_inspect_patch_bytes_rejects_trailing_controls_preserved_by_parser(
    suffix: str,
) -> None:
    diff_git_control = (
        f"diff --git a/x b/evil{suffix}\n--- a/x\n+++ b/evil\n@@ -1 +1 @@\n-a\n+b\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(diff_git_control)
    header_control = (
        f"diff --git a/x b/x\n--- a/x\n+++ b/x{suffix}\n@@ -1 +1 @@\n-a\n+b\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(header_control)
    rename_control = (
        f"diff --git a/x b/evil\nsimilarity index 100%\nrename from x\nrename to evil{suffix}\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(rename_control)


@pytest.mark.parametrize("suffix", ["\x0c", "\u2028", "\r\r"])
def test_inspect_patch_bytes_rejects_control_before_tab_timestamp(suffix: str) -> None:
    patch = (
        "diff --git a/x b/x\n"
        "--- a/x\n"
        f"+++ b/x{suffix}\t2026-01-01 00:00:00 +0000\n"
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(patch)


def test_inspect_patch_bytes_accepts_plain_unified_multifile_diff() -> None:
    patch = (
        "--- a/one\n"
        "+++ b/one\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        "--- a/two\n"
        "+++ b/two\n"
        "@@ -1 +1 @@\n"
        "-alpha\n"
        "+beta\n"
    ).encode("utf-8")
    inspected = inspect_patch_bytes(patch)
    assert set(inspected.paths) == {"one", "two"}


def test_inspect_patch_bytes_treats_hunk_body_dash_line_as_content() -> None:
    patch = (
        "--- a/one\n"
        "+++ b/one\n"
        "@@ -1 +1 @@\n"
        "--- hunk content\n"
        "+++ hunk content\n"
        "--- a/two\n"
        "+++ b/two\n"
        "@@ -1 +1 @@\n"
        "-alpha\n"
        "+beta\n"
    ).encode("utf-8")
    inspected = inspect_patch_bytes(patch)
    assert set(inspected.paths) == {"one", "two"}


def test_inspect_patch_bytes_allowlists_extended_headers() -> None:
    allowed = (
        "diff --git a/old.txt b/new.txt\n"
        "similarity index 100%\n"
        "rename old old.txt\n"
        "rename new new.txt\n"
    ).encode("utf-8")
    inspected = inspect_patch_bytes(allowed)
    assert set(inspected.paths) == {"old.txt", "new.txt"}

    mode_change = (
        "diff --git a/x b/x\n"
        "old mode 100644\n"
        "new mode 100755\n"
        "dissimilarity index 12%\n"
        "index 1111111..2222222 100755\n"
        "--- a/x\n"
        "+++ b/x\n"
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n"
    ).encode("utf-8")
    assert "x" in set(inspect_patch_bytes(mode_change).paths)

    for bad in (
        "diff --git a/old.txt b/new.txt\n"
        "similarity index 100%\n"
        "rename old old.txt\n"
        "rename new ../evil.txt\n"
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n",
        "diff --git a/old.txt b/new.txt\n"
        "similarity index 100%\n"
        "rename old ../evil.txt\n"
        "rename new new.txt\n"
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n",
        "diff --git a/x b/x\nunknown header value\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
        "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\nsimilarity index 100%\n",
    ):
        with pytest.raises(PatchInspectionError):
            inspect_patch_bytes(bad.encode("utf-8"))


def test_inspect_patch_bytes_resolves_b_segment_paths_and_header_consistency() -> None:
    malicious = (
        'diff --git a/dir b/.GIT "b/dir b/.GIT"\n'
        "--- a/dir\n"
        '+++ b/.GIT "b/dir b/.GIT"\n'
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(malicious)

    valid = (
        'diff --git a/dir b/README.md "b/caf\\303\\251.md"\n'
        "--- a/dir b/README.md\n"
        '+++ "b/caf\\303\\251.md"\n'
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n"
    ).encode("utf-8")
    inspected = inspect_patch_bytes(valid)
    assert set(inspected.paths) == {"dir b/README.md", "café.md"}

    ambiguous = ("diff --git a/old.txt b/new.txt\n@@ -1 +1 @@\n-a\n+b\n").encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(ambiguous)

    inconsistent_headers = ("diff --git a/x b/x\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n").encode(
        "utf-8"
    )
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(inconsistent_headers)

    inconsistent_rename = (
        "diff --git a/old.txt b/new.txt\n"
        "similarity index 100%\n"
        "rename from old.txt\n"
        "rename to other.txt\n"
    ).encode("utf-8")
    with pytest.raises(PatchInspectionError):
        inspect_patch_bytes(inconsistent_rename)

    real_git_rename = (
        "diff --git a/README.md b/dir b/README.md\n"
        "similarity index 100%\n"
        "rename from README.md\n"
        "rename to dir b/README.md\n"
    ).encode("utf-8")
    real_checked = inspect_patch_bytes(real_git_rename)
    assert set(real_checked.paths) == {"README.md", "dir b/README.md"}


def test_apply_prepared_patch_verifies_git_numstat_paths(
    env: ApplyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch = modify_readme_patch()
    real_inspect = apply_module.inspect_patch_bytes
    inspected = real_inspect(patch)

    def bypassed_inspect(data: bytes, *, max_bytes: int = MAX_PATCH_BYTES) -> Any:
        genuine = real_inspect(data, max_bytes=max_bytes)
        return apply_module.InspectedPatch(
            data=genuine.data,
            sha256=genuine.sha256,
            size=genuine.size,
            paths=("unrelated.txt",),
        )

    monkeypatch.setattr(apply_module, "inspect_patch_bytes", bypassed_inspect)
    with pytest.raises(PatchInspectionError):
        apply_prepared_patch(
            inspected,
            repo_path=env.repo,
            base_sha=env.base_sha,
            in_place=True,
        )
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"
    target = env.tmp_path / "bypass-worktree"
    with pytest.raises(PatchInspectionError):
        apply_prepared_patch(
            inspected,
            repo_path=env.repo,
            base_sha=env.base_sha,
            worktree=target,
        )
    assert not target.exists()
    assert (env.repo / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_patch_inspection_constant_size() -> None:
    assert MAX_PATCH_BYTES == 10 * 1024 * 1024
