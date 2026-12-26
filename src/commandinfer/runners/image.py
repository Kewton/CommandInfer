"""Runner for jobs whose working folder is inside a prebuilt image (Issue #109).

``ImageRunner`` executes ``target_mode='image'`` jobs in the same strict isolation as
``repo`` jobs (:mod:`commandinfer.runners.docker_base`), with these differences:

- no host repository is mounted.  The only mounts are the output folder, the config
  folder and the agent binary, all below one private (``0700``) attempt folder;
- the image is the job's own local image, pinned by digest and never pulled, and
  ``docker_platform`` is passed to ``docker create --platform``;
- the container keeps the image's default user;
- Git is used only when the job has a ``base_sha``.  Before the agent starts, ``HEAD``
  must equal ``base_sha`` and every object that ``base_sha`` does not lead to is removed
  from ``.git``; when that cannot be proven, the agent is not started;
- the patch is the difference to ``base_sha``, built with a private index, so that the
  agent's own ``git add`` or ``git commit`` does not change what is collected.

The working folder comes from ``workdir_in_container`` and nothing about it (Git,
``/testbed``, conda) is assumed.  Harness option ``include_untracked`` (default true)
selects whether files that are not in ``base_sha`` belong to the patch; when they do, only
new text files count: files that existed before the agent started and build products are
left out.

Object stores of submodules (``.git/modules``) are not inspected.
"""

from __future__ import annotations

import os
import posixpath
import secrets
import shutil
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from commandinfer.adapters import get_adapter
from commandinfer.adapters.base import InvocationRequest
from commandinfer.jobqueue.store import JobRecord
from commandinfer.providers.registry import child_secret_env_names
from commandinfer.runners.base import (
    CONTAINER_EVENTS_PATH,
    AgentExecution,
    AttemptExecutor,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    PatchExtractionError,
    PreparedAttempt,
    RunnerExecutionError,
    RunnerUnavailableError,
    VerifyExecution,
)
from commandinfer.runners.docker_base import (
    AGENT_BIN_CONTAINER_DIR,
    CONFIG_CONTAINER_DIR,
    OUT_CONTAINER_DIR,
    AgentAssets,
    ContainerMount,
    DockerAttemptExecutor,
    DockerIsolationConfig,
    _diff_exclude_pathspecs,
    _EditState,
    _is_excluded_path,
    _run_docker_text,
    _StreamResult,
    _truncate,
    validate_elf_binary,
)
from commandinfer.runners.local_repo import (
    ARTIFACT_EVENTS_FILENAME,
    FULL_SHA_RE,
    LocalRepoRunner,
    _load_json_object,
    _prepare_attempt_dir,
    _QuarantinedPatch,
    _remove_path,
    _validate_env_mapping,
    _write_private_file,
)

INCLUDE_UNTRACKED_OPTION = "include_untracked"
MAX_EVENTS_BYTES = 64 * 1024 * 1024

# Repacking a large repository, possibly under CPU emulation, takes minutes.
HISTORY_TIMEOUT_SECONDS = 1800.0
STOP_GRACE_SECONDS = 2
MAX_OBJECT_LIST_BYTES = 512 * 1024 * 1024
MAX_PATH_LIST_BYTES = 64 * 1024 * 1024
PATHS_PER_COMMAND = 200

# Entries of the Git directory that may name or hold history besides refs and objects.
# The commit graph lists commits that the repack removes; the others are written by
# commit, fetch, merge, rebase, bisect, rerere and worktree.
_GIT_HISTORY_ENTRIES = (
    "logs",
    "worktrees",
    "remotes",
    "branches",
    "lost-found",
    "rr-cache",
    "info/grafts",
    "objects/info/commit-graph",
    "objects/info/commit-graphs",
    "FETCH_HEAD",
    "ORIG_HEAD",
    "MERGE_HEAD",
    "MERGE_MSG",
    "SQUASH_MSG",
    "COMMIT_EDITMSG",
    "TAG_EDITMSG",
    "NOTES_EDITMSG",
    "rebase-apply",
    "rebase-merge",
    "sequencer",
    "AUTO_MERGE",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "BISECT_LOG",
    "BISECT_EXPECTED_REV",
)
_BUILD_DIR_NAMES = frozenset({".eggs", "build", "dist"})
_BUILD_SUFFIXES = (".a", ".class", ".egg", ".o", ".so")
_RESERVED_CONTAINER_DIRS = (OUT_CONTAINER_DIR, "/run/commandinfer", "/opt/commandinfer")


def _container_workdir(job: Any) -> str:
    raw = getattr(job, "workdir_in_container", None)
    if not isinstance(raw, str) or not raw.strip():
        raise RunnerExecutionError("image job requires workdir_in_container")
    workdir = raw.strip()
    if not workdir.startswith("/") or ".." in workdir.split("/") or not workdir.isprintable():
        raise RunnerExecutionError("workdir_in_container must be a plain absolute path")
    workdir = posixpath.normpath("/" + workdir.lstrip("/"))
    for reserved in _RESERVED_CONTAINER_DIRS:
        if workdir == reserved or workdir.startswith(reserved + "/"):
            raise RunnerExecutionError(f"workdir_in_container must not be below {reserved}")
    return workdir


def _job_options(job: Any) -> tuple[dict[str, Any], bool]:
    """Return the adapter's options and whether untracked files are collected."""
    options = _load_json_object(getattr(job, "harness_options_json", None), "harness_options")
    include_untracked = options.pop(INCLUDE_UNTRACKED_OPTION, True)
    if not isinstance(include_untracked, bool):
        raise RunnerExecutionError(f"{INCLUDE_UNTRACKED_OPTION} must be true or false")
    return options, include_untracked


def _is_build_product(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    return (
        _is_excluded_path(relative)
        or any(part in _BUILD_DIR_NAMES or part.endswith(".egg-info") for part in parts)
        or relative.endswith(_BUILD_SUFFIXES)
    )


def _split_nul(data: bytes) -> list[str]:
    return [part for part in data.decode("utf-8", errors="surrogateescape").split("\x00") if part]


def _chunks(paths: Sequence[str]) -> Iterable[Sequence[str]]:
    for start in range(0, len(paths), PATHS_PER_COMMAND):
        yield paths[start : start + PATHS_PER_COMMAND]


def _read_events(path: Path, limit: int) -> tuple[bytes, bool] | None:
    """Read a regular, singly linked file; cut it after a whole line at ``limit``."""
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) <= limit:
        return data, False
    return data[: data.rfind(b"\n", 0, limit) + 1], True


@dataclass
class _ImageAttempt:
    """What the executor remembers about one running container."""

    workdir: str
    config_files: tuple[str, ...]
    initial_untracked: frozenset[str] = frozenset()
    settled: bool = False
    settle_error: str | None = None


class ImageAttemptExecutor(DockerAttemptExecutor):
    """Run the agent in a folder of the image instead of a mounted clone.

    ``ExecutionRequest.workspace`` is a private host folder that only holds the output
    folder, the config files and, when needed, a copy of the agent binary.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._image_attempts: dict[tuple[int, int], _ImageAttempt] = {}

    def _resolve_image_ref(self, job: Any) -> str:
        image = getattr(job, "docker_image", None)
        if not isinstance(image, str) or not image.strip():
            raise RunnerUnavailableError("image job requires docker_image; no image is pulled")
        return image.strip()

    def _container_platform(self, job: Any) -> str | None:
        platform = getattr(job, "docker_platform", None)
        return platform.strip() if isinstance(platform, str) and platform.strip() else None

    def _container_user(self, workspace: Path) -> tuple[int, int] | None:
        """Keep the image's default user: its files belong to that user."""
        del workspace
        return None

    # Host folders and mounts

    def _create_temp_dirs(
        self,
        workspace: Path,
        assets: AgentAssets,
        job_id: int,
        attempt_no: int,
    ) -> tuple[Path, Path | None, tuple[Path, ...]]:
        # The runner removes the workspace, and these folders with it.  Without
        # CAP_DAC_OVERRIDE even root in the container needs the "other" permissions;
        # the 0700 workspace keeps other host users out.
        del job_id, attempt_no
        os.chmod(workspace, 0o700)
        out_dir = workspace / "out"
        out_dir.mkdir()
        os.chmod(out_dir, 0o777)
        if not assets.config_files:
            return out_dir, None, ()
        config_dir = workspace / "config"
        for relative, content in assets.config_files.items():
            target = config_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="")
            os.chmod(target, 0o644)
            for parent in target.parents:
                os.chmod(parent, 0o755)
                if parent == config_dir:
                    break
        return out_dir, config_dir, ()

    def _stage_agent_binary(self, state: _EditState, mount: ContainerMount) -> ContainerMount:
        """Mount a readable copy when "other" may not read and run the binary."""
        if os.stat(mount.source).st_mode & 0o005 == 0o005:
            return mount
        bin_dir = state.workspace / "bin"
        bin_dir.mkdir()
        os.chmod(bin_dir, 0o755)
        copy = bin_dir / mount.source.name
        shutil.copyfile(mount.source, copy)
        os.chmod(copy, 0o755)
        validate_elf_binary(copy, expected_arch=state.image.architecture)
        return replace(mount, source=copy)

    def _edit_mounts(self, state: _EditState) -> list[ContainerMount]:
        mounts = [ContainerMount(state.out_dir, OUT_CONTAINER_DIR, False)]
        if state.config_dir is not None:
            mounts.append(ContainerMount(state.config_dir, CONFIG_CONTAINER_DIR, True))
        for mount in state.assets.mounts:
            if not mount.target.startswith(AGENT_BIN_CONTAINER_DIR + "/"):
                raise RunnerExecutionError("unexpected mount for an image job")
            mounts.append(self._stage_agent_binary(state, mount))
        return mounts

    # Commands in the container

    def _checked(
        self,
        state: _EditState,
        argv: Sequence[str],
        label: str,
        *,
        error: type[RunnerExecutionError] = RunnerExecutionError,
        timeout: float | None = None,
        max_stdout: int = 65536,
        env: Mapping[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> bytes:
        result: _StreamResult = self._run_in_edit(
            state,
            argv,
            timeout=self.config.git_timeout_s if timeout is None else timeout,
            max_stdout=max_stdout,
            env=env,
            input_bytes=input_bytes,
        )
        if result.timed_out:
            raise error(f"{label} timed out")
        if result.error or result.returncode != 0:
            detail = result.error or result.stderr.decode("utf-8", errors="replace")
            raise error(f"{label} failed: {_truncate(detail)}")
        if len(result.stdout) >= max_stdout:
            raise error(f"{label} exceeded the size limit")
        return result.stdout

    @staticmethod
    def _git(workdir: str, *, literal: bool = False) -> list[str]:
        argv = ["git", "--no-replace-objects"]
        if literal:
            argv.append("--literal-pathspecs")
        argv += ["-C", workdir]
        for setting in (
            "core.fsmonitor=false",
            "core.hooksPath=/dev/null",
            "safe.directory=*",
            "protocol.allow=never",
        ):
            argv += ["-c", setting]
        return argv

    # Before the agent

    def _prepare_edit_container(self, state: _EditState, request: ExecutionRequest) -> None:
        attempt = _ImageAttempt(
            workdir=_container_workdir(request.job),
            config_files=tuple(state.assets.config_files),
        )
        self._image_attempts[state.key] = attempt
        self._checked(state, ["test", "-d", attempt.workdir], "working folder check")
        if request.base_sha:
            git_dir = self._check_base(state, attempt.workdir, request.base_sha)
            self._remove_future_history(state, attempt.workdir, git_dir, request.base_sha)
            if _job_options(request.job)[1]:
                attempt.initial_untracked = self._initial_untracked(
                    state, attempt.workdir, git_dir, request.base_sha
                )
        for relative in attempt.config_files:
            target = posixpath.join(attempt.workdir, relative)
            self._checked(
                state, ["mkdir", "-p", posixpath.dirname(target)], "config folder creation"
            )
            self._checked(
                state,
                ["cp", posixpath.join(CONFIG_CONTAINER_DIR, relative), target],
                "config file copy",
            )

    def _git_dir(self, state: _EditState, workdir: str) -> str:
        argv = [*self._git(workdir), "rev-parse", "--absolute-git-dir", "--git-dir"]
        output = self._checked(
            state, [*argv, "--git-common-dir", "--show-prefix"], "Git folder lookup"
        )
        lines = output.decode("utf-8", errors="surrogateescape").split("\n")
        if len(lines) < 4 or lines[1] != lines[2] or lines[3]:
            raise RunnerExecutionError(
                "the working folder must be the top of a Git repository that is not a "
                "linked worktree"
            )
        git_dir = lines[0]
        if not git_dir.startswith("/") or git_dir == "/":
            raise RunnerExecutionError("Git folder lookup returned an unexpected path")
        return git_dir

    def _check_base(self, state: _EditState, workdir: str, base_sha: str) -> str:
        head = self._checked(
            state,
            [*self._git(workdir), "rev-parse", "--verify", "HEAD^{commit}"],
            "HEAD lookup in the image",
        )
        found = head.decode("ascii", errors="replace").strip()
        if found != base_sha:
            raise RunnerExecutionError(
                f"HEAD of the image ({_truncate(found, 64)}) is not base_sha ({base_sha}); "
                "the agent was not started"
            )
        return self._git_dir(state, workdir)

    def _refs(self, state: _EditState, workdir: str, *extra: str) -> set[str]:
        output = self._checked(
            state,
            [*self._git(workdir), "for-each-ref", *extra, "--format=%(refname)"],
            "ref listing",
            max_stdout=MAX_PATH_LIST_BYTES,
        )
        return set(output.decode("utf-8", errors="surrogateescape").splitlines())

    def _foreign_refs(self, state: _EditState, workdir: str, base_sha: str) -> list[str]:
        """Return the refs that must go: not an ancestor of the base, or not local."""
        ancestors = self._refs(state, workdir, f"--merged={base_sha}")
        return sorted(
            ref
            for ref in self._refs(state, workdir)
            if ref not in ancestors or ref.startswith(("refs/remotes/", "refs/replace/"))
        )

    def _has_foreign_objects(self, state: _EditState, workdir: str, base_sha: str) -> bool:
        """Compare every stored object with what the base and the kept refs lead to."""
        git = self._git(workdir)

        def run(argv: Sequence[str], label: str) -> bytes:
            return self._checked(
                state,
                [*git, *argv],
                label,
                timeout=HISTORY_TIMEOUT_SECONDS,
                max_stdout=MAX_OBJECT_LIST_BYTES,
            )

        stored = [
            line.split(b" ")
            for line in run(
                [
                    "cat-file",
                    "--batch-all-objects",
                    "--batch-check=%(objectname) %(objecttype)",
                ],
                "object listing",
            ).splitlines()
        ]
        ancestors = set(run(["rev-list", base_sha], "ancestor listing").split())
        if any(kind == b"commit" and name not in ancestors for name, kind in stored):
            return True
        # An object name may be followed by a path.
        reachable = {
            line[:40]
            for line in run(
                ["rev-list", "--objects", "--glob=*", base_sha],
                "reachable object listing",
            ).split(b"\n")
        }
        return any(name not in reachable for name, _kind in stored)

    def _remove_future_history(
        self, state: _EditState, workdir: str, git_dir: str, base_sha: str
    ) -> None:
        """Remove what ``base_sha`` does not lead to and prove that it is gone."""
        git = self._git(workdir)
        entries = [f"{git_dir}/{name}" for name in _GIT_HISTORY_ENTRIES]
        # Neither holds objects, and a repack writes info/refs again (from the kept refs),
        # so they are no reason to repack.
        self._checked(
            state,
            ["rm", "-rf", "--", f"{git_dir}/hooks", f"{git_dir}/info/refs"],
            "hook removal",
        )
        present = self._checked(
            state,
            ["sh", "-c", 'for p; do [ ! -e "$p" ] || echo found; done', "sh", *entries],
            "history file listing",
        )
        removed = bool(present.strip())
        remotes = self._checked(state, [*git, "remote"], "remote listing").decode(
            "utf-8", errors="surrogateescape"
        )
        for name in remotes.splitlines():
            self._checked(state, [*git, "remote", "remove", name], "remote removal")
            removed = True
        foreign = self._foreign_refs(state, workdir, base_sha)
        if foreign:
            commands = "".join(f"delete {ref}\n" for ref in foreign)
            self._checked(
                state,
                [*git, "update-ref", "--no-deref", "--stdin"],
                "ref removal",
                input_bytes=commands.encode("utf-8", errors="surrogateescape"),
            )
            removed = True
        # The command covers reflogs kept outside "logs"; the folder also holds the
        # reflogs of refs that no longer exist.
        self._checked(
            state,
            [*git, "reflog", "expire", "--expire=all", "--expire-unreachable=all", "--all"],
            "reflog removal",
        )
        self._checked(state, ["rm", "-rf", "--", *entries], "history file removal")
        if removed or self._has_foreign_objects(state, workdir, base_sha):
            # A repack keeps what the index names; the working folder is not touched.
            if self._checked(
                state,
                [*git, "diff-index", "--cached", "--name-only", base_sha],
                "index check",
                max_stdout=MAX_PATH_LIST_BYTES,
            ):
                self._checked(state, [*git, "read-tree", base_sha], "index reset")
            for argv in (["repack", "-a", "-d", "-q"], ["prune", "--expire=now"]):
                self._checked(
                    state, [*git, *argv], f"git {argv[0]}", timeout=HISTORY_TIMEOUT_SECONDS
                )
            if self._has_foreign_objects(state, workdir, base_sha):
                raise RunnerExecutionError(
                    "objects that base_sha does not lead to are still readable; "
                    "the agent was not started"
                )
        reflog = self._checked(
            state, [*git, "log", "-g", "--all", "-n", "1", "--format=%H"], "reflog check"
        )
        if (
            reflog.strip()
            or self._foreign_refs(state, workdir, base_sha)
            or self._checked(state, [*git, "remote"], "remote check").strip()
        ):
            raise RunnerExecutionError(
                "refs, remotes or reflogs could not be removed; the agent was not started"
            )

    def _base_index(
        self,
        state: _EditState,
        workdir: str,
        git_dir: str,
        base_sha: str,
        error: type[RunnerExecutionError],
    ) -> dict[str, str]:
        """Create a private index of ``base_sha``; return the variables that select it."""
        env = {"GIT_INDEX_FILE": f"{git_dir}/commandinfer-index-{secrets.token_hex(8)}"}
        self._checked(
            state,
            [*self._git(workdir), "read-tree", base_sha],
            "base index creation",
            error=error,
            env=env,
        )
        return env

    def _initial_untracked(
        self, state: _EditState, workdir: str, git_dir: str, base_sha: str
    ) -> frozenset[str]:
        env = self._base_index(state, workdir, git_dir, base_sha, RunnerExecutionError)
        # Ignored files count too: the agent may edit .gitignore.
        output = self._checked(
            state,
            [*self._git(workdir), "ls-files", "--others", "-z"],
            "untracked file listing",
            env=env,
            max_stdout=MAX_PATH_LIST_BYTES,
        )
        self._checked(state, ["rm", "-f", "--", env["GIT_INDEX_FILE"]], "index removal")
        return frozenset(_split_nul(output))

    # After the agent

    def _open_output(self, state: _EditState) -> bool:
        """Let the host read and delete what the container's user wrote."""
        return _run_docker_text(
            [self.config.docker_bin, "exec", state.edit_container]
            + ["chmod", "-R", "a+rwX", OUT_CONTAINER_DIR],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        ).ok

    def _settle_edit_container(self, state: _EditState) -> None:
        """Restart the container: a timed-out agent or its children may still write."""
        attempt = self._image_attempts[state.key]
        stopped = _run_docker_text(
            [self.config.docker_bin, "stop", "-t", str(STOP_GRACE_SECONDS), state.edit_container],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s + STOP_GRACE_SECONDS,
        )
        started = self._start_container(state.edit_container) if stopped.ok else stopped
        if not started.ok:
            attempt.settle_error = f"the agent's processes could not be stopped: {started.detail()}"
            return
        attempt.settled = self._open_output(state)

    def _cleanup_edit_state(self, state: _EditState) -> dict[str, bool]:
        attempt = self._image_attempts.pop(state.key, None)
        if attempt is not None and not attempt.settled:
            self._open_output(state)
        return super()._cleanup_edit_state(state)

    def _extract_patch_from_container(self, state: _EditState, request: ExecutionRequest) -> bytes:
        if not request.base_sha:
            return b""
        attempt = self._image_attempts[state.key]
        if attempt.settle_error is not None:
            raise PatchExtractionError(attempt.settle_error)
        try:
            git_dir = self._git_dir(state, attempt.workdir)
        except RunnerExecutionError as exc:
            raise PatchExtractionError(str(exc)) from None
        env = self._base_index(
            state, attempt.workdir, git_dir, request.base_sha, PatchExtractionError
        )
        if _job_options(request.job)[1]:
            self._add_new_text_files(state, attempt, env)
        return self._checked(
            state,
            [
                *self._git(attempt.workdir),
                "-c",
                "diff.noprefix=false",
                "-c",
                "diff.mnemonicPrefix=false",
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=dirty",
                "--binary",
                request.base_sha,
                "--",
                ".",
                *_diff_exclude_pathspecs(),
                *(f":(exclude,literal){relative}" for relative in attempt.config_files),
            ],
            "patch extraction",
            error=PatchExtractionError,
            env=env,
            max_stdout=self.config.max_patch_bytes + 65536,
        )

    def _add_new_text_files(
        self, state: _EditState, attempt: _ImageAttempt, env: Mapping[str, str]
    ) -> None:
        """Register the agent's new text files in the private index."""
        git = self._git(attempt.workdir, literal=True)

        def run(argv: Sequence[str], label: str) -> list[str]:
            output = self._checked(
                state,
                [*git, *argv],
                label,
                error=PatchExtractionError,
                env=env,
                max_stdout=MAX_PATH_LIST_BYTES,
            )
            return _split_nul(output)

        candidates = [
            relative
            for relative in run(
                ["ls-files", "--others", "--exclude-standard", "-z"], "untracked file listing"
            )
            # A trailing slash is a nested repository.
            if not relative.endswith("/")
            and relative not in attempt.initial_untracked
            and relative not in attempt.config_files
            and not _is_build_product(relative)
        ]
        for chunk in _chunks(candidates):
            run(["add", "-N", "--", *chunk], "untracked file registration")
            rejected = {
                entry.split("\t", 1)[1]
                for entry in run(["ls-files", "-s", "-z", "--", *chunk], "file mode listing")
                if not entry.startswith(("100644 ", "100755 "))
            }
            rejected.update(
                entry.split("\t", 2)[2]
                for entry in run(
                    ["diff", "--no-ext-diff", "--no-textconv", "--numstat", "--no-renames", "-z"]
                    + ["--", *chunk],
                    "binary file detection",
                )
                if entry.startswith("-\t-\t")
            )
            if rejected:
                run(["update-index", "--force-remove", "--", *sorted(rejected)], "file removal")


class ImageRunner(LocalRepoRunner):
    """Run ``image`` jobs: the working folder is in the image, not on the host."""

    runner_name = "image"
    target_modes = frozenset({"image"})

    def _build_docker_executor(self) -> AttemptExecutor:
        if self._proxy_session is None:
            raise RunnerUnavailableError("ImageRunner requires a proxy session")
        config = self._docker_config if self._docker_config is not None else DockerIsolationConfig()
        if not isinstance(config, DockerIsolationConfig):
            raise TypeError("docker_config must be a DockerIsolationConfig")
        self._docker_config = config
        self._executor = ImageAttemptExecutor(
            self._proxy_session,
            config=config,
            extra_secret_envs=self._extra_secret_envs,
            on_runtime_update=self._on_runtime_update,
        )
        self._pending_docker = False
        return self._executor

    @staticmethod
    def check_job(job: JobRecord | Any) -> None:
        """Raise for a job this runner never executes; needs neither Docker nor a claim."""
        if job.target_mode != "image":
            raise RunnerUnavailableError(
                f"ImageRunner does not support target_mode {job.target_mode!r}"
            )
        if getattr(job, "isolation_policy", None) != "strict":
            raise RunnerUnavailableError("image jobs require isolation_policy 'strict'")
        verify_cmd = getattr(job, "verify_cmd", None)
        if isinstance(verify_cmd, str) and verify_cmd.strip():
            raise RunnerUnavailableError("verify_cmd is not supported for image jobs")
        base_sha = getattr(job, "base_sha", None)
        if base_sha is not None and (
            not isinstance(base_sha, str) or not FULL_SHA_RE.fullmatch(base_sha)
        ):
            raise RunnerExecutionError("image job base_sha must be a full 40-character SHA")
        _container_workdir(job)
        _job_options(job)

    def prepare(self, request: AttemptRequest) -> PreparedAttempt:
        self._require_executor()
        job = request.job
        attempt = request.attempt
        self.check_job(job)
        workdir = _container_workdir(job)
        options, _include_untracked = _job_options(job)
        max_iterations = getattr(job, "max_iterations", None)
        if max_iterations is not None:
            options["max_iterations"] = max_iterations
        options.setdefault("events_path", CONTAINER_EVENTS_PATH)

        prompt = job.prompt
        if not isinstance(prompt, str) or not prompt.strip():
            raise RunnerExecutionError("job prompt must be a non-blank string")
        retry_meta_prompt = getattr(job, "retry_meta_prompt", None)
        if isinstance(retry_meta_prompt, str) and retry_meta_prompt.strip():
            prompt = f"{prompt}\n\n{retry_meta_prompt}"
        else:
            retry_meta_prompt = None
        try:
            adapter = get_adapter(job.agent_harness)
            invocation = adapter.build_invocation(
                InvocationRequest(prompt=prompt, workdir=workdir, options=options)
            )
        except Exception as exc:
            raise RunnerExecutionError(
                f"adapter {job.agent_harness!r} rejected the invocation: {exc}"
            ) from exc
        _validate_env_mapping(
            getattr(invocation, "env", None),
            forbidden_secrets=frozenset(child_secret_env_names(self._extra_secret_envs)),
            label="invocation env",
        )
        env = self._child_env(_load_json_object(getattr(job, "extra_env_json", None), "extra_env"))
        timeout_seconds = getattr(job, "timeout_seconds", None)
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int)
        ):
            raise RunnerExecutionError("timeout_seconds must be a positive integer or null")

        workspace = request.paths.workspaces_dir / f"{job.id}-a{attempt.attempt_no}"
        if os.path.lexists(workspace):
            raise RunnerExecutionError(f"workspace {workspace.name!r} already exists")
        workspace.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        workspace.mkdir(mode=0o700)
        try:
            _prepare_attempt_dir(self._attempt_dir(request.paths, job, attempt))
        except BaseException:
            _remove_path(workspace)
            raise
        return PreparedAttempt(
            request=request,
            workspace=workspace,
            adapter=adapter,
            invocation=invocation,
            prompt=prompt,
            execution_request=ExecutionRequest(
                job=job,
                attempt=attempt,
                workspace=workspace,
                invocation=invocation,
                base_sha=job.base_sha or "",
                verify_cmd=None,
                timeout_seconds=timeout_seconds,
                env=env,
                state_root=request.paths.state_root,
                target_mode=job.target_mode,
                prompt=prompt,
                retry_meta_prompt=retry_meta_prompt,
                adapter_workdir=workdir,
                adapter_events_path=options["events_path"],
            ),
        )

    def _save_events(self, prepared: PreparedAttempt) -> bool:
        """Keep the agent's ``events.jsonl`` as an artifact; return whether it was cut."""
        request = prepared.request
        target = (
            self._attempt_dir(request.paths, request.job, request.attempt)
            / ARTIFACT_EVENTS_FILENAME
        )
        if os.path.lexists(target):
            return False
        events = _read_events(
            prepared.workspace / "out" / ARTIFACT_EVENTS_FILENAME, MAX_EVENTS_BYTES
        )
        if events is None:
            return False
        try:
            _write_private_file(target, events[0])
        except OSError as exc:
            raise RunnerExecutionError(f"failed to write attempt artifacts: {exc}") from exc
        return events[1]

    def _assemble_outcome(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        quarantine: _QuarantinedPatch,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        if self._save_events(prepared):
            note = f"\n[events.jsonl truncated to {MAX_EVENTS_BYTES} bytes]\n"
            edit = replace(edit, logs=edit.logs + note)
        return super()._assemble_outcome(prepared, edit, quarantine, verify)

    def cleanup(self, prepared: PreparedAttempt) -> None:
        # An attempt that failed half way still leaves its events.
        try:
            self._cleanup_executor_state(prepared)
            try:
                self._save_events(prepared)
            except RunnerExecutionError:
                pass
        finally:
            self._remove_workspace(prepared.workspace)


__all__ = [
    "INCLUDE_UNTRACKED_OPTION",
    "MAX_EVENTS_BYTES",
    "ImageAttemptExecutor",
    "ImageRunner",
]
