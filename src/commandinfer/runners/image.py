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
- a repository inside the working folder is allowed only as a submodule that ``base_sha``
  records, at the recorded commit and with its Git folder below ``.git/modules``.  Its
  history is removed in the same way, and so is everything else below ``.git/modules``;
- the patch is the difference to ``base_sha``, built with a private Git directory that
  only shares the object store, so that nothing the agent does to Git (commits, index,
  configuration, attributes, exclude rules) changes how it is collected.  Those settings
  are kept on the host while the agent runs: attributes come from ``base_sha``, ignore
  rules from ``base_sha`` and the untracked rule files that existed before the agent.

The working folder comes from ``workdir_in_container`` and nothing about it (Git,
``/testbed``, conda) is assumed.  Harness option ``include_untracked`` (default true)
selects whether files that are not in ``base_sha`` belong to the patch; when they do, only
new text files count: files that existed before the agent started and build products are
left out.

The programs of the image (Git itself, a filter that the image configures) and the stored
objects are used as the agent left them; the patch is the agent's output, and it is always
inspected as such.
What the agent adds to ``PATH`` is not used: after the agent, Git runs from the path it had
before, and every other program, filters included, comes from the system folders.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import secrets
import shutil
import stat
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from commandinfer.adapters import get_adapter
from commandinfer.adapters.base import InvocationRequest
from commandinfer.adapters.commandagent import CONFIG_PLACED_OPTION, CONFIG_TOML_OPTION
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
    _container_create_command,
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
    _refuse_agent_network,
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

# The only folders that programs are looked up in after the agent.
SYSTEM_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
# The container is restarted after the agent, and this command with it.
_IDLE_COMMAND = f"PATH={SYSTEM_PATH}; trap 'exit 0' TERM INT; while :; do sleep 1; done"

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
)
_GIT_HISTORY_GLOBS = "BISECT_* NOTES_MERGE_*"
_KEPT_REF_PREFIXES = ("refs/heads/", "refs/tags/")
_CONFIG_HEADER_RE = re.compile(
    r'^[ \t]*\[[ \t]*([A-Za-z0-9.-]+)(?:[ \t]+"((?:[^"\\]|\\.)*)")?[ \t]*\]', re.MULTILINE
)

ATTRIBUTES_NAME = ".gitattributes"
_RULE_FILE_NAMES = (ATTRIBUTES_NAME, ".gitignore")
_RULE_PATHSPECS = tuple(f":(glob)**/{name}" for name in _RULE_FILE_NAMES)
# Settings that decide how a file is converted and how a difference is shown.  Everything
# else, above all settings that name a path, a hook or a remote, is not carried over.
_KEPT_CORE_SETTINGS = frozenset(
    "abbrev autocrlf bigfilethreshold checkroundtripencoding eol filemode ignorecase "
    "precomposeunicode quotepath symlinks".split()
)
_KEPT_DIFF_SETTINGS = frozenset(
    "algorithm context indentheuristic interhunkcontext renamelimit renames "
    "suppressblankempty".split()
)
_KEPT_DIFF_DRIVER_SETTINGS = frozenset({"algorithm", "binary", "funcname", "xfuncname"})

# Print the size and the content of the attribute and exclude files outside the work tree:
# system, user and repository attributes, then user and repository exclude rules.
_SETTINGS_SCRIPT = """
emit() {
  if [ -f "$1" ] && [ -r "$1" ]; then wc -c < "$1" && cat < "$1"; else echo 0; fi
}
info=$1
cd "$2" || exit 1
shift 2
user=${XDG_CONFIG_HOME:-${HOME:-}/.config}/git
if ! system=$("$@" var GIT_ATTR_SYSTEM 2>/dev/null); then
  prefix=$("$@" --exec-path)
  prefix=${prefix%/lib*}
  [ "$prefix" != /usr ] || prefix=
  system=$prefix/etc/gitattributes
fi
attributes=$("$@" config --type=path --get core.attributesFile) || attributes=$user/attributes
excludes=$("$@" config --type=path --get core.excludesFile) || excludes=$user/ignore
emit "$system" && emit "$attributes" && emit "$info/attributes" &&
emit "$excludes" && emit "$info/exclude"
"""
# Git does not follow a rule file that is a symbolic link.
_RULE_FILES_SCRIPT = """
cd "$1" || exit 1
shift
for p; do
  if [ -f "$p" ] && [ ! -L "$p" ]; then wc -c < "$p" && cat < "$p" || exit 1; else echo 0; fi
done
"""
_NESTED_GIT_SCRIPT = """
cd "$1" && find . -path ./.git -prune -o -name .git -print0
"""
# Check one submodule: working folder, its Git folder, path, recorded commit, Git command.
# Print the path of the submodule's Git folder below "modules".
_SUBMODULE_SCRIPT = """
refuse() { echo "$1" >&2; exit 1; }
unset CDPATH
work=$(cd "$1" && pwd -P) && modules=$(cd "$2" && pwd -P)/modules || refuse 'folder not found'
folder=$work/$3
commit=$4
shift 4
cd "$folder" && [ "$(pwd -P)" = "$folder" ] || refuse 'the path has a symbolic link'
[ -f .git ] && [ ! -L .git ] || refuse '.git is not a plain file'
link=$(cat .git) || refuse '.git is not readable'
case $link in
  'gitdir: '?*) link=${link#gitdir: } ;;
  *) refuse '.git does not name a Git folder' ;;
esac
store=$(cd -P "$link" && pwd -P) || refuse 'the Git folder is missing'
case $store in
  "$modules"/?*) ;;
  *) refuse 'the Git folder is not below .git/modules' ;;
esac
[ "$(cd -L "$link" && pwd -L)" = "$store" ] || refuse 'the Git folder is behind a symbolic link'
for name in commondir shallow reftable objects/info/alternates objects/info/http-alternates; do
  [ ! -e "$store/$name" ] && [ ! -L "$store/$name" ] || refuse "the Git folder has $name"
done
# Git never removes what is in a pack with one of these marks.
found=$(find "$store" -type l -o -path '*/objects/pack/*.keep' -o \
  -path '*/objects/pack/*.promisor') || refuse 'the Git folder is not readable'
[ -z "$found" ] || refuse 'the Git folder has symbolic links or packs that are kept'
[ "$("$@" rev-parse --absolute-git-dir)" = "$store" ] || refuse 'Git uses another Git folder'
[ "$("$@" rev-parse --show-toplevel)" = "$folder" ] || refuse 'Git uses another working folder'
[ "$("$@" rev-parse --verify 'HEAD^{commit}')" = "$commit" ] ||
  refuse 'its HEAD is not the commit that base_sha records'
printf %s "${store#"$modules"/}"
"""
_REAL_PATHS_SCRIPT = """
for p; do
  cd "$p" && pwd -P || exit 1
done
"""
# A resolved path that resolves to something else now has a link in it.
_SAME_FOLDERS_SCRIPT = """
for p; do
  cd "$p" 2> /dev/null && [ "$(pwd -P)" = "$p" ] || {
    echo "$p is missing or a symbolic link" >&2
    exit 1
  }
done
"""
_NO_LINKS_SCRIPT = """
for p; do
  [ ! -L "$p" ] || { echo "$p is a symbolic link" >&2; exit 1; }
done
"""
_PRIVATE_GIT_SCRIPT = """
umask 077
mkdir "$1" && cd "$1" && mkdir -p repo/objects repo/refs repo/info xdg/git rules saved &&
echo 'ref: refs/heads/main' > repo/HEAD
"""
# find returns 1 for folders it may not read; Git cannot read those either.
_FIND_ATTRIBUTES_SCRIPT = f"""
cd "$1" && command -v find > /dev/null || exit 2
find . -name .git -prune -o ! -type f ! -type d ! -type l -exec rm -f {{}} + 2> /dev/null
find . -name .git -prune -o -name {ATTRIBUTES_NAME} -prune -print0 2> /dev/null
[ $? -le 1 ]
"""
_FIND_NESTED_GIT_SCRIPT = """
cd "$1" || exit 2
find . -path ./.git -prune -o -name .git -print0 2> /dev/null
[ $? -le 1 ]
"""
_MOVE_SCRIPT = """
cd "$1" || exit 1
target=$2
n=$3
shift 3
for p; do
  mv -f "$p" "$target/$n" 2> /dev/null || {
    chmod u+rwx "$(dirname "$p")" && mv -f "$p" "$target/$n" || exit 1
  }
  n=$((n + 1))
done
"""
_READ_SAVED_SCRIPT = """
cd "$1" || exit 1
shift
for p; do
  if [ -L "$p" ]; then echo "l $(readlink "$p" | wc -c)" && readlink "$p"
  elif [ -f "$p" ]; then
    kind=f
    [ ! -x "$p" ] || kind=x
    [ -r "$p" ] || chmod u+r "$p" || exit 1
    echo "$kind $(wc -c < "$p")" && cat < "$p" || exit 1
  else echo "d 0"
  fi
done
"""
# Print the paths that are not regular files or that hold a NUL byte anywhere.
_NOT_TEXT_SCRIPT = """
cd "$1" || exit 1
shift
export LC_ALL=C
for p; do
  shift
  if [ -f "./$p" ] && [ ! -L "./$p" ]; then set -- "$@" "./$p"; else printf '%s\\000' "$p"; fi
done
[ $# -gt 0 ] || exit 0
[ "$(cat "$@" | tr -cd '\\000' | wc -c)" -ne 0 ] || exit 0
for p; do
  [ "$(tr -cd '\\000' < "$p" | wc -c)" -eq 0 ] || printf '%s\\000' "${p#./}"
done
"""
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


def _script(script: str, *args: str) -> list[str]:
    return ["/bin/sh", "-c", script, "sh", *args]


def _split_blocks(data: bytes, count: int) -> list[tuple[str, bytes]]:
    """Split ``count`` blocks of a header line, which ends with a size, and content."""
    blocks: list[tuple[str, bytes]] = []
    position = 0
    for _ in range(count):
        end = data.find(b"\n", position)
        words = data[position : max(end, position)].decode("ascii", errors="replace").split()
        if not words or not words[-1].isdigit():
            raise ValueError("unexpected output while files were read")
        position = end + 1 + int(words[-1])
        blocks.append((words[0], data[end + 1 : position]))
    if position != len(data):
        raise ValueError("unexpected output while files were read")
    return blocks


def _config_quote(value: str) -> str:
    for raw, escaped in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("\b", "\\b")):
        value = value.replace(raw, escaped)
    return f'"{value}"'


def _render_config(listing: bytes) -> tuple[bytes, bool]:
    """Turn ``git config --list -z`` into a file with the settings that shape a patch.

    Also return whether the file mode counts (``core.fileMode``).
    """
    lines: list[str] = []
    file_mode = True
    for entry in _split_nul(listing):
        key, has_value, value = entry.partition("\n")
        section, _, rest = key.partition(".")
        subsection, has_subsection, name = rest.rpartition(".")
        if section == "core":
            keep = not has_subsection and name in _KEPT_CORE_SETTINGS
        elif section == "diff":
            keep = name in (_KEPT_DIFF_DRIVER_SETTINGS if has_subsection else _KEPT_DIFF_SETTINGS)
        else:
            keep = section == "filter" and bool(has_subsection)
        if not keep:
            continue
        if key == "core.filemode":
            file_mode = not has_value or value.lower() not in ("false", "no", "off", "0", "")
        lines.append(
            f"[{section} {_config_quote(subsection)}]" if has_subsection else f"[{section}]"
        )
        lines.append(f"\t{name} = {_config_quote(value)}" if has_value else f"\t{name}")
    text = "".join(line + "\n" for line in lines)
    return text.encode("utf-8", errors="surrogateescape"), file_mode


def _config_sections(raw: bytes) -> set[tuple[str, str]]:
    """Return the (section, subsection) pairs of a Git configuration file."""
    found: set[tuple[str, str]] = set()
    for match in _CONFIG_HEADER_RE.finditer(raw.decode("utf-8", errors="surrogateescape")):
        section, quoted = match.group(1), match.group(2)
        if quoted is None:
            section, _, subsection = section.partition(".")
        else:
            subsection = re.sub(r"\\(.)", r"\1", quoted)
        found.add((section.lower(), subsection))
    return found


def _import_stream(base_sha: str, files: Mapping[str, bytes]) -> bytes:
    """Build ``git fast-import`` input: ``base_sha`` plus rule files, as two branches."""
    parts: list[bytes] = []
    parent = base_sha
    for branch, wanted in (("attributes", True), ("rules", False)):
        parts.append(
            f"commit refs/heads/{branch}\ncommitter commandinfer <> 0 +0000\n"
            f"data 0\nfrom {parent}\n".encode("ascii")
        )
        parent = f"refs/heads/{branch}"
        for relative, content in files.items():
            if (posixpath.basename(relative) == ATTRIBUTES_NAME) is wanted:
                name = "".join(
                    f"\\{byte:03o}" for byte in relative.encode("utf-8", errors="surrogateescape")
                )
                parts.append(f'M 100644 inline "{name}"\ndata {len(content)}\n'.encode("ascii"))
                parts.append(content + b"\n")
    return b"".join(parts)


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


# Runs a command in the container and returns its output; the text says what it is for.
RunInContainer = Callable[[Sequence[str], str], bytes]


@dataclass(frozen=True)
class Submodule:
    """A repository in the working folder whose history can be removed."""

    path: str
    # Of its Git folder, below "modules" in the Git folder of the working folder.
    name: str
    commit: str


@dataclass(frozen=True)
class _GitSettings:
    """The Git settings of the image before the agent, kept where it cannot reach them."""

    config: bytes
    file_mode: bool
    attributes: bytes
    info_attributes: bytes
    excludes: bytes
    info_exclude: bytes
    # Untracked .gitattributes and .gitignore files.
    rule_files: Mapping[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class _PrivateGit:
    """A Git directory made after the agent; it shares only the object store."""

    root: str
    env: Mapping[str, str]

    def select(self, index: str, work_tree: str | None = None) -> dict[str, str]:
        env = {**self.env, "GIT_INDEX_FILE": f"{self.root}/{index}"}
        if work_tree is not None:
            env["GIT_WORK_TREE"] = work_tree
        return env

    @property
    def rules(self) -> str:
        """A work tree with only the rule files that count."""
        return f"{self.root}/rules"


@dataclass
class _ImageAttempt:
    """What the executor remembers about one running container."""

    workdir: str
    config_files: tuple[str, ...]
    # Found before the agent; the folders are resolved, so they have no links in them.
    git_program: str = ""
    work_tree: str = ""
    git_dir: str = ""
    objects: str = ""
    settings: _GitSettings | None = None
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

    def _create_idle_container(
        self,
        state: _EditState,
        *,
        role: str,
        name: str,
        network: str,
        mounts: Sequence[ContainerMount],
    ) -> bool:
        command = _container_create_command(
            self.config,
            role=role,
            name=name,
            image_id=state.image.digest,
            network=network,
            mounts=mounts,
            ownership=state.ownership,
            job_id=state.key[0],
            attempt_no=state.key[1],
            shell_command=_IDLE_COMMAND,
            user=self._container_user(state.workspace),
            platform=state.platform,
        )
        return _run_docker_text(
            command, env=self._control_env(), timeout=self.config.cleanup_timeout_s
        ).ok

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
    def _git(workdir: str, *, literal: bool = False, program: str = "git") -> list[str]:
        argv = [program, "--no-replace-objects"]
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
            self._check_base(state, attempt.workdir, request.base_sha)
            git_dir, submodules = self.inspect_repositories(
                lambda argv, label: self._checked(
                    state,
                    argv,
                    label,
                    timeout=HISTORY_TIMEOUT_SECONDS,
                    max_stdout=MAX_PATH_LIST_BYTES,
                ),
                attempt.workdir,
                request.base_sha,
            )
            self._remove_future_history(state, attempt.workdir, git_dir, request.base_sha)
            self._clean_config(state, attempt.workdir, git_dir)
            self._clean_submodules(state, attempt.workdir, git_dir, submodules)
            self._remember_paths(state, attempt, git_dir)
            untracked = self._initial_untracked(
                state,
                attempt.workdir,
                git_dir,
                request.base_sha,
                () if _job_options(request.job)[1] else ("--", *_RULE_PATHSPECS),
            )
            attempt.initial_untracked = frozenset(untracked)
            attempt.settings = self._read_settings(state, attempt.workdir, git_dir, untracked)
        for relative in attempt.config_files:
            self._place_config_file(state, attempt.workdir, relative)

    def _remember_paths(self, state: _EditState, attempt: _ImageAttempt, git_dir: str) -> None:
        """Note where Git and its folders are, for the time after the agent."""
        found = self._checked(state, _script("command -v git"), "Git program lookup")
        program = os.fsdecode(found).removesuffix("\n")
        if not program.startswith("/") or "\n" in program:
            raise RunnerExecutionError("Git program lookup returned an unexpected path")
        output = self._checked(
            state,
            _script(_REAL_PATHS_SCRIPT, attempt.workdir, git_dir, f"{git_dir}/objects"),
            "folder lookup",
        )
        folders = os.fsdecode(output).removesuffix("\n").split("\n")
        if len(folders) != 3:
            raise RunnerExecutionError("folder lookup returned unexpected paths")
        attempt.git_program = program
        attempt.work_tree, attempt.git_dir, attempt.objects = folders

    def _place_config_file(self, state: _EditState, workdir: str, relative: str) -> None:
        target = posixpath.join(workdir, relative)
        parts = PurePosixPath(relative).parts
        below = [posixpath.join(workdir, *parts[: n + 1]) for n in range(len(parts))]
        self._checked(state, _script(_NO_LINKS_SCRIPT, *below), "config file placement")
        self._checked(state, ["mkdir", "-p", posixpath.dirname(target)], "config folder creation")
        self._checked(
            state,
            ["cp", posixpath.join(CONFIG_CONTAINER_DIR, relative), target],
            "config file copy",
        )

    @classmethod
    def inspect_repositories(
        cls, run: RunInContainer, workdir: str, base_sha: str
    ) -> tuple[str, tuple[Submodule, ...]]:
        """Return the Git folder and the submodules; raise when the agent must not start.

        Nothing is changed.  ``queue import-swebench`` asks the same question.
        """
        git_dir = cls._git_dir(run, workdir)
        outer = run(
            [*cls._git(workdir), "rev-parse", "--show-superproject-working-tree"],
            "outer repository lookup",
        )
        if outer.strip() or "/.git/modules/" in git_dir:
            raise RunnerExecutionError(
                "the working folder is a submodule of another repository; the agent was not started"
            )
        found = _split_nul(run(_script(_NESTED_GIT_SCRIPT, workdir), "nested repository search"))
        return git_dir, cls._inspect_submodules(
            run,
            workdir,
            git_dir,
            base_sha,
            sorted(posixpath.dirname(path).removeprefix("./") for path in found),
        )

    @classmethod
    def _inspect_submodules(
        cls,
        run: RunInContainer,
        workdir: str,
        git_dir: str,
        base_sha: str,
        paths: Sequence[str],
    ) -> tuple[Submodule, ...]:
        def refusal(path: str, reason: object) -> RunnerExecutionError:
            return RunnerExecutionError(
                f"the working folder contains another repository ({_truncate(f'./{path}/.git')}: "
                f"{reason}); the agent was not started"
            )

        recorded: dict[str, str] = {}
        for chunk in _chunks(paths):
            tree = [*cls._git(workdir, literal=True), "ls-tree", "-z", base_sha, "--", *chunk]
            for entry in _split_nul(run(tree, "submodule listing")):
                info, _, path = entry.partition("\t")
                mode, _kind, commit = info.split(" ")
                if mode == "160000":
                    recorded[path] = commit
        submodules: list[Submodule] = []
        for path in paths:
            if any(path.startswith(other + "/") for other in paths):
                raise refusal(path, "it is inside another one")
            if path not in recorded:
                raise refusal(path, "base_sha does not record it as a submodule")
            git = cls._git(f"{workdir}/{path}")
            try:
                output = run(
                    _script(_SUBMODULE_SCRIPT, workdir, git_dir, path, recorded[path], *git),
                    "submodule check",
                )
            except RunnerExecutionError as exc:
                raise refusal(path, exc) from None
            name = os.fsdecode(output)
            for other in submodules:
                if f"{name}/".startswith(f"{other.name}/") or other.name.startswith(f"{name}/"):
                    raise refusal(path, f"it shares its Git folder with ./{other.path}")
            submodules.append(Submodule(path, name, recorded[path]))
        return tuple(submodules)

    def _clean_submodules(
        self, state: _EditState, workdir: str, git_dir: str, submodules: Sequence[Submodule]
    ) -> None:
        """Remove the later history of the submodules and every other Git folder of one."""
        modules = f"{git_dir}/modules"
        stores = {f"{modules}/{submodule.name}": submodule for submodule in submodules}

        def others() -> list[str]:
            """Return what is below ``modules`` and neither a store nor a folder above one."""
            above = {modules}
            for submodule in submodules:
                parts = submodule.name.split("/")[:-1]
                above.update(posixpath.join(modules, *parts[: n + 1]) for n in range(len(parts)))
            script = (
                'find "$@" -mindepth 1 -maxdepth 1 -print0'
                if stores
                else '[ ! -e "$1" ] && [ ! -L "$1" ] || printf "%s\\0" "$1"'
            )
            found = self._checked(
                state,
                _script(script, *sorted(above)),
                "submodule folder listing",
                max_stdout=MAX_PATH_LIST_BYTES,
            )
            return [p for p in _split_nul(found) if p not in stores and p not in above - {modules}]

        for chunk in _chunks(others()):
            self._checked(state, ["rm", "-rf", "--", *chunk], "submodule folder removal")
        for store, submodule in stores.items():
            folder = f"{workdir}/{submodule.path}"
            git = self._git(folder)
            self._checked(
                state,
                [*git, "update-ref", "--no-deref", "HEAD", submodule.commit],
                "submodule HEAD detachment",
            )
            # The index may name later objects, and submodules of a submodule are not checked.
            self._checked(
                state,
                _script('rm -rf -- "$1"/index "$1"/sharedindex.* "$1"/modules', store),
                "submodule index removal",
            )
            self._checked(state, [*git, "read-tree", submodule.commit], "submodule index reset")
            self._remove_future_history(state, folder, store, submodule.commit)
            self._clean_config(state, folder, store)
            entries = [*self._history_entries(state, store), f"{store}/modules"]
            if self._present(state, entries):
                raise RunnerExecutionError(
                    f"history files of the submodule {submodule.path} could not be removed; "
                    "the agent was not started"
                )
        if others():
            raise RunnerExecutionError(
                "Git folders of other submodules could not be removed; the agent was not started"
            )

    def _clean_config(self, state: _EditState, workdir: str, git_dir: str) -> None:
        """Remove settings that name deleted branches or where the repository came from."""
        path = f"{git_dir}/config"
        git = [*self._git(workdir), "config", "--file", path]

        def leftovers() -> tuple[list[str], list[str]]:
            raw = self._checked(state, ["cat", path], "configuration read", max_stdout=1 << 24)
            sections = [
                f"{section}.{subsection}"
                for section, subsection in sorted(_config_sections(raw))
                if (section == "branch" and f"refs/heads/{subsection}" not in refs)
                or section == "url"
                or (section == "lfs" and ("/" in subsection or ":" in subsection))
            ]
            names = self._checked(
                state,
                [*git, "--name-only", "-z", "--list"],
                "configuration listing",
                max_stdout=1 << 24,
            )
            urls = sorted({"lfs.url", "lfs.pushurl"} & set(_split_nul(names)))
            return sections, urls

        refs = self._refs(state, workdir, "refs/heads/")
        sections, urls = leftovers()
        for name in sections:
            self._checked(state, [*git, "--remove-section", name], "configuration cleaning")
        for name in urls:
            self._checked(state, [*git, "--unset-all", name], "configuration cleaning")
        if (sections or urls) and leftovers() != ([], []):
            raise RunnerExecutionError(
                "settings of removed branches or URLs could not be removed; "
                "the agent was not started"
            )

    def _read_settings(
        self, state: _EditState, workdir: str, git_dir: str, untracked: Sequence[str]
    ) -> _GitSettings:
        git = self._git(workdir)

        def blocks(argv: Sequence[str], count: int) -> list[bytes]:
            data = self._checked(state, argv, "Git settings read", max_stdout=MAX_PATH_LIST_BYTES)
            try:
                return [content for _header, content in _split_blocks(data, count)]
            except ValueError as exc:
                raise RunnerExecutionError(f"Git settings read failed: {exc}") from None

        config, file_mode = _render_config(
            self._checked(
                state,
                [*git, "config", "--list", "-z"],
                "configuration listing",
                max_stdout=MAX_PATH_LIST_BYTES,
            )
        )
        system, user, info_attributes, excludes, info_exclude = blocks(
            _script(_SETTINGS_SCRIPT, f"{git_dir}/info", workdir, *git), 5
        )
        rule_paths = [p for p in untracked if posixpath.basename(p) in _RULE_FILE_NAMES]
        rule_files: dict[str, bytes] = {}
        for chunk in _chunks(rule_paths):
            contents = blocks(
                _script(_RULE_FILES_SCRIPT, workdir, *(f"./{p}" for p in chunk)), len(chunk)
            )
            rule_files.update(zip(chunk, contents, strict=True))
        return _GitSettings(
            config=config,
            file_mode=file_mode,
            attributes=system + b"\n" + user,
            info_attributes=info_attributes,
            excludes=excludes,
            info_exclude=info_exclude,
            rule_files=rule_files,
        )

    @classmethod
    def _git_dir(cls, run: RunInContainer, workdir: str) -> str:
        argv = [*cls._git(workdir), "rev-parse", "--absolute-git-dir", "--git-dir"]
        output = run([*argv, "--git-common-dir", "--show-prefix"], "Git folder lookup")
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

    def _check_base(self, state: _EditState, workdir: str, base_sha: str) -> None:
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

    def _refs(self, state: _EditState, workdir: str, *extra: str) -> set[str]:
        output = self._checked(
            state,
            [*self._git(workdir), "for-each-ref", *extra, "--format=%(refname)"],
            "ref listing",
            max_stdout=MAX_PATH_LIST_BYTES,
        )
        return set(output.decode("utf-8", errors="surrogateescape").splitlines())

    def _foreign_refs(self, state: _EditState, workdir: str, base_sha: str) -> list[str]:
        """Return the refs that must go: not an ancestor of the base, or no branch or tag."""
        ancestors = self._refs(state, workdir, f"--merged={base_sha}")
        return sorted(
            ref
            for ref in self._refs(state, workdir)
            if ref not in ancestors or not ref.startswith(_KEPT_REF_PREFIXES)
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

    def _history_entries(self, state: _EditState, git_dir: str) -> list[str]:
        matched = self._checked(
            state,
            _script(f'cd "$1" && for p in {_GIT_HISTORY_GLOBS}; do echo "$p"; done', git_dir),
            "history file search",
        )
        # A pattern without a match stays as it is and names no file.
        names = [*_GIT_HISTORY_ENTRIES, *os.fsdecode(matched).splitlines()]
        return [f"{git_dir}/{name}" for name in names]

    def _present(self, state: _EditState, paths: Sequence[str]) -> bool:
        output = self._checked(
            state,
            ["sh", "-c", 'for p; do [ ! -e "$p" ] || echo found; done', "sh", *paths],
            "history file listing",
        )
        return bool(output.strip())

    def _remove_future_history(
        self, state: _EditState, workdir: str, git_dir: str, base_sha: str
    ) -> None:
        """Remove what ``base_sha`` does not lead to and prove that it is gone."""
        git = self._git(workdir)
        entries = self._history_entries(state, git_dir)
        # Neither holds objects, and a repack writes info/refs again (from the kept refs),
        # so they are no reason to repack.
        self._checked(
            state,
            ["rm", "-rf", "--", f"{git_dir}/hooks", f"{git_dir}/info/refs"],
            "hook removal",
        )
        removed = self._present(state, entries)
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

    def _initial_untracked(
        self,
        state: _EditState,
        workdir: str,
        git_dir: str,
        base_sha: str,
        pathspecs: Sequence[str],
    ) -> list[str]:
        git = self._git(workdir)
        env = {"GIT_INDEX_FILE": f"{git_dir}/commandinfer-index-{secrets.token_hex(8)}"}
        self._checked(state, [*git, "read-tree", base_sha], "base index creation", env=env)
        # Ignored files count too: the ignore rules may change what they cover.
        output = self._checked(
            state,
            [*git, "ls-files", "--others", "-z", *pathspecs],
            "untracked file listing",
            env=env,
            max_stdout=MAX_PATH_LIST_BYTES,
        )
        self._checked(state, ["rm", "-f", "--", env["GIT_INDEX_FILE"]], "index removal")
        return _split_nul(output)

    # After the agent

    def _open_output(self, state: _EditState) -> bool:
        """Let the host read and delete what the container's user wrote."""
        return _run_docker_text(
            [self.config.docker_bin, "exec", "-e", f"PATH={SYSTEM_PATH}", state.edit_container]
            + _script('chmod -R a+rwX "$1"', OUT_CONTAINER_DIR),
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        ).ok

    def _settle_edit_container(self, state: _EditState) -> None:
        """Restart the container: a timed-out agent or its children may still write."""
        self._canceller.raise_if_cancelled()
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
        self._canceller.raise_if_cancelled()
        attempt = self._image_attempts[state.key]
        if attempt.settle_error is not None:
            raise PatchExtractionError(attempt.settle_error)
        if not request.base_sha:
            return b""
        self._collect(
            state,
            _script(_SAME_FOLDERS_SCRIPT, attempt.work_tree, attempt.git_dir, attempt.objects),
            "folder check",
        )
        private = self._create_private_git(state, attempt, request.base_sha)
        env = private.select("index")
        self._forget_replaced_files(state, attempt, env)
        untracked: list[str] = []
        if _job_options(request.job)[1]:
            # Leaves out what is in a nested repository, attribute files too.
            git = self._git(attempt.work_tree, program=attempt.git_program)
            untracked = _split_nul(
                self._collect(
                    state, [*git, "ls-files", "--others", "-z"], "untracked file listing", env
                )
            )
        saved = self._move_attributes_away(state, attempt, private)
        new = self._new_files(state, attempt, private, untracked)
        self._add_new_text_files(
            state, attempt, env, [p for p in new if posixpath.basename(p) != ATTRIBUTES_NAME]
        )
        patch = self._diff(
            state,
            attempt,
            attempt.work_tree,
            env,
            [request.base_sha],
            [f":(exclude,glob)**/{ATTRIBUTES_NAME}"],
        )
        return patch + self._attributes_patch(
            state, attempt, private, saved, [path for path in new if path in saved]
        )

    def _collect(
        self,
        state: _EditState,
        argv: Sequence[str],
        label: str,
        env: Mapping[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> bytes:
        return self._checked(
            state,
            argv,
            label,
            error=PatchExtractionError,
            env={**(env or {}), "PATH": SYSTEM_PATH},
            input_bytes=input_bytes,
            max_stdout=MAX_PATH_LIST_BYTES,
        )

    def _diff(
        self,
        state: _EditState,
        attempt: _ImageAttempt,
        folder: str,
        env: Mapping[str, str],
        revision: Sequence[str],
        pathspecs: Sequence[str] = (),
    ) -> bytes:
        return self._checked(
            state,
            [
                *self._git(folder, program=attempt.git_program),
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=dirty",
                "--binary",
                *revision,
                "--",
                ".",
                *_diff_exclude_pathspecs(),
                *(f":(exclude,literal){relative}" for relative in attempt.config_files),
                *pathspecs,
            ],
            "patch extraction",
            error=PatchExtractionError,
            env={**env, "PATH": SYSTEM_PATH},
            max_stdout=self.config.max_patch_bytes + 65536,
        )

    def _create_private_git(
        self, state: _EditState, attempt: _ImageAttempt, base_sha: str
    ) -> _PrivateGit:
        """Set up Git with the settings from before the agent."""
        settings = attempt.settings
        assert settings is not None
        root = f"{attempt.git_dir}/commandinfer-{secrets.token_hex(8)}"
        objects = attempt.objects
        if ":" in objects or '"' in objects:
            objects = _config_quote(objects)
        private = _PrivateGit(
            root,
            {
                "GIT_DIR": f"{root}/repo",
                "GIT_WORK_TREE": attempt.work_tree,
                "GIT_ALTERNATE_OBJECT_DIRECTORIES": objects,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_ATTR_NOSYSTEM": "1",
                # Git before 2.32 does not know GIT_CONFIG_GLOBAL.
                "HOME": f"{root}/xdg",
                "XDG_CONFIG_HOME": f"{root}/xdg",
            },
        )
        self._collect(state, _script(_PRIVATE_GIT_SCRIPT, root), "private Git folder creation")
        for name, content in (
            ("repo/config", settings.config),
            ("repo/info/attributes", settings.info_attributes),
            ("repo/info/exclude", settings.info_exclude),
            ("xdg/git/attributes", settings.attributes),
            ("xdg/git/ignore", settings.excludes),
        ):
            self._collect(
                state,
                _script('cat > "$1"', f"{root}/{name}"),
                "private Git settings",
                input_bytes=content,
            )
        git = self._git(attempt.work_tree, program=attempt.git_program)
        attributes = rules = base_sha
        if settings.rule_files:
            self._collect(
                state,
                [*git, "fast-import", "--quiet"],
                "rule file import",
                private.env,
                _import_stream(base_sha, settings.rule_files),
            )
            attributes, rules = "refs/heads/attributes", "refs/heads/rules"
        # Git looks for a .gitattributes file that the work tree lacks in the index.
        self._collect(
            state, [*git, "read-tree", attributes], "base index creation", private.select("index")
        )
        env = private.select("rules-index", private.rules)
        git = self._git(private.rules, program=attempt.git_program)
        self._collect(state, [*git, "read-tree", rules], "rule index creation", env)
        names = self._collect(
            state, [*git, "ls-files", "-z", "--", *_RULE_PATHSPECS], "rule file listing", env
        )
        if names:
            self._collect(
                state,
                [*git, "checkout-index", "--quiet", "--force", "-z", "--stdin"],
                "rule file creation",
                env,
                names,
            )
        return private

    def _move_attributes_away(
        self, state: _EditState, attempt: _ImageAttempt, private: _PrivateGit
    ) -> dict[str, str]:
        """Take the agent's ``.gitattributes`` out of the work tree, where Git obeys them.

        Return where each one is now.  Devices, sockets and FIFOs are deleted: Git ignores
        new ones, and reading a FIFO in the place of a tracked file never ends.
        """
        found = _split_nul(
            self._collect(
                state,
                _script(_FIND_ATTRIBUTES_SCRIPT, attempt.work_tree),
                "attribute file search",
            )
        )
        target = f"{private.root}/saved"
        saved: dict[str, str] = {}
        for chunk in _chunks(found):
            start = len(saved)
            self._collect(
                state,
                _script(_MOVE_SCRIPT, attempt.work_tree, target, str(start), *chunk),
                "attribute file move",
            )
            saved.update((path.removeprefix("./"), str(start + n)) for n, path in enumerate(chunk))
        return saved

    def _forget_replaced_files(
        self, state: _EditState, attempt: _ImageAttempt, env: Mapping[str, str]
    ) -> None:
        """Count a file that became a repository as deleted, not as a new submodule."""
        found = self._collect(
            state,
            _script(_FIND_NESTED_GIT_SCRIPT, attempt.work_tree),
            "nested repository search",
        )
        folders = [posixpath.dirname(path).removeprefix("./") for path in _split_nul(found)]
        git = self._git(attempt.work_tree, literal=True, program=attempt.git_program)
        for chunk in _chunks(folders):
            entries = _split_nul(
                self._collect(
                    state, [*git, "ls-files", "-s", "-z", "--", *chunk], "file listing", env
                )
            )
            replaced = {
                entry.split("\t", 1)[1] for entry in entries if not entry.startswith("160000 ")
            }.intersection(chunk)
            if replaced:
                self._collect(
                    state,
                    [*git, "update-index", "--force-remove", "--", *sorted(replaced)],
                    "file removal",
                    env,
                )

    def _new_files(
        self,
        state: _EditState,
        attempt: _ImageAttempt,
        private: _PrivateGit,
        paths: Iterable[str],
    ) -> list[str]:
        """Drop what existed before the agent, build products and ignored files."""
        candidates = [
            relative
            for relative in paths
            # A trailing slash is a nested repository.
            if not relative.endswith("/")
            and relative not in attempt.initial_untracked
            and relative not in attempt.config_files
            and not _is_build_product(relative)
        ]
        if not candidates:
            return []
        # The rules folder decides, because the agent may edit .gitignore.  The exit
        # status 1 says that no path is ignored.
        output = self._collect(
            state,
            _script(
                '"$@" || [ $? -eq 1 ]',
                *self._git(private.rules, program=attempt.git_program),
                *("check-ignore", "--no-index", "-z", "--stdin"),
            ),
            "ignored file detection",
            private.select("rules-index", private.rules),
            # "./" keeps a leading ":" from being read as pathspec magic.
            b"".join(os.fsencode(f"./{relative}") + b"\0" for relative in candidates),
        )
        ignored = {relative.removeprefix("./") for relative in _split_nul(output)}
        return [relative for relative in candidates if relative not in ignored]

    def _add_new_text_files(
        self,
        state: _EditState,
        attempt: _ImageAttempt,
        env: Mapping[str, str],
        paths: Sequence[str],
    ) -> None:
        """Register the agent's new text files in the private index."""
        git = self._git(attempt.work_tree, literal=True, program=attempt.git_program)

        def run(argv: Sequence[str], label: str) -> list[str]:
            return _split_nul(self._collect(state, argv, label, env))

        for chunk in _chunks(paths):
            not_text = set(
                run(_script(_NOT_TEXT_SCRIPT, attempt.work_tree, *chunk), "file type detection")
            )
            text = [relative for relative in chunk if relative not in not_text]
            if not text:
                continue
            run([*git, "add", "--force", "-N", "--", *text], "untracked file registration")
            # Attributes can declare a file binary as well.
            binary = [
                entry.split("\t", 2)[2]
                for entry in run(
                    [*git, "diff", "--no-ext-diff", "--no-textconv", "--numstat"]
                    + ["--no-renames", "-z", "--", *text],
                    "binary file detection",
                )
                if entry.startswith("-\t-\t")
            ]
            if binary:
                run([*git, "update-index", "--force-remove", "--", *binary], "file removal")

    def _attributes_patch(
        self,
        state: _EditState,
        attempt: _ImageAttempt,
        private: _PrivateGit,
        saved: Mapping[str, str],
        new: Sequence[str],
    ) -> bytes:
        """Return the changes of the ``.gitattributes`` files themselves.

        Two trees that hold nothing else are compared, so no other change is repeated and
        a file whose name is a folder now is not in the way.  A folder named
        ``.gitattributes`` counts as a deleted file; its content is not collected.
        """
        settings = attempt.settings
        assert settings is not None
        rules_env = private.select("rules-index", private.rules)
        env = private.select("attributes-index", private.rules)
        git = self._git(private.rules, program=attempt.git_program)
        listing = self._collect(
            state,
            [*git, "ls-files", "-s", "-z", "--", _RULE_PATHSPECS[0]],
            "file listing",
            rules_env,
        )
        tracked: dict[str, tuple[str, str]] = {}
        for entry in _split_nul(listing):
            info, path = entry.split("\t", 1)
            mode, name, _stage = info.split(" ")
            if posixpath.basename(path) == ATTRIBUTES_NAME and path not in settings.rule_files:
                tracked[path] = (mode, name)

        def tree(entries: Sequence[str]) -> str:
            self._collect(
                state,
                [*git, "update-index", "-z", "--index-info"],
                "attribute file registration",
                env,
                b"".join(os.fsencode(line) + b"\0" for line in entries),
            )
            output = self._collect(state, [*git, "write-tree"], "attribute tree creation", env)
            return output.decode("ascii", errors="replace").strip()

        wanted = [*(path for path in tracked if path in saved), *new]
        updates = [f"0 {'0' * 40}\t{path}" for path in tracked if path not in saved]
        for chunk in _chunks(wanted):
            data = self._collect(
                state,
                _script(_READ_SAVED_SCRIPT, f"{private.root}/saved", *(saved[p] for p in chunk)),
                "attribute file read",
            )
            try:
                blocks = _split_blocks(data, len(chunk))
            except ValueError as exc:
                raise PatchExtractionError(f"attribute file read failed: {exc}") from None
            for path, (kind, content) in zip(chunk, blocks, strict=True):
                old_mode, old_name = tracked.get(path, ("", ""))
                if kind == "d":
                    if old_name:
                        updates.append(f"0 {'0' * 40}\t{path}")
                    continue
                if not old_name and (kind == "l" or b"\0" in content):
                    continue
                if kind == "l":
                    mode, content = "120000", content.removesuffix(b"\n")
                elif settings.file_mode or old_mode not in ("100644", "100755"):
                    mode = "100755" if kind == "x" else "100644"
                else:
                    mode = old_mode
                name = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
                if name != old_name:
                    name = self._store_attributes(state, git, env, path, kind, content, old_name)
                if (mode, name) != (old_mode, old_name):
                    updates.append(f"{mode} {name}\t{path}")
        if not updates:
            return b""
        before = tree([f"{mode} {name}\t{path}" for path, (mode, name) in tracked.items()])
        # Not from the index: Git would obey the attribute files that it holds.
        return self._diff(state, attempt, private.rules, rules_env, [before, tree(updates)])

    def _store_attributes(
        self,
        state: _EditState,
        git: Sequence[str],
        env: Mapping[str, str],
        path: str,
        kind: str,
        content: bytes,
        old_name: str,
    ) -> str:
        """Store one file as Git would on ``git add``; return its object name."""
        convert = kind != "l"
        if convert and old_name:
            # Like Git, leave line endings alone when the committed file has CRLF.
            old = self._collect(state, [*git, "cat-file", "blob", old_name], "file read", env)
            convert = b"\r\n" not in old
        name = self._collect(
            state,
            [*git, "hash-object", "-w", "--stdin"]
            + ([f"--path={path}"] if convert else ["--no-filters"]),
            "attribute file storage",
            env,
            content,
        )
        return name.decode("ascii", errors="replace").strip()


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
        _refuse_agent_network(job)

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
        if CONFIG_TOML_OPTION in options:
            # This runner puts the file where the agent looks for it.
            options[CONFIG_PLACED_OPTION] = True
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
