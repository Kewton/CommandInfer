"""Image pulling for SWE-bench runs: preflight checks and HTTP 429 handling (Issue #25).

``preflight`` runs before any pull and reports:

- how many images are not local (task images and, when requested, the proxy image);
- the space they are expected to need (missing x average image size x 1.35, because
  the containerd image store keeps both compressed and unpacked data) against the
  free space of Docker's data root;
- whether the Docker CLI is logged in to Docker Hub, the pull allowance, and how many
  allowance windows the missing Docker Hub images need.

``pull_images`` pulls missing images in a thread pool. A failed pull no longer aborts
the pool: rate-limit failures (HTTP 429 / ``toomanyrequests``) are retried with a
backoff that all workers share, so they do not hammer the registry together, and any
image that still fails is reported at the end.

Credentials are never read or printed. Login is detected from the *names* of the
registries in the Docker CLI config (``auths`` keys); the values are ignored. The
rate-limit probe is anonymous and its token is never printed or logged.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

GB = 1_000_000_000
# containerd image store keeps compressed + unpacked data (measured ~1.35x unpacked size).
CONTAINERD_OVERHEAD = 1.35
# Average *unique* (not shared with other local images) size of one SWE-bench image,
# from the 2026-12-09 random-100 run: ~135 GB consumed for 97 images / 1.35.
DEFAULT_AVG_IMAGE_GB = 1.0
MIN_LOCAL_SAMPLE = 3
SWEBENCH_IMAGE_MARKER = "sweb.eval."

# Docker's documentation (docs.docker.com/docker-hub/usage/pulls/, read 2026-12-10):
# 100 pulls per 6 h per IP unauthenticated, 200 per 6 h for a Personal account.
ANON_PULL_LIMIT = 100
AUTH_PULL_LIMIT = 200
DEFAULT_PULL_WINDOW_S = 6 * 3600

RATE_LIMIT_PROBE_TOKEN_URL = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull"
# A HEAD request on this manifest returns the rate-limit headers and does not count as a pull.
RATE_LIMIT_PROBE_MANIFEST_URL = (
    "https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest"
)

RATE_LIMIT_PATTERNS = re.compile(
    r"toomanyrequests|too many requests|\b429\b|rate limit|pull rate limit", re.IGNORECASE
)

DEFAULT_RATE_LIMIT_WAIT_S = 60.0
DEFAULT_RATE_LIMIT_MAX_STEP_S = 1800.0
DEFAULT_MAX_RETRIES = 8

DOCKER_DESKTOP_RAW_DEFAULT = Path(
    "~/Library/Containers/com.docker.docker/Data/vms/0/data/Docker.raw"
)
DOCKER_DESKTOP_SETTINGS = (
    Path("~/Library/Group Containers/group.com.docker/settings-store.json"),
    Path("~/Library/Group Containers/group.com.docker/settings.json"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_size(text: str) -> float | None:
    """Parse a Docker human size (``1.801GB``, ``261MB``, ``0B``) into bytes (decimal units)."""
    m = re.match(r"^\s*([\d.]+)\s*([kKMGTP]?i?B)\s*$", str(text or ""))
    if not m:
        return None
    unit = m.group(2)
    base = 1024 if "i" in unit else 1000
    power = {"B": 0, "K": 1, "k": 1, "M": 2, "G": 3, "T": 4, "P": 5}[unit[0]]
    return float(m.group(1)) * (base**power)


def is_docker_hub_image(ref: str) -> bool:
    """True when ``ref`` resolves to Docker Hub (no registry host in its first component)."""
    first = ref.split("/", 1)[0] if "/" in ref else ""
    if not first:
        return True
    if first in ("docker.io", "index.docker.io", "registry-1.docker.io"):
        return True
    return not ("." in first or ":" in first or first == "localhost")


def is_rate_limit_error(text: str) -> bool:
    return bool(RATE_LIMIT_PATTERNS.search(text or ""))


def _run(cmd: Sequence[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, check=False)


def normalize_ref(ref: str) -> str:
    """``docker.io/library/python`` -> ``python:latest`` (the form ``docker image ls`` shows)."""
    r = ref.strip()
    for prefix in ("docker.io/", "index.docker.io/", "registry-1.docker.io/"):
        if r.startswith(prefix):
            r = r[len(prefix) :]
            break
    if r.startswith("library/"):
        r = r[len("library/") :]
    if "@" in r:
        return r
    if ":" not in r.rsplit("/", 1)[-1]:
        r += ":latest"
    return r


def list_local_images(images: Sequence[str], *, docker_bin: str = "docker") -> set[str]:
    """Return the subset of ``images`` that exist locally.

    One ``docker image ls`` call; falls back to ``docker image inspect`` per image
    when that fails.
    """
    wanted = list(dict.fromkeys(images))
    try:
        res = _run(
            [docker_bin, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], timeout=120.0
        )
    except (OSError, subprocess.SubprocessError):
        res = None
    if res is not None and res.returncode == 0:
        present = {normalize_ref(line) for line in res.stdout.splitlines() if line.strip()}
        return {img for img in wanted if normalize_ref(img) in present}
    local: set[str] = set()
    for img in wanted:
        try:
            chk = _run([docker_bin, "image", "inspect", "--format", "{{.Id}}", img], timeout=60.0)
        except (OSError, subprocess.SubprocessError):
            continue
        if chk.returncode == 0:
            local.add(img)
    return local


# ---------------------------------------------------------------------------
# Disk space
# ---------------------------------------------------------------------------


def _docker_info(docker_bin: str) -> dict[str, Any]:
    try:
        res = _run([docker_bin, "info", "--format", "{{json .}}"], timeout=30.0)
    except (OSError, subprocess.SubprocessError):
        return {}
    if res.returncode != 0:
        return {}
    try:
        data = json.loads(res.stdout.strip() or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _docker_desktop_raw() -> tuple[Path | None, int | None]:
    """Locate Docker Desktop's VM disk image and its configured size (bytes)."""
    disk_size: int | None = None
    raw_path = Path(os.path.expanduser(str(DOCKER_DESKTOP_RAW_DEFAULT)))
    for sp in DOCKER_DESKTOP_SETTINGS:
        p = Path(os.path.expanduser(str(sp)))
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        mib = data.get("DiskSizeMiB") or data.get("diskSizeMiB")
        if isinstance(mib, (int, float)) and mib > 0:
            disk_size = int(mib) * 1024 * 1024
        folder = data.get("DataFolder") or data.get("dataFolder")
        if isinstance(folder, str) and folder:
            cand = Path(os.path.expanduser(folder)) / "Docker.raw"
            if cand.is_file():
                raw_path = cand
        break
    return (raw_path if raw_path.is_file() else None), disk_size


def docker_free_space(
    *,
    docker_bin: str = "docker",
    info: Mapping[str, Any] | None = None,
    platform: str = sys.platform,
) -> dict[str, Any]:
    """Free space for new images: ``{"free_bytes", "source", "reliability"}``.

    - Docker Desktop on macOS: the data root is inside ``Docker.raw``. Free space is
      the smaller of (configured disk size - space allocated to ``Docker.raw``) and the
      free space of the host volume holding it. Approximate: space freed inside the VM
      is returned to the host only after it is trimmed, so this can under-report.
    - Otherwise, when ``DockerRootDir`` exists on this machine: its filesystem's free
      space (exact).
    - Otherwise unknown (``free_bytes`` is ``None``).
    """
    info = dict(info) if info is not None else _docker_info(docker_bin)
    os_name = str(info.get("OperatingSystem") or "")
    if platform == "darwin" and "Docker Desktop" in os_name:
        raw, disk_size = _docker_desktop_raw()
        if raw is not None:
            st = raw.stat()
            allocated = int(getattr(st, "st_blocks", 0)) * 512
            limit = disk_size or int(st.st_size)
            vm_free = max(0, limit - allocated)
            host_free = shutil.disk_usage(raw.parent).free
            return {
                "free_bytes": min(vm_free, host_free),
                "source": f"Docker Desktop disk image {raw} (limit {limit / GB:.0f} GB, allocated "
                f"{allocated / GB:.0f} GB; host volume free {host_free / GB:.0f} GB)",
                "reliability": "approximate: space freed inside the VM is returned only after it is "
                "trimmed, so free space may be under-reported",
            }
    root = info.get("DockerRootDir")
    if isinstance(root, str) and root and Path(root).is_dir() and "Docker Desktop" not in os_name:
        return {
            "free_bytes": shutil.disk_usage(root).free,
            "source": f"filesystem of DockerRootDir {root}",
            "reliability": "exact",
        }
    return {
        "free_bytes": None,
        "source": "unknown (Docker's data root is not reachable from this machine)",
        "reliability": "unknown: pass --free-gb to set it",
    }


def average_image_bytes(*, docker_bin: str = "docker") -> tuple[float, str]:
    """Average unique size of local SWE-bench images, or the measured default."""
    try:
        res = _run(
            [docker_bin, "system", "df", "-v", "--format", "{{json .Images}}"], timeout=300.0
        )
        rows = json.loads(res.stdout.strip() or "[]") if res.returncode == 0 else []
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        rows = []
    sizes: list[float] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, Mapping) or SWEBENCH_IMAGE_MARKER not in str(
            row.get("Repository", "")
        ):
            continue
        b = parse_size(str(row.get("UniqueSize", "")))
        if b is not None:
            sizes.append(b)
    if len(sizes) >= MIN_LOCAL_SAMPLE:
        return sum(sizes) / len(sizes), f"mean unique size of {len(sizes)} local SWE-bench images"
    return (
        DEFAULT_AVG_IMAGE_GB * GB,
        f"default {DEFAULT_AVG_IMAGE_GB:g} GB (fewer than {MIN_LOCAL_SAMPLE} local SWE-bench images)",
    )


# ---------------------------------------------------------------------------
# Login and pull allowance
# ---------------------------------------------------------------------------


def docker_hub_logged_in(env: Mapping[str, str] | None = None) -> bool:
    """True when the Docker CLI config lists Docker Hub under ``auths``.

    Only the registry names (keys) are looked at; credential values are ignored.
    """
    env = os.environ if env is None else env
    cfg_dir = Path(env.get("DOCKER_CONFIG") or os.path.expanduser("~/.docker"))
    cfg = cfg_dir / "config.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    auths = data.get("auths") if isinstance(data, dict) else None
    if not isinstance(auths, dict):
        return False
    return any("docker.io" in str(k) for k in auths.keys())


def _parse_ratelimit_header(value: str | None) -> tuple[int | None, int | None]:
    """``"100;w=21600"`` -> ``(100, 21600)``."""
    if not value:
        return None, None
    m = re.match(r"\s*(\d+)(?:\s*;\s*w=(\d+))?", value)
    if not m:
        return None, None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) else None)


def probe_anonymous_rate_limit(timeout: float = 10.0) -> dict[str, Any] | None:
    """Ask Docker Hub for the anonymous allowance of this IP without using a pull.

    Uses Docker's documented probe (HEAD on ``ratelimitpreview/test``). The token is
    kept in memory only. Returns ``None`` when the registry did not answer or sent
    no rate-limit headers (for example, an unlimited plan).
    """
    try:
        with urllib.request.urlopen(RATE_LIMIT_PROBE_TOKEN_URL, timeout=timeout) as resp:
            token = json.loads(resp.read().decode("utf-8")).get("token")
        if not token:
            return None
        req = urllib.request.Request(
            RATE_LIMIT_PROBE_MANIFEST_URL,
            method="HEAD",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = resp.headers
    except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
        return None
    limit, window = _parse_ratelimit_header(headers.get("ratelimit-limit"))
    remaining, _ = _parse_ratelimit_header(headers.get("ratelimit-remaining"))
    if limit is None:
        return None
    return {"limit": limit, "remaining": remaining, "window_s": window or DEFAULT_PULL_WINDOW_S}


def pull_allowance(
    *,
    logged_in: bool,
    pull_limit: int | None = None,
    pull_window_s: float | None = None,
    probe: bool = True,
    probe_fn: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Return ``{"limit", "remaining", "window_s", "source"}``."""
    if pull_limit is not None:
        return {
            "limit": int(pull_limit),
            "remaining": None,
            "window_s": float(pull_window_s or DEFAULT_PULL_WINDOW_S),
            "source": "--pull-limit",
        }
    if not logged_in and probe:
        got = (probe_fn or probe_anonymous_rate_limit)()
        if got is not None:
            return {
                "limit": int(got["limit"]),
                "remaining": got.get("remaining"),
                "window_s": float(pull_window_s or got.get("window_s") or DEFAULT_PULL_WINDOW_S),
                "source": "registry rate-limit headers (anonymous probe; uses no pull)",
            }
    if logged_in:
        source = "assumed for a Docker Personal account (the probe is anonymous, so it cannot read an account's allowance)"
        limit = AUTH_PULL_LIMIT
    else:
        source = "assumed for unauthenticated pulls" + (" (registry probe failed)" if probe else "")
        limit = ANON_PULL_LIMIT
    return {
        "limit": limit,
        "remaining": None,
        "window_s": float(pull_window_s or DEFAULT_PULL_WINDOW_S),
        "source": source,
    }


def windows_needed(hub_missing: int, *, limit: int, remaining: int | None) -> int:
    """Allowance windows needed to pull ``hub_missing`` images (the current one counts)."""
    if hub_missing <= 0:
        return 0
    now = limit if remaining is None else max(0, remaining)
    if hub_missing <= now:
        return 1
    return 1 + math.ceil((hub_missing - now) / max(1, limit))


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def preflight(
    images: Sequence[str],
    *,
    proxy_image: str | None = None,
    docker_bin: str = "docker",
    avg_image_gb: float | None = None,
    free_gb: float | None = None,
    pull_limit: int | None = None,
    pull_window_s: float | None = None,
    probe: bool = True,
    probe_fn: Callable[[], dict[str, Any] | None] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect the preflight figures. Pulls nothing."""
    wanted = list(dict.fromkeys([*images, *([proxy_image] if proxy_image else [])]))
    local = list_local_images(wanted, docker_bin=docker_bin)
    missing = [img for img in wanted if img not in local]
    hub_missing = [img for img in missing if is_docker_hub_image(img)]

    report: dict[str, Any] = {
        "images": len(wanted),
        "local": len(local),
        "missing": len(missing),
        "missing_docker_hub": len(hub_missing),
    }
    if not missing:
        return report

    if avg_image_gb is not None:
        avg_bytes, avg_source = float(avg_image_gb) * GB, "--avg-image-gb"
    else:
        avg_bytes, avg_source = average_image_bytes(docker_bin=docker_bin)
    need = len(missing) * avg_bytes * CONTAINERD_OVERHEAD
    if free_gb is not None:
        space = {"free_bytes": float(free_gb) * GB, "source": "--free-gb", "reliability": "given"}
    else:
        space = docker_free_space(docker_bin=docker_bin)
    free = space["free_bytes"]

    logged_in = docker_hub_logged_in(env)
    allowance = pull_allowance(
        logged_in=logged_in,
        pull_limit=pull_limit,
        pull_window_s=pull_window_s,
        probe=probe,
        probe_fn=probe_fn,
    )
    fits_now = (
        allowance["limit"]
        if allowance["remaining"] is None
        else max(0, int(allowance["remaining"]))
    )
    report.update(
        {
            "avg_image_gb": round(avg_bytes / GB, 3),
            "avg_image_source": avg_source,
            "overhead_factor": CONTAINERD_OVERHEAD,
            "estimated_need_gb": round(need / GB, 1),
            "free_gb": None if free is None else round(free / GB, 1),
            "free_space_source": space["source"],
            "free_space_reliability": space["reliability"],
            "space_short": (free is not None and need > free),
            "docker_hub_logged_in": logged_in,
            "pull_limit": allowance["limit"],
            "pull_remaining": allowance["remaining"],
            "pull_window_hours": round(allowance["window_s"] / 3600, 2),
            "pull_allowance_source": allowance["source"],
            "fits_in_current_window": min(len(hub_missing), fits_now),
            "windows_needed": windows_needed(
                len(hub_missing), limit=allowance["limit"], remaining=allowance["remaining"]
            ),
        }
    )
    return report


def format_preflight(report: Mapping[str, Any]) -> list[str]:
    """Human-readable preflight lines (stderr)."""
    lines = [
        f"[preflight] images: {report['images']} wanted, {report['local']} local, "
        f"{report['missing']} missing ({report['missing_docker_hub']} from Docker Hub)"
    ]
    if not report["missing"]:
        return lines
    free = "unknown" if report["free_gb"] is None else f"{report['free_gb']} GB"
    lines.append(
        f"[preflight] space: need ~{report['estimated_need_gb']} GB "
        f"({report['missing']} x {report['avg_image_gb']} GB x {report['overhead_factor']}; "
        f"average from {report['avg_image_source']}), free {free}"
    )
    lines.append(
        f"[preflight] free space from {report['free_space_source']} ({report['free_space_reliability']})"
    )
    remaining = (
        "" if report["pull_remaining"] is None else f", {report['pull_remaining']} remaining now"
    )
    lines.append(
        f"[preflight] Docker Hub: logged in: {'yes' if report['docker_hub_logged_in'] else 'no'}; "
        f"allowance {report['pull_limit']} pulls per {report['pull_window_hours']:g} h{remaining} "
        f"({report['pull_allowance_source']})"
    )
    lines.append(
        f"[preflight] {report['fits_in_current_window']} of {report['missing_docker_hub']} Docker Hub "
        f"pull(s) fit in the current window; the whole set needs {report['windows_needed']} window(s)"
    )
    if report["windows_needed"] > 1:
        lines.append(
            "[preflight] WARNING: the pulls exceed the allowance; `pull` will wait through HTTP 429 "
            "(see --max-rate-limit-wait) or stop with a time to resume"
        )
    if not report["docker_hub_logged_in"] and report["missing_docker_hub"]:
        lines.append(
            "[preflight] Recommend `docker login` (raises the allowance for a Personal account)"
        )
    if report["space_short"]:
        lines.append(
            f"[preflight] ERROR: not enough space: need ~{report['estimated_need_gb']} GB, free {free}. "
            "Free space (docker image prune, docker builder prune) or pass --force"
        )
    elif report["free_gb"] is None:
        lines.append("[preflight] WARNING: free space unknown; pass --free-gb to check it")
    return lines


# ---------------------------------------------------------------------------
# Pulling with shared rate-limit backoff
# ---------------------------------------------------------------------------


class RateLimitGate:
    """Backoff shared by all pull workers.

    The first worker to hit HTTP 429 schedules a resume time; workers that hit it while
    a resume time is pending reuse it instead of stacking their own, and every worker
    waits for it before its next pull. The step doubles on each new 429 (capped) and
    resets after a successful pull. Once the total wait would exceed ``max_total_s``
    the gate gives up and no further pulls start.
    """

    def __init__(
        self,
        *,
        initial_s: float = DEFAULT_RATE_LIMIT_WAIT_S,
        max_step_s: float = DEFAULT_RATE_LIMIT_MAX_STEP_S,
        max_total_s: float = DEFAULT_PULL_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._lock = threading.Lock()
        self._initial = max(0.0, float(initial_s))
        self._step = self._initial
        self._max_step = max(self._initial, float(max_step_s))
        self._max_total = float(max_total_s)
        self._clock = clock
        self._sleep = sleep
        self._resume_at = 0.0
        self._waited = 0.0
        self.gave_up = False
        self.next_try_after_s: float | None = None
        self.hits = 0

    def wait_turn(self) -> None:
        while True:
            with self._lock:
                delay = self._resume_at - self._clock()
            if delay <= 0 or self.gave_up:
                return
            self._sleep(min(delay, 1.0))

    def hit(self) -> bool:
        """Record a 429. Returns False when the gate has given up."""
        with self._lock:
            self.hits += 1
            now = self._clock()
            if self._resume_at > now:
                return not self.gave_up
            step = self._step
            if self._waited + step > self._max_total:
                self.gave_up = True
                self.next_try_after_s = step
                return False
            self._resume_at = now + step
            self._waited += step
            self._step = min(self._step * 2 if self._step else self._initial, self._max_step)
            return True

    def success(self) -> None:
        with self._lock:
            self._step = self._initial


def pull_images(
    images: Sequence[str],
    *,
    platform: str,
    max_workers: int = 4,
    docker_bin: str = "docker",
    proxy_image: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    rate_limit_wait_s: float = DEFAULT_RATE_LIMIT_WAIT_S,
    max_rate_limit_wait_s: float = DEFAULT_PULL_WINDOW_S,
    gate: RateLimitGate | None = None,
) -> dict[str, Any]:
    """Pull missing images; a failed pull does not abort the others.

    Returns ``{"total", "cached", "pulled"}`` (plus ``"proxy_image"``) exactly as before
    when everything succeeds. When some images fail, adds ``"failed"`` (list of
    ``{"image", "reason", "error"}``) and, if the rate-limit wait was exhausted,
    ``"resume_after"`` (local ``HH:MM``).
    """
    unique_images = list(dict.fromkeys(images))
    stats: dict[str, Any] = {"total": len(unique_images), "cached": 0, "pulled": 0}
    gate = gate or RateLimitGate(
        initial_s=rate_limit_wait_s,
        max_step_s=max(
            rate_limit_wait_s, min(DEFAULT_RATE_LIMIT_MAX_STEP_S, max_rate_limit_wait_s)
        ),
        max_total_s=max_rate_limit_wait_s,
    )
    failures: list[dict[str, str]] = []
    fail_lock = threading.Lock()

    def _pull(img: str, cmd: list[str], label: str) -> str:
        chk = subprocess.run(
            [docker_bin, "image", "inspect", img], capture_output=True, check=False
        )
        if chk.returncode == 0:
            return "cached"
        attempts = 0
        while True:
            gate.wait_turn()
            if gate.gave_up:
                with fail_lock:
                    failures.append(
                        {
                            "image": img,
                            "reason": "rate_limited",
                            "error": "not attempted: rate-limit wait exhausted",
                        }
                    )
                return "failed"
            print(f"[pull] Pulling {label}...", file=sys.stderr, flush=True)
            res = subprocess.run(cmd, stdout=None, stderr=subprocess.PIPE, text=True, check=False)
            err = (res.stderr or "").strip()
            if res.returncode == 0:
                gate.success()
                return "pulled"
            if err:
                print(err, file=sys.stderr, flush=True)
            if is_rate_limit_error(err):
                attempts += 1
                if attempts > max_retries or not gate.hit():
                    with fail_lock:
                        failures.append(
                            {"image": img, "reason": "rate_limited", "error": _last_line(err)}
                        )
                    return "failed"
                _log(
                    f"[pull] rate limited on {img}; retry {attempts}/{max_retries} after the shared backoff"
                )
                continue
            with fail_lock:
                failures.append(
                    {
                        "image": img,
                        "reason": "error",
                        "error": _last_line(err) or f"exit {res.returncode}",
                    }
                )
            return "failed"

    def _ensure(img: str) -> str:
        return _pull(img, [docker_bin, "pull", "--platform", platform, img], f"{img} ({platform})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        for result in ex.map(_ensure, unique_images):
            if result != "failed":
                stats[result] += 1

    if proxy_image:
        result = _pull(
            proxy_image, [docker_bin, "pull", proxy_image], f"native proxy image {proxy_image}"
        )
        if result != "failed":
            stats["proxy_image"] = {"image": proxy_image, "status": result}
        else:
            stats["proxy_image"] = {"image": proxy_image, "status": "failed"}

    if failures:
        stats["failed"] = sorted(failures, key=lambda f: f["image"])
        if gate.gave_up:
            wait = gate.next_try_after_s or DEFAULT_RATE_LIMIT_WAIT_S
            resume = datetime.now() + timedelta(seconds=wait)
            stats["resume_after"] = resume.strftime("%H:%M")
    return stats


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def format_failures(stats: Mapping[str, Any]) -> list[str]:
    failed = stats.get("failed") or []
    if not failed:
        return []
    lines = [f"[pull] ERROR: {len(failed)} image(s) not pulled:"]
    lines += [f"[pull]   {f['image']}: {f['reason']} ({f['error']})" for f in failed]
    if stats.get("resume_after"):
        lines.append(
            f"[pull] Docker Hub rate limit: stopped waiting. Run `pull` again after {stats['resume_after']} "
            "(images already pulled are kept)."
        )
    else:
        lines.append("[pull] Run `pull` again to retry them (images already pulled are kept).")
    return lines
