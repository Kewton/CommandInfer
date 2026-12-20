"""Tests for `swebench_eval.py pull` preflight and HTTP 429 handling (Issue #25).

Most tests drive `swebench_eval.main(["pull", ...])` against a fake `docker`
executable that keeps its state (local images, pull outcomes, call log) in files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import swebench_eval, swebench_pull

ORIGINAL_PROBE = swebench_pull.probe_anonymous_rate_limit

FAKE_DOCKER = r"""
import fcntl, json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
# Parallel pull workers run several copies of this script at once. Hold an
# exclusive lock for the whole call so one copy never reads state.json while
# another is rewriting it, or overwrites another's update. Released on exit.
_lock = (here / "state.lock").open("a")
fcntl.flock(_lock, fcntl.LOCK_EX)
state_path = here / "state.json"
state = json.loads(state_path.read_text())
args = sys.argv[1:]
with (here / "calls.jsonl").open("a") as f:
    f.write(json.dumps(args) + "\n")

def save():
    state_path.write_text(json.dumps(state))

if args[:2] == ["image", "ls"]:
    print("\n".join(state["local"]))
    sys.exit(0)
if args[:2] == ["image", "inspect"]:
    sys.exit(0 if args[-1] in state["local"] else 1)
if args[:1] == ["info"]:
    print(json.dumps(state["info"]))
    sys.exit(0)
if args[:2] == ["system", "df"]:
    print(json.dumps(state.get("df_images", [])))
    sys.exit(0)
if args[:1] == ["pull"]:
    img = args[-1]
    plan = state.setdefault("plan", {}).get(img) or ["ok"]
    outcome = plan.pop(0) if len(plan) > 1 else plan[0]
    save()
    if outcome == "ok":
        state["local"].append(img)
        save()
        print(f"latest: Pulling from {img}")
        sys.exit(0)
    if outcome == "429":
        print("Error response from daemon: toomanyrequests: You have reached your unauthenticated pull rate limit.", file=sys.stderr)
        sys.exit(1)
    print("Error response from daemon: manifest unknown", file=sys.stderr)
    sys.exit(1)
print("unexpected " + " ".join(args), file=sys.stderr)
sys.exit(3)
"""


class FakeDocker:
    def __init__(
        self, tmp_path: Path, *, local: list[str], plan: dict[str, list[str]] | None = None
    ) -> None:
        self.dir = tmp_path / "fake_docker"
        self.dir.mkdir()
        (self.dir / "fake_docker.py").write_text(FAKE_DOCKER, encoding="utf-8")
        self.bin = self.dir / "docker"
        self.bin.write_text(
            f'#!/bin/sh\nexec {sys.executable} {self.dir / "fake_docker.py"} "$@"\n',
            encoding="utf-8",
        )
        self.bin.chmod(0o755)
        root = tmp_path / "docker_root"
        root.mkdir()
        self.state = {
            "local": list(local),
            "plan": plan or {},
            "info": {"OperatingSystem": "Ubuntu 24.04", "DockerRootDir": str(root)},
            "df_images": [
                {
                    "Repository": f"swebench/sweb.eval.x86_64.local{i}",
                    "UniqueSize": "2GB",
                    "Size": "4GB",
                }
                for i in range(3)
            ],
        }
        self._save()

    def _save(self) -> None:
        (self.dir / "state.json").write_text(json.dumps(self.state), encoding="utf-8")

    def calls(self) -> list[list[str]]:
        p = self.dir / "calls.jsonl"
        return (
            [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            if p.exists()
            else []
        )

    def pulls(self) -> list[str]:
        return [c[-1] for c in self.calls() if c[:1] == ["pull"]]


def _dataset(tmp_path: Path, n: int) -> tuple[Path, list[str]]:
    items = [
        {
            "instance_id": f"django__django-{10000 + i}",
            "repo": "django/django",
            "base_commit": "a",
            "problem_statement": "x",
        }
        for i in range(n)
    ]
    ds = tmp_path / "ds.jsonl"
    ds.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    return ds, [swebench_eval.resolve_instance_image(it) for it in items]


@pytest.fixture(autouse=True)
def _no_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "docker_config"
    cfg.mkdir()
    (cfg / "config.json").write_text(json.dumps({"auths": {}}), encoding="utf-8")
    monkeypatch.setenv("DOCKER_CONFIG", str(cfg))
    # Never contact the registry from tests.
    monkeypatch.setattr(swebench_pull, "probe_anonymous_rate_limit", lambda timeout=10.0: None)


def _pull(docker: FakeDocker, ds: Path, *extra: str) -> int:
    return swebench_eval.main(
        [
            "pull",
            "--dataset",
            str(ds),
            "--docker-bin",
            str(docker.bin),
            "--rate-limit-wait",
            "0.05",
            *extra,
        ]
    )


def test_preflight_only_reports_figures_and_pulls_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 1
    ds, images = _dataset(tmp_path, 3)
    docker = FakeDocker(tmp_path, local=[images[0]])
    rc = _pull(docker, ds, "--preflight-only", "--isolate-network")
    out, err = capsys.readouterr()
    assert rc == 0
    rep = json.loads(out)
    assert rep["images"] == 4  # 3 task images + proxy image
    assert rep["missing"] == 3 and rep["missing_docker_hub"] == 3
    assert rep["avg_image_gb"] == 2.0 and "3 local SWE-bench images" in rep["avg_image_source"]
    assert rep["estimated_need_gb"] == round(3 * 2.0 * 1.35, 1)
    assert rep["free_gb"] is not None and rep["free_space_reliability"] == "exact"
    assert rep["docker_hub_logged_in"] is False
    assert rep["pull_limit"] == 100 and rep["pull_window_hours"] == 6
    assert rep["windows_needed"] == 1
    assert docker.pulls() == []
    assert "[preflight] images: 4 wanted, 1 local, 3 missing" in err
    assert "free space from filesystem of DockerRootDir" in err
    assert "logged in: no; allowance 100 pulls per 6 h" in err
    assert "Recommend `docker login`" in err


def test_preflight_over_allowance_warns_two_windows_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 1b
    ds, _images = _dataset(tmp_path, 250)
    docker = FakeDocker(tmp_path, local=[])
    rc = _pull(docker, ds, "--preflight-only", "--pull-limit", "200", "--free-gb", "100000")
    out, err = capsys.readouterr()
    assert rc == 0
    rep = json.loads(out)
    assert rep["missing_docker_hub"] == 250
    assert rep["pull_limit"] == 200 and rep["pull_allowance_source"] == "--pull-limit"
    assert rep["fits_in_current_window"] == 200
    assert rep["windows_needed"] == 2
    assert (
        "200 of 250 Docker Hub pull(s) fit in the current window; the whole set needs 2 window(s)"
        in err
    )
    assert "WARNING: the pulls exceed the allowance" in err
    assert docker.pulls() == []


def test_preflight_space_short_stops_before_pulling_and_force_continues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 2
    ds, images = _dataset(tmp_path, 2)
    docker = FakeDocker(tmp_path, local=[])
    rc = _pull(docker, ds, "--free-gb", "1")
    err = capsys.readouterr().err
    assert rc == 1
    assert docker.pulls() == []
    assert "ERROR: not enough space: need ~5.4 GB, free 1.0 GB" in err

    rc2 = _pull(docker, ds, "--free-gb", "1", "--force")
    out = capsys.readouterr().out
    assert rc2 == 0
    assert sorted(docker.pulls()) == sorted(images)
    assert json.loads(out[out.index("{") :]) == {"total": 2, "cached": 0, "pulled": 2}


def test_rate_limited_image_is_retried_and_others_continue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 3
    ds, images = _dataset(tmp_path, 3)
    docker = FakeDocker(tmp_path, local=[], plan={images[1]: ["429", "429", "ok"]})
    rc = _pull(docker, ds, "--free-gb", "1000", "--workers", "3")
    out, err = capsys.readouterr()
    assert rc == 0
    pulls = docker.pulls()
    assert pulls.count(images[1]) == 3
    assert pulls.count(images[0]) == 1 and pulls.count(images[2]) == 1
    stats = json.loads(out[out.index("{\n") :])
    assert stats == {"total": 3, "cached": 0, "pulled": 3}
    assert "rate limited on" in err and "retry 1/8" in err


def test_failed_images_are_listed_and_exit_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 4
    ds, images = _dataset(tmp_path, 4)
    docker = FakeDocker(tmp_path, local=[images[3]], plan={images[0]: ["err"], images[1]: ["429"]})
    rc = _pull(docker, ds, "--free-gb", "1000", "--max-retries", "1")
    out, err = capsys.readouterr()
    assert rc == 1
    stats = json.loads(out[out.index("{\n") :])
    assert stats["pulled"] == 1 and stats["cached"] == 1
    failed = {f["image"]: f["reason"] for f in stats["failed"]}
    assert failed == {images[0]: "error", images[1]: "rate_limited"}
    assert docker.pulls().count(images[1]) == 2  # first try + one retry
    assert "[pull] ERROR: 2 image(s) not pulled:" in err
    assert images[0] in err and images[1] in err
    assert "Run `pull` again" in err


def test_rate_limit_wait_exhausted_reports_resume_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds, images = _dataset(tmp_path, 2)
    docker = FakeDocker(tmp_path, local=[], plan={img: ["429"] for img in images})
    rc = _pull(
        docker,
        ds,
        "--free-gb",
        "1000",
        "--workers",
        "1",
        "--rate-limit-wait",
        "0.2",
        "--max-rate-limit-wait",
        "0.1",
    )
    out, err = capsys.readouterr()
    assert rc == 1
    stats = json.loads(out[out.index("{\n") :])
    assert len(stats["failed"]) == 2
    assert stats["resume_after"]
    assert f"Run `pull` again after {stats['resume_after']}" in err
    # The gate gave up after the first 429: the second image was not attempted.
    assert docker.pulls() == [images[0]]


def test_all_local_keeps_todays_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # AC 5
    ds, images = _dataset(tmp_path, 2)
    docker = FakeDocker(tmp_path, local=list(images))
    rc = _pull(docker, ds)
    out, err = capsys.readouterr()
    assert rc == 0
    assert json.loads(out) == {"total": 2, "cached": 2, "pulled": 0}
    assert "[preflight]" not in err
    assert docker.pulls() == []
    assert not any(c[:1] in (["info"], ["system"]) for c in docker.calls())


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def test_windows_needed_and_helpers() -> None:
    assert swebench_pull.windows_needed(0, limit=100, remaining=None) == 0
    assert swebench_pull.windows_needed(250, limit=200, remaining=None) == 2
    assert swebench_pull.windows_needed(100, limit=100, remaining=100) == 1
    assert swebench_pull.windows_needed(100, limit=100, remaining=20) == 2
    assert swebench_pull.windows_needed(400, limit=100, remaining=0) == 5
    assert swebench_pull.is_docker_hub_image("swebench/sweb.eval.x86_64.a:latest")
    assert swebench_pull.is_docker_hub_image("python:3.12-slim")
    assert not swebench_pull.is_docker_hub_image("ghcr.io/x/y:1")
    assert not swebench_pull.is_docker_hub_image("localhost:5000/x")
    assert swebench_pull.parse_size("1.801GB") == pytest.approx(1.801e9)
    assert swebench_pull.parse_size("261MB") == pytest.approx(261e6)
    assert swebench_pull.parse_size("0B") == 0
    assert swebench_pull.parse_size("N/A") is None
    assert swebench_pull.is_rate_limit_error(
        "toomanyrequests: You have reached your pull rate limit"
    )
    assert not swebench_pull.is_rate_limit_error("manifest unknown")
    assert swebench_pull._parse_ratelimit_header("100;w=21600") == (100, 21600)
    assert swebench_pull._parse_ratelimit_header("76;w=3600") == (76, 3600)


def test_login_detection_uses_registry_names_only(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.json").write_text(
        json.dumps({"auths": {"https://index.docker.io/v1/": {}}, "credsStore": "osxkeychain"}),
        encoding="utf-8",
    )
    assert swebench_pull.docker_hub_logged_in({"DOCKER_CONFIG": str(cfg)}) is True
    (cfg / "config.json").write_text(json.dumps({"auths": {"ghcr.io": {}}}), encoding="utf-8")
    assert swebench_pull.docker_hub_logged_in({"DOCKER_CONFIG": str(cfg)}) is False
    assert swebench_pull.docker_hub_logged_in({"DOCKER_CONFIG": str(tmp_path / "none")}) is False


def test_pull_allowance_sources() -> None:
    probe = lambda: {"limit": 100, "remaining": 40, "window_s": 3600}  # noqa: E731
    got = swebench_pull.pull_allowance(logged_in=False, probe_fn=probe)
    assert (got["limit"], got["remaining"], got["window_s"]) == (100, 40, 3600)
    assert "probe" in got["source"]
    got = swebench_pull.pull_allowance(logged_in=True, probe_fn=probe)
    assert (got["limit"], got["remaining"]) == (200, None) and "Personal" in got["source"]
    got = swebench_pull.pull_allowance(logged_in=False, probe_fn=lambda: None)
    assert got["limit"] == 100 and "probe failed" in got["source"]
    got = swebench_pull.pull_allowance(
        logged_in=False, pull_limit=500, pull_window_s=7200, probe_fn=probe
    )
    assert (got["limit"], got["window_s"], got["source"]) == (500, 7200, "--pull-limit")


def test_rate_limit_gate_shares_one_backoff_across_workers() -> None:
    now = {"t": 0.0}
    slept: list[float] = []

    def _sleep(d: float) -> None:
        slept.append(d)
        now["t"] += d

    gate = swebench_pull.RateLimitGate(
        initial_s=10, max_step_s=40, max_total_s=100, clock=lambda: now["t"], sleep=_sleep
    )
    assert gate.hit() is True  # schedules resume at t=10
    assert gate.hit() is True  # second worker during the pending wait: no new schedule
    assert gate.hit() is True
    gate.wait_turn()
    assert now["t"] == pytest.approx(10)
    assert gate.hit() is True  # next step doubles: resume at 30
    gate.wait_turn()
    assert now["t"] == pytest.approx(30)
    gate.success()  # resets the step
    assert gate.hit() is True
    gate.wait_turn()
    assert now["t"] == pytest.approx(40)
    # total scheduled so far 10 + 20 + 10 = 40; next steps 20, 40 -> 100, then 40 more exceeds 100
    assert gate.hit() is True
    gate.wait_turn()
    assert gate.hit() is True
    gate.wait_turn()
    assert gate.hit() is False and gate.gave_up
    assert gate.next_try_after_s == 40
    assert gate.hits == 8


def test_eval_pull_images_delegates_and_returns_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        swebench_eval.swebench_pull,
        "pull_images",
        lambda *a, **k: {
            "total": 1,
            "cached": 0,
            "pulled": 0,
            "failed": [{"image": "x", "reason": "error", "error": "e"}],
        },
    )
    stats = swebench_eval.pull_images(["x"])
    assert stats["failed"]


def test_probe_never_prints_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _Resp:
        def __init__(self, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
            self._body = body
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _urlopen(req: Any, timeout: float = 10.0) -> _Resp:
        if isinstance(req, str):
            return _Resp(json.dumps({"token": "SECRET-TOKEN"}).encode())
        assert req.get_method() == "HEAD"
        return _Resp(headers={"ratelimit-limit": "100;w=3600", "ratelimit-remaining": "97;w=3600"})

    monkeypatch.setattr(swebench_pull.urllib.request, "urlopen", _urlopen)
    got = ORIGINAL_PROBE()
    assert got == {"limit": 100, "remaining": 97, "window_s": 3600}
    out, err = capsys.readouterr()
    assert "SECRET-TOKEN" not in out + err
    assert "SECRET-TOKEN" not in json.dumps(got)
