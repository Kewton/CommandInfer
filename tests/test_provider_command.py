"""State-file safety and concurrency tests."""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

import pytest

from commandinfer import cli


def test_concurrent_state_updates_preserve_other_ids_and_lock_times_out(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "concurrent.json"
    cli.save_state(state_file, {"keep": {"instance_id": "keep"}})

    def _update(instance_id: str) -> None:
        cli.update_state(
            state_file,
            lambda state: state.__setitem__(
                instance_id, {"instance_id": instance_id, "in_use_by": "batch"}
            ),
        )

    import threading

    threads = [threading.Thread(target=_update, args=(f"id-{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state = cli.load_state(state_file)
    assert "keep" in state
    assert {f"id-{i}" for i in range(4)} <= set(state)

    # A corrupt state file is never treated as empty and overwritten.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(cli.StateFileError):
        cli.update_state(corrupt, lambda state: state.update({"x": {"instance_id": "x"}}))
    assert corrupt.read_text(encoding="utf-8") == "{not json"


def test_state_lock_timeout_is_configurable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    state_file = tmp_path / "locked.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_file.with_name(state_file.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(cli, "STATE_LOCK_TIMEOUT_SECONDS", 0.05)
        with pytest.raises(TimeoutError):
            with cli._state_lock(state_file):
                pass
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_state_file_concurrent_processes_preserve_all_ids(tmp_path: Path) -> None:
    import subprocess

    worker = tmp_path / "state_worker.py"
    worker.write_text(
        textwrap.dedent(
            """
            import sys
            from pathlib import Path
            from commandinfer import cli

            state_file = Path(sys.argv[1])
            instance_id = sys.argv[2]

            def _mutate(state):
                state[instance_id] = {
                    "instance_id": instance_id,
                    "provider": "runpod",
                }

            sys.stdout.write("ready\\n")
            sys.stdout.flush()
            sys.stdin.readline()
            cli.update_state(state_file, _mutate)
            """
        ).lstrip(),
        encoding="utf-8",
    )
    state_file = tmp_path / "multi_process.json"
    cli.save_state(state_file, {"existing": {"instance_id": "existing", "provider": "runpod"}})

    for round_index in range(3):
        ids = [f"proc-{round_index}-a", f"proc-{round_index}-b"]
        procs = [
            subprocess.Popen(
                [sys.executable, str(worker), str(state_file), instance_id],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for instance_id in ids
        ]
        try:
            for proc in procs:
                ready = proc.stdout.readline() if proc.stdout is not None else ""
                assert ready == "ready\n", proc.stderr.read() if proc.stderr else ""
            assert all(proc.stdin is not None for proc in procs)
            for proc in procs:
                proc.stdin.write("go\n")
                proc.stdin.flush()
                proc.stdin.close()
            for proc in procs:
                rc = proc.wait(timeout=30)
                stderr = proc.stderr.read() if proc.stderr is not None else ""
                assert rc == 0, stderr
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    state = cli.load_state(state_file)
    expected = {"existing", "proc-0-a", "proc-0-b", "proc-1-a", "proc-1-b", "proc-2-a", "proc-2-b"}
    assert set(state) == expected
