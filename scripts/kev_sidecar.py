#!/usr/bin/env python3
"""Managed CommandKev (`kev serve`) Fast Signal Lane sidecar helper for CommandInfer."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class KevSidecarHandle:
    proc: subprocess.Popen[Any]
    base_url: str
    log_path: Path | None = None
    _log_fp: Any = None


def wait_for_kev_ready(base_url: str, *, timeout_s: float = 90.0) -> dict[str, Any]:
    """Poll `GET /v1/kev/health` until `kev serve` finishes lifespan `warmup()`."""
    url = f"{base_url.rstrip('/')}/v1/kev/health"
    deadline = time.monotonic() + float(timeout_s)
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.3)
    raise TimeoutError(
        f"CommandKev sidecar at {url} did not become ready within {timeout_s}s: {last_err}"
    )


def fetch_kev_metrics(base_url: str, *, timeout_s: float = 3.0) -> dict[str, Any]:
    """Fetch live telemetry from `GET /v1/kev/metrics`."""
    url = f"{base_url.rstrip('/')}/v1/kev/metrics"
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_kev_sidecar(
    *,
    kev_bin: str | Path,
    config_path: str | Path,
    weights_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 18081,
    mode: str = "active",
    log_path: Path | None = None,
    ready_timeout_s: float = 90.0,
) -> KevSidecarHandle:
    """Spawn `kev serve` and wait until `warmup()` completes and `/v1/kev/health` returns 200."""
    cmd = [
        str(kev_bin),
        "serve",
        "--config",
        str(config_path),
        "--weights",
        str(weights_path),
        "--mode",
        mode,
        "--host",
        host,
        "--port",
        str(int(port)),
    ]
    log_fp = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fp = log_path.open("w", encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        stdout=log_fp if log_fp is not None else subprocess.DEVNULL,
        stderr=subprocess.STDOUT if log_fp is not None else subprocess.DEVNULL,
    )
    base_url = f"http://{host}:{int(port)}"
    handle = KevSidecarHandle(proc=proc, base_url=base_url, log_path=log_path, _log_fp=log_fp)
    try:
        wait_for_kev_ready(base_url, timeout_s=ready_timeout_s)
    except Exception:
        stop_kev_sidecar(handle)
        raise
    return handle


def stop_kev_sidecar(handle: KevSidecarHandle | None) -> None:
    """Terminate the managed `kev serve` process cleanly."""
    if handle is None:
        return
    try:
        if handle.proc.poll() is None:
            handle.proc.terminate()
            try:
                handle.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                handle.proc.kill()
                handle.proc.wait(timeout=5.0)
    finally:
        if handle._log_fp is not None:
            try:
                handle._log_fp.close()
            except Exception:
                pass
