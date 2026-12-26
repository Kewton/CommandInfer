#!/bin/sh
# Example "command" provider script for CommandInfer.
#
# This is a local fake cloud used by examples/providers/example-cloud.yaml. It
# starts a tiny local OpenAI-compatible HTTP server, records instance state as
# JSON files, and implements provision/status/terminate as subcommands. Replace
# this script (and the YAML commands) with your cloud CLI or shell script; keep
# the same output contract:
#   provision -> last non-empty stdout line is JSON
#                {"instance_id", "endpoint_url", "hourly_cost_usd"?, "api_key_env"?}
#   status    -> last non-empty stdout line is JSON {"status": "running"|...}
#   terminate -> stops/deletes the instance; may exit non-zero when the
#                subsequent status reports terminated/not_found
set -eu

PYCODE=$(cat <<'PY'
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path


def state_dir():
    raw = os.environ.get("EXAMPLE_CLOUD_STATE_DIR") or str(
        Path.home() / ".cache" / "commandinfer" / "example-cloud"
    )
    path = Path(raw).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_state(instance_id):
    path = state_dir() / f"{instance_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def validate_instance_id(instance_id):
    if not instance_id or instance_id.startswith("-"):
        return False
    if "/" in instance_id or "\\" in instance_id or ".." in instance_id:
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in instance_id)


def write_state(instance_id, data):
    (state_dir() / f"{instance_id}.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop_server(state):
    pid = state.get("server_pid") if state else None
    if isinstance(pid, int):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def start_server(port, model):
    code = os.environ.get("EXAMPLE_CLOUD_PYCODE") or ""
    proc = subprocess.Popen(
        [sys.executable, "-c", code, "serve", str(port), model],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc.pid
        except OSError:
            time.sleep(0.05)
    raise SystemExit("example cloud HTTP server did not start")


def serve(port, model):
    import socketserver
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps(
                    {"object": "list", "data": [{"id": model}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                body = b"vllm:generation_tokens_total 0\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    class Server(ThreadingHTTPServer):
        def server_bind(self):
            # HTTPServer.server_bind() does a reverse lookup, which can block for a
            # long time (about 35 s on macOS).
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    Server(("127.0.0.1", port), Handler).serve_forever()


def parse_option(argv, name, default=None):
    if name in argv:
        index = argv.index(name)
        if index + 1 < len(argv):
            return argv[index + 1]
    return default


def provision(argv):
    gpu = parse_option(argv, "--gpu-type", "unknown")
    model_id = parse_option(argv, "--model-id", "unknown")
    served = parse_option(argv, "--served-model-name", model_id)
    max_runtime = parse_option(argv, "--max-runtime-seconds", "3600")
    instance_id = f"example-{uuid.uuid4().hex[:12]}"
    port = free_port()
    server_pid = start_server(port, served)
    write_state(
        instance_id,
        {
            "instance_id": instance_id,
            "status": "running",
            "server_pid": server_pid,
            "port": port,
            "gpu_type": gpu,
            "model_id": model_id,
            "max_runtime_seconds": max_runtime,
        },
    )
    hourly = os.environ.get("EXAMPLE_CLOUD_HOURLY_COST_USD")
    payload = {
        "instance_id": instance_id,
        "endpoint_url": f"http://127.0.0.1:{port}/v1",
    }
    if hourly:
        payload["hourly_cost_usd"] = float(hourly)
    print(json.dumps(payload), flush=True)
    return 0


def status(argv):
    instance_id = argv[0] if argv else ""
    if not validate_instance_id(instance_id):
        print("invalid instance id", file=sys.stderr)
        return 2
    state = read_state(instance_id)
    print(json.dumps({"status": state.get("status", "running") if state else "not_found"}))
    return 0


def terminate(argv):
    instance_id = argv[0] if argv else ""
    if not validate_instance_id(instance_id):
        print("invalid instance id", file=sys.stderr)
        return 2
    state = read_state(instance_id)
    if state is not None:
        stop_server(state)
        state["status"] = "terminated"
        write_state(instance_id, state)
    return 0


def main():
    if len(sys.argv) < 2:
        return 2
    command = sys.argv[1]
    argv = sys.argv[2:]
    if command == "provision":
        return provision(argv)
    if command == "status":
        return status(argv)
    if command == "terminate":
        return terminate(argv)
    if command == "serve":
        serve(int(argv[0]), argv[1])
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
PY
)
export EXAMPLE_CLOUD_PYCODE="$PYCODE"
exec python3 -c "$PYCODE" "$@"
