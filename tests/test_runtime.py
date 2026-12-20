"""Unit tests for llm-jp-4.1-33b config, parser args, and runtime/entrypoint.sh."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from commandinfer.providers.base import build_vllm_args, load_model_config

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = REPO_ROOT / "runtime" / "entrypoint.sh"


def test_load_llm_jp_config_and_build_vllm_args() -> None:
    cfg = load_model_config("llm-jp-4.1-33b")
    assert cfg["model"]["id"] == "InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic"
    assert cfg["hardware"]["volume_mount_path"] == "/workspace"
    assert cfg["runtime"]["port"] == 8000

    args = build_vllm_args(cfg)
    assert args[args.index("--model") + 1] == "InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic"
    assert args[args.index("--served-model-name") + 1] == "llm-jp-4.1-33b-thinking"
    # Pre-quantized FP8-Dynamic checkpoint is auto-detected by vLLM
    assert "--quantization" not in args
    assert "--enable-prefix-caching" in args
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"
    assert args[args.index("--max-num-seqs") + 1] == "24"
    assert args[args.index("--max-model-len") + 1] == "32768"
    assert "--trust-remote-code" in args
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "llmjp4"
    assert args[args.index("--tool-parser-plugin") + 1] == "llm_jp_vllm.llmjp4"
    assert args[args.index("--reasoning-parser") + 1] == "llmjp4"
    assert args[args.index("--reasoning-parser-plugin") + 1] == "llm_jp_vllm.llmjp4"


def test_entrypoint_cli_args_mode(tmp_path: Path) -> None:
    cfg = load_model_config("llm-jp-4.1-33b")
    vllm_args = build_vllm_args(cfg)

    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "ENTRYPOINT_DRY_RUN": "1",
    }
    result = subprocess.run(
        ["bash", str(ENTRYPOINT), *vllm_args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert lines[:2] == ["vllm", "serve"]
    assert lines[2:] == vllm_args
    assert (tmp_path / "hf").is_dir()


def test_entrypoint_env_var_mode(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "ENTRYPOINT_DRY_RUN": "1",
        "MODEL_ID": "llm-jp/llm-jp-4.1-33b-thinking",
        "SERVED_MODEL_NAME": "llm-jp-4.1-33b-thinking",
        "QUANTIZATION": "fp8",
        "PORT": "8000",
        "ENABLE_PREFIX_CACHING": "true",
        "KV_CACHE_DTYPE": "fp8",
        "MAX_NUM_SEQS": "24",
        "MAX_MODEL_LEN": "32768",
        "GPU_MEMORY_UTILIZATION": "0.92",
        "DTYPE": "auto",
        "TRUST_REMOTE_CODE": "true",
        "ENABLE_AUTO_TOOL_CHOICE": "true",
        "TOOL_CALL_PARSER": "llmjp4",
        "TOOL_PARSER_PLUGIN": "llm_jp_vllm.llmjp4",
        "REASONING_PARSER": "llmjp4",
        "REASONING_PARSER_PLUGIN": "llm_jp_vllm.llmjp4",
        "VLLM_EXTRA_ARGS": "--disable-log-requests",
    }
    result = subprocess.run(
        ["bash", str(ENTRYPOINT)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert lines[:4] == ["vllm", "serve", "--model", "llm-jp/llm-jp-4.1-33b-thinking"]
    assert "--enable-prefix-caching" in lines
    assert "--trust-remote-code" in lines
    assert "--enable-auto-tool-choice" in lines
    assert lines[lines.index("--tool-call-parser") + 1] == "llmjp4"
    assert lines[lines.index("--tool-parser-plugin") + 1] == "llm_jp_vllm.llmjp4"
    assert lines[lines.index("--reasoning-parser") + 1] == "llmjp4"
    assert lines[lines.index("--reasoning-parser-plugin") + 1] == "llm_jp_vllm.llmjp4"
    assert "--disable-log-requests" in lines


def test_entrypoint_requires_model_id_without_args(tmp_path: Path) -> None:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HF_HOME": str(tmp_path / "hf"),
        "ENTRYPOINT_DRY_RUN": "1",
    }
    result = subprocess.run(
        ["bash", str(ENTRYPOINT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "MODEL_ID" in result.stderr
