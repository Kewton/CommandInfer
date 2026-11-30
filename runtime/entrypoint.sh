#!/usr/bin/env bash
# CommandInfer cloud-agnostic vLLM runtime entrypoint.
#
# Modes of operation:
#   1. Explicit CLI arguments (e.g. RunPod dockerArgs from build_vllm_args()):
#      - If $1 is "vllm", executes "$@" directly.
#      - Otherwise executes "vllm serve $@".
#   2. Environment-variable mode (no CLI arguments):
#      - Assembles "vllm serve ..." from environment variables:
#        MODEL_ID (required), HOST, PORT, SERVED_MODEL_NAME, QUANTIZATION,
#        ENABLE_PREFIX_CACHING, KV_CACHE_DTYPE, MAX_NUM_SEQS, MAX_MODEL_LEN,
#        GPU_MEMORY_UTILIZATION, DTYPE, TRUST_REMOTE_CODE,
#        ENABLE_AUTO_TOOL_CHOICE, TOOL_CALL_PARSER, TOOL_PARSER_PLUGIN,
#        REASONING_PARSER, REASONING_PARSER_PLUGIN, VLLM_EXTRA_ARGS.
#
# Safety & caching:
#   - Ensures HF_HOME directory exists on the mounted volume (/workspace/huggingface).
#   - Enables HF_HUB_ENABLE_HF_TRANSFER=1 by default for fast downloads.
#   - If MAX_RUNTIME_SECONDS > 0, starts a container-side watchdog that sends
#     SIGTERM to the server process after the limit to prevent runaway runs.

set -euo pipefail

log() {
  echo "[commandinfer-entrypoint] $*" >&2
}

is_truthy() {
  case "${1:-}" in
    1|true|TRUE|True|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

# Configure Hugging Face cache directory (defaults to RunPod Network Volume mount)
export HF_HOME="${HF_HOME:-/workspace/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"

if ! mkdir -p "${HF_HOME}" 2>/dev/null; then
  log "WARNING: Could not create HF_HOME=${HF_HOME}; continuing with existing path."
fi

# Build final command
CMD=()
if [[ "$#" -gt 0 ]]; then
  if [[ "$1" == "vllm" ]]; then
    CMD=("$@")
  elif [[ "$1" == "serve" ]]; then
    CMD=("vllm" "$@")
  else
    CMD=("vllm" "serve" "$@")
  fi
else
  if [[ -z "${MODEL_ID:-}" ]]; then
    log "ERROR: MODEL_ID environment variable is required when no CLI arguments are provided."
    exit 1
  fi

  HOST="${HOST:-0.0.0.0}"
  PORT="${PORT:-8000}"

  CMD=(
    "vllm" "serve"
    "--model" "${MODEL_ID}"
    "--host" "${HOST}"
    "--port" "${PORT}"
  )

  if [[ -n "${SERVED_MODEL_NAME:-}" ]]; then
    CMD+=("--served-model-name" "${SERVED_MODEL_NAME}")
  fi

  if [[ -n "${QUANTIZATION:-}" ]]; then
    CMD+=("--quantization" "${QUANTIZATION}")
  fi

  if is_truthy "${ENABLE_PREFIX_CACHING:-true}"; then
    CMD+=("--enable-prefix-caching")
  fi

  if [[ -n "${KV_CACHE_DTYPE:-}" ]]; then
    CMD+=("--kv-cache-dtype" "${KV_CACHE_DTYPE}")
  fi

  if [[ -n "${MAX_NUM_SEQS:-}" ]]; then
    CMD+=("--max-num-seqs" "${MAX_NUM_SEQS}")
  fi

  if [[ -n "${MAX_MODEL_LEN:-}" ]]; then
    CMD+=("--max-model-len" "${MAX_MODEL_LEN}")
  fi

  if [[ -n "${GPU_MEMORY_UTILIZATION:-}" ]]; then
    CMD+=("--gpu-memory-utilization" "${GPU_MEMORY_UTILIZATION}")
  fi

  if [[ -n "${DTYPE:-}" ]]; then
    CMD+=("--dtype" "${DTYPE}")
  fi

  if is_truthy "${TRUST_REMOTE_CODE:-false}"; then
    CMD+=("--trust-remote-code")
  fi

  if is_truthy "${ENABLE_AUTO_TOOL_CHOICE:-false}"; then
    CMD+=("--enable-auto-tool-choice")
  fi

  if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
    CMD+=("--tool-call-parser" "${TOOL_CALL_PARSER}")
  fi

  if [[ -n "${TOOL_PARSER_PLUGIN:-}" ]]; then
    CMD+=("--tool-parser-plugin" "${TOOL_PARSER_PLUGIN}")
  fi

  if [[ -n "${REASONING_PARSER:-}" ]]; then
    CMD+=("--reasoning-parser" "${REASONING_PARSER}")
  fi

  if [[ -n "${REASONING_PARSER_PLUGIN:-}" ]]; then
    CMD+=("--reasoning-parser-plugin" "${REASONING_PARSER_PLUGIN}")
  fi

  if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${VLLM_EXTRA_ARGS})
    CMD+=("${EXTRA_ARR[@]}")
  fi
fi

# Optional dry-run mode for testing without launching vLLM
if is_truthy "${ENTRYPOINT_DRY_RUN:-false}"; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi

# Container-side dead-man's switch watchdog (supplements host-side podTerminate)
if [[ -n "${MAX_RUNTIME_SECONDS:-}" ]] && [[ "${MAX_RUNTIME_SECONDS}" =~ ^[0-9]+$ ]] && [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
  TARGET_PID="$$"
  log "Arming container watchdog: MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s (pid=${TARGET_PID})"
  (
    sleep "${MAX_RUNTIME_SECONDS}"
    echo "[commandinfer-entrypoint] MAX_RUNTIME_SECONDS (${MAX_RUNTIME_SECONDS}s) reached; sending SIGTERM to pid=${TARGET_PID}" >&2
    kill -TERM "${TARGET_PID}" 2>/dev/null || true
    sleep 15
    kill -KILL "${TARGET_PID}" 2>/dev/null || true
  ) &
fi

log "HF_HOME=${HF_HOME} HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER}"
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  log "Bearer authentication enabled via VLLM_API_KEY"
else
  log "WARNING: VLLM_API_KEY is not set; OpenAI API endpoint is unauthenticated."
fi
log "Starting: ${CMD[*]}"
exec "${CMD[@]}"
