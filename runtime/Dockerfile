# CommandInfer cloud-agnostic vLLM runtime image
# Includes:
#   - Official vLLM OpenAI-compatible server
#   - hf_transfer for high-speed Hugging Face Hub weight downloads
#   - llm-jp-vllm plugin for llm-jp-4.1-33b-thinking Harmony (llmjp4) parsing
#   - Unified entrypoint.sh supporting both CLI args (RunPod dockerArgs) and env vars

ARG VLLM_BASE_IMAGE=vllm/vllm-openai:latest
FROM ${VLLM_BASE_IMAGE}

LABEL org.opencontainers.image.title="CommandInfer vLLM Runtime" \
      org.opencontainers.image.description="Cloud-agnostic vLLM inference image with hf_transfer and Harmony/llmjp4 parsers"

ENV HF_HOME=/workspace/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    VLLM_LOGGING_LEVEL=INFO \
    PYTHONUNBUFFERED=1

# Install fast Hugging Face transfer backend and llm-jp Harmony parser plugin
RUN pip install --no-cache-dir --upgrade \
        "hf_transfer>=0.1.9" \
        "huggingface_hub[hf_transfer]" \
        "llm-jp-vllm>=0.1.1"

# Ensure default workspace mount point exists
RUN mkdir -p /workspace/huggingface

COPY runtime/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=10 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/v1/models || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
