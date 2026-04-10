# Shared environment for all scripts. Source this, don't run it directly.
# Override any of these in your shell or a .env file before sourcing.

export GEMMA4_MODEL="${GEMMA4_MODEL:-google/gemma-4-E4B-it}"
export GEMMA4_PORT="${GEMMA4_PORT:-8001}"
export GEMMA4_HOST="${GEMMA4_HOST:-0.0.0.0}"
export GEMMA4_MAX_LEN="${GEMMA4_MAX_LEN:-8192}"
export GEMMA4_GPU_UTIL="${GEMMA4_GPU_UTIL:-0.90}"
export GEMMA4_VENV="${GEMMA4_VENV:-$HOME/vllm-env}"
export GEMMA4_PYTHON="${GEMMA4_PYTHON:-python3.12}"

# xet stalls reliably on some networks — disable it by default.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
