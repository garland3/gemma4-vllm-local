#!/usr/bin/env bash
# One-time setup: create Python venv, install vLLM, and install a transformers
# version that supports Gemma 4. Safe to re-run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

echo "==> Using Python: $GEMMA4_PYTHON"
if ! command -v "$GEMMA4_PYTHON" >/dev/null 2>&1; then
    echo "!! $GEMMA4_PYTHON not found. Install Python 3.12 first — vLLM has no"
    echo "   wheels for Python 3.13/3.14 yet."
    exit 1
fi

if [[ ! -d "$GEMMA4_VENV" ]]; then
    echo "==> Creating venv at $GEMMA4_VENV"
    "$GEMMA4_PYTHON" -m venv "$GEMMA4_VENV"
fi

# shellcheck disable=SC1091
source "$GEMMA4_VENV/bin/activate"

echo "==> Upgrading pip"
pip install --upgrade pip wheel

echo "==> Installing vLLM"
pip install -U vllm

echo "==> Installing transformers from git main (vLLM's pin is wrong for Gemma 4)"
# Gemma 4 needs transformers>=5.5, but vLLM 0.19 pins transformers<5.
# The runtime works fine; just ignore pip's dependency warning.
pip install --upgrade "git+https://github.com/huggingface/transformers.git@main"

echo "==> Verifying"
python -c "import vllm, transformers; print(f'vllm={vllm.__version__} transformers={transformers.__version__}')"

echo
echo "==> Setup complete. Next:"
echo "    ./scripts/download.sh"
echo "    ./scripts/serve.sh"
