#!/usr/bin/env bash
# Download the Gemma 4 weights via plain HTTPS, bypassing the xet protocol
# which has been observed to stall indefinitely.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
# shellcheck disable=SC1091
source "$GEMMA4_VENV/bin/activate"

echo "==> Model:   $GEMMA4_MODEL"
echo "==> HF_HOME: $HF_HOME"
echo "==> xet:     disabled (HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET)"

# Gemma 4 is gated — make sure the user has accepted the license and logged in.
if ! hf auth whoami >/dev/null 2>&1; then
    echo
    echo "!! Not logged in to Hugging Face."
    echo "   Run:  hf auth login"
    echo "   And accept the Gemma 4 license at https://huggingface.co/$GEMMA4_MODEL"
    exit 1
fi

hf download "$GEMMA4_MODEL"

echo
echo "==> Download complete. Cache size:"
du -sh "$HF_HOME" 2>/dev/null || true
