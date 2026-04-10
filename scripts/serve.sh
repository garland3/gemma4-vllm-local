#!/usr/bin/env bash
# Launch vLLM serving Gemma 4 with tool calling enabled.
#
# Runs in the foreground — wrap with tmux, nohup, or systemd for persistence
# (see systemd/gemma4-vllm.service for a ready-made unit).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
# shellcheck disable=SC1091
source "$GEMMA4_VENV/bin/activate"

echo "==> Serving $GEMMA4_MODEL on :$GEMMA4_PORT"
echo "==> max-model-len=$GEMMA4_MAX_LEN gpu-util=$GEMMA4_GPU_UTIL"

# Flag notes:
#   --dtype bfloat16         Gemma 4 is trained in BF16. Do NOT use FP8 (vllm#39049 → gibberish).
#   --enforce-eager          Skip torch.compile. Without it, first launch on an
#                            RTX 3090 hangs in inductor for 15+ minutes with no output.
#   --enable-auto-tool-choice  Let the model emit tool calls automatically.
#   --tool-call-parser gemma4  Use Gemma 4's native tool-call format parser.
#   (no --reasoning-parser)  The gemma4 reasoning parser has a bug (vllm#38855)
#                            where reasoning_content is left empty and thinking
#                            leaks into content. Omit it until fixed.
exec vllm serve "$GEMMA4_MODEL" \
    --host "$GEMMA4_HOST" \
    --port "$GEMMA4_PORT" \
    --max-model-len "$GEMMA4_MAX_LEN" \
    --gpu-memory-utilization "$GEMMA4_GPU_UTIL" \
    --dtype bfloat16 \
    --enforce-eager \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4
