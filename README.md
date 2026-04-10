# gemma4-vllm-local

Reproducible local setup for serving **Google Gemma 4** with **vLLM**, including
tool calling and structured output, on a single-GPU workstation.

Battle-tested on: **NVIDIA RTX 3090 (24 GB)**, Ubuntu, CUDA 13.0, driver 580.

## What this gives you

- A one-shot install of vLLM + the right `transformers` version in a venv
- A reliable download script that avoids the xet protocol hang
- A launch script with the exact flags that actually work on a 24 GB GPU
- Health-check and example clients for chat, JSON output, and tool calling
- A documented list of Gemma 4 + vLLM gotchas so you don't step on them

## Hardware requirements

Gemma 4 comes in four sizes. What actually fits on what:

| Model | HF ID | VRAM (BF16) | Fits on |
|---|---|---|---|
| `E2B` | `google/gemma-4-E2B-it` | ~5 GB | Any GPU, even Jetson |
| `E4B` | `google/gemma-4-E4B-it` | ~16 GB weights + KV | **RTX 3090/4090 (24 GB)** ← default |
| `26B-A4B` | `google/gemma-4-26B-A4B-it` | ~52 GB (all weights resident, MoE activates only 4B) | A100-80GB / H100 |
| `31B` | `google/gemma-4-31B-it` | ~62 GB | 2× A100 / H100 with TP=2 |

> The 26B MoE does **not** fit on a 24 GB card. "Only 4B active" refers to
> compute per token, not storage — all 26 B weights must be resident.

## Quickstart

```bash
git clone <this repo>
cd gemma4-vllm-local

# 1. One-time setup: venv + vLLM + transformers from git main
./scripts/setup.sh

# 2. Download Gemma 4 (bypasses the broken xet transport)
./scripts/download.sh

# 3. Launch the server (foreground; use tmux/systemd for persistence)
./scripts/serve.sh

# 4. In another shell, verify it works
./scripts/health.sh
```

By default this runs `google/gemma-4-E4B-it` on port `8001` with tool calling
enabled. Override via env vars — see **Configuration** below.

## Configuration

All scripts read the same environment variables. Defaults are chosen for a
single 24 GB GPU:

| Variable | Default | Description |
|---|---|---|
| `GEMMA4_MODEL` | `google/gemma-4-E4B-it` | HF model ID |
| `GEMMA4_PORT` | `8001` | vLLM OpenAI-API port |
| `GEMMA4_MAX_LEN` | `8192` | `--max-model-len` (raise if VRAM allows) |
| `GEMMA4_GPU_UTIL` | `0.90` | `--gpu-memory-utilization` |
| `GEMMA4_VENV` | `$HOME/vllm-env` | Path to Python venv |
| `HF_HOME` | `$HOME/.cache/huggingface` | Where models are cached |
| `HF_HUB_DISABLE_XET` | `1` | **Leave this on.** See GOTCHAS.md. |

Example: launch the 26B MoE on an A100-80GB:

```bash
GEMMA4_MODEL=google/gemma-4-26B-A4B-it \
GEMMA4_MAX_LEN=16384 \
./scripts/serve.sh
```

## Tests

The `examples/` directory has standalone scripts using the `openai` Python
client. Point them at your running vLLM:

```bash
pip install openai
python examples/chat.py             # plain chat
python examples/structured_json.py  # JSON schema output
python examples/tool_call.py        # function calling
python examples/vision.py           # image input (E4B and larger)
```

All examples use `base_url=http://localhost:8001/v1` and `api_key="none"`.

## Persistence

To run this as a background service, see [`systemd/gemma4-vllm.service`](systemd/gemma4-vllm.service)
for a ready-to-install user unit. Install with:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/gemma4-vllm.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now gemma4-vllm
journalctl --user -u gemma4-vllm -f
```

## Gotchas

Read [`docs/GOTCHAS.md`](docs/GOTCHAS.md) **before** you spend hours debugging.
Key highlights:

- **xet downloads stall indefinitely** → use `HF_HUB_DISABLE_XET=1`
- **`torch.compile` hangs for 15+ min on first run** → use `--enforce-eager`
- **FP8 quantization produces gibberish** ([vllm#39049](https://github.com/vllm-project/vllm/issues/39049)) → don't use `--quantization fp8`
- **MXFP4 crashes on the 26B MoE** ([vllm#39000](https://github.com/vllm-project/vllm/issues/39000))
- **`reasoning_content` field is empty** ([vllm#38855](https://github.com/vllm-project/vllm/issues/38855)) → thinking lands in `content`
- **vLLM 0.19 pins `transformers<5`** but Gemma 4 needs `transformers>=5.5` → install from git main; the pin is wrong
- **System Python 3.14 has no vLLM wheels** → use Python 3.12

## License

MIT. The Gemma 4 weights themselves are Apache 2.0 (Google).
