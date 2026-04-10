# Gemma 4 + vLLM Gotchas

Things that cost hours of debugging on the first run. All of these are real
and reproducible as of April 2026 (vLLM 0.19, Gemma 4 released 2026-04-02).

## Download / Hugging Face

### xet transport stalls indefinitely
The default HF downloader uses the "xet" chunked transport for Gemma 4
weights. On some networks it establishes 40+ connections, reports cumulative
bandwidth in logs, but never advances the actual blob file past a few hundred
MB. vLLM's loader calls this silently and prints no progress, so it looks
like the server is frozen.

**Fix:** set `HF_HUB_DISABLE_XET=1`. Plain HTTPS downloads the model in ~20
minutes instead of never.

### Gemma 4 is a gated model
You must:
1. Accept the license at `https://huggingface.co/google/gemma-4-E4B-it`
2. Run `hf auth login` with a token that has `read` scope

## Environment / Install

### `transformers<5` pin is wrong
vLLM 0.19.0's metadata pins `transformers<5`, but Gemma 4 needs
`transformers>=5.5` to recognize the `Gemma4ForConditionalGeneration`
architecture. Install `transformers` from git main — pip will warn about
the version conflict but the runtime works fine.

```bash
pip install --upgrade "git+https://github.com/huggingface/transformers.git@main"
```

### Python 3.13/3.14 have no vLLM wheels
Use Python 3.12 in a venv. The system Python on a fresh Ubuntu may be 3.14.

## Launch / Runtime

### `torch.compile` hangs for 15+ minutes on first launch
On an RTX 3090 (and reportedly other consumer cards), the torch.compile /
inductor stage sits with 0% GPU util and prints nothing to the log for
15+ minutes, so it looks like a hang. You can either wait it out or use
`--enforce-eager` to skip compilation entirely (small perf hit, much
smoother startup). This repo uses `--enforce-eager` by default.

### Head-dim mismatch forces TRITON_ATTN
Gemma 4 has heterogeneous attention head dimensions (local=256, global=512).
vLLM auto-selects `TRITON_ATTN` as the only backend that handles this. Do
not override with `VLLM_ATTENTION_BACKEND`.

## Quantization (avoid these)

### FP8 produces gibberish
[vllm#39049](https://github.com/vllm-project/vllm/issues/39049). Do **not**
pass `--quantization fp8`. Output is semantically nonsense.

### MXFP4 crashes the 26B MoE
[vllm#39000](https://github.com/vllm-project/vllm/issues/39000). Tensor shape
mismatch in the MoE expert layers.

### What does work
- **BF16** (default, this repo): works on all variants
- **`nvidia/Gemma-4-31B-IT-NVFP4`**: pre-quantized FP4 checkpoint, lower VRAM
- **GGUF** via llama.cpp (different server, not vLLM): `unsloth/gemma-4-*-GGUF`

## Tool calling & reasoning

### Reasoning parser is broken
[vllm#38855](https://github.com/vllm-project/vllm/issues/38855). The
`--reasoning-parser gemma4` flag exists but the parser never populates
`reasoning_content` on responses. Thinking tokens leak into the `content`
field and special tokens get stripped before the parser sees them.

**Workaround:** do not pass `--reasoning-parser`. Parse thinking blocks
yourself from `content` if you need them.

### Tool-call parser works
`--tool-call-parser gemma4` works correctly. The model emits clean
structured tool calls in `choices[].message.tool_calls` with
`finish_reason: "tool_calls"`.

### Claude Code integration is buggy
[vllm#39043](https://github.com/vllm-project/vllm/issues/39043). If you're
pointing Claude Code at a local vLLM-served Gemma 4, expect problems with
tool arguments. Use the openai-python client instead for now.

## Multimodal

### Dynamic image resolution
Default image budget is 280 soft tokens. Options: 70, 140, 280, 560, 1120.
Higher = better detail but more VRAM:

```bash
vllm serve google/gemma-4-31B-it \
    --mm-processor-kwargs '{"max_soft_tokens": 560}'
```

### Audio is only on E2B/E4B
The 26B-A4B and 31B variants do not support audio input, only image and
video (without audio track).

### Limit per-prompt modalities
Use `--limit-mm-per-prompt image=4,audio=1` to cap how many of each
modality a single request can include. Set to 0 for modalities you won't
use, to free up the corresponding processor overhead:

```bash
# Text-only deployment: no image/audio preprocessing overhead at all
vllm serve google/gemma-4-E4B-it --limit-mm-per-prompt image=0,audio=0
```

## Speculative decoding / throughput

### No MTP heads
Google shipped Gemma 4 on HuggingFace **without** the multi-token
prediction heads that power built-in speculative decoding. Third-party
engines (vLLM included) can only do standard autoregressive generation,
which is significantly slower. Benchmarks show ~11 tok/s where comparable
models do 60+.

**Partial workaround:** vLLM now supports Eagle3 with an external draft
model, which claws back some of the lost throughput. Not as fast as native
MTP would have been.

## Hardware sizing (actual, not advertised)

| Variant | Advertised | Reality |
|---|---|---|
| E2B | 2.3B effective | ~5 GB BF16 weights — any GPU |
| E4B | 4.5B effective | ~16 GB BF16 weights + KV — needs 24 GB GPU |
| 26B-A4B | "only 4B active" | **All 26 B weights must be resident**, ~52 GB — 80 GB card |
| 31B | 31B dense | ~62 GB — needs TP=2 across 2 big cards |

The "effective params" and "active params" numbers describe *compute*, not
*storage*. VRAM needs are driven by total parameters. Don't believe a
blog post that tells you 26B-A4B fits in 24 GB.
