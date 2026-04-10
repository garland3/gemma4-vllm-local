# Testing the local Gemma 4 server

Once `scripts/serve.sh` is running and `scripts/health.sh` passes, you can
exercise the server with any OpenAI-compatible client.

## Quick smoke test with curl

```bash
# List models
curl http://localhost:8001/v1/models | jq

# Plain chat
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/gemma-4-E4B-it",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 50
  }' | jq
```

## Python examples

Install the OpenAI client once:

```bash
pip install openai
```

Then run each example. They all assume the server is on `localhost:8001`
(override with `GEMMA4_PORT`):

| Example | What it tests |
|---|---|
| `examples/chat.py` | Plain text chat with a system prompt |
| `examples/structured_json.py` | JSON schema-constrained output via `guided_json` |
| `examples/tool_call.py` | Two-round function-calling loop with a fake weather API |
| `examples/vision.py` | Image input (URL) with a text prompt |

Expected output for `tool_call.py`:
```
Round 1 finish_reason: tool_calls
Tool calls: [ChatCompletionMessageToolCall(id='...', function=Function(arguments='{"city": "Tokyo"}', name='get_weather'), ...)]
  -> get_weather({'city': 'Tokyo'}) = {'temp_c': 18, 'conditions': 'cloudy'}
  -> get_weather({'city': 'Austin'}) = {'temp_c': 27, 'conditions': 'sunny'}

Final answer: Tokyo is currently 18°C and cloudy, while Austin is 27°C and sunny.
```

## Streaming

All endpoints support SSE streaming. Add `"stream": true` to any request
body or use the OpenAI client's `.create(..., stream=True)`.

## Integrating with an agent framework

The server is fully OpenAI-API compatible, so it slots into LangChain,
LlamaIndex, Pydantic AI, the OpenAI Agents SDK, etc. The base URL is
`http://localhost:8001/v1` and the API key can be any non-empty string.

## Known limitations when testing

- **Thinking / reasoning tokens** end up in `content`, not `reasoning_content`
  (see `docs/GOTCHAS.md`). If your test asserts on `reasoning_content`, it
  will fail.
- **Tool calls from Claude Code specifically** are buggy as of April 2026
  (vllm#39043). Use the `openai` Python client for tool-call assertions.
- **Throughput is low** (~11 tok/s on a 3090) because Gemma 4 ships without
  MTP heads for speculative decoding. Don't benchmark this against
  natively-speculative models.
