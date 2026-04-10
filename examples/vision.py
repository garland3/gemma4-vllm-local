"""Multimodal image input against a local vLLM Gemma 4 server.

All Gemma 4 variants support image input. By default vLLM uses a budget of
280 soft tokens per image; raise it with --mm-processor-kwargs for higher
quality (see docs/GOTCHAS.md).
"""
import os
import sys
from openai import OpenAI

client = OpenAI(
    base_url=f"http://localhost:{os.environ.get('GEMMA4_PORT', '8001')}/v1",
    api_key="none",
)
model = os.environ.get("GEMMA4_MODEL", "google/gemma-4-E4B-it")

# Default: a Wikimedia Commons cat for reproducibility. Pass a URL as argv[1] to override.
image_url = sys.argv[1] if len(sys.argv) > 1 else (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/320px-Cat03.jpg"
)

resp = client.chat.completions.create(
    model=model,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": "Describe this image in one sentence."},
        ],
    }],
    max_tokens=200,
)

print(resp.choices[0].message.content)
