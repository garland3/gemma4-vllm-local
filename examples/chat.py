"""Minimal chat completion against a local vLLM Gemma 4 server."""
import os
from openai import OpenAI

client = OpenAI(
    base_url=f"http://localhost:{os.environ.get('GEMMA4_PORT', '8001')}/v1",
    api_key="none",
)
model = os.environ.get("GEMMA4_MODEL", "google/gemma-4-E4B-it")

resp = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
        {"role": "user", "content": "What is the capital of France, and what is its population?"},
    ],
    max_tokens=200,
)

print(resp.choices[0].message.content)
