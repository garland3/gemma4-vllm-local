"""Structured JSON output via vLLM's guided decoding.

vLLM constrains token generation to match a JSON schema, so the output is
guaranteed to be valid JSON conforming to the schema.
"""
import json
import os
from openai import OpenAI

client = OpenAI(
    base_url=f"http://localhost:{os.environ.get('GEMMA4_PORT', '8001')}/v1",
    api_key="none",
)
model = os.environ.get("GEMMA4_MODEL", "google/gemma-4-E4B-it")

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "latitude": {"type": "number"},
        "longitude": {"type": "number"},
        "population": {"type": "integer"},
        "country": {"type": "string"},
    },
    "required": ["name", "latitude", "longitude", "population", "country"],
}

resp = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "user", "content": "Give me facts about Paris, France."},
    ],
    max_tokens=300,
    extra_body={"guided_json": schema},
)

raw = resp.choices[0].message.content
print("Raw:", raw)
print("Parsed:", json.dumps(json.loads(raw), indent=2))
