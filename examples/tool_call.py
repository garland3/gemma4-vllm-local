"""Function calling against a local vLLM Gemma 4 server.

Demonstrates the full tool-calling loop: model decides to call a tool, we
execute it, then feed the result back and get a final answer.
"""
import json
import os
from openai import OpenAI

client = OpenAI(
    base_url=f"http://localhost:{os.environ.get('GEMMA4_PORT', '8001')}/v1",
    api_key="none",
)
model = os.environ.get("GEMMA4_MODEL", "google/gemma-4-E4B-it")

# Fake weather data — in a real app this would call an actual API.
def get_weather(city: str) -> dict:
    fake_db = {
        "Tokyo": {"temp_c": 18, "conditions": "cloudy"},
        "Paris": {"temp_c": 12, "conditions": "rainy"},
        "Austin": {"temp_c": 27, "conditions": "sunny"},
    }
    return fake_db.get(city, {"error": f"no data for {city}"})

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}]

messages = [{"role": "user", "content": "What's the weather in Tokyo and Austin right now?"}]

# Round 1: model should emit tool calls
resp = client.chat.completions.create(
    model=model, messages=messages, tools=tools, tool_choice="auto", max_tokens=300
)
msg = resp.choices[0].message
print("Round 1 finish_reason:", resp.choices[0].finish_reason)
print("Tool calls:", msg.tool_calls)

if not msg.tool_calls:
    print("Model did not call any tools. Response:", msg.content)
    raise SystemExit(0)

# Execute each tool call
messages.append({
    "role": "assistant",
    "content": msg.content,
    "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
})
for tc in msg.tool_calls:
    args = json.loads(tc.function.arguments)
    result = get_weather(**args)
    print(f"  -> {tc.function.name}({args}) = {result}")
    messages.append({
        "role": "tool",
        "tool_call_id": tc.id,
        "content": json.dumps(result),
    })

# Round 2: model summarizes based on tool results
resp2 = client.chat.completions.create(
    model=model, messages=messages, tools=tools, max_tokens=300
)
print("\nFinal answer:", resp2.choices[0].message.content)
