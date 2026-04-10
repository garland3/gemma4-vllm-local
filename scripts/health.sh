#!/usr/bin/env bash
# Quick end-to-end health check: model listing, chat completion, tool call.
# Exits non-zero on any failure.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

BASE_URL="http://localhost:$GEMMA4_PORT"

echo "==> 1. GET $BASE_URL/v1/models"
curl -sf "$BASE_URL/v1/models" | python -m json.tool
echo

echo "==> 2. Plain chat"
curl -sf "$BASE_URL/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"$GEMMA4_MODEL\",
        \"messages\": [{\"role\": \"user\", \"content\": \"Reply with exactly the word READY.\"}],
        \"max_tokens\": 20
    }" | python -m json.tool
echo

echo "==> 3. Tool call (should return a get_weather call for Tokyo)"
curl -sf "$BASE_URL/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"$GEMMA4_MODEL\",
        \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in Tokyo?\"}],
        \"tools\": [{
            \"type\": \"function\",
            \"function\": {
                \"name\": \"get_weather\",
                \"description\": \"Get current weather for a city\",
                \"parameters\": {
                    \"type\": \"object\",
                    \"properties\": {\"city\": {\"type\": \"string\"}},
                    \"required\": [\"city\"]
                }
            }
        }],
        \"tool_choice\": \"auto\",
        \"max_tokens\": 150
    }" | python -m json.tool
echo

echo "==> All checks passed."
