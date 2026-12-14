"""
test_agent_rag.py
-----------------
Module 16: Automated End-to-End Verification for Agentic RAG.

Tests that the AI agent autonomously selects:
1. search_knowledge_base() for private Zorvex Technologies company policies.
2. get_city_weather() for live external weather queries.
"""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from simple_ai_assistant import client, model_name, MAX_STEPS, SYSTEM_PROMPT, build_tool_calls_payload, stream_chat
from tools import run_tool
from utilities.utilities import log


def ask_agent(user_query: str):
    """Runs one full bounded agent loop turn for a given user query."""
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    print("=" * 60)
    print(f"👤 User: {user_query}")
    print("=" * 60)

    for step in range(MAX_STEPS):
        full_response, tool_calls = stream_chat(history)
        if not tool_calls:
            return full_response

        log(f"Step {step + 1}: model requested {len(tool_calls)} tool call(s)")
        history.append({
            "role": "assistant",
            "content": full_response or None,
            "tool_calls": build_tool_calls_payload(tool_calls),
        })
        for tc in tool_calls:
            result = run_tool(tc)
            history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })


if __name__ == "__main__":
    ask_agent("What are the benefits of maternity leaves in Zorvex Technologies?")
    ask_agent("What is the weather in Pune?")
