"""
simple_ai_assistant.py
----------------------
Module 16: AI Agent with Agentic RAG Integration.

Notice that the entire streaming agent loop remains completely unchanged from Module 12!
Only the SYSTEM_PROMPT was updated to instruct the model when to call search_knowledge_base
and how to cite sources.
"""

# 1. Standard Library Imports
import os
import sys
from types import SimpleNamespace

# 2. Third-Party Library Imports
from dotenv import load_dotenv
from openai import OpenAI

# 3. Local Application Imports (Ensure code/RAG and code/Foundation/utilities resolve cleanly)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FOUNDATION_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Foundation")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if FOUNDATION_DIR not in sys.path:
    sys.path.append(FOUNDATION_DIR)

from tools import TOOLS, run_tool
from utilities.utilities import log

# Load environment configuration
load_dotenv()

# Initialize OpenAI-compatible local client
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

model_name = os.getenv("MODEL")

# Safety boundary: Maximum allowed model rounds per user query
MAX_STEPS = 5

SYSTEM_PROMPT = (
    "You are a helpful assistant for Zorvex Technologies employees. "
    "Use get_current_time, get_city_weather, and get_user_city only for time, weather, or city. "
    "Use search_knowledge_base whenever the user asks about company policies, leave, maternity, benefits, "
    "medical insurance, HR, hiring, tech, or expenses. "
    "When answering based on search_knowledge_base, cite the source file and chunk like (leave_policy.txt #3). "
    "Keep answers under 100 words."
)

messages = [
    {"role": "system", "content": SYSTEM_PROMPT}
]


def build_tool_calls_payload(tool_calls):
    """Converts SimpleNamespace tool calls into OpenAI-compliant assistant message dicts."""
    payload = []
    for tc in tool_calls:
        payload.append({
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        })
    return payload


def stream_chat(messages_history):
    """Streams chunks from the model, prints live text, and rebuilds streamed tool calls."""
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages_history,
        tools=TOOLS,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    index = tc.index
                    obj = calls.setdefault(
                        index,
                        SimpleNamespace(
                            id="",
                            function=SimpleNamespace(name="", arguments=""),
                        ),
                    )
                    if tc.id:
                        obj.id = tc.id
                    if tc.function and tc.function.name:
                        obj.function.name += tc.function.name
                    if tc.function and tc.function.arguments:
                        obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt:
        print("\n\n⏹️ [Stopped by you]")
        calls.clear()
        return full_response, []

    if label_printed:
        print()

    calls_list = [calls[k] for k in sorted(calls.keys())]
    return full_response, calls_list


if __name__ == "__main__":
    print(f"--- 🤖 Agentic RAG Assistant Ready ({model_name}) ---")
    print("Type 'exit', 'quit', or 'bye' to end the session.\n")

    while True:
        try:
            user_input = input("\n👤 User: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nSession ended.")
            break

        if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
            print("🤖 Assistant: Shutting down. Goodbye!")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Unchanged Agent Loop: routes between RAG, real-time tools, and general chat
        for step in range(MAX_STEPS):
            full_response, tool_calls = stream_chat(messages)

            if not tool_calls:
                if full_response.strip():
                    messages.append({"role": "assistant", "content": full_response})
                else:
                    fallback = "I didn't quite catch that. Could you please rephrase?"
                    print("🤖 Assistant: " + fallback)
                    messages.append({"role": "assistant", "content": fallback})
                break

            log(f"Step {step + 1}: model requested {len(tool_calls)} tool call(s)")
            messages.append({
                "role": "assistant",
                "content": full_response or None,
                "tool_calls": build_tool_calls_payload(tool_calls),
            })

            for tool_call in tool_calls:
                result = run_tool(tool_call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        else:
            fallback_msg = "Sorry, I could not complete your request within the maximum allowed step limit."
            print("🤖 Assistant: " + fallback_msg)
            messages.append({"role": "assistant", "content": fallback_msg})
