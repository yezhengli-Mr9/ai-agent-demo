"""Optional LLM planner: a model chooses which sandbox tools to call.

Works with any OpenAI-compatible Chat Completions endpoint (hosted or local,
e.g. llama.cpp server, vLLM, or Ollama). Numbers in the final report always
come from the agent's own tool runs, never from model text.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable, Dict, List

from .agent import Agent
from .probes import PROBES

Chat = Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]

SYSTEM_PROMPT = (
    "You audit an LLM-serving benchmark harness for silent measurement errors. "
    "Call run_probe once for every probe. When a probe fails, call it again with "
    "with_fix=true to test whether the reference fix resolves it. Finish with a "
    "short summary: what was wrong, its impact on reported results, and which "
    "fixes were verified. Do not invent numbers; quote tool results."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_probe",
            "description": "Run one deterministic sandbox experiment against the harness.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(PROBES)},
                    "with_fix": {
                        "type": "boolean",
                        "description": "Patch in the reference fix for this probe's component first.",
                    },
                },
                "required": ["name"],
            },
        },
    }
]


def openai_chat(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    body = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": messages,
        "tools": tools,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["message"]


def llm_audit(agent: Agent, chat: Chat = openai_chat, max_turns: int = 24) -> str:
    """Let the model drive the tool loop, then fill any gaps it left."""
    agent.log(f"[plan]   LLM planner, {len(PROBES)} probes against harness '{agent.harness.name}'")
    catalog = "\n".join(f"- {name}: {probe.question}" for name, probe in PROBES.items())
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Audit harness '{agent.harness.name}'. Probes:\n{catalog}"},
    ]
    summary = ""
    for _ in range(max_turns):
        message = chat(messages, TOOLS)
        calls = message.get("tool_calls") or []
        if not calls:
            summary = message.get("content") or ""
            break
        messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": calls})
        for call in calls:
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                result = agent.run_probe(args["name"], bool(args.get("with_fix")))
                content = json.dumps({"passed": result.passed, "metric": result.metric})
            except (KeyError, TypeError, ValueError) as error:
                content = json.dumps({"error": f"invalid call: {error}"})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    agent.complete()
    return summary.strip()
