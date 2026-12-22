"""The audit agent, built on the OpenAI Agents SDK.

The SDK `Agent` gets one function tool, `run_probe`, that runs a sandbox
experiment. `Runner` drives the plan -> tool call -> observe loop. Any
OpenAI-compatible Chat Completions endpoint can be the model (OpenAI, a
llama.cpp server, vLLM, Ollama, ...). Without an API key, an offline planner
that implements the SDK's `Model` interface runs the same loop.
Report numbers always come from tool runs, never from model text.
"""

from __future__ import annotations

import json
import os
from typing import Literal, Optional

import agents as sdk
from openai import AsyncOpenAI
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from .agent import Agent as Auditor
from .probes import PROBES

ProbeName = Literal[
    "arrival_budget", "pacing_drift", "replay_drain", "percentiles",
    "cache_admission", "cache_eviction", "monitor_startup",
]

INSTRUCTIONS = (
    "You audit an LLM-serving benchmark harness for silent measurement errors. "
    "Call run_probe once for every probe with with_fix=false. When a probe fails, "
    "call it again with with_fix=true to test whether the reference fix resolves it. "
    "Finish with a short summary: what was wrong, its impact on reported results, "
    "and which fixes were verified. Quote tool results; do not invent numbers."
)


@sdk.function_tool
def run_probe(ctx: sdk.RunContextWrapper[Auditor], name: ProbeName, with_fix: bool) -> str:
    """Run one deterministic sandbox experiment against the benchmark harness.

    Args:
        name: Probe to run.
        with_fix: Patch in the reference fix for this probe's component first.
    """
    result = ctx.context.run_probe(name, with_fix)
    return json.dumps({"probe": name, "with_fix": with_fix, "passed": result.passed, "metric": result.metric})


class OfflinePlanner(sdk.Model):
    """A deterministic planner behind the SDK `Model` interface: probe everything,
    retry failures with the fix, then summarize from the tool outputs it saw."""

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None,
                           prompt=None, **_):
        outputs = [json.loads(item["output"]) for item in input
                   if isinstance(item, dict) and item.get("type") == "function_call_output"]
        if not outputs:
            calls = [{"name": name, "with_fix": False} for name in PROBES]
        elif not any(o["with_fix"] for o in outputs):
            calls = [{"name": o["probe"], "with_fix": True} for o in outputs if not o["passed"]]
        else:
            calls = []
        if calls:
            items = [
                ResponseFunctionToolCall(id=f"fc_{i}", call_id=f"call_{len(outputs)}_{i}", name="run_probe",
                                         arguments=json.dumps(args), type="function_call", status="completed")
                for i, args in enumerate(calls)
            ]
        else:
            items = [ResponseOutputMessage(
                id="msg_0", role="assistant", status="completed", type="message",
                content=[ResponseOutputText(text=self._summary(outputs), type="output_text", annotations=[])],
            )]
        return sdk.ModelResponse(output=items, usage=sdk.Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("the offline planner does not stream")

    @staticmethod
    def _summary(outputs) -> str:
        failed = [o for o in outputs if not o["with_fix"] and not o["passed"]]
        fixed = {o["probe"] for o in outputs if o["with_fix"] and o["passed"]}
        if not failed:
            return "No silent measurement errors found."
        lines = [f"{len(failed)} probe(s) failed; {len(fixed)} fix(es) verified."]
        lines += [f"- {o['probe']}: {o['metric']}" + (" (fix verified)" if o["probe"] in fixed else "")
                  for o in failed]
        return "\n".join(lines)


def make_model(planner: str = "auto") -> tuple[sdk.Model, str]:
    """Pick the model behind the agent: an OpenAI-compatible LLM or the offline planner."""
    use_llm = planner == "llm" or (planner == "auto" and os.environ.get("OPENAI_API_KEY"))
    if not use_llm:
        return OfflinePlanner(), "offline planner"
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("--planner llm needs OPENAI_API_KEY (and optionally OPENAI_BASE_URL, OPENAI_MODEL)")
    name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    return sdk.OpenAIChatCompletionsModel(model=name, openai_client=client), name


def build_agent(model: sdk.Model) -> sdk.Agent[Auditor]:
    return sdk.Agent[Auditor](name="benchaudit", instructions=INSTRUCTIONS, tools=[run_probe], model=model)


def sdk_audit(agent: Auditor, planner: str = "auto", model: Optional[sdk.Model] = None) -> str:
    """Run the SDK agent loop over the sandbox tools, then fill any gaps it left."""
    label = "custom model"
    if model is None:
        model, label = make_model(planner)
    agent.log(f"[plan]   OpenAI Agents SDK ({label}), {len(PROBES)} probes against harness '{agent.harness.name}'")
    result = sdk.Runner.run_sync(
        build_agent(model),
        f"Audit harness '{agent.harness.name}'. Probes:\n"
        + "\n".join(f"- {name}: {probe.question}" for name, probe in PROBES.items()),
        context=agent,
        max_turns=24,
        run_config=sdk.RunConfig(tracing_disabled=True),
    )
    agent.complete()
    return str(result.final_output or "").strip()
