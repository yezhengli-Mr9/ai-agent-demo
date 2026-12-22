"""Command line: python -m benchaudit [--target naive|fixed|module:attr] [--planner auto|llm|offline]"""

from __future__ import annotations

import argparse
import importlib
import sys

from . import harnesses
from .agent import Agent
from .harnesses import Harness
from .probes import PROBES
from .report import render_markdown, render_text, to_json
from .sdk_agent import sdk_audit


def load_target(spec: str) -> Harness:
    builtin = {"naive": harnesses.NAIVE, "fixed": harnesses.FIXED}
    if spec in builtin:
        return builtin[spec]
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"--target must be 'naive', 'fixed' or 'module:attr', got {spec!r}")
    target = getattr(importlib.import_module(module_name), attr)
    if not isinstance(target, Harness):
        raise SystemExit(f"{spec} is not a benchaudit Harness")
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchaudit",
        description="Audit an LLM-serving benchmark harness for silent measurement errors.",
    )
    parser.add_argument("--target", default="naive", help="naive (default), fixed, or module:attr")
    parser.add_argument(
        "--planner", choices=["auto", "llm", "offline"], default="auto",
        help="model behind the SDK agent: llm (OpenAI-compatible, needs OPENAI_API_KEY), "
             "offline (deterministic), or auto (llm when OPENAI_API_KEY is set)",
    )
    parser.add_argument("--markdown", metavar="FILE", help="also write a Markdown report")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--list", action="store_true", help="list probes and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name, probe in PROBES.items():
            print(f"{name:<16} {probe.question}")
        return 0

    harness = load_target(args.target)
    agent = Agent(harness, log=(lambda _: None) if args.json else print)
    summary = sdk_audit(agent, planner=args.planner)
    findings = agent.results()

    print(to_json(findings, harness.name, summary) if args.json else render_text(findings, harness.name, summary))
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(findings, harness.name, summary))
    return 1 if any(not f.target.passed for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
