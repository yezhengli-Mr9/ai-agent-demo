"""Text, Markdown and JSON reports built only from recorded tool results."""

from __future__ import annotations

import json
from typing import List

from .agent import Finding, short_ref


def _counts(findings: List[Finding]):
    failed = [f for f in findings if f.target and not f.target.passed]
    verified = [f for f in failed if f.with_fix and f.with_fix.passed]
    return len(findings) - len(failed), len(failed), len(verified)


def headline(findings: List[Finding], harness: str) -> str:
    passed, failed, verified = _counts(findings)
    text = f"Harness '{harness}': {passed} passed, {failed} failed"
    return text + (f"; {verified}/{failed} fixes verified in the sandbox." if failed else ".")


def render_text(findings: List[Finding], harness: str, summary: str = "") -> str:
    lines = ["", headline(findings, harness), ""]
    for f in findings:
        status = "PASS" if f.target.passed else "FAIL"
        lines.append(f"{status}  {f.probe.name:<16} {f.target.metric}")
        if f.with_fix:
            mark = "fixed" if f.with_fix.passed else "still failing"
            lines.append(f"      {mark + ':':<16} {f.with_fix.metric}")
            lines.append(f"      {'upstream:':<16} {', '.join(short_ref(u) for u in f.probe.refs)}")
    if summary:
        lines += ["", "Agent summary:", summary]
    return "\n".join(lines)


def render_markdown(findings: List[Finding], harness: str, summary: str = "") -> str:
    lines = [
        f"## Benchmark audit: `{harness}`",
        "",
        headline(findings, harness),
        "",
        "| Probe | Checks | Result | With reference fix | Upstream fix |",
        "| --- | --- | --- | --- | --- |",
    ]
    for f in findings:
        target = f"{'✅' if f.target.passed else '❌'} {f.target.metric}"
        fixed = f"{'✅' if f.with_fix.passed else '❌'} {f.with_fix.metric}" if f.with_fix else "—"
        refs = ", ".join(f"[{short_ref(u)}]({u})" for u in f.probe.refs)
        lines.append(f"| `{f.probe.name}` | {f.probe.question} | {target} | {fixed} | {refs} |")
    if summary:
        lines += ["", "### Agent summary", "", summary]
    return "\n".join(lines) + "\n"


def to_json(findings: List[Finding], harness: str, summary: str = "") -> str:
    def result(r):
        return None if r is None else {"passed": r.passed, "metric": r.metric}

    return json.dumps(
        {
            "harness": harness,
            "summary": summary,
            "findings": [
                {
                    "probe": f.probe.name,
                    "component": f.probe.component,
                    "question": f.probe.question,
                    "target": result(f.target),
                    "with_fix": result(f.with_fix),
                    "upstream": list(f.probe.refs),
                }
                for f in findings
            ],
        },
        indent=2,
    )
