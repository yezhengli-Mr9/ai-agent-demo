"""The audit agent: probe -> diagnose -> patch in a sandbox -> verify -> report."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional

from .harnesses import FIXED, Harness
from .probes import PROBES, Probe, Result


@dataclass
class Finding:
    probe: Probe
    target: Optional[Result] = None
    with_fix: Optional[Result] = None


def short_ref(url: str) -> str:
    owner, repo, _, number = url.split("/")[-4:]
    return f"{owner}/{repo}#{number}"


class Agent:
    def __init__(
        self,
        harness: Harness,
        reference: Harness = FIXED,
        log: Callable[[str], None] = print,
    ):
        self.harness = harness
        self.reference = reference
        self.log = log
        self.findings: Dict[str, Finding] = {name: Finding(probe) for name, probe in PROBES.items()}
        self._lock = threading.Lock()

    def run_probe(self, name: str, with_fix: bool = False) -> Result:
        """Tool: run one sandbox experiment, optionally with the reference fix patched in."""
        # Agent frameworks may run parallel tool calls on threads; probes share counters.
        with self._lock:
            return self._run_probe(name, with_fix)

    def _run_probe(self, name: str, with_fix: bool) -> Result:
        probe = PROBES[name]
        harness = self.harness
        if with_fix:
            fix = getattr(self.reference, probe.component)
            harness = replace(harness, name=f"{harness.name}+fix", **{probe.component: fix})
            refs = ", ".join(short_ref(url) for url in probe.refs)
            self.log(f"[patch]  {name:<16} swap in reference `{probe.component}` ({refs})")
        try:
            result = probe.run(harness)
        except Exception as error:  # a crashing harness is a finding, not an agent failure
            result = Result(False, f"crashed: {type(error).__name__}: {error}")
        finding = self.findings[name]
        if with_fix:
            finding.with_fix = result
        else:
            finding.target = result
        step = "[verify]" if with_fix else "[probe]"
        self.log(f"{step:<9}{name:<16} {'PASS' if result.passed else 'FAIL'}  {result.metric}")
        return result

    def audit(self) -> List[Finding]:
        """Deterministic plan: run every probe; reproduce each failure with the fix applied."""
        self.log(f"[plan]   {len(PROBES)} probes against harness '{self.harness.name}'")
        for name in PROBES:
            if not self.run_probe(name).passed:
                self.run_probe(name, with_fix=True)
        return self.results()

    def complete(self) -> List[Finding]:
        """Run anything a planner skipped so the report never has gaps."""
        for name, finding in self.findings.items():
            if finding.target is None:
                self.run_probe(name)
            if not finding.target.passed and finding.with_fix is None:
                self.run_probe(name, with_fix=True)
        return self.results()

    def results(self) -> List[Finding]:
        return list(self.findings.values())
