import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

from benchaudit import FIXED, NAIVE, PROBES, Agent
from benchaudit.__main__ import main
from benchaudit.harnesses import fixed_generate_arrivals, naive_pace
from benchaudit.llm import llm_audit

quiet = lambda _: None  # noqa: E731


class AuditTests(unittest.TestCase):
    def test_naive_harness_fails_every_probe_and_each_fix_is_verified(self):
        findings = Agent(NAIVE, log=quiet).audit()
        self.assertEqual(len(findings), len(PROBES))
        for finding in findings:
            self.assertFalse(finding.target.passed, finding.probe.name)
            self.assertTrue(finding.with_fix.passed, finding.probe.name)

    def test_fixed_harness_passes_without_patching(self):
        for finding in Agent(FIXED, log=quiet).audit():
            self.assertTrue(finding.target.passed, finding.probe.name)
            self.assertIsNone(finding.with_fix)

    def test_one_bad_component_is_isolated(self):
        harness = replace(FIXED, name="custom", pace=naive_pace)
        failed = [f.probe.name for f in Agent(harness, log=quiet).audit() if not f.target.passed]
        self.assertEqual(failed, ["pacing_drift"])

    def test_catches_clients_selected_by_list_position(self):
        def unshuffled(rates, window, target_rate, rng):
            rng.shuffle = lambda _: None
            return fixed_generate_arrivals(rates, window, target_rate, rng)

        result = PROBES["arrival_budget"].run(replace(FIXED, generate_arrivals=unshuffled))
        self.assertFalse(result.passed)
        self.assertIn("list position", result.metric)

    def test_cli_exit_code_and_json(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--target", "fixed", "--json"]), 0)
            self.assertEqual(main(["--target", "benchaudit.harnesses:NAIVE", "--json"]), 1)
        self.assertIn('"probe": "arrival_budget"', out.getvalue())


class LLMPlannerTests(unittest.TestCase):
    def test_model_drives_tools_and_agent_fills_gaps(self):
        def call(i, name, **args):
            return {"id": f"c{i}", "type": "function",
                    "function": {"name": "run_probe", "arguments": json.dumps({"name": name, **args})}}

        script = [
            {"role": "assistant", "content": None, "tool_calls": [call(1, "percentiles"), call(2, "nope")]},
            {"role": "assistant", "content": None, "tool_calls": [call(3, "percentiles", with_fix=True)]},
            {"role": "assistant", "content": "p99 was inflated; nearest-rank fix verified."},
        ]
        seen = []

        def chat(messages, tools):
            seen.append([m for m in messages if m["role"] == "tool"])
            return script[len(seen) - 1]

        agent = Agent(NAIVE, log=quiet)
        summary = llm_audit(agent, chat=chat)

        self.assertEqual(summary, "p99 was inflated; nearest-rank fix verified.")
        self.assertIn("invalid call", seen[1][1]["content"])
        self.assertIn('"passed": true', seen[2][-1]["content"])
        for finding in agent.results():
            self.assertIsNotNone(finding.target, finding.probe.name)
            self.assertTrue(finding.with_fix.passed, finding.probe.name)


if __name__ == "__main__":
    unittest.main()
