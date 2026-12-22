import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from typing import get_args

import agents as sdk
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from benchaudit import FIXED, NAIVE, PROBES, Agent
from benchaudit.__main__ import main
from benchaudit.harnesses import fixed_generate_arrivals, naive_pace
from benchaudit.sdk_agent import ProbeName, sdk_audit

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


class SDKAgentTests(unittest.TestCase):
    def test_probe_enum_matches_probes(self):
        self.assertEqual(set(get_args(ProbeName)), set(PROBES))

    def test_model_drives_sdk_tools_and_agent_fills_gaps(self):
        def call(i, name, **args):
            return ResponseFunctionToolCall(id=f"fc{i}", call_id=f"c{i}", name="run_probe", type="function_call",
                                            arguments=json.dumps({"name": name, "with_fix": False, **args}))

        text = "p99 was inflated; nearest-rank fix verified."
        script = [
            [call(1, "percentiles"), call(2, "nope")],
            [call(3, "percentiles", with_fix=True)],
            [ResponseOutputMessage(id="m", role="assistant", status="completed", type="message",
                                   content=[ResponseOutputText(text=text, type="output_text", annotations=[])])],
        ]
        seen = []

        class ScriptedModel(sdk.Model):
            async def get_response(self, system_instructions, input, *args, **kwargs):
                seen.append([str(i["output"]) for i in input
                             if isinstance(i, dict) and i.get("type") == "function_call_output"])
                return sdk.ModelResponse(output=script[len(seen) - 1], usage=sdk.Usage(), response_id=None)

            def stream_response(self, *args, **kwargs):
                raise NotImplementedError

        agent = Agent(NAIVE, log=quiet)
        summary = sdk_audit(agent, model=ScriptedModel())

        self.assertEqual(summary, text)
        self.assertIn('"passed": false', seen[1][0])
        self.assertNotIn('"passed"', seen[1][1])  # invalid probe name goes back to the model as an error
        self.assertIn('"passed": true', seen[2][-1])
        for finding in agent.results():
            self.assertIsNotNone(finding.target, finding.probe.name)
            self.assertTrue(finding.with_fix.passed, finding.probe.name)


if __name__ == "__main__":
    unittest.main()
