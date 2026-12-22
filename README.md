# benchaudit: an agent that finds silent errors in LLM benchmarks

LLM serving benchmarks can be wrong without crashing. A load generator sends too few requests, a percentile is off by one rank, or a cache quietly drops its warm entries. The run still finishes and prints believable numbers.

`benchaudit` is a small agent that checks a benchmark harness for seven of these failures. For each one, it runs an experiment in a deterministic sandbox, swaps in the fixed component, and runs the experiment again to confirm the fix. Each failure is a bug I found in an open-source project between November and December 2026 and submitted a fix for. Every finding links to that upstream pull request; the table below shows whether each one is merged or still open.

- **No dependencies.** Python 3.10+ standard library only.
- **Deterministic.** Uses a simulated clock and counted operations, so results don't depend on machine speed.
- **Optional LLM planner.** Any OpenAI-compatible model can drive the agent through one tool, `run_probe`. The numbers in the report always come from the sandbox, not from the model.

## Try it (10 seconds)

```bash
git clone https://github.com/yezhengli-Mr9/ai-agent-demo
cd ai-agent-demo
python -m benchaudit                 # audit the buggy harness: finds 7 issues and verifies 7 fixes
python -m benchaudit --target fixed  # audit the fixed harness: 7/7 pass, exit code 0
```

```text
[plan]   7 probes against harness 'naive'
[probe]  arrival_budget   FAIL  5-19 of 100 arrivals (20 seeds)
[patch]  arrival_budget   swap in reference `generate_arrivals` (alibaba/ServeGen#8)
[verify] arrival_budget   PASS  100-100 of 100 arrivals (20 seeds)
[probe]  pacing_drift     FAIL  174 of 250 req/s offered
[patch]  pacing_drift     swap in reference `pace` (sgl-project/sglang#58637, mlcommons/storage#891)
[verify] pacing_drift     PASS  250 of 250 req/s offered
...
Harness 'naive': 0 passed, 7 failed; 7/7 fixes verified in the sandbox.
```

## How the agent works

```mermaid
flowchart LR
    P[plan] --> R[probe the target]
    R -->|fails| S[patch in the reference component]
    S --> V[verify the probe passes]
    R -->|passes| O[report]
    V --> O
```

A harness is a dataclass with six swappable parts: `generate_arrivals`, `pace`, `replay`, `percentile`, `cache`, and `start_monitor`. A probe tests one part. If the target fails, the agent swaps in the reference implementation of only that part, which isolates the failure to that component.

## What it checks

| Probe | Silent failure | Buggy → fixed (measured) | Upstream fix |
|---|---|---|---|
| `arrival_budget` | Per-client rounding drops the last arrival in each window | 5–19 → **100** of 100 arrivals | [alibaba/ServeGen#8](https://github.com/alibaba/ServeGen/pull/8) (open) |
| `pacing_drift` | Sleeping a fixed gap after each send adds up the send time and oversleep | 174 → **250** of 250 req/s | [sgl-project/sglang#58637](https://github.com/sgl-project/sglang/pull/58637), [mlcommons/storage#891](https://github.com/mlcommons/storage/pull/891) (open) |
| `replay_drain` | Trace replay stops when the trace ends, not when requests finish | 1/32 → **32/32** completed (p99 10 → 320 ms) | [mlcommons/storage#892](https://github.com/mlcommons/storage/pull/892) (open) |
| `percentiles` | Wrong rank index: one 5 s outlier among 99 × 100 ms gives p99 = 5000 | 5000 → **100** ms | [NVIDIA/TensorRT-LLM#24116](https://github.com/NVIDIA/TensorRT-LLM/pull/24116) (open) |
| `cache_admission` | Clearing space for a state larger than the cache empties the cache | 0/10 → **10/10** warm states kept | [abetlen/llama-cpp-python#2502](https://github.com/abetlen/llama-cpp-python/pull/2502) (open) |
| `cache_eviction` | Bulk eviction sums every cached size again for each eviction (quadratic) | 376,251 → **1,502** size reads | [abetlen/llama-cpp-python#2510](https://github.com/abetlen/llama-cpp-python/pull/2510) (open) |
| `monitor_startup` | Memory monitor reports ready even when it failed to start | run continues → **run stops** | [openvinotoolkit/openvino.genai#5261](https://github.com/openvinotoolkit/openvino.genai/pull/5261) (**merged**) |

The sandbox mechanisms are short, standalone reproductions of each bug class. They aren't copies of the upstream code.

## Audit your own harness

Start from the reference harness and replace any part with your own code ([examples/my_harness.py](examples/my_harness.py)):

```python
from dataclasses import replace
from benchaudit.harnesses import FIXED

HARNESS = replace(FIXED, name="my_harness", percentile=my_percentile)
```

```bash
python -m benchaudit --target examples.my_harness:HARNESS
# FAIL  percentiles  p99 of 99x100 ms + one 5000 ms = 149 (nearest rank: 100)
```

Other options: `--json` prints machine-readable output, `--markdown report.md` writes a report table, and `--list` lists the probes. The exit code is 1 when any probe fails, so you can use it as a CI gate.

## Let an LLM drive it (optional)

```bash
export OPENAI_API_KEY=...                       # any OpenAI-compatible endpoint
export OPENAI_BASE_URL=https://api.openai.com/v1 # optional
export OPENAI_MODEL=gpt-4o-mini                  # optional
python -m benchaudit --llm
```

The model decides which probes to run, and when to test the fix, through the `run_probe(name, with_fix)` tool, then writes a summary. Invalid tool calls go back to the model as errors. Any probe the model skips still runs before the report, so the report is always complete. Tested with `gpt-4.1-mini`. The tests use a scripted fake model, so they don't need network access.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover these cases: every naive probe fails and every fix verifies; a single bad component is isolated; a client-selection bias by list position is caught; CLI exit codes and JSON output; and the LLM loop, including invalid calls and gap filling.

## Open-source work, Nov 6 – Dec 22, 2026

This repo covers the benchmarking theme. Over the same period I opened **246 pull requests**, and **24 were merged across 18 projects**:

| Area | Merged pull requests |
|---|---|
| LLM serving and tooling | [openvino.genai#5261](https://github.com/openvinotoolkit/openvino.genai/pull/5261) benchmark memory-monitor startup · [TypeChat#554](https://github.com/microsoft/TypeChat/pull/554) repair overflowing JSON output · [magnitude#611](https://github.com/magnitudedev/magnitude/pull/611) dedupe llama.cpp cache roots · [MemMachine#2063](https://github.com/MemMachine/MemMachine/pull/2063) Ollama CI on macOS · [mcp-scanner#379](https://github.com/cisco-ai-defense/mcp-scanner/pull/379) UTF-8 BOM JSON |
| Data and numerics | [delta-rs#5242](https://github.com/delta-io/delta-rs/pull/5242) streamed merge pruning · [statistics#553](https://github.com/gnu-octave/statistics/pull/553), [#554](https://github.com/gnu-octave/statistics/pull/554), [#555](https://github.com/gnu-octave/statistics/pull/555), [#556](https://github.com/gnu-octave/statistics/pull/556) pdist and datasample · [pycma#406](https://github.com/CMA-ES/pycma/pull/406) NaN fitness · [meteostat#392](https://github.com/meteostat/meteostat/pull/392) monthly completeness |
| Scientific simulation | [torch-sim#656](https://github.com/TorchSim/torch-sim/pull/656), [#681](https://github.com/TorchSim/torch-sim/pull/681) correlations · [pathsim#352](https://github.com/pathsim/pathsim/pull/352), [#354](https://github.com/pathsim/pathsim/pull/354) checkpoints and seeded reset · [sap-voicebox#7](https://github.com/ImperialCollegeLondon/sap-voicebox/pull/7) overlap-add streaming |
| Developer tools and languages | [dafny#6777](https://github.com/dafny-lang/dafny/pull/6777) ZonedDateTime · [git-town#6367](https://github.com/git-town/git-town/pull/6367) JSON status · [OpenCLI#3014](https://github.com/jackwener/OpenCLI/pull/3014) JSON Lines · [gopass#3739](https://github.com/gopasspw/gopass/pull/3739) token expiry audit |
| Policy and healthcare rules | [policyengine-us#12641](https://github.com/PolicyEngine/policyengine-us/pull/12641), [#12642](https://github.com/PolicyEngine/policyengine-us/pull/12642) Minnesota and Louisiana credits · [davinci-pas-test-kit#126](https://github.com/inferno-framework/davinci-pas-test-kit/pull/126) UUID URNs |

## License

MIT
