"""Sandbox experiments. Each probe checks one way a benchmark can silently
measure the wrong thing, using simulated clocks so results are deterministic."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

from .harnesses import Harness


@dataclass(frozen=True)
class Result:
    passed: bool
    metric: str


@dataclass(frozen=True)
class Probe:
    name: str
    component: str  # Harness field the probe exercises and the agent may patch
    question: str
    refs: Tuple[str, ...]
    run: Callable[[Harness], Result]


def _arrival_budget(harness: Harness) -> Result:
    counts, by_position = [], False
    for seed in range(20):
        arrivals = harness.generate_arrivals([1.0] * 200, 100.0, 1.0, random.Random(seed))
        counts.append(len(arrivals))
        parities = {client % 2 for client, _ in arrivals}
        by_position |= len(arrivals) >= 20 and len(parities) == 1
    metric = f"{min(counts)}-{max(counts)} of 100 arrivals (20 seeds)"
    if by_position:
        metric += "; clients chosen by list position"
    return Result(set(counts) == {100} and not by_position, metric)


class SimClock:
    """Each sleep overshoots by 0.25 ms, like a real OS timer."""

    def __init__(self, overshoot: float = 0.00025):
        self.t, self.overshoot = 0.0, overshoot

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds + self.overshoot


def _pacing_drift(harness: Harness) -> Result:
    clock, sent = SimClock(), []

    def send():
        sent.append(clock.now())
        clock.t += 0.0015  # 1.5 ms of client work per request

    harness.pace([0.004] * 300, send, clock)
    rate = (len(sent) - 1) / (sent[-1] - sent[0])
    return Result(rate >= 245, f"{rate:.0f} of 250 req/s offered")


def _replay_drain(harness: Harness) -> Result:
    latencies = harness.replay([0.0] * 32, 0.010)
    ordered = sorted(latencies)
    p99 = ordered[max(-(-len(ordered) * 99 // 100) - 1, 0)] * 1000 if ordered else 0.0
    return Result(len(latencies) == 32, f"{len(latencies)}/32 completed, p99 {p99:.0f} ms")


_PERCENTILE_CASES = [
    ("99x100 ms + one 5000 ms", [100] * 99 + [5000], 99, 100),
    ("1..100 ms", list(range(1, 101)), 50, 50),
    ("1..10 ms", list(range(1, 11)), 90, 9),
    ("[1, 2] ms", [1, 2], 50, 1),
]


def _percentiles(harness: Harness) -> Result:
    for label, values, p, expected in _PERCENTILE_CASES:
        got = harness.percentile(values, p)
        if got != expected:
            return Result(False, f"p{p} of {label} = {got:g} (nearest rank: {expected:g})")
    return Result(True, f"nearest rank in {len(_PERCENTILE_CASES)}/{len(_PERCENTILE_CASES)} cases")


class _State:
    reads = 0

    def __init__(self, nbytes: int):
        self._nbytes = nbytes

    @property
    def nbytes(self) -> int:
        _State.reads += 1
        return self._nbytes


def _cache_admission(harness: Harness) -> Result:
    cache = harness.cache(100)
    for i in range(10):
        cache.put(f"warm-{i}", _State(10))
    cache.put("oversized", _State(150))
    kept = sum(str(key).startswith("warm-") for key in cache.keys())
    return Result(kept == 10, f"{kept}/10 warm states kept after one oversized insert")


def _cache_eviction(harness: Harness) -> Result:
    cache = harness.cache(1000)
    for i in range(1000):
        cache.put(i, _State(1))
    _State.reads = 0
    cache.put("large", _State(500))
    reads = _State.reads
    return Result(reads <= 4000, f"{reads:,} size reads to evict 500 states")


def _monitor_startup(harness: Harness) -> Result:
    def broken_monitor():
        raise OSError("memory sampler unavailable")

    try:
        monitor = harness.start_monitor(broken_monitor)
    except Exception:
        return Result(True, "failed startup stopped the benchmark")
    state = "no monitor" if monitor is None else "a monitor object"
    return Result(False, f"benchmark continued with {state} after startup failed")


PROBES: Dict[str, Probe] = {
    probe.name: probe
    for probe in [
        Probe(
            "arrival_budget", "generate_arrivals",
            "Does the workload generator offer the requested number of arrivals?",
            ("https://github.com/alibaba/ServeGen/pull/8",),
            _arrival_budget,
        ),
        Probe(
            "pacing_drift", "pace",
            "Does the client keep the target request rate when sending takes time?",
            ("https://github.com/sgl-project/sglang/pull/58637",
             "https://github.com/mlcommons/storage/pull/891"),
            _pacing_drift,
        ),
        Probe(
            "replay_drain", "replay",
            "Does finite trace replay finish every submitted request?",
            ("https://github.com/mlcommons/storage/pull/892",),
            _replay_drain,
        ),
        Probe(
            "percentiles", "percentile",
            "Are reported p50/p90/p99 latencies the true nearest-rank values?",
            ("https://github.com/NVIDIA/TensorRT-LLM/pull/24116",),
            _percentiles,
        ),
        Probe(
            "cache_admission", "cache",
            "Does one oversized prompt state flush the warm cache?",
            ("https://github.com/abetlen/llama-cpp-python/pull/2502",),
            _cache_admission,
        ),
        Probe(
            "cache_eviction", "cache",
            "Does bulk cache eviction stay linear?",
            ("https://github.com/abetlen/llama-cpp-python/pull/2510",),
            _cache_eviction,
        ),
        Probe(
            "monitor_startup", "start_monitor",
            "Does a failed memory monitor stop the run instead of reporting ready?",
            ("https://github.com/openvinotoolkit/openvino.genai/pull/5261",),
            _monitor_startup,
        ),
    ]
}
