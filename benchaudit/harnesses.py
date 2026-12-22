"""Reference benchmark harnesses.

`NAIVE` reproduces failure modes found in real LLM-serving benchmarks.
`FIXED` applies the corresponding upstream fixes. Each component is a small,
self-contained model of the mechanism, not a copy of the upstream code.
"""

from __future__ import annotations

import math
import random
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, List, Sequence, Tuple

Arrival = Tuple[int, float]  # (client index, seconds since window start)


@dataclass(frozen=True)
class Harness:
    """The pieces of a benchmark harness that the agent can probe and patch."""

    name: str
    generate_arrivals: Callable[[Sequence[float], float, float, random.Random], List[Arrival]]
    pace: Callable[[Sequence[float], Callable[[], None], Any], None]
    replay: Callable[[Sequence[float], float], List[float]]
    percentile: Callable[[Sequence[float], int], float]
    cache: Callable[[int], Any]
    start_monitor: Callable[[Callable[[], Any]], Any]


# --- Workload generation (alibaba/ServeGen#8) --------------------------------

def naive_generate_arrivals(rates, window, target_rate, rng):
    """Per-client ceil() quota; gaps scaled to fill the window, so the last arrival
    lands on the excluded boundary and is dropped."""
    total = sum(rates)
    arrivals = []
    for client, rate in enumerate(rates):
        count = math.ceil(target_rate * window * rate / total)
        gaps = [rng.expovariate(1.0) for _ in range(count)]
        if not gaps:
            continue
        scale = window / sum(gaps)
        t = 0.0
        for gap in gaps:
            t += gap * scale
            if t < window:
                arrivals.append((client, t))
    return arrivals


def fixed_generate_arrivals(rates, window, target_rate, rng):
    """Round quotas jointly with one shared offset over shuffled clients, then
    reserve a trailing gap so every scheduled arrival stays inside the window."""
    active = [client for client, rate in enumerate(rates) if rate > 0]
    if not active:
        return []
    rng.shuffle(active)
    total = sum(rates[client] for client in active)
    target = target_rate * window
    offset = rng.random()
    cumulative, previous, arrivals = 0.0, 0, []
    for client in active:
        cumulative += rates[client]
        boundary = math.floor(cumulative / total * target + offset)
        count, previous = boundary - previous, boundary
        if count == 0:
            continue
        gaps = [rng.expovariate(1.0) for _ in range(count + 1)]
        scale = window / sum(gaps)
        t = 0.0
        for gap in gaps[:-1]:
            t += gap * scale
            arrivals.append((client, min(t, math.nextafter(window, 0.0))))
    return arrivals


# --- Request pacing (sgl-project/sglang#58637, mlcommons/storage#891) -------

def naive_pace(gaps, send, clock):
    """Sleep each gap after the previous send, so send cost and timer overshoot add up."""
    for gap in gaps:
        clock.sleep(gap)
        send()


def fixed_pace(gaps, send, clock):
    """Sleep until cumulative monotonic deadlines; late sends go out immediately."""
    deadline = clock.now()
    for gap in gaps:
        deadline += gap
        wait = deadline - clock.now()
        if wait > 0:
            clock.sleep(wait)
        send()


# --- Finite trace replay (mlcommons/storage#892) -----------------------------

def naive_replay(arrivals, service_time):
    """One worker; the stop event fires at the final submission and the worker
    abandons whatever is still queued."""
    stop_at = max(arrivals)
    now, latencies = 0.0, []
    for arrival in sorted(arrivals):
        start = max(now, arrival)
        if start > stop_at:
            break
        now = start + service_time
        latencies.append(now - arrival)
    return latencies


def fixed_replay(arrivals, service_time):
    """Drain every submitted request before stopping."""
    now, latencies = 0.0, []
    for arrival in sorted(arrivals):
        now = max(now, arrival) + service_time
        latencies.append(now - arrival)
    return latencies


# --- Latency percentiles (NVIDIA/TensorRT-LLM#24116) -------------------------

def naive_percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) * p // 100, len(ordered) - 1)]


def fixed_percentile(values, p):
    """Nearest rank: the smallest value with at least p% of samples at or below it."""
    ordered = sorted(values)
    return ordered[max(-(-len(ordered) * p // 100) - 1, 0)]


# --- Prompt-state RAM cache (abetlen/llama-cpp-python#2502, #2510) -----------

class NaiveRAMCache:
    """Inserts before checking capacity and re-sums every entry per eviction."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()

    @property
    def size(self):
        return sum(state.nbytes for state in self.entries.values())

    def put(self, key, state):
        self.entries[key] = state
        self.entries.move_to_end(key)
        while self.entries and self.size > self.capacity:
            self.entries.popitem(last=False)

    def keys(self):
        return list(self.entries)


class FixedRAMCache(NaiveRAMCache):
    """Rejects states larger than the whole budget and evicts with one running total."""

    def put(self, key, state):
        if state.nbytes > self.capacity:
            return
        self.entries[key] = state
        self.entries.move_to_end(key)
        size = self.size
        while size > self.capacity:
            _, evicted = self.entries.popitem(last=False)
            size -= evicted.nbytes


# --- Memory monitor startup (openvinotoolkit/openvino.genai#5261) ------------

def naive_start_monitor(factory):
    """The worker signals readiness even when initialization fails."""
    ready, box = threading.Event(), {}

    def worker():
        try:
            box["monitor"] = factory()
        except Exception:
            pass
        finally:
            ready.set()

    thread = threading.Thread(target=worker)
    thread.start()
    ready.wait(5)
    thread.join(5)
    return box.get("monitor")


def fixed_start_monitor(factory):
    """Readiness means initialization succeeded; otherwise startup fails loudly."""
    ready, box = threading.Event(), {}

    def worker():
        try:
            box["monitor"] = factory()
            ready.set()
        except Exception as error:
            box["error"] = error

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(5)
    if not ready.is_set():
        raise RuntimeError("memory monitor failed to start") from box.get("error")
    return box["monitor"]


NAIVE = Harness(
    name="naive",
    generate_arrivals=naive_generate_arrivals,
    pace=naive_pace,
    replay=naive_replay,
    percentile=naive_percentile,
    cache=NaiveRAMCache,
    start_monitor=naive_start_monitor,
)

FIXED = Harness(
    name="fixed",
    generate_arrivals=fixed_generate_arrivals,
    pace=fixed_pace,
    replay=fixed_replay,
    percentile=fixed_percentile,
    cache=FixedRAMCache,
    start_monitor=fixed_start_monitor,
)
