"""Deterministic synthetic incidents. Values are illustrative, not GPU measurements."""
from dataclasses import asdict, dataclass
import random

SCENARIOS = ("queue_saturation", "kv_pressure", "repeated_prefix", "worker_unhealthy")
TRIALS = ("trial_batching", "trial_memory_budget", "trial_prefix_cache", "trial_worker_recovery")
ACTIONS = ("inspect_metrics", "inspect_logs", "benchmark_baseline", *TRIALS, "finish")
ADVICE = {
    "trial_batching": "Evaluate a higher batch capacity under an identical workload.",
    "trial_memory_budget": "Evaluate a smaller per-request context budget; reject quality regressions.",
    "trial_prefix_cache": "Evaluate prefix caching with repeated and unique prompts.",
    "trial_worker_recovery": "Investigate and recover the unhealthy worker in an approved maintenance window.",
}
LOGS = {
    "queue_saturation": "WARN scheduler: waiting requests increasing; workers healthy",
    "kv_pressure": "WARN cache: allocation pressure; preemption increasing",
    "repeated_prefix": "INFO workload: repeated system prompts; no prefix reuse",
    "worker_unhealthy": "ERROR worker: heartbeat missed; failed requests increasing",
}

@dataclass(frozen=True)
class Metrics:
    p95_ms: float
    output_tokens_s: float
    gpu_memory_pct: float
    gpu_util_pct: float
    queue_depth: int
    error_rate: float
    quality: float
    prefix_hit_rate: float
    healthy: bool

    def as_dict(self):
        return asdict(self)

def compliant(m: dict) -> bool:
    return (m["p95_ms"] <= 1800 and m["error_rate"] <= .02
            and m["quality"] >= .97 and m["gpu_memory_pct"] <= 95
            and m["healthy"])

def utility(m: dict) -> float:
    # Explicit objective: latency/throughput efficiency, with strong reliability penalties.
    return (m["output_tokens_s"] / 100 - m["p95_ms"] / 1000
            - 25*m["error_rate"] - 30*max(0, .97-m["quality"])
            - 0.05*max(0, m["gpu_memory_pct"]-95))

def best_trial(trials: dict) -> str | None:
    if not trials:
        return None
    return max(trials, key=lambda t: (compliant(trials[t]), utility(trials[t]), t))

def symptom(m: dict) -> str:
    """Discretized observable state used by the RL controller."""
    if not m["healthy"]: return "worker_down"
    if m["gpu_memory_pct"] >= 95: return "memory_high"
    if m["prefix_hit_rate"] < .05 and m["gpu_util_pct"] < 65: return "prefix_miss"
    if m["queue_depth"] >= 10: return "queue_high"
    return "other"

class Simulator:
    def __init__(self, scenario: str, seed: int):
        if scenario not in SCENARIOS:
            raise ValueError("unknown scenario")
        self.scenario, self.seed = scenario, seed

    def measure(self, action: str = "benchmark_baseline") -> dict:
        if action not in ("benchmark_baseline", "inspect_metrics", *TRIALS):
            raise ValueError("unknown measurement")
        rows = {
            "queue_saturation": [2900, 140, 81, 93, 27, .008, .99, .12, True],
            "kv_pressure": [3200, 120, 98, 87, 19, .055, .99, .10, True],
            "repeated_prefix": [2500, 155, 79, 52, 15, .006, .99, .01, True],
            "worker_unhealthy": [3900, 70, 68, 32, 31, .24, .99, .10, False],
        }
        a = rows[self.scenario].copy()
        optimum = dict(zip(SCENARIOS, TRIALS))[self.scenario]
        if action in TRIALS:
            if action == optimum:
                a = [1250, 245, 83, 85, 3, .004, .985, .72 if action == "trial_prefix_cache" else .12, True]
            elif action == "trial_memory_budget":
                # A tempting but quality-degrading intervention on other workloads.
                a[0] *= .78; a[1] *= 1.1; a[2] -= 12; a[6] = .90
            elif action == "trial_batching":
                a[0] *= .88; a[1] *= 1.2; a[2] = min(100, a[2]+8)
            elif action == "trial_prefix_cache":
                a[0] *= .9; a[1] *= 1.08; a[2] = min(100, a[2]+2)
            elif action == "trial_worker_recovery":
                a[0] *= .97
        rng = random.Random(self.seed)
        a[0] *= rng.uniform(.94, 1.06)
        a[1] *= rng.uniform(.96, 1.04)
        return Metrics(round(a[0], 2), round(a[1], 2), *a[2:]).as_dict()

    def logs(self):
        return LOGS[self.scenario]
