"""Rule, heuristic, and tabular Q-learning policies. No arbitrary tool execution."""
import json, random, math
from pathlib import Path
from .core import State, allowed, step
from .simulator import SCENARIOS, TRIALS, ACTIONS, compliant, symptom

VERSION = 1
def rule(s: State) -> str:
    choices = allowed(s)
    # Exhaustive diagnostic baseline: collect logs and test every candidate.
    for a in ("inspect_metrics", "inspect_logs", "benchmark_baseline", *TRIALS, "finish"):
        if a in choices: return a
    raise ValueError("no available action")

def heuristic(s: State) -> str:
    choices = allowed(s)
    if "finish" in choices and any(compliant(x) for x in s.trials.values()): return "finish"
    if s.metrics and s.baseline:
        suggested = dict(zip(("queue_high","memory_high","prefix_miss","worker_down"), TRIALS)).get(symptom(s.metrics))
        if suggested in choices: return suggested
    # No hindsight or hidden incident label.
    if "benchmark_baseline" in choices: return "benchmark_baseline"
    return rule(s)

def q_action(s: State, table: dict, rng: random.Random | None = None, epsilon: float = 0.0):
    choices = allowed(s)
    if not choices: raise ValueError("no available action")
    if rng and rng.random() < epsilon: return rng.choice(choices)
    row = table.get(s.key(), {})
    if not row: return heuristic(s)
    return max(choices, key=lambda a: (row.get(a, 0.0), a == heuristic(s)))

def train(episodes: int = 3000, seed: int = 7):
    if not 1 <= episodes <= 100000: raise ValueError("episodes must be 1..100000")
    rng = random.Random(seed)
    q = {}
    for i in range(episodes):
        s = State(SCENARIOS[i % len(SCENARIOS)], i % 6000)
        epsilon = max(.03, .5*(1-i/episodes))
        while allowed(s):
            key = s.key()
            a = q_action(s, q, rng, epsilon)
            r = step(s, a, "training")
            nxt = allowed(s)
            future = max((q.get(s.key(), {}).get(v, 0.0) for v in nxt), default=0)
            row = q.setdefault(key, {})
            old = row.get(a, 0.0)
            row[a] = old + .20*(r + .95*future - old)
    return {"schema_version": VERSION, "episodes": episodes, "seed": seed, "q": q}

def load_policy(path):
    obj = json.loads(Path(path).read_text())
    if obj.get("schema_version") != VERSION or not isinstance(obj.get("q"), dict):
        raise ValueError("incompatible policy artifact")
    for key, row in obj["q"].items():
        if not isinstance(key, str) or not isinstance(row, dict): raise ValueError("invalid policy")
        for a, value in row.items():
            if a not in ACTIONS or type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError("invalid Q value")
    return obj
