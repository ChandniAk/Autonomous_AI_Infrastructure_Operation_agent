"""Agent state machine, deterministic safety policy, evidence and rewards."""
from dataclasses import dataclass, field, asdict
from .simulator import ACTIONS, TRIALS, Simulator, best_trial, compliant, symptom, ADVICE, utility

MAX_STEPS = 8
PLAN = ["Inspect telemetry", "Collect baseline", "Test isolated candidate configurations",
        "Compare evidence against SLO and quality gates", "Produce recommendation"]

@dataclass
class State:
    scenario: str
    seed: int
    metrics: dict | None = None
    logs: str | None = None
    baseline: dict | None = None
    trials: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    status: str = "running"
    reward: float = 0.0
    recommendation: str | None = None
    success: bool = False

    def snapshot(self):
        return asdict(self)

    def observable(self):
        # The hidden incident label is not available to the policy or model.
        return {k: v for k, v in self.snapshot().items() if k not in ("scenario", "seed")}

    def key(self):
        return "|".join([symptom(self.metrics) if self.metrics else "unobserved",
                         str(int(self.logs is not None)), str(int(self.baseline is not None)),
                         ",".join(t for t in TRIALS if t in self.trials),
                         str(int(any(compliant(t) for t in self.trials.values())))])

def allowed(s: State) -> tuple[str, ...]:
    if s.status != "running" or len(s.trace) >= MAX_STEPS: return ()
    if s.metrics is None: return ("inspect_metrics",)
    if s.baseline is None:
        return ("benchmark_baseline",) if s.logs is not None else ("inspect_logs", "benchmark_baseline")
    remaining = [t for t in TRIALS if t not in s.trials]
    if s.trials and len(s.trace) >= MAX_STEPS-1: return ("finish",)
    actions = remaining + (["inspect_logs"] if s.logs is None else [])
    if s.trials: actions.append("finish")
    return tuple(actions)

def step(s: State, action: str, source: str = "policy") -> float:
    if action not in ACTIONS or action not in allowed(s):
        raise ValueError("action denied: outside allowlist or invalid in current state")
    env = Simulator(s.scenario, s.seed)
    reward = -.25  # every tool step has a cost
    if action == "inspect_metrics":
        s.metrics = env.measure(action); observation = s.metrics
    elif action == "inspect_logs":
        s.logs = env.logs(); observation = {"logs": s.logs}
    elif action == "benchmark_baseline":
        s.baseline = env.measure(); observation = s.baseline
    elif action in TRIALS:
        s.trials[action] = env.measure(action); observation = s.trials[action]
        if not compliant(observation): reward -= .15
    else:
        s.recommendation = best_trial(s.trials)
        best = s.trials[s.recommendation]
        s.success = compliant(best) and utility(best) > utility(s.baseline)
        s.status = "complete"
        reward += 10.0 if s.success else -5.0
        observation = {"recommendation": s.recommendation, "meets_slo": s.success}
    s.reward = round(s.reward+reward, 6)
    s.trace.append({"step": len(s.trace)+1, "action": action, "source": source,
                    "observation": observation, "reward": round(reward, 6)})
    return reward

def report(s: State):
    selected = s.trials.get(s.recommendation, {}) if s.recommendation else {}
    return {
        "mode": "simulation", "scenario": s.scenario, "status": s.status,
        "plan": PLAN, "baseline": s.baseline, "candidate_results": s.trials,
        "selected_candidate": s.recommendation if s.success else None,
        "recommendation": ADVICE[s.recommendation] if s.success else "No validated change; collect more evidence.",
        "selected_metrics": selected if s.success else None,
        "success": s.success, "reward": s.reward, "steps": len(s.trace),
        "p95_improvement_pct": round(100*(1-selected["p95_ms"]/s.baseline["p95_ms"]), 2) if s.success else None,
        "throughput_improvement_pct": round(100*(selected["output_tokens_s"]/s.baseline["output_tokens_s"]-1), 2) if s.success else None,
        "approval_required_for_real_change": True,
        "trace": s.trace,
    }
