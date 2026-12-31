"""Durable runs with bounded action selection and deterministic evidence validation."""
from .core import State, allowed, step, report, MAX_STEPS
from .policies import rule, heuristic, q_action
from .inference import InferenceClient
from .storage import Store

class Agent:
    def __init__(self, store: Store, client=None):
        self.store = store
        self.client = client

    def start(self, scenario, seed, policy="heuristic", policy_data=None):
        if policy not in ("rule","heuristic","rl","llm"):
            raise ValueError("invalid policy")
        from .simulator import Simulator
        Simulator(scenario,seed)
        if policy=="rl" and not policy_data: raise ValueError("RL requires trained policy")
        return self.store.create(State(scenario,seed),policy,policy_data)

    def run(self, run_id, steps=MAX_STEPS):
        if not 1 <= steps <= MAX_STEPS: raise ValueError("invalid step budget")
        rev, policy, data, s = self.store.load(run_id)
        for _ in range(steps):
            choices = allowed(s)
            if not choices: break
            source = policy
            if policy=="rule": a=rule(s)
            elif policy=="heuristic": a=heuristic(s)
            elif policy=="rl": a=q_action(s,data["q"])
            else:
                try:
                    a=(self.client or InferenceClient()).choose(s.observable(), choices)
                    if a not in choices: raise ValueError("unapproved action")
                except Exception:
                    a=heuristic(s); source="heuristic_fallback"
            step(s,a,source)
            rev=self.store.save(run_id,rev,s)
        return {"run_id":run_id,"policy":policy,**report(s)}
