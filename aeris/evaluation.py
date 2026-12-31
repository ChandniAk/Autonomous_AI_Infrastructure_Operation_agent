"""Deterministic validation and holdout evaluation; explicit promotion and rollback."""
from pathlib import Path
import json, hashlib, statistics, os, tempfile, time
from .core import State, allowed, step
from .policies import rule, heuristic, q_action, train, load_policy
from .simulator import SCENARIOS

SPLITS = {"validation":10000, "test":20000}

def evaluate(policy="rule", artifact=None, split="test", count=100):
    if split not in SPLITS or not 4 <= count <= 1000: raise ValueError("invalid evaluation split/count")
    if policy not in ("rule","heuristic","rl"): raise ValueError("invalid offline policy")
    if policy=="rl" and artifact is None: raise ValueError("RL requires policy file")
    rows=[]
    for i in range(count):
        s=State(SCENARIOS[i%len(SCENARIOS)], SPLITS[split]+i)
        while allowed(s):
            a=rule(s) if policy=="rule" else heuristic(s) if policy=="heuristic" else q_action(s,artifact["q"])
            step(s,a,policy)
        rows.append({"scenario":s.scenario,"success":s.success,"steps":len(s.trace),"reward":s.reward})
    return {"mode":"simulation","split":split,"policy":policy,"episodes":count,
            "success_rate":statistics.mean(r["success"] for r in rows),
            "mean_steps":statistics.mean(r["steps"] for r in rows),
            "mean_reward":statistics.mean(r["reward"] for r in rows),
            "per_scenario":{n:statistics.mean(r["success"] for r in rows if r["scenario"]==n) for n in SCENARIOS}}

def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        tmp=f.name
        json.dump(data,f,indent=2,sort_keys=True); f.write("\n"); f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def candidate(path, episodes=3000, seed=7):
    obj=train(episodes,seed)
    baseline=evaluate("rule",split="validation")
    result=evaluate("rl",obj,split="validation")
    obj["validation"]={"baseline":baseline,"heuristic":evaluate("heuristic",split="validation"),"candidate":result}
    atomic_json(path,obj)
    return obj["validation"]

def promote(candidate_path, active_path, approved=False):
    if not approved: raise ValueError("explicit human approval is required")
    obj=load_policy(candidate_path)
    baseline=evaluate("rule",split="test")
    result=evaluate("rl",obj,split="test")
    strong=evaluate("heuristic",split="test")
    # Prevent new policy from doing worse than exhaustive baseline in the synthetic environment.
    gate=(result["success_rate"]>=baseline["success_rate"] and
          result["mean_steps"]<=baseline["mean_steps"] and
          result["success_rate"]>=strong["success_rate"] and
          result["mean_reward"]>=strong["mean_reward"]-1e-9 and
          all(result["per_scenario"][n]>=baseline["per_scenario"][n] for n in SCENARIOS))
    if not gate: raise ValueError("held-out promotion gate failed")
    active=Path(active_path)
    archive=None
    if active.exists():
        old=load_policy(active)
        archive=str(active.with_name(active.stem+"."+hashlib.sha256(active.read_bytes()).hexdigest()[:12]+".json"))
        atomic_json(archive,old)
    obj["promotion"]={"baseline":baseline,"heuristic":strong,"candidate":result,"approved_at":time.time()}
    atomic_json(active,obj)
    return {"promoted":str(active),"previous_version":archive,"gate_passed":True,"evaluation":result}

def rollback(archive, active, approved=False):
    if not approved: raise ValueError("explicit human approval is required")
    # Run the same current holdout gate even for an older version.
    return promote(archive,active,approved=True)
