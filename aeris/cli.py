"""Command-line entry point. All mutations are local simulator/checkpoint artifacts."""
import argparse
import json
import os
from pathlib import Path
from .agent import Agent
from .storage import Store
from .core import report
from .policies import load_policy
from .evaluation import candidate, evaluate, promote, rollback, atomic_json
from .inference import InferenceClient, benchmark, compare, investigate_live, quality
from .simulator import SCENARIOS

def parser():
    p=argparse.ArgumentParser(prog="aeris",description=__doc__)
    p.add_argument("--db",default=os.getenv("AERIS_DB","data/runs.sqlite3"))
    sub=p.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run",help="start a simulated incident")
    run.add_argument("--scenario",choices=SCENARIOS,default=SCENARIOS[0])
    run.add_argument("--seed",type=int,default=42)
    run.add_argument("--policy",choices=["rule","heuristic","rl","llm"],default="heuristic")
    run.add_argument("--policy-file",default="data/active_policy.json")
    run.add_argument("--steps",type=int,default=8)
    resume=sub.add_parser("resume")
    resume.add_argument("run_id"); resume.add_argument("--steps",type=int,default=8)
    status=sub.add_parser("status"); status.add_argument("run_id")
    sub.add_parser("list")
    t=sub.add_parser("train"); t.add_argument("--episodes",type=int,default=3000)
    t.add_argument("--seed",type=int,default=7); t.add_argument("--out",default="data/candidate.json")
    e=sub.add_parser("evaluate"); e.add_argument("--policy",choices=["rule","heuristic","rl"],default="rule")
    e.add_argument("--policy-file",default="data/candidate.json")
    e.add_argument("--split",choices=["validation","test"],default="test")
    e.add_argument("--count",type=int,default=100)
    for name in ["promote","rollback"]:
        a=sub.add_parser(name); a.add_argument("artifact"); a.add_argument("--active",default="data/active_policy.json")
        a.add_argument("--approve",action="store_true",help="explicitly approve local policy change after gate")
    for name in ["benchmark","live"]:
        b=sub.add_parser(name); b.add_argument("--url"); b.add_argument("--model")
        b.add_argument("--requests",type=int,default=16); b.add_argument("--concurrency",type=int,default=4)
        b.add_argument("--max-tokens",type=int,default=128); b.add_argument("--warmup",type=int,default=2)
        b.add_argument("--prefix-reuse",action="store_true"); b.add_argument("--out")
    q=sub.add_parser("quality"); q.add_argument("--url"); q.add_argument("--model"); q.add_argument("--out")
    c=sub.add_parser("compare"); c.add_argument("before"); c.add_argument("after")
    return p

def main(argv=None):
    p=parser(); a=p.parse_args(argv)
    try:
        if a.command in ("run","resume","status","list"):
            store=Store(a.db); agent=Agent(store)
            if a.command=="run":
                artifact=load_policy(a.policy_file) if a.policy=="rl" else None
                rid=agent.start(a.scenario,a.seed,a.policy,artifact)
                result=agent.run(rid,a.steps)
            elif a.command=="resume": result=agent.run(a.run_id,a.steps)
            elif a.command=="status":
                _,policy,_,s=store.load(a.run_id); result={"run_id":a.run_id,"policy":policy,**report(s)}
            else: result=store.recent()
        elif a.command=="train": result=candidate(a.out,a.episodes,a.seed)
        elif a.command=="evaluate":
            result=evaluate(a.policy,load_policy(a.policy_file) if a.policy=="rl" else None,a.split,a.count)
        elif a.command=="promote": result=promote(a.artifact,a.active,a.approve)
        elif a.command=="rollback": result=rollback(a.artifact,a.active,a.approve)
        elif a.command in ("benchmark","live"):
            client=InferenceClient(a.url,a.model)
            fn=benchmark if a.command=="benchmark" else investigate_live
            result=fn(client,requests=a.requests,concurrency=a.concurrency,max_tokens=a.max_tokens,
                      prefix_reuse=a.prefix_reuse,warmup=a.warmup)
            if a.out: atomic_json(a.out,result)
        elif a.command=="quality":
            result=quality(InferenceClient(a.url,a.model))
            if a.out: atomic_json(a.out,result)
        elif a.command=="compare": result=compare(json.loads(Path(a.before).read_text()),json.loads(Path(a.after).read_text()))
        print(json.dumps(result,indent=2))
        return 0
    except (ValueError,KeyError,RuntimeError,OSError) as exc:
        p.exit(2,f"error: {exc}\n")

if __name__=="__main__":
    raise SystemExit(main())
