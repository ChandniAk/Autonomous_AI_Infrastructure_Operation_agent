"""Optional local FastAPI control plane. No production-write tools or user-supplied URLs."""
import os
import secrets
import threading
from typing import Literal
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from .agent import Agent
from .storage import Store
from .core import report
from .policies import load_policy

store=Store(os.getenv("AERIS_DB","data/runs.sqlite3"))
agent=Agent(store)
slots=threading.BoundedSemaphore(4)
app=FastAPI(title="AERIS Operations Agent",version="0.1.0")

def auth(authorization: str | None = Header(default=None)):
    token=os.getenv("AERIS_API_TOKEN","")
    if token and not secrets.compare_digest(authorization or "", "Bearer "+token):
        raise HTTPException(401,"invalid credentials")

class RunRequest(BaseModel):
    scenario: Literal["queue_saturation","kv_pressure","repeated_prefix","worker_unhealthy"]="queue_saturation"
    seed: int=42
    policy: Literal["rule","heuristic","rl","llm"]="heuristic"
    steps: int=Field(default=8,ge=1,le=8)

class ResumeRequest(BaseModel):
    steps: int=Field(default=8,ge=1,le=8)

def execute(rid,steps):
    if not slots.acquire(blocking=False): raise HTTPException(429,"agent worker pool full")
    try:
        return agent.run(rid,steps)
    except KeyError: raise HTTPException(404,"run not found")
    except RuntimeError: raise HTTPException(409,"checkpoint changed; reload before resuming")
    except ValueError as exc: raise HTTPException(400,str(exc))
    finally: slots.release()

@app.get("/health")
def health(): return {"status":"ok","mode":"simulation"}

@app.get("/metrics",dependencies=[Depends(auth)],response_class=PlainTextResponse)
def metrics():
    return "\n".join(f"# TYPE {k} gauge\n{k} {v}" for k,v in store.metrics().items())+"\n"

@app.post("/runs",dependencies=[Depends(auth)])
def new_run(body: RunRequest):
    artifact=None
    try:
        if body.policy=="rl":
            artifact=load_policy(os.getenv("AERIS_POLICY_FILE","data/active_policy.json"))
    except (OSError,ValueError): raise HTTPException(400,"active RL policy unavailable")
    # Start is cheap; all expensive work uses the bounded pool.
    rid=agent.start(body.scenario,body.seed,body.policy,artifact)
    return execute(rid,body.steps)

@app.post("/runs/{run_id}/resume",dependencies=[Depends(auth)])
def resume(run_id: str, body: ResumeRequest): return execute(run_id,body.steps)

@app.get("/runs/{run_id}",dependencies=[Depends(auth)])
def get_run(run_id: str):
    try:
        _,policy,_,s=store.load(run_id)
    except KeyError: raise HTTPException(404,"run not found")
    return {"run_id":run_id,"policy":policy,**report(s)}

@app.get("/runs",dependencies=[Depends(auth)])
def recent_runs(): return store.recent()
