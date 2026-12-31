# Four-week learning roadmap

The repo is a starting point, not a substitute for implementing and understanding the system.
Work through one module at a time; make a Git commit and write your own experiment results
at each milestone. Allow 2–3 hours/day. Start locally on your Mac; GPU tasks can run over
SSH against an authorized GX10. Keep company data and credentials out of public repositories.

## Week 1 — AI inference engineering

| Day | Learn | Hands-on exercise |
|---|---|---|
| 1 | Architecture and latency budgets | Run all 4 scenarios; draw your own diagram |
| 2 | GPU memory, bandwidth, CUDA, prefill/decode | Calculate theoretical weight-memory footprint |
| 3 | KV cache and attention | Estimate KV cache bytes per token from model config |
| 4 | vLLM serving and streaming | Start compatible model on GPU; inspect stream events |
| 5 | Throughput, TTFT, TPOT | Study inference.py; measure concurrency 1 and 4 |
| 6 | Batching and queueing | Measure concurrency 8, 16 under comparable workloads |
| 7 | Evaluation discipline | Commit baseline report with hardware, model revision and configs |

## Week 2 — Agent harness and memory

| Day | Learn | Hands-on exercise |
|---|---|---|
| 8 | State machine | Read core.py and diagram allowed transitions |
| 9 | Tool schemas and validation | Add one safe read-only synthetic diagnostic action |
| 10 | Planning and execution | Add a new synthetic scenario with explicit acceptance criteria |
| 11 | Multi-turn agent decisions | Compare rule, heuristic, and optional LLM policy |
| 12 | SQLite, revisions and persistence | Interrupt and resume; inspect stored trajectory |
| 13 | Failure handling | Add invalid-output and replay tests |
| 14 | Long-horizon extension | Introduce a dependent multi-stage task and checkpoint tests |

## Week 3 — Agent learning and optimization

| Day | Learn | Hands-on exercise |
|---|---|---|
| 15 | MDP: state, action, reward, transition | Map each simulator component |
| 16 | Q-learning and exploration | Re-implement the update rule yourself |
| 17 | Policy evaluation | Plot rewards and compare exhaustive vs heuristic vs learned |
| 18 | Distribution shift | Change random noise or add a mixed incident; retest |
| 19 | Controlled improvement | Train candidate, run validation, promote with approval |
| 20 | Inference optimization | Tune one approved vLLM configuration at a time |
| 21 | Quality trade-offs | Evaluate a supported quantized model; document latency vs quality |

## Week 4 — Production engineering

| Day | Learn | Hands-on exercise |
|---|---|---|
| 22 | FastAPI contract | Call API, inspect validation errors and authentication |
| 23 | Containerization | Build/run Compose locally; test restart recovery |
| 24 | Observability | Use metrics/Grafana, add a useful counter or alert |
| 25 | Threat modeling | Test prompt injection, unauthorized actions and budget limits |
| 26 | CI and regression checks | Read workflow; add a regression dimension |
| 27 | Rollback and operations | Promote a new policy then run documented rollback |
| 28 | Evaluation finalization | Publish measured results with units and limitations |
| 29 | Technical writing | Update architecture, assumptions and runbook |
| 30 | Portfolio demo | Record a 3-minute demo of issue, evidence, intervention and results |

## What to measure on real hardware

Track model ID + revision, engine version, GPU and memory, driver/CUDA version, config
flags, prompt set, output limits, sampling settings, warmups, request rate/concurrency,
p50/p95/p99 latency, TTFT, output throughput, failure rate, and quality accuracy.
Run repeated trials and record variability. Use an isolated authorized test instance.
Do not use synthetic simulator performance as an actual latency or throughput claim.

## Interview preparation

Answer these questions with your own evidence:
- Why does queue delay increase under concurrency? Why can GPU memory stay high with low GPU utilization?
- What distinguishes prefill from decode and why does KV memory grow?
- What is the difference between an LLM and its harness?
- Why is Q-learning used here? Why does the heuristic tie it in this toy environment?
- How would you evaluate a learned controller on unseen incidents?
- How do checkpoint revisions and retries prevent duplicate execution?
- What safety gates can be deterministic? Which require human review?
- What would need to change for multi-node, multi-tenant production serving?
