# System design

## Goal

Build a bounded operations-agent harness around an inference workload, demonstrate measurable
agent policies and reliable deployment, then extend it to actual inference optimization.
Scope: one developer, roughly one month, single GPU host when available.

## Functional requirements

| ID | Requirement | Implementation |
|---|---|---|
| FR1 | Observe incident telemetry and optionally logs | Simulator and read-only metric adapter |
| FR2 | Test optimization candidates without changing actual infrastructure | Isolated synthetic experiments |
| FR3 | Plan, use tools, validate evidence, complete task | State machine with bounded action selection |
| FR4 | Pause and resume | SQLite checkpoint after every action |
| FR5 | Learn from episodes | Tabular Q-learning |
| FR6 | Evaluate and gate model/policy changes | Validation, holdout, explicit local promotion |
| FR7 | Measure live inference | OpenAI-compatible streaming load test and quality smoke set |
| FR8 | Provide local observability | REST API, Prometheus and Grafana |
| FR9 | Support repeatable operations | Docker Compose, CI, runbook |

## Non-functional requirements

- Safety: no shell, arbitrary tool, model-generated network destination or infrastructure
  modification tool. Production change is an operator responsibility.
- Bounded execution: at most 8 simulator steps, finite benchmark parameters; API limits
  simultaneous executing runs to 4 per process.
- Persistence: atomic SQLite transaction for each checkpoint, optimistic concurrency.
- Predictability: seeded synthetic environment, versioned Q table and isolated held-out seeds.
- Security: bind to loopback by default; optional API bearer token; trusted network only.
  For real deployment require TLS, identity/access management, an external authorization
  layer, rate limits, secret manager, tenant isolation and hard resource quotas.
- Maintainability: modular Python package, tests; no mandatory model dependencies for simulator.
- Quality: reject synthetic candidate below 0.97 quality score, >2% errors, >1800 ms p95,
  >95% GPU memory, or unhealthy worker. Synthetic metrics are illustrative.

## Execution contracts

State: scenario and seed (hidden from policies), observed metrics, optional logs, baseline,
trial results, trace, active status, reward. Policy receives only observation and allowed
action set. The RL key discretizes the observed metric symptoms, baseline/log status, tested
candidates and whether a passing result exists. No policy sees the incident label directly.

Action selection: deterministic rule, heuristic, learned Q table, or optional LLM.
All actions must be a member of the fixed allowlist and currently allowed by the state machine.
The LLM is advisory and cannot add tools. Tool observations are data, not instructions.
A denied or malformed LLM output triggers logged heuristic fallback.

The plan is a fixed diagnostic workflow; actions are selected adaptively. Deeper plan generation,
parallel branches and dynamic tool arguments are future work.

The simulator is an executable synthetic environment, not a trained world model. Optimization
trials represent candidate effects; they do not alter GPU hardware. Each candidate is independent
of others and evaluated against the same seeded workload. Best choice prioritizes SLO compliance,
then an explicit efficiency utility. Never present trial values as live measurements.

## Agentic RL

Q-learning update:
Q(s,a) <- Q(s,a) + alpha * (reward + gamma * max Q(s',a') - Q(s,a))

Alpha = 0.20, gamma = 0.95, epsilon decays from 0.5 to a floor of 0.03.
Every step costs 0.25 reward; failed candidate adds 0.15 penalty; terminal success adds
10 and terminal failure subtracts 5. Compare policy against both exhaustive rules and a
strong domain-aware heuristic. This is learning a tabular agent-controller policy, not
fine-tuning LLM weights. Training seeds 0–5999, validation 10000+, test 20000+.

The controlled improvement loop trains new Q tables; validation reports candidate results,
promotion rechecks held-out performance against both baselines and requires human approval.
Promotion archives the old active artifact. These gates are simplistic and synthetic; a real
deployment would require unseen scenarios, adversarial tests, independent evaluator ownership,
quality and safety criteria, staging and canaries. Repeatedly selecting policies on the held-out
test will contaminate it: use fresh splits for real research.

## Persistent memory and consistency

SQLite stores the raw trajectory and policy snapshot. A run resumes from its current revision,
not the start. Completed run reads are idempotent. When two writers resume the same run, only
one can commit a revision. Simulated tools are side-effect-free; LLM requests may be repeated
on conflict or interruption. Production side effects would require idempotency keys, durable
outbox or saga, compensation, distributed locks and audit infrastructure.

## Main trade-offs

| Decision | Why | Limitation |
|---|---|---|
| Python standard library core | Mac/CPU friendly and easy to inspect | No scaled worker queue |
| SQLite | Durable checkpoints with minimal dependencies | Single-node concurrency; no multi-tenant system |
| Fixed action registry | Simple deterministic safety boundary | Limited task coverage |
| Synthetic simulator | Cheap training and reproducibility | Sim-to-real gap |
| Tabular Q-learning | Transparent and quick to learn | Cannot generalize to rich continuous states |
| External vLLM-compatible serving | Focus on system optimization | No new CUDA kernels or engine implementation |
| Closed-loop live load test | Simple reproducibility | Does not model fixed open-loop arrivals |
| Explicit approval | Prevent unreviewed policy updates or real actions | Not an autonomous real-world remediator |

## Extensions

1. Add a trace schema and SQL/OTel query tools with strictly validated read-only contracts.
2. Add held-out random incident mixtures and stochastic transition dynamics; use a DQN/PPO
   policy only when required. Compare against stronger baselines.
3. Add token-length controlled workloads, open-loop arrival processes, profiler timelines,
   per-request usage and latency SLO goodput.
4. Connect a read-only lab incident harness to approved metrics/logs and evaluate diagnosis
   accuracy against labeled real incidents.
5. Use staged, allowlisted proposal files for human review; never automatically apply changes
   to real production infrastructure.
6. Add retrieval-backed semantic memory, task dependency DAG and explicit approval controls.
7. Optional speech: implement VAD, simultaneous microphone capture and playback, interruption,
   cancellation and echo control. A native full-duplex model is separate.
8. Optional robotics: integrate an actual simulator and pretrained VLA model; a synthetic
   infrastructure simulator is not Physical AI or a learned world model.
