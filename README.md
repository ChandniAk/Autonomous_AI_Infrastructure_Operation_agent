# AERIS — Adaptive Agentic Runtime for Intelligent Serving

A portfolio-scale AI infrastructure operations agent and LLM inference optimization lab.
Designed for local development (including macOS) and later experiments against an
authorized NVIDIA GPU server, such as an ASUS Ascent GX10.

**This is a tested research/engineering prototype, not a production-ready remediation service.**
The agent's incident diagnosis, interventions, and learning run in a deterministic
synthetic simulator. The separately invoked live mode collects read-only metrics and sends
bounded test requests to a configured inference server. It never changes a real server.

## What it does

1. Observe simulated inference-service telemetry and optional logs.
2. Collect a baseline; select and test isolated intervention candidates.
3. Reject candidates that violate latency, error-rate, memory or quality gates.
4. Provide an evidence-backed recommendation, with an auditable execution trajectory.
5. Persist each step in SQLite, allowing tasks to resume after interruption.
6. Train a tabular Q-learning controller on multi-step episodes; compare it with an exhaustive
   rule baseline and a strong heuristic.
7. Evaluate candidate policies on separate seeds and promote only with an explicit operator approval.
8. Benchmark an OpenAI-compatible inference server (vLLM or a compatible alternative) using
   streaming requests, concurrency, latency, throughput and a small quality smoke test.

## Architecture

```mermaid
flowchart TD
    U[CLI or local REST API] --> H[Bounded agent harness]
    H --> P[Rule / Heuristic / Q-learning / optional LLM policy]
    P --> G[Deterministic action and step-budget gate]
    G --> S[Simulated tools and incident environment]
    S --> H
    H --> D[(SQLite checkpoints and trajectories)]
    H --> R[Evidence and recommendation]
    E[Offline training and evaluation] --> C[Candidate policy]
    C --> A[Holdout gate and explicit human approval]
    A --> P
    B[Explicit live benchmark command] --> V[Authorized vLLM endpoint]
    B --> M[Read-only metrics and performance report]
    D --> O[Prometheus / Grafana]
```

The simulator and live path are intentionally separate. Simulated performance numbers
must not be reported as hardware measurements.

## Quick start — no GPU or API key required

Requires Python 3.10+. In the extracted repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m aeris run --scenario kv_pressure
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

The core can also be run directly from the repo without installing anything: `python -m aeris --help`.

### Available incidents

| Scenario | Observable symptom | Simulated intervention |
|---|---|---|
| queue_saturation | Queue and tail latency high | Batch capacity |
| kv_pressure | Cache pressure and errors | Memory budget |
| repeated_prefix | Low efficiency with repeated prompts | Prefix caching |
| worker_unhealthy | Unhealthy service worker | Worker recovery |

```bash
python -m aeris run --scenario queue_saturation --policy rule
python -m aeris run --scenario repeated_prefix --policy heuristic --steps 2
python -m aeris list
# Copy the run_id from the previous result:
python -m aeris resume RUN_ID
python -m aeris status RUN_ID
```

SQLite records each run, policy snapshot, evidence and action. An incomplete run may
be resumed; completed runs are idempotent. A conflicting concurrent resume is rejected.

### Train and evaluate a learned controller

```bash
python -m aeris train --episodes 3000 --out data/candidate.json
python -m aeris evaluate --policy rule
python -m aeris evaluate --policy heuristic
python -m aeris evaluate --policy rl --policy-file data/candidate.json
# Operator explicitly authorizes a local policy promotion; the gate is recomputed:
python -m aeris promote data/candidate.json --approve
python -m aeris run --scenario worker_unhealthy --policy rl
```

To update, train a new candidate and promote it again. A previous active artifact is archived;
use its returned path with `python -m aeris rollback ARCHIVE_PATH --approve`. Rollback is
also gated by the current evaluator. No LLM weights are updated.

### Reproducible example results

The included `examples/simulated_evaluation.json` was produced by the default 3,000
training episodes and 100 held-out synthetic evaluation episodes.

| Controller | Success rate | Mean tool steps | Mean reward |
|---|---:|---:|---:|
| Exhaustive rule baseline | 100% | 8 | 7.55 |
| Strong heuristic | 100% | 4 | 9.00 |
| Learned Q policy | 100% | 4 | 9.00 |

The learned policy matches the strong heuristic in this simple environment;
it is not shown to outperform the heuristic. Real-world generalization is unproven.
The simulation reward function is designed by the author, not a measured business KPI.

## Real inference lab — authorized GPU server only

You need a running compatible inference server, hosted locally or on a GPU server you are
authorized to test. Keep the server on a trusted network / SSH tunnel; never expose its
unprotected control endpoints publicly. Check support for your selected GPU, OS, model and
engine build. On a Mac, the simulator works natively; vLLM GPU experiments typically run
on a separately available Linux GPU environment.

On the GPU host, use a supported vLLM installation and a model you have permission to use.
Example only; verify flags with your installed version:

```bash
vllm serve Qwen/Qwen3-4B --host 127.0.0.1 --port 8000 --max-model-len 4096
```

If the server is on your GX10, connect from the Mac using your authorized SSH account:

```bash
ssh -N -L 8000:127.0.0.1:8000 YOUR_USER@YOUR_GX10_HOST
```

In a second terminal on the Mac:

```bash
export AERIS_LLM_URL=http://127.0.0.1:8000/v1
export AERIS_MODEL=Qwen/Qwen3-4B
# Set AERIS_LLM_KEY via your shell/secret manager if required.
python -m aeris benchmark --requests 32 --concurrency 8 --max-tokens 128 --out data/baseline.json
python -m aeris quality --out data/baseline_quality.json
python -m aeris live --requests 16 --concurrency 4 --out data/live_report.json
python -m aeris run --scenario kv_pressure --policy llm
```

The optional LLM policy gets only observable synthetic state and allowed action names.
Invalid results or endpoint failure fall back to the heuristic, and the trace records the fallback.

Manually start a second inference configuration in an **isolated, approved test environment**,
change only one parameter, and repeat the identical workload. Options to investigate include
`--max-num-seqs`, prefix caching, GPU-memory utilization, and a supported quantized model.
Use `vllm serve --help` and your engine version's documentation; not all modes support all hardware.
Compare:

```bash
python -m aeris benchmark --requests 32 --concurrency 8 --max-tokens 128 --out data/optimized.json
python -m aeris quality --out data/optimized_quality.json
python -m aeris compare data/baseline.json data/optimized.json
```

Benchmark limits: 256 requests per experiment, concurrency 64, 1,024 output-token limit
and 8 excluded warmups. These bounds prevent accidentally launching an unlimited workload,
not overload on every possible server; begin with concurrency 1. Benchmarks are closed-loop
and report successful-request percentiles, request success rate and wall-clock throughput.
Output token throughput is null if streaming usage is absent. TTFT uses the first
nonempty content or reasoning chunk; TPOT uses first-to-last content arrival divided by
completion tokens minus one. It is a client-side estimate (chunking varies).
The included quality suite is a tiny exact-match smoke test, not a general-quality benchmark.

Live mode samples engine metrics and optional `nvidia-smi` before and after the load test.
Snapshots alone are not proof of a bottleneck, and unified-memory devices may report N/A.
No actual GPU benchmark is included in the example results.

Reference docs:
- https://docs.vllm.ai/en/latest/serving/openai_compatible_server/
- https://docs.vllm.ai/en/latest/configuration/engine_args/
- https://docs.vllm.ai/en/latest/benchmarking/cli/

## REST API and monitoring

```bash
pip install -e '.[api]'
uvicorn aeris.api:app --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080/docs for interactive endpoints. Optional:
set `AERIS_API_TOKEN` and send an Authorization: Bearer header on protected endpoints.

```bash
curl -X POST http://127.0.0.1:8080/runs \
  -H 'Content-Type: application/json' \
  -d '{"scenario":"kv_pressure","policy":"heuristic","steps":2}'

curl http://127.0.0.1:8080/runs
curl http://127.0.0.1:8080/metrics
```

Container deployment:
```bash
docker compose up --build -d
docker compose logs -f aeris
docker compose down
```

Optional monitoring (local demo without AERIS_API_TOKEN or with separately configured
Prometheus authentication):
```bash
export GRAFANA_ADMIN_PASSWORD='choose-a-local-password'
docker compose --profile monitoring up --build -d
```

Prometheus: http://127.0.0.1:9090. Grafana: http://127.0.0.1:3000, user admin;
open the provisioned **AERIS — simulator operations** dashboard. Dashboard metrics are
simulator run counters, not GPU metrics. Containers expose ports only to loopback by default.
Do not use `docker compose down -v` unless you intend to delete stored runs.

## Tests & CI

```bash
python -m unittest discover -s tests -v
```

Install `.[api]` and `httpx` to run optional API tests; otherwise that test is skipped.
GitHub Actions runs tests on Python 3.10 and 3.12 and checks the synthetic policy promotion gate.
Tested locally during project creation with Python 3.12 (including optional API test). Docker,
real vLLM, real GPU and deployment on your hardware have not been executed in this environment.

## Repository map

- `aeris/simulator.py`: synthetic environment, SLO gates, rewards
- `aeris/core.py`: typed state, allowed actions, execution, reporting
- `aeris/policies.py`: rule, heuristic, Q-learning
- `aeris/agent.py`: durable agent orchestration, fallback
- `aeris/storage.py`: SQLite checkpoints and monitoring counters
- `aeris/evaluation.py`: held-out evaluation and gated policy lifecycle
- `aeris/inference.py`: real inference client, bounded load and quality tests
- `aeris/api.py`: local FastAPI interface
- `docs/LEARNING.md`: four-week learning plan
- `docs/DESIGN.md`: requirements, design trade-offs and safety
- `docs/RUNBOOK.md`: operational procedures
- `examples/`: reproducible synthetic result files

## Scope and roadmap

Agentic RL is a small tabular sequential action policy, not LLM RL fine-tuning.
Self-improvement is bounded offline policy training and gated promotion, not unrestricted
recursive self-improvement. Memory is durable task and trajectory memory, not a general
vector memory system. The agent uses diagnostic tool sequences, not real physical robot actions.
Native full-duplex voice, world models, VLA, multi-node scaling and real automatic remediation
are future extensions. See the learning guide. Choose a license before publishing publicly.
