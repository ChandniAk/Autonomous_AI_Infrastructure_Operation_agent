# Operations and maintenance runbook

## Services

- Agent API: /health, /docs, /runs, /metrics on local port 8080.
- SQLite: data/runs.sqlite3 (container /data/runs.sqlite3).
- Candidate and active policies: data/candidate.json and data/active_policy.json.
- Optional monitoring: Prometheus 9090, Grafana 3000.
- Separate authorized inference service: configured AERIS_LLM_URL.

## First startup

Run unit tests. Run one simulator incident under each policy. Verify checkpoint/resume
using --steps 2. Start API and verify /health and /metrics. Configure an API token if
anyone else can reach the service. Keep ports bound to loopback or behind authenticated
TLS proxy. No bundled production credentials.

## Incident triage

| Symptom | Check | Safe response |
|---|---|---|
| API unreachable | /health; container logs | Restart the local agent container; inspect error |
| Agent 429 | Worker saturation | Retry later; investigate queueing |
| Agent 409 | Concurrent checkpoint update | Read latest state before retrying |
| Invalid LLM action | Trace contains heuristic_fallback | Inspect model output format; do not expand allowlist |
| LLM timeout | Authorized server health and URL | Keep heuristic fallback; reduce load |
| Failed benchmark | Failed requests and server logs | Reduce concurrency before investigation |
| GPU memory pressure | Cache metrics and profiler | Test a controlled candidate configuration |
| Lower quality | Smoke tests and task-specific heldout set | Reject configuration until reviewed |
| Active RL artifact unavailable | Artifact location and schema | Fall back to heuristic; train/promote candidate |

## Backup and rollback

Stop the local app for a consistent filesystem backup, or use SQLite's online backup API.
Copy database plus policy artifacts into a restricted backup location. Do not commit these
files to GitHub. Restore only trusted local artifacts. When a policy is promoted an earlier
artifact is archived. Explicitly roll back with the archive path; the current holdout gate
is checked again. Never treat simulator success as approval for a real service setting.

## Release process

1. Run unittest and CI, including promotion gate.
2. Evaluate validation and fresh unseen tasks; document changes.
3. For a new model/server configuration, benchmark identical workloads and run quality tests.
4. Stage the artifact; use a canary in an isolated environment when real infrastructure is involved.
5. Human owner approves local policy version or separately authorizes real change.
6. Monitor performance, failures and resource consumption, and roll back when regression occurs.

## Known limitations

The API is a single-process local demo with a small worker pool, not hardened public service.
No live logs, distributed tracing, tenant isolation, model registry service or authentication
provider. Metrics are durable count gauges for the simulator; live benchmarks are JSON
reports. GPU samples are snapshots. Docker and real GPU service must be verified on target.
