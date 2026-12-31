"""SQLite checkpoint store with optimistic concurrency; one atomic snapshot per step."""
import sqlite3, json, time, uuid
from contextlib import contextmanager
from pathlib import Path
from .core import State

class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, revision INTEGER NOT NULL, policy TEXT NOT NULL,
                policy_data TEXT, state TEXT NOT NULL, updated REAL NOT NULL)""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, state: State, policy: str, policy_data: dict | None = None):
        run_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)",
                       (run_id, 0, policy, json.dumps(policy_data), json.dumps(state.snapshot()), time.time()))
        return run_id

    def load(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT revision,policy,policy_data,state FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None: raise KeyError("run not found")
        rev, policy, data, state = row
        return rev, policy, json.loads(data), State(**json.loads(state))

    def save(self, run_id, rev, state):
        with self.connect() as db:
            updated = db.execute("UPDATE runs SET revision=?,state=?,updated=? WHERE id=? AND revision=?",
                                 (rev+1,json.dumps(state.snapshot()),time.time(),run_id,rev))
            if updated.rowcount != 1: raise RuntimeError("checkpoint conflict; reload before retrying")
        return rev+1

    def recent(self, limit=20):
        with self.connect() as db:
            rows = db.execute("SELECT id,policy,state,updated FROM runs ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r[0],"policy":r[1],"status":json.loads(r[2])["status"],"updated":r[3]} for r in rows]

    def metrics(self):
        with self.connect() as db:
            rows = [json.loads(r[0]) for r in db.execute("SELECT state FROM runs")]
        complete = [s for s in rows if s["status"]=="complete"]
        return {"aeris_runs_total":len(rows), "aeris_completed_total":len(complete),
                "aeris_successful_total":sum(s["success"] for s in complete),
                "aeris_tool_steps_total":sum(len(s["trace"]) for s in rows)}
