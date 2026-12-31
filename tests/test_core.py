import tempfile
import unittest
from pathlib import Path
from aeris.core import State, allowed, step
from aeris.simulator import SCENARIOS, TRIALS, compliant, Simulator
from aeris.storage import Store
from aeris.agent import Agent
from aeris.evaluation import candidate, evaluate, promote, rollback
from aeris.policies import load_policy

class BadModel:
    def choose(self, observation, choices):
        assert "scenario" not in observation and "seed" not in observation
        return "execute_shell"

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.store=Store(self.root/"runs.db")
        self.agent=Agent(self.store)

    def tearDown(self): self.tmp.cleanup()

    def test_scenarios_and_quality_gate(self):
        for scenario, action in zip(SCENARIOS,TRIALS):
            env=Simulator(scenario,123)
            self.assertFalse(compliant(env.measure()))
            self.assertTrue(compliant(env.measure(action)))
            self.assertEqual(env.measure(action),env.measure(action))
            rid=self.agent.start(scenario,123)
            result=self.agent.run(rid)
            self.assertTrue(result["success"])
            self.assertEqual(result["selected_candidate"],action)
            self.assertTrue(result["approval_required_for_real_change"])

    def test_resume_does_not_replay(self):
        rid=self.agent.start(SCENARIOS[0],4,"rule")
        partial=self.agent.run(rid,2)
        self.assertEqual(partial["status"],"running")
        new_agent=Agent(Store(self.root/"runs.db"))
        final=new_agent.run(rid)
        self.assertEqual(final["steps"],8)
        self.assertEqual(final["trace"][:2],partial["trace"])
        self.assertEqual(new_agent.run(rid),final)

    def test_unsafe_action_denied(self):
        s=State(SCENARIOS[0],4)
        for bad in ("execute_shell","trial_batching","finish"):
            with self.assertRaises(ValueError): step(s,bad)
        self.assertEqual(s.trace,[])
        self.assertEqual(allowed(s),("inspect_metrics",))

    def test_llm_fallback(self):
        agent=Agent(self.store,BadModel())
        rid=agent.start(SCENARIOS[0],4,"llm")
        result=agent.run(rid)
        self.assertTrue(result["success"])
        self.assertTrue(all(t["source"]=="heuristic_fallback" for t in result["trace"]))

    def test_checkpoint_conflict(self):
        rid=self.agent.start(SCENARIOS[0],4)
        rev,_,_,s=self.store.load(rid)
        step(s,"inspect_metrics"); self.store.save(rid,rev,s)
        with self.assertRaises(RuntimeError): self.store.save(rid,rev,s)

    def test_training_and_promotion(self):
        cand=self.root/"candidate.json"; active=self.root/"active.json"
        validation=candidate(cand,3000)
        q=load_policy(cand)
        self.assertGreaterEqual(validation["candidate"]["success_rate"],.95)
        baseline=evaluate("rule",split="test")
        result=evaluate("rl",q,split="test")
        self.assertEqual(result["success_rate"],baseline["success_rate"])
        self.assertLess(result["mean_steps"],baseline["mean_steps"])
        with self.assertRaises(ValueError): promote(cand,active)
        first=promote(cand,active,True)
        self.assertTrue(first["gate_passed"])
        second=promote(cand,active,True)
        self.assertTrue(Path(second["previous_version"]).exists())
        self.assertTrue(rollback(second["previous_version"],active,True)["gate_passed"])
        rid=self.agent.start(SCENARIOS[2],10,"rl",q)
        self.assertTrue(self.agent.run(rid)["success"])

if __name__=="__main__": unittest.main()
