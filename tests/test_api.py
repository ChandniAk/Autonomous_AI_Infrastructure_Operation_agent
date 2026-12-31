import os, tempfile, unittest
try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient=None

@unittest.skipIf(TestClient is None,"optional FastAPI/httpx not installed")
class ApiTests(unittest.TestCase):
    def test_local_api_and_auth(self):
        with tempfile.TemporaryDirectory() as temp:
            previous=os.environ.get("AERIS_DB")
            old_token=os.environ.get("AERIS_API_TOKEN")
            os.environ["AERIS_DB"]=temp+"/api.db"
            os.environ["AERIS_API_TOKEN"]="test-only-token"
            try:
                from aeris.api import app
                with TestClient(app) as c:
                    h={"Authorization":"Bearer test-only-token"}
                    self.assertEqual(c.get("/health").status_code,200)
                    self.assertEqual(c.get("/runs").status_code,401)
                    self.assertEqual(c.post("/runs",json={"steps":99},headers=h).status_code,422)
                    start=c.post("/runs",json={"steps":2},headers=h).json()
                    self.assertEqual(start["status"],"running")
                    rid=start["run_id"]
                    result=c.post(f"/runs/{rid}/resume",json={"steps":8},headers=h)
                    self.assertEqual(result.status_code,200)
                    self.assertTrue(result.json()["success"])
                    self.assertIn("aeris_completed_total 1",c.get("/metrics",headers=h).text)
            finally:
                for key,value in [("AERIS_DB",previous),("AERIS_API_TOKEN",old_token)]:
                    if value is None: os.environ.pop(key,None)
                    else: os.environ[key]=value
