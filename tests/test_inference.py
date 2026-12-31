import io
import json
import unittest
from aeris.inference import InferenceClient, benchmark, compare, percentile, quality

class FakeClient:
    model="test-model"
    def stream_one(self,prompt,max_tokens):
        return {"ok":True,"ttft_ms":10,"e2e_ms":50,"output_tokens":5,"tpot_ms":10}

class InferenceTests(unittest.TestCase):
    def test_streaming(self):
        client=InferenceClient()
        events=[{"choices":[{"delta":{"content":"hello"},"finish_reason":None}]},
                {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]},
                {"choices":[],"usage":{"completion_tokens":2}}]
        content="".join("data: "+json.dumps(e)+"\n\n" for e in events)+"data: [DONE]\n\n"
        client.request=lambda *args:io.BytesIO(content.encode())
        row=client.stream_one("hello",32)
        self.assertTrue(row["ok"])
        self.assertEqual(row["output_tokens"],2)
        self.assertGreaterEqual(row["tpot_ms"],0)

    def test_truncated_stream_fails(self):
        client=InferenceClient()
        client.request=lambda *args:io.BytesIO(b'data: {"choices": [{"delta": {"content": "hello"}}]}\n')
        self.assertFalse(client.stream_one("x",16)["ok"])

    def test_benchmark(self):
        rows=benchmark(FakeClient(),8,2,32,warmup=0)
        self.assertEqual(rows["successful_requests"],8)
        self.assertEqual(rows["p95_e2e_ms"],50)
        self.assertIsNotNone(rows["output_tokens_s"])
        result=compare(rows,rows)
        self.assertEqual(result["p95_latency_reduction_pct"],0)
        with self.assertRaises(ValueError): benchmark(FakeClient(),10,64)
        with self.assertRaises(ValueError): compare(rows,benchmark(FakeClient(),4,2,32))
        self.assertEqual(percentile([],0.95),None)

    def test_missing_usage_is_not_estimated(self):
        class NoUsage(FakeClient):
            def stream_one(self,*args):
                return {"ok":True,"ttft_ms":10,"e2e_ms":50,"output_tokens":None,"tpot_ms":None}
        result=benchmark(NoUsage(),2,1,warmup=0)
        self.assertIsNone(result["output_tokens_s"])

    def test_quality_smoke(self):
        client=InferenceClient()
        client.request=lambda *args:io.BytesIO(b'{"choices":[{"message":{"content":"45"}}]}')
        self.assertAlmostEqual(quality(client)["exact_match_accuracy"],1/12)

if __name__=="__main__": unittest.main()
