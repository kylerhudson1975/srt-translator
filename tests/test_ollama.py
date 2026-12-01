"""OllamaProvider against a fake local Ollama server (no real model needed)."""
import json, os, sys, threading, time, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt_translator.providers import (
    BatchTimeout, FatalError, OllamaProvider, RetryableError,
    infer_cue_count, num_predict_for,
)

S = {"models": ["gemma:1"], "seen": [], "chat": "ok", "pulled": False}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _j(self, code, obj):
        d = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_GET(self):
        if self.path == "/api/version":
            return self._j(200, {"version": "0"})
        if self.path == "/api/tags":
            return self._j(200, {"models": [{"name": m} for m in S["models"]]})
        self._j(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        S["seen"].append((self.path, body))
        if self.path == "/api/pull":
            S["pulled"] = True
            S["models"].append(body["model"])
            data = b'{"status":"pulling","total":100,"completed":50}\n{"status":"success"}\n'
            self.send_response(200); self.end_headers(); self.wfile.write(data); return
        if S["chat"] == "nothink" and "think" in body:
            return self._j(400, {"error": "model does not support think"})
        if S["chat"] == "500":
            return self._j(500, {"error": "oom"})
        if S["chat"] == "pause":
            self.send_response(200)
            self.end_headers()
            self.wfile.write((json.dumps({"message": {"content": '{"1":"At dawn'}, "done": False}) + "\n").encode())
            self.wfile.flush()
            time.sleep(0.4)
            self.wfile.write((json.dumps({"message": {"content": ' when I walk"}'}, "done": True,
                                          "prompt_eval_count": 9, "eval_count": 6}) + "\n").encode())
            self.wfile.flush()
            return
        if S["chat"] == "stall":
            self.send_response(200)
            self.end_headers()
            self.wfile.write((json.dumps({"message": {"content": '{"1":'}, "done": False}) + "\n").encode())
            self.wfile.flush()
            ev = S.get("started")
            if ev is not None:
                ev.set()
            try:
                for _ in range(400):  # up to 20s if nobody hangs up
                    time.sleep(0.05)
                    try:
                        self.wfile.write(b" ")
                        self.wfile.flush()
                    except Exception:
                        S["disconnected"] = True
                        return
            except Exception:
                S["disconnected"] = True
            return
        if S["chat"] == "runaway":
            self.send_response(200)
            self.end_headers()
            chunk = json.dumps({"message": {"content": ("word " * 40)}, "done": False}) + "\n"
            for _ in range(200):
                try:
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()
                except Exception:
                    S["disconnected"] = True
                    return
            return
        payload = {"message": {"content": ""}, "prompt_eval_count": 11, "eval_count": 4, "done": True}
        if body.get("stream"):
            data = (json.dumps({"message": {"content": '{"1":"hi"}'}, "done": False}) + "\n"
                    + json.dumps(payload) + "\n").encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)
            return
        self._j(200, {"message": {"content": '{"1":"hi"}'}, "prompt_eval_count": 11, "eval_count": 4, "done": True})


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_prepare_pulls_missing_model_and_chat(self):
        S.update(models=["gemma:1"], seen=[], chat="ok", pulled=False)
        logs = []
        p = OllamaProvider("newmodel:7b", self.url + "/v1")  # /v1 suffix tolerated
        p.prepare(logs.append)
        self.assertTrue(S["pulled"])
        text, usage = p.chat("sys", "usr")
        self.assertEqual(text, '{"1":"hi"}')
        self.assertEqual(usage, {"prompt_tokens": 11, "completion_tokens": 4})
        body = S["seen"][-1][1]
        self.assertEqual((body["format"], body["think"], body["options"]["num_ctx"]), ("json", False, 8192))
        self.assertFalse(body["think"])
        self.assertIn("num_predict", body["options"])
        self.assertGreater(body["options"]["repeat_penalty"], 1.0)
        self.assertTrue(body["options"]["stop"])

    def test_prepare_skips_pull_when_present(self):
        S.update(models=["a:1"], seen=[], pulled=False)
        OllamaProvider("a:1", self.url).prepare()
        self.assertFalse(S["pulled"])

    def test_think_param_dropped_if_unsupported(self):
        S.update(seen=[], chat="nothink")
        p = OllamaProvider("a:1", self.url)
        self.assertEqual(p.chat("s", "u")[0], '{"1":"hi"}')
        self.assertFalse(p.think_param)

    def test_server_error_retryable(self):
        S.update(chat="500")
        with self.assertRaises(RetryableError):
            OllamaProvider("a:1", self.url).chat("s", "u")

    def test_not_installed_message(self):
        import srt_translator.providers as pr
        old = pr.find_ollama_exe
        pr.find_ollama_exe = lambda: None
        try:
            with self.assertRaises(FatalError) as c:
                OllamaProvider("a:1", "http://127.0.0.1:9").prepare()
            self.assertIn("ollama.com/download", str(c.exception))
        finally:
            pr.find_ollama_exe = old

    def test_num_predict_scales_with_batch(self):
        self.assertEqual(num_predict_for(1), 384)
        self.assertEqual(num_predict_for(12), 96 * 12 + 256)
        self.assertLess(num_predict_for(12), 2048)
        self.assertLessEqual(num_predict_for(200, 8192), 4096)
        user = json.dumps({"translate": {str(i): "x" for i in range(1, 6)}})
        self.assertEqual(infer_cue_count(user), 5)

    def test_chat_sends_num_predict_for_payload_size(self):
        S.update(models=["a:1"], seen=[], chat="ok")
        p = OllamaProvider("a:1", self.url)
        user = json.dumps({"translate": {"1": "a", "2": "b", "3": "c"}})
        p.chat("sys", user)
        opts = S["seen"][-1][1]["options"]
        self.assertEqual(opts["num_predict"], num_predict_for(3))
        self.assertEqual(S["seen"][-1][1]["think"], False)

    def test_paused_stream_is_not_truncated(self):
        """A short gap between tokens must not end the stream early."""
        S.update(models=["a:1"], seen=[], chat="pause")
        p = OllamaProvider("a:1", self.url)
        text, usage = p.chat("s", json.dumps({"translate": {"1": "bonjour"}}))
        self.assertEqual(text, '{"1":"At dawn when I walk"}')
        self.assertEqual(usage["completion_tokens"], 6)

    def test_cancel_aborts_in_flight_request(self):

        """Cancel must return immediately, not wait for the model to finish."""
        from srt_translator.engine import Cancelled
        S.update(models=["a:1"], seen=[], chat="stall", started=threading.Event(), disconnected=False)
        ev = threading.Event()
        p = OllamaProvider("a:1", self.url, cancel=ev)
        result = {}

        def run():
            try:
                p.chat("s", "u")
                result["ok"] = True
            except Cancelled:
                result["cancelled"] = True
            except Exception as e:
                result["err"] = repr(e)

        t0 = time.time()
        t = threading.Thread(target=run)
        t.start()
        self.assertTrue(S["started"].wait(3), "server never started the stalled reply")
        ev.set()
        p.abort()
        t.join(2)
        elapsed = time.time() - t0
        self.assertFalse(t.is_alive(), f"chat() still blocked after Cancel ({elapsed:.2f}s): {result}")
        self.assertTrue(result.get("cancelled"), result)
        self.assertLess(elapsed, 2.0)
        # Give the handler a moment to notice the dropped connection.
        for _ in range(20):
            if S.get("disconnected"):
                break
            time.sleep(0.05)

    def test_runaway_stream_is_capped(self):
        S.update(models=["a:1"], seen=[], chat="runaway", disconnected=False)
        p = OllamaProvider("a:1", self.url)
        t0 = time.time()
        with self.assertRaises(BatchTimeout):
            p.chat("s", json.dumps({"translate": {"1": "bonjour"}}), num_predict=64)
        self.assertLess(time.time() - t0, 5.0)



if __name__ == "__main__":
    unittest.main()
