"""Tests the HTTP provider against a local loopback fake server (no real API calls)."""
import json, os, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt_translator.providers import FatalError, OpenAICompatProvider, RetryableError

STATE = {"mode": "ok", "seen": []}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["seen"].append((self.path, self.headers.get("Authorization"), body))
        mode = STATE["mode"]
        if mode == "401":
            return self._send(401, {"error": "bad key sk-secret"})
        if mode == "429":
            return self._send(429, {"error": "slow down"}, {"Retry-After": "3"})
        if mode == "nojson" and "response_format" in body:
            return self._send(400, {"error": "response_format unsupported"})
        self._send(200, {"choices": [{"message": {"content": '{"1":"hi"}'}}],
                         "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    def _send(self, code, obj, headers=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def prov(self):
        return OpenAICompatProvider("sk-secret", self.url, "grok-test")

    def test_ok(self):
        STATE.update(mode="ok", seen=[])
        text, usage = self.prov().chat("sys", "usr")
        self.assertEqual(text, '{"1":"hi"}')
        self.assertEqual(usage["prompt_tokens"], 7)
        path, auth, body = STATE["seen"][0]
        self.assertEqual((path, auth), ("/v1/chat/completions", "Bearer sk-secret"))
        self.assertEqual(body["model"], "grok-test")

    def test_auth_error_is_fatal_and_key_redacted(self):
        STATE.update(mode="401", seen=[])
        with self.assertRaises(FatalError) as c:
            self.prov().chat("s", "u")
        self.assertNotIn("sk-secret", str(c.exception))

    def test_rate_limit_retry_after(self):
        STATE.update(mode="429", seen=[])
        with self.assertRaises(RetryableError) as c:
            self.prov().chat("s", "u")
        self.assertEqual(c.exception.retry_after, 3.0)

    def test_json_mode_fallback(self):
        STATE.update(mode="nojson", seen=[])
        p = self.prov()
        text, _ = p.chat("s", "u")
        self.assertEqual(len(STATE["seen"]), 2)
        self.assertNotIn("response_format", STATE["seen"][1][2])
        self.assertFalse(p.use_json_mode)

    def test_no_key(self):
        with self.assertRaises(FatalError):
            OpenAICompatProvider("", self.url, "m").chat("s", "u")

    def test_connection_refused_is_retryable(self):
        with self.assertRaises(RetryableError):
            OpenAICompatProvider("k", "http://127.0.0.1:9/v1", "m", timeout=3).chat("s", "u")


if __name__ == "__main__":
    unittest.main()
