"""v1.2.11: Ollama 'prediction aborted, token repeat limit reached' must not abort a film."""
import json, os, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt_translator import __version__
from srt_translator import srtfile
from srt_translator.engine import Options, Translator
from srt_translator.providers import (
    FatalError, MockProvider, OllamaProvider, RepeatLimitError, RetryableError,
    is_repeat_limit_message, ollama_retry_options,
)

NOSLEEP = lambda s: None
REPEAT_MSG = "prediction aborted, token repeat limit reached"

# The real Whisper hallucination loop from Kasimir der Kuckuckskleber (1977), cues 381-386.
LOOP = ["Und das ist der dritte Satz.", "Und das ist der dritte Satz.", "Und das ist der dritte Satz.",
        "Und das ist der dritte.", "Und", "das ist der dritte."]


def make_cues(texts):
    return [srtfile.Cue(str(i + 1), f"00:00:{i % 60:02d},000 --> 00:00:{i % 60:02d},900", t, 0, 0)
            for i, t in enumerate(texts)]


class LoopProvider:
    """Fake Ollama engine. `policy(req, state)` returns 'repeat' to abort like Ollama does,
    'drop' to omit the last cue, or 'ok'. Records every request and the sampling state."""
    def __init__(self, policy):
        self.policy = policy
        self.retry_level = 0
        self.retry_repeat_limit = False
        self.calls = []

    def chat(self, system, user, **kw):
        req = json.loads(user)
        state = {"level": self.retry_level, "repeat": self.retry_repeat_limit}
        self.calls.append((req, state))
        mode = self.policy(req, state)
        if mode == "repeat":
            raise RepeatLimitError("Ollama error: " + REPEAT_MSG)
        if mode == "rate":
            raise RetryableError("mock 429", 0)
        key = "revise" if "revise" in req else "translate"
        out = {}
        for k, v in req[key].items():
            src = v.get("src") if isinstance(v, dict) else v
            out[k] = (v.get("draft") if isinstance(v, dict) else None) or "EN: " + src
        if mode == "drop" and len(out) > 1:
            out.pop(list(out)[-1])
        return json.dumps(out, ensure_ascii=False), {}


def run(provider, texts, logs, **kw):
    kw.setdefault("refine", False)
    kw.setdefault("batch_size", 12)
    t = Translator(provider, Options(min_interval=0, **kw), log=logs.append, sleep=NOSLEEP)
    t.run(make_cues(texts), "de")
    return t


class OptionsEscalation(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")

    def test_first_try_unchanged(self):
        o = ollama_retry_options(0, 0.6)
        self.assertEqual(o, {"temperature": 0.6, "repeat_penalty": 1.15, "repeat_last_n": 128})
        self.assertNotIn("seed", o)

    def test_escalates_per_retry(self):
        o1 = ollama_retry_options(1, 0.6, True)
        o2 = ollama_retry_options(2, 0.6, True)
        o3 = ollama_retry_options(3, 0.6, True)
        self.assertEqual([o1["repeat_penalty"], o2["repeat_penalty"], o3["repeat_penalty"]], [1.25, 1.35, 1.45])
        self.assertLess(o1["temperature"], o2["temperature"])
        self.assertLess(o2["temperature"], o3["temperature"])
        self.assertEqual(len({o1["seed"], o2["seed"], o3["seed"]}), 3)
        self.assertEqual(o1["repeat_last_n"], 256)
        big = ollama_retry_options(20, 0.6, True)
        self.assertLessEqual(big["repeat_penalty"], 1.6)
        self.assertLessEqual(big["temperature"], 1.0)

    def test_detects_message(self):
        self.assertTrue(is_repeat_limit_message(REPEAT_MSG))
        self.assertTrue(is_repeat_limit_message("Token Repeat Limit reached"))
        self.assertFalse(is_repeat_limit_message("out of memory"))


S = {"bodies": [], "mode": "repeat_stream"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        S["bodies"].append(body)
        if S["mode"] == "repeat_http":
            d = json.dumps({"error": REPEAT_MSG}).encode()
            self.send_response(500); self.send_header("Content-Length", str(len(d))); self.end_headers()
            self.wfile.write(d); return
        self.send_response(200); self.end_headers()
        if S["mode"] == "repeat_stream":
            self.wfile.write((json.dumps({"error": REPEAT_MSG}) + "\n").encode())
            return
        self.wfile.write((json.dumps({"message": {"content": '{"1":"hi"}'}, "done": False}) + "\n"
                          + json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())


class FakeOllama(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        S["bodies"].clear()

    def test_stream_repeat_error_is_repeat_limit(self):
        S["mode"] = "repeat_stream"
        p = OllamaProvider("m", self.url)
        with self.assertRaises(RepeatLimitError) as cm:
            p.chat("s", json.dumps({"translate": {"1": "Und"}}))
        self.assertNotIsInstance(cm.exception, RetryableError)
        self.assertNotIsInstance(cm.exception, FatalError)

    def test_http_repeat_error_is_repeat_limit(self):
        S["mode"] = "repeat_http"
        p = OllamaProvider("m", self.url)
        with self.assertRaises(RepeatLimitError):
            p.chat("s", json.dumps({"translate": {"1": "Und"}}))

    def test_request_options_follow_retry_level(self):
        S["mode"] = "ok"
        p = OllamaProvider("m", self.url, temperature=0.6)
        user = json.dumps({"translate": {"1": "Und"}})
        p.chat("s", user)
        p.retry_level, p.retry_repeat_limit = 2, True
        p.chat("s", user)
        first, second = S["bodies"][0]["options"], S["bodies"][1]["options"]
        self.assertEqual(first["repeat_penalty"], 1.15)
        self.assertNotIn("seed", first)
        self.assertEqual(second["repeat_penalty"], 1.35)
        self.assertIn("seed", second)
        self.assertEqual(first["num_predict"], second["num_predict"])  # cap still proportional to the batch
        self.assertLessEqual(first["num_predict"], 384)


class ContextDedup(unittest.TestCase):
    def texts(self):
        return [f"Satz {i}" for i in range(1, 8)] + LOOP + ["Du sollst sehen.", "Auch schon was."]

    def test_repeated_context_lines_collapsed(self):
        p = LoopProvider(lambda req, st: "ok")
        # batch starting at cue 14 (index 13) so the loop is in previous_cues
        t = Translator(p, Options(min_interval=0, refine=False, batch_size=2, context_cues=12), sleep=NOSLEEP)
        cues = make_cues(self.texts())
        t._cues = cues
        prev, nxt = t._context([13, 14])
        srcs = [x["src"] for x in prev]
        self.assertEqual(srcs.count("Und das ist der dritte Satz."), 1)
        self.assertIn("Und", srcs)

    def test_real_repeats_twice_kept(self):
        t = Translator(LoopProvider(lambda r, s: "ok"), Options(refine=False), sleep=NOSLEEP)
        t._cues = make_cues(["Ja.", "Nein.", "Ja.", "Komm.", "Geh."])
        prev, _ = t._context([4])
        self.assertEqual([x["src"] for x in prev].count("Ja."), 2)

    def test_non_repeated_context_unchanged(self):
        t = Translator(LoopProvider(lambda r, s: "ok"), Options(refine=False), sleep=NOSLEEP)
        t._cues = make_cues([f"Satz {i}" for i in range(20)])
        prev, nxt = t._context([10, 11])
        self.assertEqual(len(prev), 10)
        self.assertEqual(len(nxt), 6)


class EngineRepeatLimit(unittest.TestCase):
    def film(self):
        return [f"Satz {i}" for i in range(1, 8)] + LOOP + [f"Danach {i}" for i in range(1, 8)]

    def test_single_cue_recovers_with_escalation_and_no_context(self):
        def policy(req, st):
            keys = req.get("translate", {})
            if list(keys.values()) == ["Und"] and not (st["repeat"] and st["level"] >= 1
                                                     and req["previous_cues"] == [] and req["upcoming_cues"] == []):
                return "repeat"
            return "ok"
        logs = []
        p = LoopProvider(policy)
        t = run(p, self.film(), logs, batch_size=1)
        self.assertEqual(t.failed, [])
        self.assertEqual(t.results[11], "EN: Und")
        retr = [(r, s) for r, s in p.calls if list(r.get("translate", {}).values()) == ["Und"]]
        self.assertGreaterEqual(len(retr), 2)
        self.assertEqual(retr[0][1]["level"], 0)
        self.assertTrue(retr[1][1]["repeat"])
        self.assertEqual(retr[1][0]["previous_cues"], [])
        # state reset afterwards: later cues use normal settings and context again
        later = [(r, s) for r, s in p.calls if list(r.get("translate", {}).values()) == ["Danach 1"]]
        self.assertEqual(later[0][1]["level"], 0)
        self.assertTrue(later[0][0]["previous_cues"])

    def test_stubborn_single_cue_kept_original_film_continues(self):
        def policy(req, st):
            if list(req.get("translate", {}).values()) == ["Und"]:
                return "repeat"
            return "ok"
        logs = []
        p = LoopProvider(policy)
        texts = self.film()
        t = run(p, texts, logs, batch_size=1)
        self.assertEqual(t.failed, [11])
        self.assertEqual(t.results[11], "Und")
        self.assertEqual(len(t.results), len(texts))
        self.assertEqual(t.results[len(texts) - 1], f"EN: Danach 7")
        tries = [1 for r, s in p.calls if list(r.get("translate", {}).values()) == ["Und"]]
        self.assertEqual(len(tries), 4)  # first try + 3 escalated retries
        levels = [s["level"] for r, s in p.calls if list(r.get("translate", {}).values()) == ["Und"]]
        self.assertEqual(levels, sorted(levels))
        self.assertEqual(len(set(levels)), 4)
        self.assertTrue(any("token repeat limit" in m and "original text was kept" in m for m in logs), logs)

    def test_batch_repeat_splits_down_to_single_cues(self):
        def policy(req, st):
            vals = list(req.get("translate", {}).values())
            if "Und" in vals and len(vals) > 1:
                return "repeat"
            if vals == ["Und"] and not st["repeat"]:
                return "repeat"
            return "ok"
        logs = []
        p = LoopProvider(policy)
        texts = self.film()
        t = run(p, texts, logs, batch_size=12)
        self.assertEqual(t.failed, [])
        self.assertEqual(len(t.results), len(texts))
        self.assertTrue(any("splitting" in m for m in logs), logs)
        sizes = [len(r.get("translate", {})) for r, s in p.calls if "Und" in r.get("translate", {}).values()]
        self.assertIn(1, sizes)

    def test_whole_batch_always_repeats_falls_back_per_cue(self):
        p = LoopProvider(lambda req, st: "repeat" if "translate" in req else "ok")
        logs = []
        texts = self.film()
        t = run(p, texts, logs, batch_size=6)
        self.assertEqual(sorted(t.failed), list(range(len(texts))))
        for i, s in enumerate(texts):
            self.assertEqual(t.results[i], s)

    def test_missing_cue_retry_escalates_sampling(self):
        seen = []
        def policy(req, st):
            if "translate" in req:
                seen.append(st["level"])
                return "drop" if st["level"] == 0 else "ok"
            return "ok"
        p = LoopProvider(policy)
        t = run(p, [f"Satz {i}" for i in range(6)], [], batch_size=6)
        self.assertEqual(t.failed, [])
        self.assertEqual(seen[0], 0)
        self.assertGreater(seen[1], 0)

    def test_refine_repeat_keeps_draft(self):
        p = LoopProvider(lambda req, st: "repeat" if "revise" in req else "ok")
        logs = []
        texts = [f"Satz {i}" for i in range(4)]
        t = run(p, texts, logs, batch_size=4, refine=True)
        self.assertEqual(t.failed, [])
        for i, s in enumerate(texts):
            self.assertEqual(t.results[i], "EN: " + s)
        self.assertTrue(any("earlier translation" in m for m in logs), logs)

    def test_network_errors_still_abort_after_retries(self):
        p = MockProvider(fail_plan=["rate"] * 20)
        t = Translator(p, Options(min_interval=0, refine=False), sleep=NOSLEEP)
        with self.assertRaises(FatalError):
            t.run(make_cues(["a", "b"]), "de")


if __name__ == "__main__":
    unittest.main()
