"""Chat providers. Everything speaks the OpenAI-compatible /chat/completions protocol."""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

from . import __version__


class ProviderError(Exception):
    pass


class RetryableError(ProviderError):
    """Rate limit / server hiccup / network: worth retrying after a pause."""

    def __init__(self, msg: str, retry_after: Optional[float] = None):
        super().__init__(msg)
        self.retry_after = retry_after


class BatchTimeout(ProviderError):
    """The model took too long or generated past the length cap for this batch."""


class FatalError(ProviderError):
    """Bad key, wrong URL/model, no credit, ...: retrying will not help."""


class RepeatLimitError(ProviderError):
    """Ollama stopped generating because the model kept repeating the same tokens
    ('prediction aborted, token repeat limit reached'). Retrying the identical request
    usually fails the same way, so the engine retries with changed sampling settings
    and without the surrounding context instead of treating it as a network error."""


def is_repeat_limit_message(msg) -> bool:
    s = str(msg or "").lower()
    return "repeat limit" in s or "token repeat" in s


class OpenAICompatProvider:
    def __init__(self, api_key: str, base_url: str, model: str,
                 temperature: Optional[float] = 0.6, timeout: float = 300.0, log=None):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "").strip().rstrip("/")
        self.model = (model or "").strip()
        self.temperature = temperature
        self.timeout = timeout
        self.use_json_mode = True
        self.log = log or (lambda m: None)

    def _redact(self, s: str) -> str:
        return s.replace(self.api_key, "***") if self.api_key else s

    def chat(self, system: str, user: str) -> Tuple[str, dict]:
        """Return (assistant_text, usage_dict)."""
        if not self.api_key:
            raise FatalError("No API key set. Open Settings and enter your API key.")
        if not self.base_url or not self.model:
            raise FatalError("Base URL or model is empty. Check Settings.")
        for _ in range(3):  # allows dropping unsupported optional parameters
            body = {"model": self.model,
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user}]}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            if self.use_json_mode:
                body["response_format"] = {"type": "json_object"}
            try:
                return self._post(body)
            except _BadRequest as e:
                if self.use_json_mode:
                    self.use_json_mode = False
                    self.log("Note: provider rejected JSON mode; continuing without it.")
                elif self.temperature is not None:
                    self.temperature = None
                    self.log("Note: provider rejected the temperature setting; using its default.")
                else:
                    raise FatalError(f"The service rejected the request: {e}")
        raise FatalError("The service keeps rejecting the request.")

    def _post(self, body: dict) -> Tuple[str, dict]:
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key,
                     "User-Agent": f"SRT-Translator/{__version__}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                detail = ""
            detail = self._redact(detail)
            code = e.code
            if code in (401, 403):
                raise FatalError(f"HTTP {code}: the API key was rejected or the account has no access/credit. {detail}")
            if code == 404:
                raise FatalError(f"HTTP 404: model or URL not found (check Settings). {detail}")
            if code in (400, 422):
                raise _BadRequest(detail or f"HTTP {code}")
            if code == 429 or code >= 500 or code in (408, 409):
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    ra_f = float(ra) if ra else None
                except ValueError:
                    ra_f = None
                raise RetryableError(f"HTTP {code} (rate limit or server busy)", ra_f)
            raise FatalError(f"HTTP {code}: {detail}")
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
            raise RetryableError(f"Network problem: {self._redact(str(e))}")
        try:
            data = json.loads(raw)
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise RetryableError("The service returned an unexpected response.")
        return text, data.get("usage") or {}


class _BadRequest(Exception):
    pass



# Generous but finite: a healthy 12-cue JSON reply is ~150-250 tokens.
# Without a cap, Gemma 4 can fill the whole context (~6,500 tokens, ~14 minutes).
OLLAMA_REPEAT_PENALTY = 1.15
OLLAMA_REPEAT_LAST_N = 128
# v1.2.11: on retries (and especially after a token-repeat abort) sampling is escalated.
OLLAMA_RETRY_REPEAT_PENALTY_STEP = 0.10
OLLAMA_RETRY_REPEAT_PENALTY_MAX = 1.60
OLLAMA_RETRY_TEMPERATURE_STEP = 0.10
OLLAMA_RETRY_TEMPERATURE_MAX = 1.00
OLLAMA_RETRY_REPEAT_LAST_N = 256
OLLAMA_STOPS = ("<|im_end|>", "<end_of_turn>", "<|eot_id|>")


def num_predict_for(n_cues: int, num_ctx: int = 8192) -> int:
    """Max new tokens for a batch, scaled to how many cues we asked for."""
    n = max(1, int(n_cues or 1))
    ctx = max(512, int(num_ctx or 8192))
    return int(min(ctx // 2, max(384, 96 * n + 256)))


def ollama_retry_options(level: int, base_temperature: float, repeat_limit: bool = False) -> dict:
    """Sampling options for Ollama. Level 0 (first try) is exactly the 1.2.10 request.

    On retries, level >= 1: repeat_penalty 1.25, 1.35, ... (max 1.60), temperature
    +0.10 per level (max 1.00), a wider repeat_last_n window, and a seed that changes
    with the level so a retry is not a deterministic copy of the failed attempt.
    """
    level = max(0, int(level or 0))
    if level == 0 and not repeat_limit:
        return {"temperature": base_temperature,
                "repeat_penalty": OLLAMA_REPEAT_PENALTY,
                "repeat_last_n": OLLAMA_REPEAT_LAST_N}
    step = max(1, level)
    base = float(base_temperature if base_temperature is not None else 0.5)
    return {
        "temperature": round(min(OLLAMA_RETRY_TEMPERATURE_MAX,
                                  max(base, base + OLLAMA_RETRY_TEMPERATURE_STEP * step)), 3),
        "repeat_penalty": round(min(OLLAMA_RETRY_REPEAT_PENALTY_MAX,
                                     OLLAMA_REPEAT_PENALTY + OLLAMA_RETRY_REPEAT_PENALTY_STEP * step), 3),
        "repeat_last_n": OLLAMA_RETRY_REPEAT_LAST_N,
        "seed": 7919 * step + (17 if repeat_limit else 0),
    }


def batch_timeout_seconds(num_predict: int, loading: bool = False) -> float:
    """Wall-clock budget for one batch. Floor assumes ~4 tokens/s (slower than our ~8)."""
    gen = max(60.0, float(num_predict or 512) / 4.0)
    return gen + (90.0 if loading else 20.0)


def infer_cue_count(user: str) -> int:
    """Count cues in a translate/revise JSON payload; default 12 if unknown."""
    try:
        obj = json.loads(user)
        keys = obj.get("translate") or obj.get("revise") or {}
        if isinstance(keys, dict) and keys:
            return len(keys)
    except (ValueError, TypeError, AttributeError):
        pass
    return 12


class AbortableHTTP:
    """An HTTP connection that another thread can slam shut (for Cancel / timeout)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._conn = None
        self._resp = None
        self._sock = None
        self.closed = False

    def attach(self, conn, resp=None):
        with self._lock:
            self._conn = conn
            if resp is not None:
                self._resp = resp
            sock = None
            if conn is not None:
                sock = getattr(conn, "sock", None)
            if sock is None and resp is not None:
                sock = _socket_of(resp)
            if sock is not None:
                self._sock = sock
            if self.closed:
                self._shutdown()

    def close(self):
        with self._lock:
            self.closed = True
            self._shutdown()

    def _shutdown(self):
        conn, resp, sock = self._conn, self._resp, self._sock
        self._conn = None
        self._resp = None
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class MockProvider:
    """Offline stand-in used by tests and --mock. Never touches the network.

    Behaviours (to exercise the engine): fail_plan is a list consumed one entry per call:
    None/'ok' = answer normally; 'drop' = omit the last key; 'garbage' = non-JSON refusal;
    'rate' = raise RetryableError; 'fatal' = raise FatalError; 'fence' = answer inside ```json fences.
    """

    def __init__(self, fail_plan=None, prefix="EN: "):
        self.plan = list(fail_plan or [])
        self.calls = 0
        self.requests = []
        self.prefix = prefix

    def chat(self, system: str, user: str, **_kw):
        self.calls += 1
        req = json.loads(user)
        self.requests.append(req)
        mode = self.plan.pop(0) if self.plan else "ok"
        if mode == "rate":
            raise RetryableError("mock 429", 0)
        if mode == "timeout":
            raise BatchTimeout("mock batch timeout")
        if mode == "fatal":
            raise FatalError("mock auth failure")
        if mode == "garbage":
            return "I'm sorry, I can't help with that.", {}
        if "revise" in req:
            out = {}
            for k, v in req["revise"].items():
                draft = v.get("draft") if isinstance(v, dict) else str(v)
                out[k] = draft or ""
        else:
            out = {k: self.prefix + v.replace("\n", " ") for k, v in req["translate"].items()}
        if mode == "drop" and len(out) > 1:
            out.pop(list(out)[-1])
        if mode == "junk" and out:
            k = list(out)[0]
            out[k] = out[k] + "나"
        txt = json.dumps(out, ensure_ascii=False)
        if mode == "fence":
            txt = "```json\n" + txt + "\n```"
        return txt, {"prompt_tokens": 100, "completion_tokens": 50}


def find_ollama_exe():
    import shutil
    p = shutil.which("ollama")
    if p:
        return p
    for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles")):
        if base:
            c = os.path.join(base, "Programs", "Ollama", "ollama.exe") if base == os.environ.get("LOCALAPPDATA") \
                else os.path.join(base, "Ollama", "ollama.exe")
            if os.path.isfile(c):
                return c
    return None


class OllamaProvider:
    """Free offline engine: a local Ollama server (native /api/chat, so context size and
    'no thinking' can be controlled). Starts Ollama if needed and downloads the model if missing."""

    def __init__(self, model: str, url: str = "http://localhost:11434", temperature: float = 0.5,
                 num_ctx: int = 8192, timeout: float = 1800.0, cancel=None, sleep=time.sleep):
        self.model = (model or "").strip()
        self.url = (url or "http://localhost:11434").strip().rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.cancel = cancel
        self.sleep = sleep
        self.think_param = True
        self.log = lambda m: None
        self._abort_lock = threading.Lock()
        self._abortable: Optional[AbortableHTTP] = None
        # Set by the engine before a retry (see ollama_retry_options).
        self.retry_level = 0
        self.retry_repeat_limit = False

    # -- low-level
    def _get(self, path, timeout=5):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _alive(self) -> bool:
        try:
            self._get("/api/version", 3)
            return True
        except Exception:
            return False

    # -- setup
    def prepare(self, log=None):
        """Make sure the server runs and the model is present. Raises FatalError with a clear message."""
        self.log = log or self.log
        if not self.model:
            raise FatalError("No offline model name set. Open Settings.")
        if not self._alive():
            exe = find_ollama_exe()
            if not exe:
                raise FatalError("Ollama is not installed. Install it free from https://ollama.com/download "
                                 "(run the installer, nothing else to set up), then press Translate again.")
            self.log("Starting Ollama...")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            try:
                subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
            except OSError as e:
                raise FatalError(f"Could not start Ollama ({e}). Start it from the Start menu and try again.")
            for _ in range(60):
                if self._alive():
                    break
                self.sleep(0.5)
            else:
                raise FatalError("Ollama did not start within 30 seconds. Start it from the Start menu and try again.")
        try:
            names = [m.get("name", "") for m in self._get("/api/tags", 10).get("models", [])]
        except Exception as e:
            raise FatalError(f"Could not talk to Ollama at {self.url}: {e}")
        have = any(n == self.model or n == self.model + ":latest" for n in names)
        if not have:
            self._pull()

    def _pull(self):
        self.log(f"Downloading the offline model '{self.model}' (one time, several GB; this can take a while)...")
        req = urllib.request.Request(self.url + "/api/pull",
                                     data=json.dumps({"model": self.model, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        last = -10
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                for line in r:
                    if self.cancel is not None and self.cancel.is_set():
                        raise FatalError("Cancelled during model download.")
                    try:
                        d = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    if d.get("error"):
                        raise FatalError(f"Model download failed: {d['error']}")
                    tot, done = d.get("total"), d.get("completed")
                    if tot and done is not None:
                        pct = int(100 * done / tot)
                        if pct >= last + 10:
                            last = pct
                            self.log(f"  downloading... {pct}%")
        except FatalError:
            raise
        except Exception as e:
            raise FatalError(f"Model download failed: {e}. Check your internet connection and try again.")
        self.log("Model downloaded.")

    def abort(self):
        """Close the in-flight HTTP request so Cancel returns immediately and Ollama stops."""
        with self._abort_lock:
            a = self._abortable
        if a is not None:
            a.close()

    def _set_abortable(self, a: Optional[AbortableHTTP]):
        with self._abort_lock:
            self._abortable = a

    def _watch_abort(self, abortable: AbortableHTTP, deadline: float, done: threading.Event):
        while not done.wait(0.05):
            if self.cancel is not None and self.cancel.is_set():
                abortable.close()
                return
            if deadline and time.time() >= deadline:
                abortable.close()
                return

    def _open_chat(self, data: bytes, abortable: AbortableHTTP, idle_timeout: float):
        parsed = urllib.parse.urlparse(self.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if (parsed.scheme or "http") == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=idle_timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=idle_timeout)
        abortable.attach(conn)
        try:
            conn.connect()
            abortable.attach(conn)  # capture conn.sock before getresponse detaches it
            path = "/api/chat"
            conn.request("POST", path, data, {"Content-Type": "application/json", "Host": f"{host}:{port}"})
            abortable.attach(conn)
            resp = conn.getresponse()
            abortable.attach(conn, resp)
            return conn, resp
        except Exception:
            abortable.close()
            raise

    # -- chat
    def chat(self, system: str, user: str, on_delta=None, num_predict=None, timeout=None):
        from .engine import Cancelled
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled()
        n_cues = infer_cue_count(user)
        npred = int(num_predict if num_predict is not None else num_predict_for(n_cues, self.num_ctx))
        budget = float(timeout if timeout is not None else batch_timeout_seconds(npred))
        budget = min(float(self.timeout), budget)
        deadline = time.time() + budget
        body = {
            "model": self.model,
            "stream": True,
            "format": "json",
            "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {
                **ollama_retry_options(getattr(self, "retry_level", 0),
                                       self.temperature,
                                       bool(getattr(self, "retry_repeat_limit", False))),
                "num_ctx": self.num_ctx,
                "num_predict": npred,
                "top_p": 0.95,
                "top_k": 64,
                "stop": list(OLLAMA_STOPS),
            },
        }
        if self.think_param:
            body["think"] = False
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        abortable = AbortableHTTP()
        self._set_abortable(abortable)
        finished = threading.Event()
        threading.Thread(
            target=self._watch_abort, args=(abortable, deadline, finished), daemon=True
        ).start()
        idle = min(60.0, max(15.0, budget))
        try:
            try:
                conn, resp = self._open_chat(data, abortable, idle)
            except (socket.timeout, TimeoutError, ConnectionError, OSError) as e:
                self._raise_if_aborted(deadline, budget)
                raise RetryableError(f"Cannot reach Ollama: {e}", 3)
            status = resp.status
            if status == 400 and self.think_param:
                detail = self._read_error(resp)
                if "think" in detail.lower():
                    finished.set()
                    abortable.close()
                    self.think_param = False
                    return self.chat(system, user, on_delta=on_delta,
                                     num_predict=num_predict, timeout=timeout)
                self._raise_http(status, detail)
            if status >= 400:
                self._raise_http(status, self._read_error(resp))
            try:
                text, usage = read_ollama_chat_stream(
                    resp, on_delta=on_delta, cancel=self.cancel,
                    max_tokens=npred, deadline=deadline, closer=abortable.close,
                )
            except (Cancelled, BatchTimeout):
                abortable.close()
                raise
            except (http.client.IncompleteRead, BrokenPipeError, ConnectionError,
                    socket.timeout, TimeoutError, OSError) as e:
                self._raise_if_aborted(deadline, budget)
                raise RetryableError(f"Cannot reach Ollama: {e}", 3)
            return text, usage
        finally:
            finished.set()
            abortable.close()
            self._set_abortable(None)

    def _read_error(self, resp) -> str:
        try:
            return resp.read(400).decode("utf-8", errors="replace")
        except Exception:
            return ""

    def _raise_http(self, code: int, detail: str):
        if code == 404:
            raise FatalError(f"Ollama does not have the model '{self.model}'. {detail}")
        if is_repeat_limit_message(detail):
            raise RepeatLimitError(f"Ollama error {code}: {detail}")
        if code >= 500:
            raise RetryableError(f"Ollama error {code}: {detail}", 3)
        raise FatalError(f"Ollama rejected the request (HTTP {code}): {detail}")

    def _raise_if_aborted(self, deadline: float, budget: float):
        if self.cancel is not None and self.cancel.is_set():
            from .engine import Cancelled
            raise Cancelled()
        if deadline and time.time() >= deadline:
            raise BatchTimeout(
                f"This batch took too long (over {int(budget)}s) and was stopped."
            )



def _socket_of(resp):
    """The live socket for an HTTPResponse (conn.sock is None after getresponse)."""
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None) if fp is not None else None
    for obj in (resp, fp, raw, getattr(resp, "_fp", None)):
        if obj is None:
            continue
        for name in ("_sock", "sock", "_socket"):
            s = getattr(obj, name, None)
            if s is not None and hasattr(s, "settimeout"):
                return s
    return None


def _iter_http_lines(resp, cancel=None, deadline=None, closer=None, idle=5.0):
    """Yield body lines, checking Cancel / deadline when the socket times out.

    Cancel still returns immediately: abort() shuts the socket down from the
    other thread. The read timeout must stay generous (~seconds, not 0.1s);
    a short timeout desyncs HTTP chunked decoding and truncates the JSON.
    """
    fp = getattr(resp, "fp", resp)
    sock = _socket_of(resp)
    if sock is not None:
        try:
            sock.settimeout(idle)
        except Exception:
            pass
    buf = b""
    while True:
        if cancel is not None and getattr(cancel, "is_set", lambda: False)():
            if closer:
                try:
                    closer()
                except Exception:
                    pass
            from .engine import Cancelled
            raise Cancelled()
        if deadline and time.time() >= deadline:
            if closer:
                try:
                    closer()
                except Exception:
                    pass
            raise BatchTimeout("This batch took too long and was stopped.")
        try:
            # read1: return as soon as some bytes arrive. read(4096) would wait
            # for the full buffer or EOF, so Cancel could not run for minutes.
            if hasattr(fp, "read1"):
                chunk = fp.read1(4096)
            elif hasattr(fp, "read"):
                chunk = fp.read(4096)
            else:
                chunk = resp.read(4096)
        except (socket.timeout, TimeoutError):
            continue
        except (http.client.IncompleteRead, BrokenPipeError, ConnectionError, OSError):
            if cancel is not None and getattr(cancel, "is_set", lambda: False)():
                from .engine import Cancelled
                raise Cancelled()
            if deadline and time.time() >= deadline:
                raise BatchTimeout("This batch took too long and was stopped.")
            if buf:
                yield buf
            return
        if not chunk:
            if buf:
                yield buf
            return
        if not isinstance(chunk, (bytes, bytearray)):
            chunk = str(chunk).encode("utf-8")
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line


def _iter_stream_lines(lines, cancel=None, deadline=None, closer=None):
    if isinstance(lines, http.client.HTTPResponse) or hasattr(lines, "fp"):
        yield from _iter_http_lines(lines, cancel=cancel, deadline=deadline, closer=closer)
        return
    for raw in lines:
        if cancel is not None and getattr(cancel, "is_set", lambda: False)():
            from .engine import Cancelled
            raise Cancelled()
        if deadline and time.time() >= deadline:
            raise BatchTimeout("This batch took too long and was stopped.")
        yield raw


def read_ollama_chat_stream(lines, on_delta=None, cancel=None, throttle_s: float = 0.25,
                            max_tokens=None, deadline=None, closer=None):
    """Read an Ollama /api/chat NDJSON stream. Returns (text, usage).

    `on_delta` is called with the text so far, throttled, so the window can show
    that the model is writing without flooding the UI. If `max_tokens` or
    `deadline` is hit, the stream is closed and BatchTimeout is raised (unless
    the model already sent a finished reply inside the cap).
    """
    chunks: list = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    last_cb = 0.0

    def _abort_limit(why: str):
        if closer:
            try:
                closer()
            except Exception:
                pass
        raise BatchTimeout(why)

    def _check():
        if cancel is not None and getattr(cancel, "is_set", lambda: False)():
            if closer:
                try:
                    closer()
                except Exception:
                    pass
            from .engine import Cancelled
            raise Cancelled()
        if deadline and time.time() >= deadline:
            _abort_limit("This batch took too long and was stopped.")

    try:
        for raw in _iter_stream_lines(lines, cancel=cancel, deadline=deadline, closer=closer):
            _check()
            if isinstance(raw, bytes):
                line = raw.decode("utf-8", errors="replace")
            else:
                line = raw
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            if data.get("error"):
                if is_repeat_limit_message(data.get("error")):
                    raise RepeatLimitError(f"Ollama error: {data.get('error')}")
                raise RetryableError(f"Ollama error: {data.get('error')}", 3)
            part = (data.get("message") or {}).get("content") or ""
            if part:
                chunks.append(part)
                now = time.time()
                if on_delta and (now - last_cb) >= throttle_s:
                    on_delta("".join(chunks))
                    last_cb = now
            if "eval_count" in data or "prompt_eval_count" in data:
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count", usage["prompt_tokens"]) or 0,
                    "completion_tokens": data.get("eval_count", usage["completion_tokens"]) or 0,
                }
            # Only stop on an explicit done flag. A mid-stream chunk may include
            # prompt_eval_count without done; treating that as finished used to
            # cut the reply after a few words (no JSON object).
            if data.get("done") is True:
                break
            # Client-side cap: Ollama should already stop at num_predict; this
            # aborts if it does not, so we never fill the whole context again.
            if max_tokens:
                gen = usage["completion_tokens"] or (len("".join(chunks)) // 3)
                if gen > int(max_tokens):
                    _abort_limit(
                        f"The model ran past the length cap ({max_tokens} tokens) and was stopped."
                    )
    except (http.client.IncompleteRead, BrokenPipeError, ConnectionError,
            socket.timeout, TimeoutError, OSError):
        if cancel is not None and getattr(cancel, "is_set", lambda: False)():
            from .engine import Cancelled
            raise Cancelled()
        if deadline and time.time() >= deadline:
            raise BatchTimeout("This batch took too long and was stopped.")
        raise
    text = "".join(chunks)
    if cancel is not None and getattr(cancel, "is_set", lambda: False)():
        from .engine import Cancelled
        raise Cancelled()
    if deadline and time.time() >= deadline:
        raise BatchTimeout("This batch took too long and was stopped.")
    if on_delta and text:
        on_delta(text)
    return text, usage
