"""
A mock Ollama server for tests.

Speaks enough of the real API to exercise the client, registry, router,
orchestrator and synthesizer over actual HTTP — including NDJSON streaming,
which a mocked transport would not test.

It can be told to be slow, to fail, to OOM, or to return empty answers, so the
failure paths get covered rather than assumed.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

DEFAULT_MODELS = [
    {
        "name": "qwen3:8b",
        "size": 5_200_000_000,
        "details": {"family": "qwen3", "parameter_size": "8.2B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "qwen3:14b",
        "size": 9_300_000_000,
        "details": {"family": "qwen3", "parameter_size": "14.8B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "deepseek-r1:8b",
        "size": 5_100_000_000,
        "details": {"family": "deepseek2", "parameter_size": "8.0B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "qwen2.5-coder:7b",
        "size": 4_700_000_000,
        "details": {"family": "qwen2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "codestral:22b",
        "size": 12_600_000_000,
        "details": {"family": "llama", "parameter_size": "22.2B", "quantization_level": "Q4_0"},
    },
    {
        "name": "dolphin3:8b",
        "size": 4_900_000_000,
        "details": {"family": "llama", "parameter_size": "8.0B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "qwen2.5vl:7b",
        "size": 6_000_000_000,
        "details": {"family": "qwen2vl", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "nomic-embed-text:latest",
        "size": 274_000_000,
        "details": {"family": "nomic-bert", "parameter_size": "137M", "quantization_level": "F16"},
    },
    {
        "name": "qwen3:1.7b",
        "size": 1_400_000_000,
        "details": {"family": "qwen3", "parameter_size": "1.7B", "quantization_level": "Q4_K_M"},
    },
]

_CAPS = {
    "qwen2.5vl:7b": ["completion", "vision"],
    "nomic-embed-text:latest": ["embedding"],
}

_CTX = {
    "qwen3:8b": 40960,
    "qwen3:14b": 40960,
    "deepseek-r1:8b": 131072,
    "qwen2.5-coder:7b": 32768,
    "codestral:22b": 32768,
    "dolphin3:8b": 131072,
    "qwen2.5vl:7b": 32768,
    "nomic-embed-text:latest": 2048,
    "qwen3:1.7b": 40960,
}


class MockState:
    """Knobs the tests turn."""

    def __init__(self) -> None:
        self.models: list[dict[str, Any]] = [dict(m) for m in DEFAULT_MODELS]
        self.loaded: list[str] = []
        self.version = "0.5.7"

        # per-model behaviour: "ok" | "oom" | "error" | "timeout" | "empty" | "slow"
        self.behaviour: dict[str, str] = {}
        self.slow_delay_s: float = 1.0
        self.chunk_delay_s: float = 0.0
        self.answer_for: dict[str, str] = {}
        self.default_answer = "This is a mock answer."

        # The eval harness sends the judge a system prompt asking for JSON
        # scores. Without this the judge would always fail to parse, so only
        # the failure path would ever be exercised. When `judge_scores` is set,
        # any request carrying the judge's system prompt gets valid JSON back.
        self.judge_scores: dict[str, int] | None = None
        self.judge_verdict: str = "Mock verdict."
        self.judge_calls: int = 0
        self.judge_marker: str = "strict, fair grader"

        # observability for assertions
        self.calls: list[dict[str, Any]] = []
        self.concurrent_now = 0
        self.max_concurrent_seen = 0
        self.overlap_windows: list[tuple[float, float]] = []
        self._lock = threading.Lock()

    def answer(self, model: str) -> str:
        return self.answer_for.get(model, f"[{model}] {self.default_answer}")

    def note_start(self) -> None:
        with self._lock:
            self.concurrent_now += 1
            self.max_concurrent_seen = max(self.max_concurrent_seen, self.concurrent_now)

    def note_end(self, t0: float) -> None:
        with self._lock:
            self.concurrent_now -= 1
            self.overlap_windows.append((t0, time.monotonic()))

    def truly_overlapped(self) -> bool:
        """Were at least two chat calls in flight at the same moment?"""
        w = sorted(self.overlap_windows)
        for i in range(len(w) - 1):
            if w[i + 1][0] < w[i][1]:
                return True
        return False


class _Handler(BaseHTTPRequestHandler):
    state: MockState = MockState()
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:  # silence
        pass

    # -- helpers -----------------------------------------------------------

    def _json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:
        st = self.state
        if self.path.startswith("/api/version"):
            return self._json({"version": st.version})
        if self.path.startswith("/api/tags"):
            return self._json({"models": st.models})
        if self.path.startswith("/api/ps"):
            return self._json(
                {
                    "models": [
                        {"name": n, "size": 5_000_000_000, "size_vram": 5_000_000_000}
                        for n in st.loaded
                    ]
                }
            )
        return self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        st = self.state
        body = self._read_json()

        if self.path.startswith("/api/pull"):
            name = body.get("model") or body.get("name") or ""
            if name.startswith("missing"):
                return self._json({"error": "pull model manifest: file does not exist"}, 500)
            events = [{"status": "pulling manifest"},
                      {"status": "pulling abc", "total": 1000, "completed": 400},
                      {"status": "pulling abc", "total": 1000, "completed": 1000},
                      {"status": "success"}]
            data = b"".join(json.dumps(e).encode() + b"\n" for e in events)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if not any(m["name"] == name for m in st.models):
                st.models.append({"name": name, "model": name, "size": 1000,
                                  "details": {"family": "qwen3", "parameter_size": "4B",
                                              "quantization_level": "Q4_K_M"}})
            return

        if self.path.startswith("/api/show"):
            name = body.get("model") or body.get("name") or ""
            match = next((m for m in st.models if m["name"] == name), None)
            if match is None:
                return self._json({"error": f"model '{name}' not found"}, 404)
            arch = (match["details"].get("family") or "llama").split("-")[0]
            return self._json(
                {
                    "details": match["details"],
                    "model_info": {f"{arch}.context_length": _CTX.get(name, 8192)},
                    "capabilities": _CAPS.get(name, ["completion"]),
                }
            )

        if self.path.startswith("/api/embed"):
            texts = body.get("input") or []
            if isinstance(texts, str):
                texts = [texts]
            # deterministic pseudo-embeddings so similarity tests are stable
            vecs = []
            for t in texts:
                h = sum(ord(c) for c in t)
                vecs.append([((h + i * 7) % 100) / 100.0 for i in range(16)])
            return self._json({"embeddings": vecs})

        if self.path.startswith("/api/embeddings"):
            t = body.get("prompt") or ""
            h = sum(ord(c) for c in t)
            return self._json({"embedding": [((h + i * 7) % 100) / 100.0 for i in range(16)]})

        if self.path.startswith("/api/chat") or self.path.startswith("/api/generate"):
            return self._chat(body)

        return self._json({"error": "not found"}, 404)

    def _chat(self, body: dict) -> None:
        st = self.state
        model = body.get("model") or "?"
        stream = bool(body.get("stream", False))
        behaviour = st.behaviour.get(model, "ok")

        st.calls.append(
            {
                "model": model,
                "stream": stream,
                "keep_alive": body.get("keep_alive"),
                "options": body.get("options"),
                "at": time.monotonic(),
                "messages": body.get("messages"),
            }
        )

        # an unload request: prompt="" and keep_alive=0
        if body.get("keep_alive") in (0, "0") and not body.get("messages"):
            if model in st.loaded:
                st.loaded.remove(model)
            return self._json({"model": model, "done": True, "done_reason": "unload"})

        if not any(m["name"] == model for m in st.models):
            return self._json(
                {"error": f"model '{model}' not found, try pulling it first"}, 404
            )

        if behaviour == "oom":
            return self._json(
                {"error": "CUDA error: out of memory (ggml_cuda_host_malloc failed)"}, 500
            )
        if behaviour == "error":
            return self._json({"error": "internal mock failure"}, 500)

        t0 = time.monotonic()
        st.note_start()
        try:
            if behaviour in ("slow", "timeout"):
                time.sleep(st.slow_delay_s if behaviour == "slow" else 999)

            if model not in st.loaded:
                st.loaded.append(model)

            # judge request? return the configured JSON scores
            is_judge = st.judge_scores is not None and any(
                st.judge_marker in (m.get("content") or "")
                for m in (body.get("messages") or [])
            )
            if is_judge:
                st.judge_calls += 1
                text = json.dumps({**st.judge_scores, "verdict": st.judge_verdict})
            else:
                text = "" if behaviour == "empty" else st.answer(model)
            final = {
                "model": model,
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": max(1, len(text.split())),
                "eval_duration": 500_000_000,
                "load_duration": 100_000_000,
            }

            if not stream:
                out = dict(final)
                out["message"] = {"role": "assistant", "content": text}
                return self._json(out)

            # NDJSON stream, chunked
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def write_chunk(obj: dict) -> None:
                line = (json.dumps(obj) + "\n").encode()
                self.wfile.write(f"{len(line):X}\r\n".encode() + line + b"\r\n")
                self.wfile.flush()

            words = text.split(" ") if text else []
            for i, w in enumerate(words):
                write_chunk(
                    {
                        "model": model,
                        "message": {"role": "assistant", "content": w + (" " if i < len(words) - 1 else "")},
                        "done": False,
                    }
                )
                if st.chunk_delay_s:
                    time.sleep(st.chunk_delay_s)
            final_obj = dict(final)
            final_obj["message"] = {"role": "assistant", "content": ""}
            write_chunk(final_obj)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        finally:
            st.note_end(t0)


@contextmanager
def mock_ollama(state: MockState | None = None) -> Iterator[tuple[str, MockState]]:
    """
    with mock_ollama() as (base_url, state):
        state.behaviour["qwen3:8b"] = "oom"
        ...
    """
    st = state or MockState()
    _Handler.state = st
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", st
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
