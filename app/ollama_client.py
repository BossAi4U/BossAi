"""
BOSS AI MODEL V2 — Ollama client
Build By @Ali

Async client over the real Ollama HTTP API. Nothing here assumes a port, a
model, or an API shape beyond what Ollama documents; `discover_base_url`
probes for the server instead of trusting config.

Deliberate choices
------------------
* Streaming is first-class. On the fast path the user must see tokens within a
  second or two, so the chat call yields chunks as they arrive.
* OOM is detected from the error text and raised as its own exception type, so
  the orchestrator can tell the arbiter to drop concurrency instead of blindly
  retrying in parallel and reproducing the same OOM.
* Retries never apply to OOM or to a cancelled request, and never run in
  parallel.
* Token counts come from Ollama's own `prompt_eval_count` / `eval_count`. We do
  not estimate them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

import httpx

from app.config import OllamaCfg

log = logging.getLogger("boss.ollama")

# Candidate addresses tried by discover_base_url, in order.
_CANDIDATE_URLS = (
    "http://127.0.0.1:11434",
    "http://localhost:11434",
    "http://host.docker.internal:11434",
    "http://172.17.0.1:11434",
)

# Substrings that mean "the GPU ran out of memory", not "the request was bad".
_OOM_MARKERS = (
    "out of memory",
    "cudamalloc",
    "cuda error",
    "cuda_error_out_of_memory",
    "failed to allocate",
    "requires more system memory",
    "requires more memory",
    "insufficient memory",
    "no available memory",
    "unable to allocate",
    "ggml_cuda_host_malloc",
)

_MODEL_MISSING_MARKERS = (
    "not found",
    "no such model",
    "pull the model",
    "try pulling it first",
)


class OllamaError(RuntimeError):
    """Any failure talking to Ollama."""

    def __init__(self, message: str, *, status: int | None = None, model: str | None = None):
        super().__init__(message)
        self.status = status
        self.model = model


class OllamaOOMError(OllamaError):
    """The GPU ran out of memory. The arbiter must be told; do not retry in parallel."""


class OllamaModelMissingError(OllamaError):
    """The model is not installed. Never auto-pull — report it."""


class OllamaUnavailableError(OllamaError):
    """Ollama is not reachable at all."""


def _classify(text: str, *, status: int | None, model: str | None) -> OllamaError:
    low = (text or "").lower()
    if any(m in low for m in _OOM_MARKERS):
        return OllamaOOMError(f"GPU out of memory: {text}", status=status, model=model)
    if any(m in low for m in _MODEL_MISSING_MARKERS):
        return OllamaModelMissingError(
            f"model not installed: {text}", status=status, model=model
        )
    return OllamaError(text, status=status, model=model)


@dataclass
class GenerationResult:
    """One completed (non-streaming) generation."""

    model: str
    content: str
    done_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: int | None = None
    total_ms: int = 0
    eval_duration_ns: int = 0
    load_duration_ns: int = 0
    raw_final: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        # Ollama reports why it stopped. "length" means it hit num_predict.
        return self.done_reason == "length"

    @property
    def tokens_per_s(self) -> float | None:
        if self.eval_duration_ns > 0 and self.completion_tokens > 0:
            return round(self.completion_tokens / (self.eval_duration_ns / 1e9), 1)
        return None


@dataclass
class StreamChunk:
    delta: str = ""
    done: bool = False
    final: GenerationResult | None = None


class ThinkStripper:
    """
    Keeps a model's chain of thought out of the answer.

    Newer Ollama puts it in `message.thinking` (never read here). Older builds, and some
    templates, write it inline as <think> ... </think> at the very START of the answer; that
    block is dropped. Text that merely mentions the tag later on is left alone. If the answer
    was cut off inside the block, nothing is left, which the callers treat as an empty answer.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._mode = "start"        # start (undecided) -> inside -> through
        self._lead = False          # just left the block: skip the blank lines after it

    def feed(self, text: str) -> str:
        self._buf += text
        out = ""
        while True:
            if self._mode == "start":
                head = self._buf.lstrip()
                if len(head) < len(self.OPEN) and self.OPEN.startswith(head):
                    return out                      # could still become "<think>": wait
                if head.startswith(self.OPEN):
                    self._buf, self._mode = head[len(self.OPEN):], "inside"
                    continue
                self._mode = "through"
            elif self._mode == "inside":
                i = self._buf.find(self.CLOSE)
                if i < 0:
                    keep = len(self.CLOSE) - 1      # a half-seen "</think>" may be in the tail
                    self._buf = self._buf[-keep:]
                    return out
                self._buf = self._buf[i + len(self.CLOSE):]
                self._mode, self._lead = "through", True
            else:
                text, self._buf = self._buf, ""
                if self._lead:
                    text = text.lstrip()
                    self._lead = self._lead and not text
                return out + text

    def finish(self) -> str:
        """What is left when the stream ends (nothing if it ended inside the block)."""
        if self._mode == "inside":
            self._buf = ""
            return ""
        out, self._buf = self._buf, ""
        self._mode = "through"
        return out


class OllamaClient:
    """
    One client per process. Holds a pooled httpx.AsyncClient.

    Always use as an async context manager, or call `aclose()`.
    """

    def __init__(self, cfg: OllamaCfg, base_url: str | None = None) -> None:
        self.cfg = cfg
        self.base_url = (base_url or cfg.base_url).rstrip("/")
        self._client: httpx.AsyncClient | None = None
        self._server_version: str | None = None
        # Set by the engine on servers with more than one GPU: True while every
        # card is making a video. Calls then ask Ollama for the CPU (num_gpu 0)
        # instead of pushing a running video out of memory.
        self.cpu_check: Callable[[], bool] | None = None

        # Set by the engine: True for a model Ollama reports as thinking-capable and that is
        # not an always-thinking reasoning model. Only such a model is sent think=false (a
        # model without a thinking mode can answer HTTP 400 to the field), and only while
        # cfg.think == "off".
        self.thinking_model: Callable[[str], bool] | None = None

    def _no_thinking(self, model: str) -> bool:
        if self.cfg.think != "off" or self.thinking_model is None:
            return False
        try:
            return bool(self.thinking_model(model))
        except Exception:  # noqa: BLE001 — never let this break a chat
            return False

    # how long a model answered on the CPU stays in RAM: short, because the
    # video engines need the RAM while every card is busy
    CPU_KEEP_ALIVE = "3m"

    def _on_cpu(self) -> bool:
        if self.cpu_check is None:
            return False
        try:
            return bool(self.cpu_check())
        except Exception:  # noqa: BLE001 — never let this break a chat
            return False

    # -- lifecycle ---------------------------------------------------------

    def _ensure(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=self.cfg.connect_timeout_s,
                read=self.cfg.read_timeout_s,
                write=self.cfg.connect_timeout_s,
                pool=self.cfg.connect_timeout_s,
            )
            # The pool is sized for the arbiter's concurrency plus headroom for
            # registry/health calls, which must not queue behind inference.
            limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
            self._client = httpx.AsyncClient(
                base_url=self.base_url, timeout=timeout, limits=limits
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> "OllamaClient":
        self._ensure()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    # -- discovery ---------------------------------------------------------

    async def discover_base_url(self, candidates: list[str] | None = None) -> str:
        """
        Find a reachable Ollama. Tries the configured URL first, then the usual
        suspects. Returns the working URL and rebinds the client to it.

        Raises OllamaUnavailableError if none answer — we never pretend.

        `candidates` overrides the built-in list. It is an explicit parameter
        rather than a module global so tests can be deterministic: patching a
        module attribute breaks as soon as anything reloads the module, and
        relying on the real default port makes a test depend on whether Ollama
        happens to be running on the host.
        """
        tried: list[str] = []
        pool = list(candidates) if candidates is not None else list(_CANDIDATE_URLS)
        ordered = [self.base_url] + [u for u in pool if u != self.base_url]
        for url in ordered:
            tried.append(url)
            try:
                async with httpx.AsyncClient(
                    base_url=url, timeout=httpx.Timeout(3.0)
                ) as probe:
                    r = await probe.get("/api/version")
                    if r.status_code == 200:
                        data = r.json()
                        self._server_version = data.get("version")
                        if url != self.base_url:
                            log.warning(
                                "Ollama not at configured %s; discovered it at %s",
                                self.base_url,
                                url,
                            )
                            await self.aclose()
                            self.base_url = url
                        log.info("Ollama %s reachable at %s", self._server_version, url)
                        return url
            except Exception as e:
                log.debug("ollama not at %s (%s)", url, type(e).__name__)
        raise OllamaUnavailableError(
            "Ollama is not reachable. Tried: " + ", ".join(tried) + ". "
            "Check `systemctl status ollama` / `ollama serve`, and whether it binds "
            "to a different address (OLLAMA_HOST)."
        )

    @property
    def server_version(self) -> str | None:
        return self._server_version

    # -- low-level ---------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        timeout_s: float | None = None,
        retries: int | None = None,
        model: str | None = None,
    ) -> Any:
        client = self._ensure()
        attempts = (retries if retries is not None else self.cfg.max_retries) + 1
        last: Exception | None = None

        for attempt in range(attempts):
            try:
                r = await client.request(
                    method,
                    path,
                    json=json_body,
                    timeout=timeout_s or self.cfg.read_timeout_s,
                )
                if r.status_code >= 400:
                    body = r.text[:800]
                    err = _classify(
                        f"HTTP {r.status_code} from {path}: {body}",
                        status=r.status_code,
                        model=model,
                    )
                    # A missing model or an OOM will not fix itself on retry.
                    if isinstance(err, (OllamaOOMError, OllamaModelMissingError)):
                        raise err
                    if r.status_code < 500:
                        raise err
                    last = err
                else:
                    return r.json()
            except asyncio.CancelledError:
                raise
            except (OllamaOOMError, OllamaModelMissingError):
                raise
            except httpx.ConnectError as e:
                last = OllamaUnavailableError(
                    f"cannot connect to Ollama at {self.base_url}: {e}", model=model
                )
            except httpx.TimeoutException as e:
                last = OllamaError(f"timeout on {path}: {e}", model=model)
            except json.JSONDecodeError as e:
                last = OllamaError(f"invalid JSON from {path}: {e}", model=model)
            except OllamaError as e:
                last = e

            if attempt < attempts - 1:
                # exponential backoff with jitter — a thundering herd of retries
                # is how a struggling Ollama gets pushed over the edge
                delay = self.cfg.retry_backoff_s * (2**attempt)
                delay *= 0.5 + random.random()
                log.debug(
                    "retry %d/%d for %s in %.2fs (%s)",
                    attempt + 1,
                    attempts - 1,
                    path,
                    delay,
                    last,
                )
                await asyncio.sleep(delay)

        assert last is not None
        raise last

    # -- introspection endpoints ------------------------------------------

    async def version(self) -> str | None:
        data = await self._request("GET", "/api/version", retries=0, timeout_s=5.0)
        self._server_version = data.get("version")
        return self._server_version

    async def list_models(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/api/tags", timeout_s=20.0)
        models = data.get("models") or []
        if not isinstance(models, list):
            raise OllamaError("/api/tags returned an unexpected shape")
        return models

    async def show_model(self, name: str) -> dict[str, Any]:
        """
        /api/show. Newer Ollama wants {"model": ...}, older wants {"name": ...}.
        Send both — the server ignores what it does not know.
        """
        return await self._request(
            "POST",
            "/api/show",
            json_body={"model": name, "name": name},
            timeout_s=30.0,
            model=name,
        )

    async def loaded_models(self) -> list[dict[str, Any]]:
        """/api/ps — what is actually resident in VRAM right now."""
        try:
            data = await self._request("GET", "/api/ps", retries=0, timeout_s=8.0)
        except OllamaError as e:
            log.debug("/api/ps unavailable: %s", e)
            return []
        return data.get("models") or []

    async def unload(self, name: str) -> None:
        """
        Ask Ollama to drop a model from VRAM, via the supported mechanism
        (keep_alive=0). We never kill processes to free memory.
        """
        try:
            await self._request(
                "POST",
                "/api/generate",
                json_body={"model": name, "prompt": "", "keep_alive": 0},
                retries=0,
                timeout_s=30.0,
                model=name,
            )
            log.info("requested unload of %s (keep_alive=0)", name)
        except OllamaError as e:
            log.warning("unload of %s failed: %s", name, e)

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Handles both the newer /api/embed and the legacy /api/embeddings."""
        body: dict[str, Any] = {"model": model, "input": texts}
        if self._on_cpu():
            body.update(options={"num_gpu": 0}, keep_alive=self.CPU_KEEP_ALIVE)
        try:
            data = await self._request(
                "POST",
                "/api/embed",
                json_body=body,
                timeout_s=60.0,
                model=model,
            )
            emb = data.get("embeddings")
            if isinstance(emb, list) and emb:
                return emb
        except OllamaModelMissingError:
            raise
        except OllamaError as e:
            log.debug("/api/embed failed (%s); trying legacy /api/embeddings", e)

        out: list[list[float]] = []
        for t in texts:
            data = await self._request(
                "POST",
                "/api/embeddings",
                json_body={"model": model, "prompt": t},
                timeout_s=60.0,
                model=model,
            )
            vec = data.get("embedding")
            if not isinstance(vec, list):
                raise OllamaError(f"embedding response missing 'embedding' for {model}")
            out.append(vec)
        return out

    # -- generation --------------------------------------------------------

    def _options(
        self, *, max_tokens: int | None, temperature: float | None, extra: dict | None
    ) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if max_tokens is not None:
            opts["num_predict"] = int(max_tokens)
        if temperature is not None:
            opts["temperature"] = float(temperature)
        if extra:
            opts.update(extra)
        return opts

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        keep_alive: str | int | None = None,
        options: dict | None = None,
        images: list[str] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a chat completion. Yields StreamChunk(delta=...) then a final
        chunk with done=True and the full GenerationResult.
        """
        client = self._ensure()
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": self._options(
                max_tokens=max_tokens, temperature=temperature, extra=options
            ),
        }
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        if self._on_cpu():
            # every GPU is making a video: answer from the CPU (slower) rather
            # than wait for a card or squeeze into one mid-render
            body["options"]["num_gpu"] = 0
            body["keep_alive"] = self.CPU_KEEP_ALIVE
            log.info("every GPU is making a video — %s answers on the CPU", model)
        if self._no_thinking(model):
            body["think"] = False
        if images:
            # Ollama attaches images to the last user message
            for m in reversed(body["messages"]):
                if m.get("role") == "user":
                    m["images"] = images
                    break

        t0 = time.monotonic()
        ttft_ms: int | None = None
        parts: list[str] = []
        final_raw: dict[str, Any] = {}
        strip = ThinkStripper()

        try:
            async with client.stream(
                "POST", "/api/chat", json=body, timeout=self.cfg.read_timeout_s
            ) as r:
                if r.status_code >= 400:
                    raw = await r.aread()
                    raise _classify(
                        f"HTTP {r.status_code} from /api/chat: {raw.decode('utf-8', 'replace')[:800]}",
                        status=r.status_code,
                        model=model,
                    )
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        log.debug("skipping non-JSON stream line from %s", model)
                        continue
                    if obj.get("error"):
                        raise _classify(str(obj["error"]), status=None, model=model)
                    # "message.thinking" (the model's thoughts) is deliberately never read
                    delta = strip.feed((obj.get("message") or {}).get("content") or "")
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = int((time.monotonic() - t0) * 1000)
                        parts.append(delta)
                        yield StreamChunk(delta=delta)
                    if obj.get("done"):
                        final_raw = obj
                        break
            tail = strip.finish()
            if tail:
                parts.append(tail)
                yield StreamChunk(delta=tail)
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as e:
            raise OllamaError(f"{model} timed out while streaming: {e}", model=model) from e
        except httpx.ConnectError as e:
            raise OllamaUnavailableError(
                f"lost connection to Ollama while streaming {model}: {e}", model=model
            ) from e

        result = GenerationResult(
            model=model,
            content="".join(parts),
            done_reason=final_raw.get("done_reason"),
            prompt_tokens=int(final_raw.get("prompt_eval_count") or 0),
            completion_tokens=int(final_raw.get("eval_count") or 0),
            ttft_ms=ttft_ms,
            total_ms=int((time.monotonic() - t0) * 1000),
            eval_duration_ns=int(final_raw.get("eval_duration") or 0),
            load_duration_ns=int(final_raw.get("load_duration") or 0),
            raw_final=final_raw,
        )
        yield StreamChunk(done=True, final=result)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        keep_alive: str | int | None = None,
        options: dict | None = None,
        images: list[str] | None = None,
        timeout_s: float | None = None,
    ) -> GenerationResult:
        """
        Non-streaming chat. Implemented on top of the streaming call so there is
        exactly one code path to reason about, wrapped in a hard timeout the
        orchestrator can rely on.
        """

        async def _run() -> GenerationResult:
            final: GenerationResult | None = None
            async for chunk in self.chat_stream(
                model,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                keep_alive=keep_alive,
                options=options,
                images=images,
            ):
                if chunk.done and chunk.final is not None:
                    final = chunk.final
            if final is None:
                raise OllamaError(
                    f"{model} closed the stream without a completion marker", model=model
                )
            return final

        limit = timeout_s or self.cfg.total_timeout_s
        try:
            return await asyncio.wait_for(_run(), timeout=limit)
        except asyncio.TimeoutError as e:
            raise OllamaError(
                f"{model} exceeded the {limit:.0f}s total timeout", model=model
            ) from e

    async def health(self) -> dict[str, Any]:
        """Used by /health and healthcheck.sh. Never raises."""
        out: dict[str, Any] = {"reachable": False, "base_url": self.base_url}
        try:
            out["version"] = await self.version()
            out["reachable"] = True
            models = await self.list_models()
            out["model_count"] = len(models)
            loaded = await self.loaded_models()
            out["loaded"] = [m.get("name") or m.get("model") for m in loaded]
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
        return out
