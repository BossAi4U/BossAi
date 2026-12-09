"""
BOSS AI MODEL V2 — FastAPI application
Build By @Ali

Section 13. A thin HTTP layer over Engine. All the logic lives in the engine so
it can be driven from tests, the eval harness and job workers without HTTP.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import logging.handlers
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)

from app import webauth
from app.config import ConfigError, get_settings
from app.engine import Engine
from app.gpu_probe import _managed_pids
from app.schemas import (
    ChatMode,
    CollectiveChatRequest,
    HealthResponse,
    JobStatus,
    OpenAIChatRequest,
)
from app.multimodal.base import Capability, CapabilityUnavailable
from app.multimodal.media import VideoAdapter
from app.security import RedactingFilter, ValidationError, validate_prompt_size
from app.model_hub import ModelHub

log = logging.getLogger("boss")

BANNER = r"""
  ╔══════════════════════════════════════════════════════════════╗
  ║   BOSS AI MODEL V2  —  Collective Intelligence Engine        ║
  ║   Build By @Ali                                          ║
  ╚══════════════════════════════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "request_id"):
            payload["request_id"] = record.request_id
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(settings.logging.level)

    redactor = RedactingFilter()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(
        JsonFormatter()
        if settings.logging.json_logs
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)-18s %(message)s")
    )
    console.addFilter(redactor)
    root.addHandler(console)

    log_path = Path(settings.logging.file)
    if not log_path.is_absolute():
        log_path = settings.base_dir / log_path
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=settings.logging.max_bytes,
            backupCount=settings.logging.backups, encoding="utf-8",
        )
        fh.setFormatter(JsonFormatter())
        fh.addFilter(redactor)
        root.addHandler(fh)
    except OSError as e:
        log.warning("could not open the log file %s: %s", log_path, e)

    # httpx logs every request at INFO, which drowns everything else
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------

try:
    settings = get_settings()
except ConfigError as e:
    print(BANNER, file=sys.stderr)
    print(f"CONFIGURATION ERROR — refusing to start:\n\n{e}\n", file=sys.stderr)
    raise SystemExit(2)

setup_logging(settings)
engine = Engine(settings)
model_hub = ModelHub(settings.base_dir)


async def _model_pulled(name: str) -> None:
    """A model pulled from the dashboard is usable in chat at once, not after
    the autopilot's next rediscovery pass."""
    await engine.registry.discover()
    log.info("model %s pulled; registry now has %d model(s)", name, len(engine.registry.models))


model_hub.on_ollama_model_ready = _model_pulled


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(BANNER)
    log.info("starting BOSS AI MODEL V2 %s", settings.version)
    await engine.startup()
    if engine.startup_errors:
        for err in engine.startup_errors:
            log.error("startup problem: %s", err)
        log.error(
            "the engine started DEGRADED. GET /health explains what is wrong. "
            "Nothing will be faked to cover for it."
        )
    try:
        yield
    finally:
        log.info("shutting down")
        await engine.shutdown()


app = FastAPI(
    title="BOSS AI Collective Intelligence Engine",
    version=settings.version,
    description="One prompt. Multiple specialists. One intelligent answer. Build By @Ali.",
    lifespan=lifespan,
)

if settings.server.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


# ---------------------------------------------------------------------------
# middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def request_guard(request: Request, call_next):
    """Request id, body size cap, and a timing header."""
    rid = request.headers.get("x-request-id") or f"r{int(time.time()*1000) % 10**9}"
    request.state.request_id = rid

    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > settings.server.request_max_bytes:
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content={
                "error": "request body too large",
                "limit_bytes": settings.server.request_max_bytes,
                "request_id": rid,
            },
        )

    t0 = time.monotonic()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal error",
                "request_id": rid,
                "hint": "see `bash logs.sh` — the detail is in the server log, "
                        "not in this response",
            },
        )
    response.headers["x-request-id"] = rid
    response.headers["x-elapsed-ms"] = str(int((time.monotonic() - t0) * 1000))
    return response


# ---------------------------------------------------------------------------
# auth
# ---------------------------------------------------------------------------


async def require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> str:
    """API key auth plus per-identity rate limiting."""
    if not settings.security.auth_required:
        identity = "anonymous"
    else:
        presented = x_api_key
        if not presented and authorization and authorization.lower().startswith("bearer "):
            presented = authorization[7:].strip()
        label = engine.keys.verify(presented)
        if label is None and webauth.session_user(request):
            # dashboard login (username + password) -> signed session cookie
            if not webauth.csrf_ok(request):
                raise HTTPException(
                    status_code=403,
                    detail="missing X-Requested-With header on a cookie-authenticated request",
                )
            label = "admin-session"
        if label is None:
            # Never say which part was wrong, and never echo the key.
            raise HTTPException(
                status_code=401,
                detail="invalid or missing API key (send X-API-Key, or Authorization: Bearer ...)",
            )
        identity = label

    # The logged-in dashboard polls several endpoints on its own (metrics, jobs,
    # download progress). Counting those against the API-key limit makes the
    # dashboard hit 429 within a minute, so a valid password session is exempt.
    # The login itself stays throttled (webauth.LoginThrottle).
    if identity == "admin-session":
        return identity

    allowed, reason, retry = engine.rate_limiter.check(identity)
    if not allowed:
        raise HTTPException(
            status_code=429, detail=reason, headers={"Retry-After": str(retry)}
        )
    return identity


# ---------------------------------------------------------------------------
# health & status (no auth)
# ---------------------------------------------------------------------------


def _via_tunnel(request: Request) -> bool:
    """True when the request came in through Cloudflare (i.e. from the internet)."""
    return bool(request.headers.get("cf-connecting-ip") or request.headers.get("cf-ray"))


def _caller_trusted(request: Request) -> bool:
    """Local callers (scripts on the box) and logged-in / keyed callers."""
    if not _via_tunnel(request) or not settings.security.auth_required:
        return True
    key = request.headers.get("x-api-key")
    auth = request.headers.get("authorization") or ""
    if not key and auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    return bool(engine.keys.verify(key) or webauth.session_user(request))


@app.get("/health")
async def health(request: Request):
    h = await engine.health()
    if not _caller_trusted(request):
        # The public URL must not tell strangers which models, GPU, paths and
        # errors this box has. Enough for an uptime check, nothing more.
        return {"status": h["status"], "version": h["version"]}
    return HealthResponse(
        status=h["status"],
        version=h["version"],
        build_by=h["build_by"],
        uptime_s=h["uptime_s"],
        pid=os.getpid(),
        checks={**h["checks"], "problems": h["problems"],
                "startup_errors": h["startup_errors"]},
    )


@app.get("/ready")
async def ready(request: Request):
    h = await engine.health()
    problems = h["problems"] if _caller_trusted(request) else []
    if h["status"] == "error":
        return JSONResponse(status_code=503, content={"ready": False, "problems": problems})
    return {"ready": True, "degraded": h["status"] == "degraded",
            "problems": problems}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request):
    if not _caller_trusted(request):
        raise HTTPException(status_code=401, detail="metrics need the API key over the public URL")
    return PlainTextResponse(
        engine.metrics.render().decode("utf-8"), media_type="text/plain; version=0.0.4"
    )


# ---------------------------------------------------------------------------
# models & registry
# ---------------------------------------------------------------------------


@app.get("/v1/models")
async def list_models(_: str = Depends(require_auth)):
    return {
        "object": "list",
        "data": [m.model_dump() for m in engine.registry.list_info()],
        "roles": engine.registry.roles,
        "discovery_error": engine.registry.discovery_error,
        "last_discovery": engine.registry.last_discovery,
    }


@app.get("/v1/models/installed")
async def installed(_: str = Depends(require_auth)):
    """Raw passthrough of Ollama's own view, for comparison with ours."""
    try:
        return {"models": await engine.client.list_models()}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"ollama: {type(e).__name__}: {e}")


@app.get("/v1/model-hub/catalog")
async def model_hub_catalog(_: str = Depends(require_auth)):
    # off the event loop: it walks multi-GB model folders on disk
    return {"models": await asyncio.to_thread(model_hub.catalog)}

@app.get("/v1/model-hub/local")
async def model_hub_local(_: str = Depends(require_auth)):
    """Local Hugging Face snapshots and recognized specialized model folders."""
    return {"models": await asyncio.to_thread(model_hub.local), "store": str(model_hub.store)}


@app.get("/v1/model-hub/search")
async def model_hub_search(q: str = "", task: str | None = None, limit: int = 20,
                           _: str = Depends(require_auth)):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Enter a model name or search term")
    try:
        return {"models": await model_hub.search(q, limit, task)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Hugging Face search failed: {e}")


@app.post("/v1/model-hub/install")
async def model_hub_install(body: dict, _: str = Depends(require_auth)):
    repo = str(body.get("repo_id") or "")
    try:
        return await model_hub.install(repo, str(body.get("method") or "huggingface"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model installation failed: {e}")


@app.post("/v1/model-hub/jobs/{job_id}/retry")
async def model_hub_retry(job_id: str, _: str = Depends(require_auth)):
    try: return await model_hub.retry(job_id)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc: raise HTTPException(503, str(exc)) from exc

@app.delete("/v1/model-hub/local/{model_id}")
async def model_hub_delete(model_id: str, _: str = Depends(require_auth)):
    # Removing a 20-40 GB folder can take a while on a network disk. In a worker
    # thread the dashboard, the Stop buttons and chat keep answering meanwhile.
    try: return await asyncio.to_thread(model_hub.delete, model_id)
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    except OSError as exc: raise HTTPException(500, f"could not delete {model_id}: {exc}") from exc

@app.get("/v1/model-hub/jobs")
async def model_hub_jobs(_: str = Depends(require_auth)):
    """Return real in-process Hugging Face download job states."""
    return {"jobs": model_hub.job_list()}


@app.post("/v1/model-hub/jobs/{job_id}/cancel")
async def model_hub_cancel(job_id: str, _: str = Depends(require_auth)):
    try:
        return await model_hub.cancel(job_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/v1/model-hub/run")
async def model_hub_run(body: dict, _: str = Depends(require_auth)):
    try:
        return await model_hub.run(str(body.get("model_id") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model launch failed: {e}")


@app.get("/v1/models/roles")
async def roles(_: str = Depends(require_auth)):
    return engine.registry.roles_report()


@app.post("/v1/models/rediscover")
async def rediscover(_: str = Depends(require_auth)):
    await engine.registry.discover()
    return {"models": len(engine.registry.models), "roles": engine.registry.roles,
            "error": engine.registry.discovery_error}


@app.get("/v1/autopilot")
async def autopilot_status(_: str = Depends(require_auth)):
    """
    What the engine is doing on its own, and what it will never do.

    Chores wait for an idle GPU, so if nothing has run yet the usual reason is
    simply that the card has been busy — which is correct behaviour.
    """
    if engine.autopilot is None:
        return {"enabled": False, "reason": "the engine has not finished starting"}
    return engine.autopilot.status()


@app.get("/v1/capabilities")
async def capabilities(_: str = Depends(require_auth)):
    """
    What this server can ACTUALLY do right now. The agent layer (Phase 4) plans
    against this, and it is the honest answer to "can you make me a video?".
    """
    r = engine.registry
    media = engine.media.capabilities()
    agent = engine.agent_status()
    return {
        "text": bool(r.models),
        "collective": len([n for n in r.roles.values() if n]) >= 2,
        "debate": len(r.models) >= 2,
        "embedding": bool(r.model_for_role("embedding")),
        "memory": engine.memory.available,
        "semantic_cache": engine.cache.semantic_available,
        # every one of these carries the REASON when it is false, so the agent
        # planner and the user both know what is missing rather than just that
        # something is
        "vision": media["vision"]["available"],
        "image_generation": media["image_generation"]["available"],
        "video_generation": media["video_generation"]["available"],
        "speech_to_text": media["speech_to_text"]["available"],
        "text_to_speech": media["text_to_speech"]["available"],
        "agent_tools": agent["available"],
        "code_execution": agent["code_execution"],
        "detail": {"multimodal": media, "agent": agent},
        "gpu": {
            "available": engine.arbiter.snapshot().get("available"),
            "concurrency_limit": engine.arbiter.effective_concurrency(),
        },
    }


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


async def _stream_response(req: CollectiveChatRequest) -> StreamingResponse:
    async def gen():
        try:
            async for event in engine.stream_chat(req):
                yield _sse(event)
        except Exception as e:  # noqa: BLE001
            log.exception("stream failed")
            yield _sse({"type": "error", "error": f"{type(e).__name__}: {e}"})
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/collective/chat")
async def collective_chat(req: CollectiveChatRequest, _: str = Depends(require_auth)):
    try:
        validate_prompt_size(req.messages, settings.security)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if req.stream:
        return await _stream_response(req)
    return (await engine.run_chat(req)).model_dump()


# A Cloudflare tunnel cuts any single HTTP request at ~100 s, and a collective
# answer can take longer. The dashboard therefore submits the chat, gets an id
# back at once, and polls for the result with short requests.
_CHAT_TASKS: dict[str, dict[str, Any]] = {}
_CHAT_TASK_TTL_S = 3600


def _prune_chat_tasks() -> None:
    now = time.time()
    for tid in [t for t, v in _CHAT_TASKS.items()
                if v["done"] and now - v["created"] > _CHAT_TASK_TTL_S]:
        _CHAT_TASKS.pop(tid, None)


@app.post("/v1/collective/chat/submit")
async def collective_chat_submit(req: CollectiveChatRequest, _: str = Depends(require_auth)):
    try:
        validate_prompt_size(req.messages, settings.security)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    _prune_chat_tasks()
    req.stream = False
    tid = os.urandom(8).hex()
    entry: dict[str, Any] = {"done": False, "result": None, "error": None, "created": time.time()}
    _CHAT_TASKS[tid] = entry

    async def run() -> None:
        try:
            entry["result"] = (await engine.run_chat(req)).model_dump()
        except Exception as e:  # reported to the dashboard, detail in the log
            log.exception("background chat %s failed", tid)
            entry["error"] = str(e) or e.__class__.__name__
        finally:
            entry["done"] = True

    entry["task"] = asyncio.create_task(run())
    return {"task_id": tid, "poll": f"/v1/collective/chat/result/{tid}"}


@app.get("/v1/collective/chat/result/{task_id}")
async def collective_chat_result(task_id: str, _: str = Depends(require_auth)):
    entry = _CHAT_TASKS.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown or expired chat task")
    if not entry["done"]:
        return {"done": False, "elapsed_s": int(time.time() - entry["created"])}
    if entry["error"]:
        return {"done": True, "error": entry["error"]}
    return {"done": True, "result": entry["result"]}


@app.post("/v1/collective/debate")
async def collective_debate(req: CollectiveChatRequest, _: str = Depends(require_auth)):
    req.mode = ChatMode.DEBATE
    try:
        validate_prompt_size(req.messages, settings.security)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if req.stream:
        return await _stream_response(req)
    return (await engine.run_chat(req)).model_dump()


@app.post("/v1/chat/completions")
async def openai_chat(req: OpenAIChatRequest, _: str = Depends(require_auth)):
    """
    OpenAI-compatible surface so existing BOSS AI clients keep working
    unchanged. `model` may name an installed model, or a BOSS mode
    ("boss-collective", "boss-auto", "boss-debate", "boss-deep").
    """
    mode = ChatMode.STANDARD
    models: list[str] | None = None
    name = (req.model or "").strip()

    mode_aliases = {
        "boss-collective": ChatMode.COLLECTIVE,
        "boss-auto": ChatMode.AUTOMATIC,
        "boss-automatic": ChatMode.AUTOMATIC,
        "boss-debate": ChatMode.DEBATE,
        "boss-deep": ChatMode.DEEP_REASONING,
        "boss-deep-reasoning": ChatMode.DEEP_REASONING,
    }
    if name in mode_aliases:
        mode = mode_aliases[name]
    elif name:
        if not engine.registry.exists(name):
            raise HTTPException(
                status_code=404,
                detail=(
                    f"model '{name}' is not installed. Nothing is downloaded "
                    "automatically. See GET /v1/models, or use one of: "
                    + ", ".join(mode_aliases)
                ),
            )
        models = [name]

    internal = CollectiveChatRequest(
        messages=req.messages,
        mode=mode,
        stream=bool(req.stream),
        models=models,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        user_id=req.user,
        include_trace=False,
    )
    try:
        validate_prompt_size(internal.messages, settings.security)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if internal.stream:
        async def gen():
            created = int(time.time())
            cid = None
            try:
                async for ev in engine.stream_chat(internal):
                    if ev["type"] == "start":
                        cid = f"chatcmpl-{ev['job_id']}"
                    elif ev["type"] == "delta":
                        yield _sse({
                            "id": cid, "object": "chat.completion.chunk",
                            "created": created, "model": name or "boss-ai",
                            "choices": [{"index": 0, "delta": {"content": ev["text"]},
                                         "finish_reason": None}],
                        })
                    elif ev["type"] == "done":
                        yield _sse({
                            "id": cid, "object": "chat.completion.chunk",
                            "created": created, "model": name or "boss-ai",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        })
                    elif ev["type"] == "error":
                        yield _sse({"error": {"message": ev["error"], "type": "server_error"}})
            except Exception as e:  # noqa: BLE001
                yield _sse({"error": {"message": str(e), "type": "server_error"}})
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    result = await engine.run_chat(internal)
    return {
        "id": f"chatcmpl-{result.job_id}",
        "object": "chat.completion",
        "created": result.created,
        "model": name or "boss-ai",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.answer},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
        },
        "boss": {"models_used": result.models_used, "degraded": result.degraded},
    }


# ---------------------------------------------------------------------------
# gpu / jobs / metrics
# ---------------------------------------------------------------------------


@app.get("/v1/gpu/leases")
async def gpu_leases(_: str = Depends(require_auth)):
    return engine.arbiter.snapshot()


@app.get("/v1/collective/status")
async def collective_status(_: str = Depends(require_auth)):
    h = await engine.health()
    return {
        "status": h["status"],
        "modes": [m.value for m in ChatMode],
        "modes_available": {
            "standard": bool(engine.registry.models),
            "collective": len([n for n in engine.registry.roles.values() if n]) >= 2,
            "deep_reasoning": bool(engine.registry.model_for_role("reasoning")),
            "debate": len(engine.registry.models) >= 2,
            "automatic": bool(engine.registry.models),
            "agent": False,
        },
        "problems": h["problems"],
        "build_by": settings.build_by,
    }


@app.get("/v1/jobs")
async def list_jobs(status_filter: str | None = None, _: str = Depends(require_auth)):
    try:
        st = JobStatus(status_filter) if status_filter else None
    except ValueError:
        raise HTTPException(status_code=422, detail=f"unknown status '{status_filter}'")
    return {"jobs": [j.model_dump() for j in engine.queue.list_jobs(status=st)]}


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: str, _: str = Depends(require_auth)):
    job = engine.queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job '{job_id}' (it may have expired)")
    return job.info().model_dump()


@app.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, _: str = Depends(require_auth)):
    cancelled = await engine.queue.cancel(job_id)
    if not cancelled:
        raise HTTPException(
            status_code=409,
            detail="job not found, or already finished — nothing to cancel",
        )
    return {"cancelled": True, "job_id": job_id}


# ---------------------------------------------------------------------------
# background: everything running, and what may be stopped from the dashboard
# ---------------------------------------------------------------------------
#
# Only WORK can be stopped here (a queued job, an install, a download, a film
# being rendered, a chat model parked in VRAM). The services BOSS AI needs —
# this server, Ollama, the video engine, the tunnel, the watchdog — are listed
# as protected and have no stop action at all, so one wrong click can't take
# the app down. Programs on the GPU that are not BOSS AI are shown, never touched.

_JOB_NAMES = {"video": "Video", "image": "Picture", "speak": "Voice (text to speech)",
              "transcribe": "Speech to text", "vision": "Reading a picture", "agent": "Build / agent"}


def _setups() -> list[tuple[str, str, Any, str]]:
    out: list[tuple[str, str, Any, str]] = []
    if engine.video is not None:
        out.append(("video", "Installing the video engine (Wan 2.2)", engine.video, "/v1/video/setup/cancel"))
    for name, s in engine.video_addons.items():
        label = next((k.get("label") for k in _KNOWN_VIDEO_MODELS.values() if k.get("addon") == name), name)
        out.append((f"addon-{name}", f"Installing {label}", s, f"/v1/video/addons/{name}/cancel"))
    if engine.studio is not None:
        out.append(("studio", "Installing Story Studio", engine.studio.setup, "/v1/studio/setup/cancel"))
        out.append(("studio-best", "Installing Best quality (Wan 2.2 14B)", engine.studio.best,
                    "/v1/studio/best/setup/cancel"))
    return out


def _fraction(pct: Any) -> float | None:
    """0-100 (installs, downloads, films) -> 0-1, like queue jobs report."""
    try:
        return max(0.0, min(1.0, float(pct) / 100))
    except (TypeError, ValueError):
        return None


def _processes_running(*needles: str) -> dict[str, bool | None]:
    """For each needle: is a process with it in its command line running? None: unknown."""
    try:
        import psutil
    except ImportError:
        return {n: None for n in needles}
    found = {n: False for n in needles}
    try:
        for p in psutil.process_iter(["cmdline", "name"]):
            line = " ".join(p.info.get("cmdline") or []) or (p.info.get("name") or "")
            for n in needles:
                if n in line:
                    found[n] = True
    except Exception:  # noqa: BLE001 — permission errors etc.: unknown, not "off"
        return {n: None for n in needles}
    return found


async def _ollama_up() -> bool:
    try:
        await engine.client.version()
        return True
    except Exception:  # noqa: BLE001
        return False


async def _video_engine_up() -> bool | None:
    if engine.video is None or not engine.video.installed:
        return None
    return await engine.video.engine_up()


async def _video_cards_up() -> list[int] | None:
    """More than one GPU: the cards whose video engine answers (None with one GPU)."""
    if engine.video is None or not engine.video.installed or not engine.arbiter.multi:
        return None
    pool = dict(engine.comfy_pool)
    if len(pool) < 2:
        return None
    checks = await asyncio.gather(*(c.reachable() for c in pool.values()),
                                  return_exceptions=True)
    return [k for k, r in zip(pool, checks) if isinstance(r, tuple) and r[0]]


async def _background(light: bool = False) -> dict[str, Any]:
    working: list[dict[str, Any]] = []

    for j in engine.queue.list_jobs():
        d = j.model_dump()
        if d.get("status") not in ("queued", "running"):
            continue
        working.append({
            "id": f"job:{d['job_id']}", "group": "job",
            "title": _JOB_NAMES.get(d.get("kind"), d.get("kind") or "job"),
            "status": d["status"], "progress": d.get("progress"),
            "detail": d.get("current_step") or ("waiting in the queue" if d["status"] == "queued" else ""),
            "elapsed_s": d.get("elapsed_s"),
            "stop": {"url": f"/v1/jobs/{d['job_id']}/cancel", "label": "Cancel",
                     "confirm": "Cancel this job? The GPU is released right away."},
        })

    for sid, title, s, url in _setups():
        if not s.running_setup:
            continue
        st = s.state
        stopping = bool(getattr(s, "stopping", False))
        working.append({
            "id": f"setup:{sid}", "group": "install", "title": title,
            "status": "stopping" if stopping else "running",
            "progress": _fraction(st.get("progress") or 0), "detail": st.get("message") or "",
            # stays listed until it has really stopped — never "stopped" while pip still runs
            "why_no_stop": "stopping…" if stopping else None,
            "stop": None if stopping else {
                "url": url, "label": "Stop install",
                "confirm": "Stop this install? Downloaded files are kept — Install again resumes."},
        })

    for d in model_hub.job_list():
        if d.get("status") not in ("queued", "downloading"):
            continue
        stopping = bool(d.get("cancel_requested"))
        working.append({
            "id": f"download:{d['job_id']}", "group": "download",
            "title": f"Downloading {d.get('repo_id')}",
            "status": "stopping" if stopping else d["status"],
            "progress": _fraction(d.get("progress")),
            "detail": "stopping the download…" if stopping else (d.get("message") or ""),
            "why_no_stop": "stopping…" if stopping else None,
            "stop": None if stopping else {
                "url": f"/v1/model-hub/jobs/{d['job_id']}/cancel", "label": "Cancel",
                "confirm": "Cancel this download?"},
        })

    if engine.studio is not None:
        rendering = [s for s in engine.studio.story_list()
                     if s.get("status") in ("rendering", "assembling")]
        for s in rendering:
            joining = s.get("status") == "assembling"
            working.append({
                "id": f"story:{s['id']}", "group": "story", "title": f"Story Studio film: {s.get('title')}",
                "status": "running", "progress": _fraction(s.get("progress")),
                "detail": s.get("message") or "",
                "stop": None if joining else {
                    "url": f"/v1/studio/stories/{s['id']}/pause", "label": "Pause",
                    "confirm": "Pause this film? Everything made so far is kept; press Make the "
                               "video in Story Studio to carry on."},
                "why_no_stop": "joining the clips into the film — almost done" if joining else None,
            })
        if engine.studio.busy and not rendering:
            # drawing a character, training it, writing a story: these finish by themselves
            working.append({"id": "studio:busy", "group": "story", "title": "Story Studio",
                            "status": "running", "progress": None,
                            "detail": engine.studio.busy, "stop": None,
                            "why_no_stop": "finishes by itself; stopping it halfway would leave it broken"})

    if light:
        # the sidebar count, every few seconds: skip the process scan and Ollama calls
        return {"working": working}

    # every check at once, so the page answers in the time of the slowest one
    loaded, ollama_ok, video_up, cards_up, procs = await asyncio.gather(
        engine.client.loaded_models(), _ollama_up(), _video_engine_up(), _video_cards_up(),
        asyncio.to_thread(_processes_running, "cloudflared", "watchdog.sh"))
    g = engine.arbiter.snapshot()
    in_use = {l.get("model") for l in (g.get("leases") or []) if l.get("model")}
    models = []
    for m in loaded:
        name = m.get("name") or m.get("model")
        busy = name in in_use
        models.append({
            "name": name, "vram_mb": round((m.get("size_vram") or 0) / 1048576) or None,
            "in_use": busy, "expires_at": m.get("expires_at"),
            "stop": None if busy else {"url": "/v1/background/unload", "body": {"model": name},
                                       "label": "Unload",
                                       "confirm": f"Free the GPU memory {name} uses? It loads again "
                                                  "by itself with the next chat message."},
        })

    state = {True: "on", False: "off", None: "unknown"}
    video_about = "renders every video; Video Studio has its own on/off button"
    if cards_up is not None:
        # one engine per GPU: say which cards can take a video right now
        n = len(engine.comfy_pool)
        video_up = bool(cards_up)
        names = ", ".join(map(str, cards_up))
        video_about = (
            f"one per GPU — all {n} running (GPU {names}): {n} videos render at the same time"
            if len(cards_up) == n else
            f"one per GPU — running on GPU {names} only; the watchdog starts the others "
            "(their log: logs/comfyui_gpu<N>.log)" if cards_up else
            f"one per GPU — none of the {n} is running")
    core = [
        {"name": "BOSS AI server", "state": "on", "about": "this dashboard and the API",
         "uptime_s": engine.monitor.uptime_s},
        {"name": "Ollama — chat models", "state": "on" if ollama_ok else "off",
         "about": "runs every chat model" + (
             " — on the CPU right now, because every GPU is making a video"
             if g.get("chat_on_cpu") else "")},
        {"name": "Video engine (ComfyUI)",
         "state": "not installed" if video_up is None else ("on" if video_up else "off"),
         "about": video_about},
        {"name": "Public link (Cloudflare tunnel)",
         "state": state[procs["cloudflared"]], "about": "the link you open the dashboard with"},
        {"name": "Watchdog", "state": state[procs["watchdog.sh"]],
         "about": "starts BOSS AI again if it stops"},
    ]
    ours = _managed_pids()        # the video engines BOSS AI itself runs
    others = [{"pid": p.get("pid"), "name": p.get("name"), "vram_mb": p.get("used_mb"),
               "gpu": p.get("gpu")}
              for p in (g.get("processes") or [])
              if not p.get("is_own") and p.get("pid") not in ours
              and "ollama" not in (p.get("name") or "").lower()
              and "comfy" not in (p.get("name") or "").lower()]
    return {
        "working": working,
        "models_in_vram": models,
        "core": core,
        "other_gpu_programs": others,
        "gpu": {k: g.get(k) for k in ("available", "name", "vram_used_mb", "vram_total_mb",
                                       "utilization_pct", "temperature_c", "cards",
                                       "chat_on_cpu")},
        "leases": [{"model": l.get("model") or l.get("owner"), "type": l.get("lease_type"),
                    "vram_mb": l.get("vram_mb"), "gpus": l.get("gpus") or [],
                    "on_cpu": bool(l.get("on_cpu"))} for l in (g.get("leases") or [])],
    }


@app.get("/v1/background")
async def background(light: bool = False, _: str = Depends(require_auth)):
    """Everything running, which of it may be stopped, and what is protected."""
    return await _background(light)


@app.post("/v1/background/unload")
async def background_unload(body: dict, _: str = Depends(require_auth)):
    """Free the VRAM a chat model parks in; never while it is answering."""
    name = str((body or {}).get("model") or "")
    loaded = {m.get("name") or m.get("model") for m in await engine.client.loaded_models()}
    if name not in loaded:
        raise HTTPException(status_code=404, detail=f"{name or 'that model'} is not in GPU memory")
    snap = engine.arbiter.snapshot()
    if any(l.get("model") == name for l in (snap.get("leases") or [])):
        raise HTTPException(status_code=409, detail=f"{name} is answering right now — try again when it is done")
    await engine.client.unload(name)
    return {"unloaded": name}


@app.get("/v1/metrics")
async def metrics_json(_: str = Depends(require_auth)):
    return engine.monitor.snapshot()


@app.post("/v1/cache/clear")
async def clear_cache(_: str = Depends(require_auth)):
    return {"cleared": await engine.cache.clear()}


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------


@app.post("/v1/memory/search")
async def memory_search(
    body: dict, identity: str = Depends(require_auth)
):
    user_id = (body or {}).get("user_id")
    query = (body or {}).get("query", "")
    if not user_id:
        raise HTTPException(status_code=422, detail="user_id is required")
    if not engine.memory.available:
        return {"items": [], "status": engine.memory.status()}
    items = await engine.memory.search(str(user_id), str(query))
    return {"items": [i.__dict__ for i in items]}


@app.delete("/v1/memory/{user_id}")
async def memory_delete(user_id: str, _: str = Depends(require_auth)):
    return {"deleted": engine.memory.delete_user(user_id)}


@app.get("/v1/memory/status")
async def memory_status(_: str = Depends(require_auth)):
    return engine.memory.status()


# ---------------------------------------------------------------------------
# dashboard support: events, logs, config, media, eval
# ---------------------------------------------------------------------------

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _static_page(name: str) -> str:
    page = STATIC_DIR / name
    if not page.is_file():
        raise HTTPException(status_code=404, detail=f"{name} is missing from the install")
    return page.read_text("utf-8")


@app.get("/", include_in_schema=False)
async def root():
    """The Cloudflare URL opens at /; send it to the dashboard (login first)."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/dashboard", status_code=307)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    """
    The all-in-one dashboard.

    * Login configured (BOSS_ADMIN_PASSWORD set): without a valid session this
      serves only the login page — the dashboard itself is never sent.
    * Not configured: the original behaviour, a page that asks for the API key.
    """
    headers = {"Cache-Control": "no-store"}
    if webauth.enabled():
        if not webauth.session_user(request):
            return HTMLResponse(_static_page("login.html"), headers=headers)
        html = _versioned(_static_page("dashboard.html")).replace(
            "</head>", "<script>window.BOSS_SESSION=true;</script></head>", 1)
        return HTMLResponse(html, headers=headers)
    return HTMLResponse(_versioned(_static_page("dashboard.html")), headers=headers)


def _versioned(html: str) -> str:
    """Stamp dashboard.js with its modification time, so a browser never runs
    an old copy after the server was updated."""
    try:
        v = int((Path(__file__).parent / "static" / "dashboard.js").stat().st_mtime)
    except OSError:
        return html
    return html.replace('src="/static/dashboard.js"', f'src="/static/dashboard.js?v={v}"', 1)


@app.post("/auth/login")
async def auth_login(request: Request, body: dict):
    if not webauth.enabled():
        raise HTTPException(status_code=404, detail="password login is not configured")
    if not request.headers.get(webauth.CSRF_HEADER):
        raise HTTPException(status_code=403, detail="missing X-Requested-With header")
    ip = webauth.client_ip(request)
    wait = webauth.throttle.retry_after(ip)
    if wait:
        return JSONResponse(
            status_code=429,
            content={"error": f"too many failed attempts; try again in {wait}s"},
            headers={"Retry-After": str(wait)},
        )
    username = str(body.get("username", ""))[:200]
    password = str(body.get("password", ""))[:500]
    if not webauth.check_credentials(username, password):
        webauth.throttle.fail(ip)
        await asyncio.sleep(0.6)  # slow down guessing
        log.warning("dashboard login failed from %s", ip)
        raise HTTPException(status_code=401, detail="wrong username or password")
    webauth.throttle.ok(ip)
    log.info("dashboard login ok for %s from %s", username, ip)
    resp = JSONResponse({"ok": True, "user": username})
    resp.set_cookie(
        webauth.COOKIE_NAME, webauth.make_token(username),
        max_age=webauth.SESSION_TTL_S, httponly=True, samesite="strict",
        secure=webauth.is_https(request), path="/",
    )
    return resp


@app.post("/auth/logout")
async def auth_logout(request: Request):
    if not request.headers.get(webauth.CSRF_HEADER):
        raise HTTPException(status_code=403, detail="missing X-Requested-With header")
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(webauth.COOKIE_NAME, path="/")
    return resp


@app.get("/v1/events")
async def events(request: Request, _: str = Depends(require_auth)):
    """
    SSE stream of live metrics and job state, for the dashboard.

    Polling stops as soon as the client disconnects — the dashboard also pauses
    when its tab is hidden, because burning CPU on a GPU box to render a chart
    nobody is looking at is waste.
    """

    async def gen():
        interval = max(0.5, settings.monitoring.sample_interval_s)
        try:
            while True:
                if await request.is_disconnected():
                    break
                snap = engine.monitor.snapshot()
                payload = {
                    "t": time.time(),
                    "gpu": snap.get("gpu", {}),
                    "host": snap.get("host", {}),
                    "jobs": snap.get("jobs", {}),
                    "history": snap.get("history", [])[-60:],
                }
                yield f"data: {json.dumps(payload, default=str)}\n\n"
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.debug("event stream ended: %s", e)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/logs")
async def logs(n: int = 150, level: str | None = None, request_id: str | None = None,
               _: str = Depends(require_auth)):
    """Tail the structured log. Lines are already redacted on the way in."""
    n = max(1, min(int(n), 2000))
    path = Path(settings.logging.file)
    if not path.is_absolute():
        path = settings.base_dir / path
    if not path.is_file():
        return {"lines": [], "note": f"no log file at {path} yet"}
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            tail = fh.readlines()[-4000:]
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"could not read the log: {e}")

    out = []
    for raw in tail:
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            rec = {"level": "RAW", "msg": raw}
        if level and rec.get("level", "").upper() != level.upper():
            continue
        if request_id and request_id not in raw:
            continue
        out.append(rec)
    return {"lines": out[-n:], "file": str(path)}


@app.get("/v1/config")
async def get_config(_: str = Depends(require_auth)):
    """The live settings, as YAML, with secrets excluded (they are not in it)."""
    cdir = Path(os.environ.get("BOSS_CONFIG_DIR", settings.base_dir / "config"))
    out = {}
    for name in ("settings.yaml", "routing.yaml", "models.yaml"):
        f = cdir / name
        out[name] = f.read_text("utf-8") if f.is_file() else None
    return {"dir": str(cdir), "files": out,
            "note": "API keys live in .env and are never served here."}


@app.post("/v1/config")
async def put_config(body: dict, _: str = Depends(require_auth)):
    """
    Save a config file from the dashboard.

    It is validated by actually loading it, the previous version is backed up,
    and an invalid file is rejected — the engine never ends up running on a
    config it only half understood.
    """
    name = (body or {}).get("file")
    content = (body or {}).get("content")
    if name not in ("settings.yaml", "routing.yaml", "models.yaml"):
        raise HTTPException(status_code=422, detail="file must be one of the three config files")
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=422, detail="content is required")

    cdir = Path(os.environ.get("BOSS_CONFIG_DIR", settings.base_dir / "config"))
    target = cdir / name
    backups = settings.base_dir / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())

    # validate in a scratch directory first — never write then discover
    import shutil as _shutil
    import tempfile

    scratch = Path(tempfile.mkdtemp())
    try:
        for other in ("settings.yaml", "routing.yaml", "models.yaml"):
            src = cdir / other
            if src.is_file():
                _shutil.copy2(src, scratch / other)
        (scratch / name).write_text(content, "utf-8")
        try:
            from app.config import load_models_cfg, load_routing, load_settings
            load_settings(scratch)
            load_routing(scratch)
            load_models_cfg(scratch)
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail={"valid": False, "error": str(e),
                        "note": "Nothing was written. Fix the error and try again."},
            )
    finally:
        _shutil.rmtree(scratch, ignore_errors=True)

    previous = target.read_text("utf-8") if target.is_file() else ""
    if target.is_file():
        _shutil.copy2(target, backups / f"{name}.{stamp}.bak")
    target.write_text(content, "utf-8")

    import difflib
    diff = list(difflib.unified_diff(
        previous.splitlines(), content.splitlines(),
        fromfile=f"{name} (before)", tofile=f"{name} (after)", lineterm="", n=2,
    ))
    log.warning("config %s was changed through the dashboard (%d diff lines)", name, len(diff))
    return {
        "valid": True, "written": str(target),
        "backup": f"backups/{name}.{stamp}.bak",
        "diff": diff[:400],
        "restart_required": name == "settings.yaml",
        "note": (
            "settings.yaml changes need a restart: bash restart.sh"
            if name == "settings.yaml"
            else "routing and model changes take effect on the next POST /v1/models/rediscover"
        ),
    }


@app.get("/v1/media")
async def list_media(limit: int = 60, _: str = Depends(require_auth)):
    """Generated images, videos and audio, newest first."""
    root = Path(settings.multimodal.output_dir)
    if not root.is_absolute():
        root = settings.base_dir / root
    if not root.is_dir():
        return {"items": [], "dir": str(root)}
    exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".mov",
            ".wav", ".mp3", ".ogg"}
    items = []
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in exts:
            st = f.stat()
            items.append({
                "name": f.name,
                "path": str(f.relative_to(root)),
                "size_bytes": st.st_size,
                "modified": st.st_mtime,
                "kind": ("video" if f.suffix.lower() in (".mp4", ".webm", ".mov")
                         else "audio" if f.suffix.lower() in (".wav", ".mp3", ".ogg")
                         else "image"),
            })
    items.sort(key=lambda i: -i["modified"])
    return {"items": items[: max(1, min(limit, 500))], "dir": str(root),
            "total": len(items)}


@app.get("/v1/media/file")
async def get_media_file(path: str, download: bool = False, _: str = Depends(require_auth)):
    """Serve one generated file. The path is confined to the media directory."""
    root = Path(settings.multimodal.output_dir)
    if not root.is_absolute():
        root = settings.base_dir / root
    root = root.resolve()
    if path.startswith("/") or ".." in Path(path).parts:
        raise HTTPException(status_code=400, detail="invalid path")
    target = (root / path).resolve()
    if root not in target.parents and target != root:
        raise HTTPException(status_code=400, detail="path escapes the media directory")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="no such file")
    return FileResponse(target, filename=target.name if download else None, content_disposition_type="attachment" if download else "inline")


@app.get("/v1/eval/report")
async def eval_report(_: str = Depends(require_auth)):
    """The evaluation report, if one has been produced."""
    base = settings.base_dir / "eval"
    for name in ("report.md", "report.EXAMPLE.md"):
        f = base / name
        if f.is_file():
            return {
                "exists": True, "file": name,
                "is_example": name.endswith("EXAMPLE.md"),
                "markdown": f.read_text("utf-8")[:400_000],
            }
    return {
        "exists": False,
        "note": "No evaluation has been run yet. Run: bash eval.sh --quick",
    }


# ---------------------------------------------------------------------------
# feedback and training data  (Track B)
# ---------------------------------------------------------------------------


@app.post("/v1/feedback")
async def feedback(body: dict, _: str = Depends(require_auth)):
    """
    Wire your thumbs-up/down button here. This is what feeds Track B.

    An `edited` answer is the strongest signal of all — it means the user told
    us what the right answer was, so that becomes the training target instead
    of the model's original.
    """
    job_id = (body or {}).get("job_id")
    if not job_id:
        raise HTTPException(status_code=422, detail="job_id is required")
    vote = (body or {}).get("vote")
    if vote is not None:
        try:
            vote = int(vote)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="vote must be 1 or -1")
        if vote not in (1, -1):
            raise HTTPException(status_code=422, detail="vote must be 1 or -1")
    ok = engine.training.record_feedback(
        str(job_id), vote=vote,
        note=(body or {}).get("note"), edited=(body or {}).get("edited"),
    )
    if not ok:
        raise HTTPException(
            status_code=503,
            detail="training logging is disabled or the write failed; see the server log",
        )
    return {"recorded": True, "job_id": job_id, "vote": vote,
            "note": "This feeds the Track B dataset. Nothing is trained automatically."}


@app.get("/v1/training/stats")
async def training_stats(_: str = Depends(require_auth)):
    return engine.training.stats()


@app.post("/v1/training/dataset")
async def training_dataset(write: bool = False, _: str = Depends(require_auth)):
    """
    Build (or just preview) the dataset. Writing is explicit, and training is
    never started from here.
    """
    out = (engine.settings.data_dir / "dataset") if write else None
    report, train, test = await asyncio.to_thread(engine.dataset.build, out_dir=out)
    return {
        **report.to_dict(),
        "written_to": str(out) if out else None,
        "next": (
            "Run `bash train.sh` when the verdict says there is enough. It requires "
            "the service to be stopped and takes the GPU exclusively."
        ),
    }


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------


@app.get("/v1/agent/status")
async def agent_status(_: str = Depends(require_auth)):
    """Per-tool availability and the reason for anything unusable."""
    return engine.agent_status()


@app.post("/v1/agent/probe")
async def agent_probe(pull: bool = False, _: str = Depends(require_auth)):
    """Re-probe the sandbox, e.g. after starting Docker or pulling the image."""
    st = await engine.sandbox.probe(pull_if_missing=pull)
    if engine.tools is not None:
        return {"sandbox": st.to_dict(), "tools": engine.tools.availability()}
    return {"sandbox": st.to_dict(), "tools": {}}


@app.post("/v1/agent/run")
async def agent_run(body: dict, _: str = Depends(require_auth)):
    """
    Plan and build. Always a job — a build takes minutes.

    `force: true` skips the complexity gate, for when you know you want a plan.
    """
    prompt = (body or {}).get("prompt") or ""
    project_type = str((body or {}).get("project_type") or "general").strip().lower()
    allowed_project_types = {"general", "script", "website", "web_app", "api", "android", "desktop", "automation"}
    if project_type not in allowed_project_types:
        raise HTTPException(status_code=422, detail="unsupported project_type")
    if project_type != "general":
        prompt = f"Build target: {project_type.replace('_', ' ')}. Treat this as a software project request.\n\n{prompt}"
    if not prompt.strip():
        raise HTTPException(status_code=422, detail="prompt is required")
    if len(prompt) > settings.security.max_prompt_chars:
        raise HTTPException(status_code=422, detail="prompt is too large")

    status = engine.agent_status()
    if not status["available"]:
        raise HTTPException(
            status_code=503,
            detail={
                "available": False,
                "reason": status.get("reason"),
                "sandbox": status.get("sandbox"),
                "note": "Nothing was built. The agent layer is not usable on this server.",
            },
        )
    try:
        job = await engine.queue.submit(
            "agent",
            {"prompt": prompt, "force": bool((body or {}).get("force"))},
            priority=4,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {
        "job_id": job.job_id,
        "status": job.status.value,
        "poll": f"/v1/jobs/{job.job_id}",
        "cancel": f"/v1/jobs/{job.job_id}/cancel",
        "code_execution": status["code_execution"],
        "note": (
            "The plan appears in the job once it is made."
            if status["code_execution"]
            else "Code execution is DISABLED on this server, so files will be written "
                 "but not run. Output will be marked untested."
        ),
    }


@app.get("/v1/agent/tools")
async def agent_tools(_: str = Depends(require_auth)):
    if engine.tools is None:
        raise HTTPException(status_code=503, detail="the agent layer is not initialised")
    return {
        "tools": [t.spec() for t in engine.tools.tools.values()],
        "availability": engine.tools.availability(),
    }


# ---------------------------------------------------------------------------
# V6 project studio — agent workspaces and safe ZIP delivery
# ---------------------------------------------------------------------------


@app.get("/v1/projects")
async def list_projects(_: str = Depends(require_auth)):
    """List recent agent builds and whether their downloadable ZIP exists."""
    projects = []
    for job in engine.queue.list_jobs():
        if getattr(job, "kind", None) != "agent":
            continue
        job_id = str(getattr(job, "job_id", ""))
        try:
            safe_id = engine.workspaces._safe_job_id(job_id)
        except Exception:
            continue
        workspace_dir = engine.workspaces.base / safe_id
        archive = engine.workspaces.base / f"{safe_id}.zip"
        result = getattr(job, "result", None) or {}
        if not isinstance(result, dict):
            result = {}
        projects.append({
            "job_id": safe_id,
            "status": getattr(getattr(job, "status", None), "value", str(getattr(job, "status", "unknown"))),
            "created_at": getattr(job, "created_at", None),
            "summary": result.get("summary") or result.get("goal") or "",
            "zip_available": archive.is_file(),
            "zip_size_bytes": archive.stat().st_size if archive.is_file() else None,
            "files": engine.workspaces.get(safe_id).list_files() if workspace_dir.is_dir() else [],
            "download_url": f"/v1/projects/{safe_id}/download" if archive.is_file() else None,
        })
    return {"projects": projects[:50], "count": len(projects)}


@app.get("/v1/projects/{job_id}/download")
async def download_project(job_id: str, _: str = Depends(require_auth)):
    """Download only the ZIP produced for a known, validated agent job."""
    try:
        safe_id = engine.workspaces._safe_job_id(job_id)
    except Exception:
        raise HTTPException(status_code=400, detail="invalid project id")
    job = engine.queue.get(safe_id)
    if job is None or getattr(job, "kind", None) != "agent":
        raise HTTPException(status_code=404, detail="project not found or job expired")
    archive = (engine.workspaces.base / f"{safe_id}.zip").resolve()
    if archive.parent != engine.workspaces.base.resolve() or not archive.is_file():
        raise HTTPException(status_code=404, detail="project archive is not available yet")
    return FileResponse(archive, media_type="application/zip", filename=f"BOSS-AI-Project-{safe_id}.zip")


# ---------------------------------------------------------------------------
# multimodal
# ---------------------------------------------------------------------------


def _unavailable(cap: str) -> HTTPException:
    """503 with the real reason, never a fabricated result."""
    st = engine.media.status(Capability(cap)) if cap in {c.value for c in Capability} else None
    reason = (st.reason if st else None) or "not configured on this server"
    return HTTPException(
        status_code=503,
        detail={
            "capability": cap,
            "available": False,
            "reason": reason,
            "note": "Nothing was generated. This endpoint does not return placeholder output.",
        },
    )


@app.get("/v1/multimodal/status")
async def multimodal_status(_: str = Depends(require_auth)):
    return {"capabilities": engine.media.capabilities(),
            "workflows": sorted(engine.comfy.list_workflows()) if engine.comfy else [],
            "workflows_dir": str(engine.comfy.workflows_dir) if engine.comfy else None}


@app.post("/v1/multimodal/probe")
async def multimodal_probe(_: str = Depends(require_auth)):
    """Re-probe after you start ComfyUI or add a workflow."""
    await engine.media.probe_all()
    return {"capabilities": engine.media.capabilities()}


@app.post("/v1/multimodal/vision")
async def multimodal_vision(body: dict, _: str = Depends(require_auth)):
    """Understand an image. Runs inline — it is fast enough."""
    if not engine.media.available(Capability.VISION):
        raise _unavailable("vision")
    try:
        adapter = engine.media.get(Capability.VISION)
        result = await adapter.run(body or {})
    except CapabilityUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    if not result.ok:
        raise HTTPException(status_code=502, detail=result.error or "vision failed")
    return result.to_dict()


@app.post("/v1/files/extract")
async def files_extract(body: dict, _: str = Depends(require_auth)):
    """
    Read a file attached in chat — code/text, PDF, Word .docx or a .zip of
    those — and return its text for the dashboard to put in the message.
    Body: {"name": "app.py", "data_b64": "<base64 or data: URL>"}.
    Nothing is stored or executed.
    """
    from app.file_extract import DEFAULT_MAX_CHARS, MAX_UPLOAD_BYTES, ExtractError, extract

    raw = str((body or {}).get("data_b64") or "")
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    if len(raw) > MAX_UPLOAD_BYTES * 4 // 3 + 8:
        raise HTTPException(status_code=413, detail="the file is larger than 20 MB")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="the file data is not valid base64")
    budget = min(DEFAULT_MAX_CHARS, max(2000, settings.security.max_prompt_chars - 8000))
    try:
        out = await asyncio.to_thread(extract, str(body.get("name") or "file"), data,
                                      max_chars=budget)
    except ExtractError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return out.to_dict()


async def _enqueue_media(kind: str, cap: Capability, body: dict, priority: int):
    if not engine.media.available(cap):
        raise _unavailable(cap.value)
    try:
        job = await engine.queue.submit(kind, body or {}, priority=priority)
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {
        "job_id": job.job_id,
        "kind": kind,
        "status": job.status.value,
        "poll": f"/v1/jobs/{job.job_id}",
        "cancel": f"/v1/jobs/{job.job_id}/cancel",
        "note": (
            "This runs in the background and takes an EXCLUSIVE GPU lease. It will "
            "wait if anything else is using the card."
        ),
    }


@app.post("/v1/multimodal/image")
async def multimodal_image(body: dict, _: str = Depends(require_auth)):
    return await _enqueue_media("image", Capability.IMAGE_GEN, body, priority=5)


@app.post("/v1/multimodal/video")
async def multimodal_video(body: dict, _: str = Depends(require_auth)):
    """
    Always a job. A clip takes minutes on a 32 GB card; holding an HTTP
    connection open for that is a timeout, not a design.

    Image-to-video: send the start image as `image_b64` (a data URL or plain
    base64) and optionally `image_name`. It is uploaded to the video engine
    now, so the queued job carries only its name, not megabytes of base64.
    """
    body = dict(body or {})
    raw = body.pop("image_b64", None)
    if raw:
        if not engine.media.available(Capability.VIDEO_GEN) or engine.comfy is None:
            raise _unavailable("video_generation")
        try:
            b64 = raw.split(",", 1)[1] if raw.startswith("data:") else raw
            data = base64.b64decode(b64, validate=True)
        except (ValueError, binascii.Error):
            raise HTTPException(status_code=422, detail="image_b64 is not valid base64")
        if len(data) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="the start image is larger than 20 MB")
        try:
            body["image"] = await engine.comfy.upload_image(data, str(body.pop("image_name", "start.png")))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=str(e))
    # Wan 2.2 S2V: a voice (`audio_b64`) — or `speech_text`, spoken by the Urdu
    # voice when the job runs. Wan 2.2 Animate: a motion video (`motion_b64`).
    for key, kind, field, what, limit_mb in (
        ("audio_b64", "audio", "audio", "voice", 50),
        ("motion_b64", "video", "motion", "motion video", 150),
    ):
        raw = body.pop(key, None)
        if not raw:
            continue
        if not engine.media.available(Capability.VIDEO_GEN) or engine.comfy is None:
            raise _unavailable("video_generation")
        data = _b64_bytes(str(raw), what, limit_mb)
        name = str(body.pop(f"{field}_name", None) or ("voice.wav" if kind == "audio" else "motion.mp4"))
        types = engine.comfy.AUDIO_TYPES if kind == "audio" else engine.comfy.VIDEO_TYPES
        if Path(name).suffix.lower() not in types:
            raise HTTPException(status_code=422, detail=f"the {what} must be one of: "
                                f"{', '.join(sorted(types))}")
        try:
            body[field], seconds = await _talk_upload(data, name, kind)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=str(e))
        if seconds:
            body[f"{field}_seconds"] = seconds
    if body.get("speech_text"):
        body["speech_text"] = str(body["speech_text"]).strip()[:2000]
    return await _enqueue_media("video", Capability.VIDEO_GEN, body, priority=3)


def _b64_bytes(raw: str, what: str, limit_mb: int) -> bytes:
    if len(raw) > limit_mb * 1024 * 1024 * 4 // 3 + 64:
        raise HTTPException(status_code=413, detail=f"the {what} is larger than {limit_mb} MB")
    try:
        b64 = raw.split(",", 1)[1] if raw.startswith("data:") else raw
        return base64.b64decode(b64, validate=True)
    except (ValueError, binascii.Error):
        raise HTTPException(status_code=422, detail=f"the {what} is not valid base64")


async def _talk_upload(data: bytes, name: str, kind: str) -> tuple[str, float | None]:
    """
    Put a voice or a motion video into the video engine. With ffmpeg on the
    server (Story Studio uses it too) a motion video is first made 16 fps —
    the speed Wan Animate works at, so the moves keep their real speed — and
    cut to 48 s; the length of either is measured.
    """
    import tempfile

    from app.studio import media_tools as mt

    seconds: float | None = None
    if mt.have_ffmpeg():
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / f"in{Path(name).suffix.lower()}"
            src.write_bytes(data)
            try:
                if kind == "video":
                    out = Path(td) / "motion.mp4"
                    await mt.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", "48",
                                  "-vf", "fps=16", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                  "-preset", "veryfast", "-c:a", "aac", str(out)], timeout=600)
                    data, name, src = out.read_bytes(), "motion.mp4", out
                seconds = await mt.duration(src)
            except mt.MediaToolError as e:
                raise HTTPException(status_code=422, detail=f"could not read the {kind} file: {e}")
    return await engine.comfy.upload_media(data, name, kind), seconds


# ---------------------------------------------------------------------------
# video engine (hidden ComfyUI) — setup and on/off from the dashboard
# ---------------------------------------------------------------------------


def _video():
    if engine.video is None:
        raise HTTPException(status_code=503, detail="multimodal is disabled in config/settings.yaml")
    return engine.video


@app.get("/v1/video/status")
async def video_status(_: str = Depends(require_auth)):
    st = await _video().status()
    st["workflows"] = sorted(n for n in (engine.comfy.list_workflows() if engine.comfy else {})
                             if "video" in n.lower() or "wan" in n.lower())
    st["video_available"] = engine.media.available(Capability.VIDEO_GEN)
    st["models"] = _video_models(st["workflows"])
    # more than one GPU: one clip is made on one card, so the dashboard tells how many cards
    # can make clips right now (None with one GPU)
    up = await _video_cards_up()
    st["cards_total"] = engine.arbiter.cards if up is not None else None
    st["cards_up"] = up
    return st


# Video models Video Studio knows by name. A model is one family of workflows:
# its "-t2v" (from text) and "-i2v" (from a start photo) files.
#   addon:       installed from Video Studio (engine.video_addons[addon])
#   studio_best: installed by Story Studio's "Add Best quality"
#   long_render: what Story Studio uses for a 1-20 min film made with it
#   needs:       "voice" (S2V) or "motion" (Animate): a photo plus that, always
_KNOWN_VIDEO_MODELS = {
    "wan22-video-14b-best": {"label": "Wan 2.2 14B · Best", "studio_best": True, "long_render": "best",
                             "about": "Bigger Wan model: better motion and faces. Needs a start photo."},
    "ltx25-video": {"label": "LTX-2.5 · with sound", "addon": "ltx", "size_gb": 40,
                    "about": "Lightricks LTX-2.5 (22B): makes the video and its sound together. "
                             "Best on a 32 GB+ GPU."},
    "wan22-video-s2v-14b": {"label": "Wan 2.2 S2V 14B · talking photo", "addon": "s2v", "size_gb": 18,
                            "needs": "voice",
                            "about": "A photo + a voice become a talking video: lips, face and body "
                                     "move with the words. Upload a voice, or type Urdu words for the "
                                     "Urdu voice. The video is as long as the voice (up to ~48 s)."},
    "wan22-video-animate-14b": {"label": "Wan 2.2 Animate 14B · copy moves", "addon": "animate",
                                "size_gb": 21, "needs": "motion",
                                "about": "A photo of a character + a motion video (dancing, talking, "
                                         "walking…): the character makes the same moves and faces. "
                                         "As long as the motion video (up to ~45 s)."},
}


def _video_family(name: str) -> str:
    return re.sub(r"-(t2v|i2v)(?=-|$)", "", name)


def _video_models(workflows: list[str]) -> list[dict]:
    """
    Every video model a user can pick in Video Studio besides Auto (the
    bundled Wan 2.2 5B pair): one entry per family, with the workflow to use
    without a photo (t2v) and with one (i2v), and whether its model files are
    installed. Workflows a user adds to config/workflows show up too.
    """
    families: dict[str, dict] = {}
    for name in workflows:
        if name in VideoAdapter.AUTO_WORKFLOWS:
            continue
        fam = families.setdefault(_video_family(name), {"t2v": None, "i2v": None})
        fam["i2v" if "i2v" in name.lower() else "t2v"] = name
    out = []
    for fid, fam in sorted(families.items()):
        known = _KNOWN_VIDEO_MODELS.get(fid, {})
        if known.get("needs"):                   # always from a photo
            fam = {"t2v": None, "i2v": fam["i2v"] or fam["t2v"]}
        addon = known.get("addon")
        setup = engine.video_addons.get(addon) if addon else None
        if known.get("studio_best"):
            installed = bool(engine.studio is not None and engine.studio.best.installed)
        elif addon:
            installed = bool(setup is not None and setup.installed)
        else:
            installed = True                     # a workflow the user added by hand
        entry = {"id": fid, "label": known.get("label") or fid.replace("-", " ").replace("_", " "),
                 "about": known.get("about", ""), "t2v": fam["t2v"], "i2v": fam["i2v"],
                 "installed": installed, "long_render": known.get("long_render"),
                 "addon": addon, "size_gb": known.get("size_gb"), "needs": known.get("needs"),
                 "install_hint": None if installed or addon else
                 ("Add Best quality in Story Studio first" if known.get("studio_best") else None)}
        if setup is not None:
            entry["setup"] = {k: v for k, v in setup.state.items() if k != "log"}
            entry["log"] = setup.state.get("log", [])[-12:]
        out.append(entry)
    return out


@app.post("/v1/video/addons/{name}/setup")
async def video_addon_setup(name: str, _: str = Depends(require_auth)):
    setup = engine.video_addons.get(name)
    if setup is None:
        raise HTTPException(status_code=404, detail=f"no video model add-on named {name!r}")
    try:
        setup.start_setup()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": "running", "poll": "/v1/video/status"}


@app.post("/v1/video/addons/{name}/cancel")
async def video_addon_cancel(name: str, _: str = Depends(require_auth)):
    setup = engine.video_addons.get(name)
    if setup is None:
        raise HTTPException(status_code=404, detail=f"no video model add-on named {name!r}")
    return {"cancelled": await setup.cancel_setup()}


@app.post("/v1/video/setup")
async def video_setup(_: str = Depends(require_auth)):
    try:
        _video().start_setup()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": "running", "poll": "/v1/video/status"}


@app.post("/v1/video/setup/cancel")
async def video_setup_cancel(_: str = Depends(require_auth)):
    return {"cancelled": await _video().cancel_setup()}


@app.post("/v1/video/engine/{action}")
async def video_engine(action: str, _: str = Depends(require_auth)):
    try:
        return await _video().control(action)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail=f"the video engine did not {action} within 4 minutes")


# ---------------------------------------------------------------------------
# Character Studio + Story Studio
# ---------------------------------------------------------------------------


def _studio():
    if engine.studio is None:
        raise HTTPException(status_code=503, detail="Story Studio needs multimodal enabled in config/settings.yaml")
    return engine.studio


async def _studio_call(fn, *args, **kwargs):
    """Map the studio's plain exceptions to HTTP answers the dashboard can show."""
    try:
        res = fn(*args, **kwargs)
        if asyncio.iscoroutine(res):
            res = await res
        return res
    except KeyError:
        raise HTTPException(status_code=404, detail="not found")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/v1/studio/status")
async def studio_status(_: str = Depends(require_auth)):
    return await _studio().status()


@app.post("/v1/studio/setup")
async def studio_setup(_: str = Depends(require_auth)):
    st = _studio()
    if not (settings.base_dir / "data" / "video.ready").exists():
        raise HTTPException(status_code=409, detail="set up video first (Video Studio → Setup video)")
    await _studio_call(st.setup.start_setup)
    return await st.status()


@app.post("/v1/studio/setup/cancel")
async def studio_setup_cancel(_: str = Depends(require_auth)):
    return {"cancelled": await _studio().setup.cancel_setup()}


@app.post("/v1/studio/best/setup")
async def studio_best_setup(_: str = Depends(require_auth)):
    """Add "Best quality" (Wan 2.2 14B + 4-step LoRAs, ~31 GB) to Story Studio."""
    st = _studio()
    if not (settings.base_dir / "data" / "video.ready").exists():
        raise HTTPException(status_code=409, detail="set up video first (Video Studio → Setup video)")
    await _studio_call(st.best.start_setup)
    return await st.status()


@app.post("/v1/studio/best/setup/cancel")
async def studio_best_setup_cancel(_: str = Depends(require_auth)):
    return {"cancelled": await _studio().best.cancel_setup()}


@app.get("/v1/studio/characters")
async def studio_characters(_: str = Depends(require_auth)):
    return {"characters": _studio().character_list()}


@app.post("/v1/studio/characters")
async def studio_character_create(body: dict, _: str = Depends(require_auth)):
    b = body or {}
    return await _studio_call(_studio().create_character, str(b.get("name") or ""),
                              str(b.get("description") or ""), str(b.get("style") or "cartoon"))


@app.get("/v1/studio/characters/{cid}")
async def studio_character(cid: str, _: str = Depends(require_auth)):
    return await _studio_call(_studio().character, cid)


@app.post("/v1/studio/characters/{cid}/{action}")
async def studio_character_action(cid: str, action: str, body: dict | None = None,
                                  _: str = Depends(require_auth)):
    st, b = _studio(), body or {}
    acts = {
        "more": lambda: st.more_candidates(cid),
        "pick": lambda: st.pick(cid, str(b.get("file") or "")),
        "poses": lambda: st.build_dataset(cid),
        "toggle": lambda: st.toggle(cid, str(b.get("file") or ""), bool(b.get("use"))),
        "train": lambda: st.train(cid),
    }
    if action not in acts:
        raise HTTPException(status_code=404, detail="unknown action")
    await _studio_call(acts[action])
    return await _studio_call(st.character, cid)


@app.delete("/v1/studio/characters/{cid}")
async def studio_character_delete(cid: str, _: str = Depends(require_auth)):
    await _studio_call(_studio().delete_character, cid)
    return {"deleted": cid}


@app.get("/v1/studio/stories")
async def studio_stories(_: str = Depends(require_auth)):
    return {"stories": _studio().story_list()}


@app.post("/v1/studio/stories")
async def studio_story_create(body: dict, _: str = Depends(require_auth)):
    b = body or {}
    try:
        minutes = float(b.get("minutes") or 2)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="minutes must be a number")
    return await _studio_call(
        _studio().create_story, title=str(b.get("title") or ""), idea=str(b.get("idea") or ""),
        script=str(b.get("script") or ""), characters=[str(c) for c in b.get("characters") or []],
        minutes=minutes, style=str(b.get("style") or "cartoon"),
        shape=str(b.get("shape") or "landscape"), quality=str(b.get("quality") or "standard"),
        render=str(b.get("render") or "smart"), motion=str(b.get("motion") or "all"),
        auto_render=bool(b.get("auto_render")))


@app.get("/v1/studio/stories/{sid}")
async def studio_story(sid: str, _: str = Depends(require_auth)):
    return await _studio_call(_studio().story, sid)


@app.post("/v1/studio/stories/{sid}/{action}")
async def studio_story_action(sid: str, action: str, body: dict | None = None,
                              _: str = Depends(require_auth)):
    st, b = _studio(), body or {}
    try:
        n = int(b.get("n") or 0)
    except (TypeError, ValueError):
        n = 0
    acts = {
        "render": lambda: st.render_story(sid, str(b.get("stage") or "all")),
        "pause": lambda: st.pause_story(sid),
        "scene": lambda: st.update_scene(
            sid, n, narration=b.get("narration"), visual=b.get("visual"),
            moving=None if b.get("moving") is None else bool(b.get("moving"))),
        "redo": lambda: st.redo_scene(sid, n, new_picture=bool(b.get("new_picture", True))),
        "delete-scene": lambda: st.delete_scene(sid, n),
    }
    if action not in acts:
        raise HTTPException(status_code=404, detail="unknown action")
    await _studio_call(acts[action])
    return await _studio_call(st.story, sid)


@app.delete("/v1/studio/stories/{sid}")
async def studio_story_delete(sid: str, _: str = Depends(require_auth)):
    await _studio_call(_studio().delete_story, sid)
    return {"deleted": sid}


@app.get("/v1/studio/file")
async def studio_file(path: str, download: bool = False, _: str = Depends(require_auth)):
    try:
        target = _studio().file(path)
    except KeyError:
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target, filename=target.name if download else None,
                        content_disposition_type="attachment" if download else "inline")


@app.post("/v1/multimodal/transcribe")
async def multimodal_transcribe(body: dict, _: str = Depends(require_auth)):
    return await _enqueue_media("transcribe", Capability.STT, body, priority=5)


@app.post("/v1/multimodal/speak")
async def multimodal_speak(body: dict, _: str = Depends(require_auth)):
    return await _enqueue_media("speak", Capability.TTS, body, priority=6)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        workers=settings.server.workers,
        log_config=None,
    )
