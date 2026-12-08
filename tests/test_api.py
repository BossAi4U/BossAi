"""
End-to-end API tests: the real FastAPI app, with lifespan, against the mock
Ollama server.

This is the test that proves the whole thing is wired together — config,
arbiter, registry, router, orchestrator, synthesizer, cache, auth and HTTP.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.mock_ollama import mock_ollama  # noqa: E402

KEY = {"X-API-Key": "testkey"}


@pytest.fixture
def api(tmp_path):
    """A fresh app instance bound to a fresh mock Ollama."""
    with mock_ollama() as (url, state):
        env = {
            "BOSS_HOME": str(tmp_path),
            "BOSS_CONFIG_DIR": str(ROOT / "config"),
            "BOSS_OLLAMA_BASE_URL": url,
            "BOSS_API_KEYS": "testkey",
            "BOSS_GPU_ENABLED": "false",       # no GPU in this environment
            "BOSS_CACHE_ENABLED": "false",     # tested separately
            "BOSS_LOGGING_LEVEL": "WARNING",
            "BOSS_MONITORING_METRICS_ENABLED": "false",
            "BOSS_ROUTER_STAGE2_ENABLED": "false",
            "BOSS_GPU_MAX_CONCURRENT_INFERENCE": "4",
        }
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        for mod in [m for m in sys.modules if m.startswith("app")]:
            del sys.modules[mod]
        try:
            import app.main as main

            with TestClient(main.app) as client:
                yield client, state, main
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for mod in [m for m in sys.modules if m.startswith("app")]:
                del sys.modules[mod]


# ---------------------------------------------------------------------------
# health, auth
# ---------------------------------------------------------------------------


def test_health_is_open_and_reports_the_truth(api):
    client, state, _ = api
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["build_by"] == "Ali Raja"
    assert d["status"] in ("ok", "degraded")
    assert d["checks"]["ollama"]["reachable"] is True
    assert d["checks"]["ollama"]["model_count"] == len(state.models)
    assert d["checks"]["registry"]["models"] == len(state.models)
    # GPU is genuinely absent here, and the health check says so
    assert d["checks"]["gpu"]["available"] in (False, None)


def test_ready_endpoint(api):
    client, _, _ = api
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_auth_is_required_and_leaks_nothing(api):
    client, _, _ = api
    r = client.get("/v1/models")
    assert r.status_code == 401
    body = r.text.lower()
    assert "testkey" not in body          # never echo a key
    assert "invalid or missing api key" in body

    r2 = client.get("/v1/models", headers={"X-API-Key": "wrong-key"})
    assert r2.status_code == 401
    assert "wrong-key" not in r2.text

    r3 = client.get("/v1/models", headers=KEY)
    assert r3.status_code == 200


def test_bearer_token_also_works(api):
    client, _, _ = api
    r = client.get("/v1/models", headers={"Authorization": "Bearer testkey"})
    assert r.status_code == 200


def test_rate_limit_returns_429_with_retry_after(api):
    client, _, _ = api
    codes = [client.get("/v1/models", headers=KEY).status_code for _ in range(25)]
    assert 429 in codes, "the burst limit never triggered"
    blocked = next(
        c for c in [client.get("/v1/models", headers=KEY) for _ in range(3)]
        if c.status_code == 429
    )
    assert "Retry-After" in blocked.headers


# ---------------------------------------------------------------------------
# registry endpoints
# ---------------------------------------------------------------------------


def test_models_endpoint_shows_roles_and_vram(api):
    client, state, _ = api
    d = client.get("/v1/models", headers=KEY).json()
    assert len(d["data"]) == len(state.models)
    assert d["roles"]["reasoning"] == "deepseek-r1:8b"
    m14 = next(m for m in d["data"] if m["name"] == "qwen3:14b")
    assert m14["est_vram_mb"] > 9000
    assert m14["params_b"] == 14.8


def test_roles_report_suggests_pulls_without_doing_them(api):
    client, state, _ = api
    d = client.get("/v1/models/roles", headers=KEY).json()
    assert "assigned" in d and "unfilled" in d
    assert "Nothing is downloaded automatically" in d["note"]
    before = len(state.calls)
    client.get("/v1/models/roles", headers=KEY)
    assert len(state.calls) == before, "the roles report triggered model calls"


def test_capabilities_reports_every_gap_with_a_reason(api):
    """
    "false" on its own is not enough — the agent planner and the user both need
    to know WHY, or a missing ComfyUI is indistinguishable from a bug.
    """
    client, _, _ = api
    d = client.get("/v1/capabilities", headers=KEY).json()
    assert d["text"] is True
    assert d["collective"] is True
    assert d["vision"] is True            # a VL model is installed in the mock

    media = d["detail"]["multimodal"]
    # no ComfyUI in this environment, so these must be false WITH a reason
    for cap in ("image_generation", "video_generation"):
        assert d[cap] is False
        assert media[cap]["available"] is False
        assert media[cap]["reason"], f"{cap} is false with no reason given"
        assert "ComfyUI" in media[cap]["reason"]

    # no Docker daemon here, so code execution must be off with a reason
    assert d["code_execution"] is False
    sandbox = d["detail"]["agent"]["sandbox"]
    assert sandbox["available"] is False
    assert "DISABLED" in sandbox["reason"] or "not installed" in sandbox["reason"]


def test_agent_status_lists_per_tool_availability(api):
    client, _, _ = api
    d = client.get("/v1/agent/status", headers=KEY).json()
    tools = d["tools"]
    # the sandboxed tools must be off, and say why
    for name in ("code.run", "pkg.install", "test.run"):
        assert tools[name]["available"] is False
        assert tools[name]["reason"]
    # the harmless ones stay on
    for name in ("fs.write", "fs.list", "llm.ask", "artifact.package"):
        assert tools[name]["available"] is True
    assert d["available"] is True          # some tools work
    assert d["code_execution"] is False    # but not code execution
    assert d["budget"]["max_steps"] > 0


def test_agent_run_is_refused_cleanly_when_nothing_is_usable(api, monkeypatch):
    """A request to build something must never silently do nothing."""
    client, _, main = api
    monkeypatch.setattr(main.engine, "agent_status",
                        lambda: {"available": False, "code_execution": False,
                                 "reason": "test: no tools", "sandbox": {}})
    r = client.post("/v1/agent/run", headers=KEY,
                    json={"prompt": "build me a todo API with tests"})
    assert r.status_code == 503
    body = r.json()["detail"]
    assert body["available"] is False
    assert "Nothing was built" in body["note"]


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


def test_greeting_goes_down_the_fast_path_with_one_model(api):
    client, state, _ = api
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={"messages": [{"role": "user", "content": "hello"}], "stream": False},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["trace"]["path"] == "fast"
    assert d["trace"]["classification"]["request_class"] == "greeting"
    assert len(d["models_used"]) == 1
    assert len([c for c in state.calls if c["messages"]]) == 1, "a greeting used more than one model"


def test_collective_request_runs_several_models_and_synthesizes(api):
    client, state, _ = api
    state.default_answer = " ".join(["substantive"] * 40)
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={
            "messages": [{"role": "user", "content": "compare postgres and mysql for our workload"}],
            "stream": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["trace"]["path"] == "collective"
    assert d["trace"]["classification"]["request_class"] == "research"
    assert len(d["trace"]["specialists"]) >= 2
    assert d["trace"]["synthesis"] in ("ok", "fallback")
    assert d["usage"]["total_tokens"] > 0
    assert d["answer"].strip()


def test_degraded_request_is_honest_rather_than_invented(api):
    client, state, _ = api
    for m in state.models:
        state.behaviour[m["name"]] = "error"
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={
            "messages": [{"role": "user", "content": "compare postgres and mysql for our workload"}],
            "stream": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["degraded"] is True
    assert "could not get a usable answer" in d["answer"]
    assert "invent" in d["answer"]          # it says so explicitly
    assert d["trace"]["synthesis"] == "failed"


def test_streaming_emits_start_deltas_and_done(api):
    client, state, _ = api
    state.default_answer = "alpha beta gamma delta epsilon"
    with client.stream(
        "POST",
        "/v1/collective/chat",
        headers=KEY,
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        events = []
        for line in r.iter_lines():
            if line.startswith("data: "):
                body = line[6:]
                if body == "[DONE]":
                    events.append({"type": "[DONE]"})
                else:
                    events.append(json.loads(body))

    kinds = [e["type"] for e in events]
    assert kinds[0] == "start"
    assert "delta" in kinds
    assert "done" in kinds
    assert kinds[-1] == "[DONE]"
    text = "".join(e["text"] for e in events if e["type"] == "delta")
    assert "alpha" in text and "epsilon" in text
    assert len([e for e in events if e["type"] == "delta"]) >= 5, "not streamed token by token"


def test_oversized_prompt_is_rejected(api):
    client, _, _ = api
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={"messages": [{"role": "user", "content": "x" * 70000}], "stream": False},
    )
    assert r.status_code == 422
    assert "too large" in r.text


def test_empty_message_is_rejected(api):
    client, _, _ = api
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={"messages": [{"role": "user", "content": "   "}], "stream": False},
    )
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# OpenAI compatibility
# ---------------------------------------------------------------------------


def test_openai_endpoint_shape(api):
    client, state, _ = api
    state.default_answer = "hello from the mock"
    r = client.post(
        "/v1/chat/completions",
        headers=KEY,
        json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion"
    assert d["choices"][0]["message"]["role"] == "assistant"
    assert d["choices"][0]["finish_reason"] == "stop"
    assert "usage" in d and "prompt_tokens" in d["usage"]
    assert d["boss"]["models_used"] == ["qwen3:8b"]


def test_openai_endpoint_accepts_boss_mode_aliases(api):
    client, state, _ = api
    state.default_answer = " ".join(["x"] * 40)
    r = client.post(
        "/v1/chat/completions",
        headers=KEY,
        json={
            "model": "boss-collective",
            "messages": [{"role": "user", "content": "compare postgres and mysql for us"}],
        },
    )
    assert r.status_code == 200
    assert len(r.json()["boss"]["models_used"]) >= 2


def test_openai_endpoint_rejects_an_uninstalled_model(api):
    client, _, _ = api
    r = client.post(
        "/v1/chat/completions",
        headers=KEY,
        json={"model": "llama4:400b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 404
    assert "not installed" in r.text
    assert "downloaded automatically" in r.text


def test_openai_streaming_is_openai_shaped(api):
    client, state, _ = api
    state.default_answer = "one two three"
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=KEY,
        json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}],
              "stream": True},
    ) as r:
        chunks = [
            json.loads(line[6:])
            for line in r.iter_lines()
            if line.startswith("data: ") and line[6:] != "[DONE]"
        ]
    assert chunks
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "one" in text


# ---------------------------------------------------------------------------
# gpu, jobs, phase 4
# ---------------------------------------------------------------------------


def test_gpu_leases_endpoint_says_gpu_is_off(api):
    client, _, _ = api
    d = client.get("/v1/gpu/leases", headers=KEY).json()
    assert d["leases"] == []
    assert "error" in d or d["available"] is False


def test_unknown_job_is_404(api):
    client, _, _ = api
    assert client.get("/v1/jobs/nope", headers=KEY).status_code == 404
    assert client.post("/v1/jobs/nope/cancel", headers=KEY).status_code == 409


def test_unavailable_multimodal_endpoints_refuse_with_a_reason(api):
    """
    503 with the real reason — never a 200 with placeholder output, and never a
    bare failure the caller cannot act on.
    """
    client, _, _ = api
    for path, cap in (
        ("/v1/multimodal/video", "video_generation"),
        ("/v1/multimodal/image", "image_generation"),
    ):
        r = client.post(path, headers=KEY, json={"prompt": "a cat"})
        assert r.status_code == 503, f"{path} returned {r.status_code}"
        detail = r.json()["detail"]
        assert detail["capability"] == cap
        assert detail["available"] is False
        assert detail["reason"]
        assert "does not return placeholder output" in detail["note"]


def test_vision_endpoint_is_available_and_validates_input(api):
    """Vision runs on the existing Ollama, so it IS available in the mock."""
    client, _, _ = api
    d = client.get("/v1/multimodal/status", headers=KEY).json()
    assert d["capabilities"]["vision"]["available"] is True

    # available, but it still refuses a request with no image
    r = client.post("/v1/multimodal/vision", headers=KEY, json={"prompt": "what is this?"})
    assert r.status_code == 503
    assert "no image" in r.text.lower()


def test_multimodal_status_reports_missing_workflows(api):
    client, _, _ = api
    d = client.get("/v1/multimodal/status", headers=KEY).json()
    assert d["workflows"] == [], "no workflows should be shipped"
    assert "workflows" in (d["workflows_dir"] or "")


def test_video_request_in_chat_says_it_cannot_and_explains_why(api):
    """
    A video request on a server with no ComfyUI must not be answered with a
    description of a video as though one had been produced.
    """
    client, _, _ = api
    r = client.post(
        "/v1/collective/chat",
        headers=KEY,
        json={
            "messages": [{"role": "user", "content": "make a video about our new product"}],
            "stream": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["trace"]["path"] == "multimodal"
    assert d["degraded"] is True
    assert "cannot do it" in d["answer"]
    assert "ComfyUI" in d["answer"], "the answer does not say WHY"
    assert "Nothing was generated" in d["answer"]
    assert "not going to describe output that does not exist" in d["answer"]


def test_agent_mode_in_chat_refuses_cleanly_and_never_claims_to_have_built(api, monkeypatch):
    client, _, main = api
    monkeypatch.setattr(main.engine, "agent_status",
                        lambda: {"available": False, "code_execution": False,
                                 "reason": "test: sandbox unavailable", "sandbox": {}})
    r = client.post("/v1/collective/chat", headers=KEY, json={
        "messages": [{"role": "user", "content": "build me a FastAPI todo app with tests"}],
        "mode": "agent", "stream": False,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["degraded"] is True
    assert "Nothing was built" in d["answer"]
    assert "sandbox unavailable" in d["answer"]


def test_agent_mode_falls_through_for_a_question(api):
    """Agent mode on a question must not pay for a planning inference."""
    client, state, _ = api
    r = client.post("/v1/collective/chat", headers=KEY, json={
        "messages": [{"role": "user", "content": "what is a KV cache and why does it grow?"}],
        "mode": "agent", "stream": False, "include_trace": True,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["trace"]["path"] != "agent"
    assert any("agent mode skipped" in w for w in d["trace"]["warnings"])
    assert d["answer"].strip()


def test_collective_status_lists_mode_availability(api):
    client, _, _ = api
    d = client.get("/v1/collective/status", headers=KEY).json()
    assert d["build_by"] == "Ali Raja"
    assert d["modes_available"]["collective"] is True
    assert d["modes_available"]["agent"] is False


def test_metrics_json_has_real_host_numbers(api):
    client, _, _ = api
    d = client.get("/v1/metrics", headers=KEY).json()
    assert d["build_by"] == "Ali Raja"
    assert d["uptime_s"] >= 0
    assert "host" in d
    if "error" not in d["host"]:
        assert d["host"]["ram_total_mb"] > 0
    assert isinstance(d["models"], list) and d["models"]


def test_request_id_header_is_returned(api):
    client, _, _ = api
    r = client.get("/health", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    assert "x-elapsed-ms" in r.headers


def test_v6_projects_api_lists_and_downloads_only_agent_archives(api):
    client, _, main = api
    # The new endpoint remains protected by the normal dashboard/API auth.
    assert client.get('/v1/projects').status_code == 401

    from app.queue import Job, JobStatus
    job_id = 'v6project123'
    job = Job(job_id=job_id, kind='agent', payload={'prompt': 'test'}, status=JobStatus.DONE,
              result={'summary': 'Test project'})
    main.engine.queue.jobs[job_id] = job
    ws = main.engine.workspaces.create(job_id)
    ws.write('README.md', '# V6 test project\n')
    archive = ws.package()
    assert archive and archive.is_file()

    listing = client.get('/v1/projects', headers=KEY)
    assert listing.status_code == 200
    item = next(p for p in listing.json()['projects'] if p['job_id'] == job_id)
    assert item['zip_available'] is True
    assert any(f['path'] == 'README.md' for f in item['files'])

    download = client.get(f'/v1/projects/{job_id}/download', headers=KEY)
    assert download.status_code == 200
    assert download.headers['content-type'].startswith('application/zip')
    assert download.content[:2] == b'PK'

    assert client.get('/v1/projects/../../etc/passwd/download', headers=KEY).status_code in (400, 404)
