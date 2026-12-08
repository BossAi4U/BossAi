"""
Ollama client + model registry tests, over real HTTP against the mock server.

Covers: discovery, streaming, token counts, OOM classification, missing-model
classification, timeouts, VRAM estimation, role assignment (including the
different-family constraint), fallback chains, and the model allow-list.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import GpuCfg, OllamaCfg, load_models_cfg  # noqa: E402
from app.model_registry import ModelRegistry, parse_params_b  # noqa: E402
from app.ollama_client import (  # noqa: E402
    OllamaClient,
    OllamaModelMissingError,
    OllamaOOMError,
    OllamaUnavailableError,
)
from app.resource_manager import GpuArbiter  # noqa: E402
from tests.mock_ollama import MockState, mock_ollama  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def ocfg(**kw) -> OllamaCfg:
    base = dict(
        connect_timeout_s=2.0,
        read_timeout_s=10.0,
        total_timeout_s=15.0,
        max_retries=1,
        retry_backoff_s=0.05,
    )
    base.update(kw)
    return OllamaCfg(**base)


# ---------------------------------------------------------------------------
# pure functions
# ---------------------------------------------------------------------------


def test_parse_params_b():
    assert parse_params_b("14.8B") == 14.8
    assert parse_params_b("7b") == 7.0
    assert parse_params_b("8x7B") == 56.0
    assert parse_params_b("137M") == 0.137
    assert parse_params_b(None) is None
    # inferred from file size when Ollama reports nothing
    inferred = parse_params_b(None, size_bytes=5_200_000_000)
    assert inferred is not None and 8.0 <= inferred <= 9.5
    assert parse_params_b("gibberish") is None


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_version_tags_show_ps():
    with mock_ollama() as (url, st):
        async with OllamaClient(ocfg(), base_url=url) as c:
            assert await c.version() == st.version
            models = await c.list_models()
            assert len(models) == len(st.models)
            show = await c.show_model("qwen3:14b")
            assert show["details"]["parameter_size"] == "14.8B"
            assert await c.loaded_models() == []


@pytest.mark.asyncio
async def test_discover_base_url_rebinds_to_a_live_candidate():
    """
    Configured address is dead, but a candidate is alive: the client must find
    it and rebind.

    The candidate list is passed in explicitly. Without that, this test's
    result would depend on whether something happens to be listening on the
    real default port 11434 — which it IS on the production server, so the
    test would pass here and fail there. A test that depends on the host's
    state is worse than no test.
    """
    with mock_ollama() as (url, _):
        c = OllamaClient(ocfg(), base_url="http://127.0.0.1:1")
        try:
            found = await c.discover_base_url(candidates=[url])
            assert found == url
            assert c.base_url == url, "the client did not rebind to the discovered URL"
            # and it works through the new binding
            assert len(await c.list_models()) > 0
        finally:
            await c.aclose()


@pytest.mark.asyncio
async def test_discover_base_url_raises_when_nothing_answers():
    """No live candidate anywhere: say so, never pretend."""
    c = OllamaClient(ocfg(), base_url="http://127.0.0.1:1")
    try:
        with pytest.raises(OllamaUnavailableError) as ei:
            await c.discover_base_url(candidates=["http://127.0.0.1:2"])
        msg = str(ei.value)
        assert "not reachable" in msg
        assert "127.0.0.1:1" in msg and "127.0.0.1:2" in msg  # lists what it tried
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_unreachable_server_is_explicit():
    c = OllamaClient(ocfg(max_retries=0), base_url="http://127.0.0.1:1")
    try:
        with pytest.raises(OllamaUnavailableError) as ei:
            await c.list_models()
        assert "not reachable" in str(ei.value) or "cannot connect" in str(ei.value)
    finally:
        await c.aclose()


@pytest.mark.asyncio
async def test_chat_non_streaming_counts_tokens():
    with mock_ollama() as (url, st):
        st.answer_for["qwen3:8b"] = "alpha beta gamma delta"
        async with OllamaClient(ocfg(), base_url=url) as c:
            res = await c.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
            assert res.content == "alpha beta gamma delta"
            assert res.prompt_tokens == 12
            assert res.completion_tokens == 4   # from Ollama, not estimated
            assert res.done_reason == "stop"
            assert res.truncated is False
            assert res.total_ms >= 0


@pytest.mark.asyncio
async def test_chat_streaming_yields_deltas_then_final():
    with mock_ollama() as (url, st):
        st.answer_for["qwen3:8b"] = "one two three"
        async with OllamaClient(ocfg(), base_url=url) as c:
            deltas, final = [], None
            async for chunk in c.chat_stream("qwen3:8b", [{"role": "user", "content": "hi"}]):
                if chunk.done:
                    final = chunk.final
                elif chunk.delta:
                    deltas.append(chunk.delta)
            assert len(deltas) >= 3, f"expected several deltas, got {deltas}"
            assert "".join(deltas) == "one two three"
            assert final is not None and final.ttft_ms is not None


@pytest.mark.asyncio
async def test_oom_is_its_own_exception_and_not_retried():
    with mock_ollama() as (url, st):
        st.behaviour["qwen3:14b"] = "oom"
        async with OllamaClient(ocfg(max_retries=3), base_url=url) as c:
            with pytest.raises(OllamaOOMError):
                await c.chat("qwen3:14b", [{"role": "user", "content": "hi"}])
            # exactly one attempt: retrying an OOM just reproduces it
            assert len([x for x in st.calls if x["model"] == "qwen3:14b"]) == 1


@pytest.mark.asyncio
async def test_missing_model_is_its_own_exception():
    with mock_ollama() as (url, _):
        async with OllamaClient(ocfg(max_retries=2), base_url=url) as c:
            with pytest.raises(OllamaModelMissingError):
                await c.chat("not-installed:70b", [{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_total_timeout_is_enforced():
    with mock_ollama() as (url, st):
        st.behaviour["qwen3:8b"] = "slow"
        st.slow_delay_s = 5.0
        async with OllamaClient(ocfg(read_timeout_s=8.0, total_timeout_s=9.0), base_url=url) as c:
            with pytest.raises(Exception) as ei:
                await c.chat(
                    "qwen3:8b", [{"role": "user", "content": "hi"}], timeout_s=0.7
                )
            assert "timeout" in str(ei.value).lower()


@pytest.mark.asyncio
async def test_empty_answer_is_returned_not_invented():
    with mock_ollama() as (url, st):
        st.behaviour["qwen3:8b"] = "empty"
        async with OllamaClient(ocfg(), base_url=url) as c:
            res = await c.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
            assert res.content == ""   # the orchestrator decides what to do


@pytest.mark.asyncio
async def test_embeddings_both_endpoints():
    with mock_ollama() as (url, _):
        async with OllamaClient(ocfg(), base_url=url) as c:
            vecs = await c.embed("nomic-embed-text:latest", ["hello", "world"])
            assert len(vecs) == 2 and len(vecs[0]) == 16


@pytest.mark.asyncio
async def test_health_never_raises():
    c = OllamaClient(ocfg(max_retries=0), base_url="http://127.0.0.1:1")
    try:
        h = await c.health()
        assert h["reachable"] is False and "error" in h
    finally:
        await c.aclose()


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


async def _registry(url: str, tmp_path: Path, cfg_overrides: dict | None = None):
    models_cfg = load_models_cfg(CONFIG_DIR)
    if cfg_overrides:
        for k, v in cfg_overrides.items():
            if isinstance(v, dict) and isinstance(models_cfg.get(k), dict):
                models_cfg[k].update(v)
            else:
                models_cfg[k] = v
    client = OllamaClient(ocfg(), base_url=url)
    arbiter = GpuArbiter(GpuCfg(enabled=False))
    await arbiter.start()
    reg = ModelRegistry(client, models_cfg, data_dir=tmp_path, arbiter=arbiter)
    await reg.discover()
    return reg, client, arbiter


@pytest.mark.asyncio
async def test_discovery_populates_everything(tmp_path):
    with mock_ollama() as (url, st):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            assert reg.discovery_error is None
            assert len(reg.models) == len(st.models)
            m = reg.get("qwen3:14b")
            assert m is not None
            assert m.params_b == 14.8
            assert m.quantization == "Q4_K_M"
            assert m.context_length == 40960
            assert m.est_vram_mb > 0
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_vram_estimate_is_plausible(tmp_path):
    """
    A 14.8B Q4 model is ~8.7 GB of weights. With an 8k KV cache and runtime
    overhead the estimate should land in the 10-13 GB range. If this test fails
    the KV-cache constant in models.yaml is wrong again.
    """
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            est = reg.get("qwen3:14b").est_vram_mb
            assert 9_500 < est < 14_000, f"14B Q4 estimate implausible: {est} MB"

            est8 = reg.get("qwen3:8b").est_vram_mb
            assert 5_500 < est8 < 9_000, f"8B Q4 estimate implausible: {est8} MB"

            # an embedding model must not be charged for a KV cache
            emb = reg.get("nomic-embed-text:latest").est_vram_mb
            assert emb < 800, f"embedding model estimate too high: {emb} MB"
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_role_assignment(tmp_path):
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            r = reg.roles
            assert r["reasoning"] == "deepseek-r1:8b"
            assert r["coding"] in ("qwen2.5-coder:7b", "codestral:22b")
            assert r["vision"] == "qwen2.5vl:7b"
            assert r["embedding"] == "nomic-embed-text:latest"
            # classifier must be the smallest chat model, for the hot path
            assert r["classifier"] == "qwen3:1.7b"
            # synthesizer must not be a reasoning model (they think out loud)
            assert r["synthesizer"] != "deepseek-r1:8b"
            # general prefers the 6-16B band
            assert r["general"] in ("qwen3:8b", "qwen3:14b", "dolphin3:8b")
            # long_context goes to the biggest real window
            assert reg.get(r["long_context"]).context_length == 131072
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_code_review_picks_a_different_family(tmp_path):
    """Section 4.3 / D9: a model does not catch its own blind spots."""
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            coding = reg.get(reg.roles["coding"])
            review = reg.get(reg.roles["code_review"])
            assert review.name != coding.name
            assert review.family != coding.family, (
                f"code_review ({review.name}/{review.family}) shares a family with "
                f"coding ({coding.name}/{coding.family})"
            )
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_embedding_model_never_fills_a_text_role(tmp_path):
    """
    Regression guard. An embedding-only model cannot chat at all, so if it ever
    got assigned to `general` every request would fail. Capability must win over
    whatever the name looks like.
    """
    state = MockState()
    state.models = [m for m in state.models if "embed" in m["name"]]
    with mock_ollama(state) as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            for role in ("general", "reasoning", "coding", "synthesizer", "classifier", "vision"):
                assert reg.roles[role] is None, (
                    f"role '{role}' was filled with {reg.roles[role]}, but the only "
                    "installed model is embedding-only"
                )
            assert reg.roles["embedding"] == "nomic-embed-text:latest"
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_vision_assigned_by_capability_not_name(tmp_path):
    """A vision model with an unhelpful name must still be found via /api/show."""
    state = MockState()
    state.models = [
        {
            "name": "my-custom-model:latest",   # name gives nothing away
            "size": 6_000_000_000,
            "details": {"family": "mystery", "parameter_size": "7.0B", "quantization_level": "Q4_K_M"},
        }
    ]
    import tests.mock_ollama as mo

    mo._CAPS["my-custom-model:latest"] = ["completion", "vision"]
    try:
        with mock_ollama(state) as (url, _):
            reg, client, arb = await _registry(url, tmp_path)
            try:
                assert reg.roles["vision"] == "my-custom-model:latest"
            finally:
                await client.aclose()
                await arb.stop()
    finally:
        mo._CAPS.pop("my-custom-model:latest", None)


@pytest.mark.asyncio
async def test_manual_override_wins_and_bad_override_falls_back(tmp_path):
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(
            url, tmp_path, {"roles": {"general": "dolphin3:8b"}}
        )
        try:
            assert reg.roles["general"] == "dolphin3:8b"
        finally:
            await client.aclose()
            await arb.stop()

    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(
            url, tmp_path, {"roles": {"general": "llama4:400b"}}  # not installed
        )
        try:
            # must not crash, must not pretend, must fall back to something real
            assert reg.roles["general"] is not None
            assert reg.roles["general"] != "llama4:400b"
            assert reg.exists(reg.roles["general"])
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_unfilled_role_reports_pull_suggestion_without_downloading(tmp_path):
    state = MockState()
    # only a tiny general model installed — no vision, no embeddings
    state.models = [m for m in state.models if m["name"] == "qwen3:8b"]
    with mock_ollama(state) as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            rep = reg.roles_report()
            assert "vision" in rep["unfilled"]
            assert any("ollama pull" in s for s in rep["pull_suggestions"]["vision"])
            # and nothing was fetched
            assert all(c["model"] == "qwen3:8b" for c in _.calls) or not _.calls
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_fallback_chain_resolves(tmp_path):
    state = MockState()
    state.models = [m for m in state.models if m["name"] in ("qwen3:8b",)]
    with mock_ollama(state) as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            name, taken = reg.resolve_role("coding")
            assert name == "qwen3:8b"
            assert taken, "a fallback was used but not reported in the trace"
            # vision has no text fallback — it must resolve to nothing useful
            vname, _t = reg.resolve_role("vision")
            assert vname == "qwen3:8b"  # last-resort 'any' path
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_model_allowlist_blocks_unknown_names(tmp_path):
    """User-supplied model names must never reach Ollama unchecked."""
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            assert reg.exists("qwen3:8b") is True
            assert reg.exists("qwen3:8b; rm -rf /") is False
            assert reg.exists("../../etc/passwd") is False
            assert reg.exists("llama4:400b") is False
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_measured_vram_overrides_estimate_and_persists(tmp_path):
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            reg._measured["qwen3:14b"] = 11_500
            reg._save_measurements()
            await reg.discover()
            m = reg.get("qwen3:14b")
            assert m.measured_vram_mb == 11_500
            assert m.vram_mb == 11_500  # measured wins
        finally:
            await client.aclose()
            await arb.stop()

    # a fresh registry on the same data dir must remember it
    with mock_ollama() as (url, _):
        reg2, client2, arb2 = await _registry(url, tmp_path)
        try:
            assert reg2.get("qwen3:14b").measured_vram_mb == 11_500
        finally:
            await client2.aclose()
            await arb2.stop()


@pytest.mark.asyncio
async def test_measure_refuses_without_readable_gpu(tmp_path):
    """It must return None and say why, never invent a number."""
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(url, tmp_path)
        try:
            assert await reg.measure_model("qwen3:8b") is None
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_keep_alive_shorter_for_sequential_only(tmp_path):
    with mock_ollama() as (url, _):
        reg, client, arb = await _registry(
            url, tmp_path, {"overrides": {"codestral:22b": {"sequential_only": True}}}
        )
        try:
            assert reg.keep_alive_for("qwen3:8b", "5m", "30s") == "5m"
            assert reg.keep_alive_for("codestral:22b", "5m", "30s") == "30s"
        finally:
            await client.aclose()
            await arb.stop()


@pytest.mark.asyncio
async def test_discovery_failure_is_reported_not_swallowed(tmp_path):
    client = OllamaClient(ocfg(max_retries=0), base_url="http://127.0.0.1:1")
    arb = GpuArbiter(GpuCfg(enabled=False))
    await arb.start()
    try:
        reg = ModelRegistry(client, load_models_cfg(CONFIG_DIR), data_dir=tmp_path, arbiter=arb)
        await reg.discover()
        assert reg.discovery_error is not None
        assert reg.models == {}
    finally:
        await client.aclose()
        await arb.stop()
