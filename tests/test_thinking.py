"""
Thinking models (qwen3 family and the like) must never hand the user an empty answer or their own
chain of thought.

  * a model Ollama reports as thinking-capable is sent think=false (setting ollama.think = "off");
    any other model is never sent the field (some Ollama versions answer HTTP 400 to it);
  * the model's thoughts are not part of the answer: not from message.thinking, not as an inline
    <think> block, not when the block arrives split over several stream chunks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import OllamaCfg  # noqa: E402
from app.ollama_client import OllamaClient, ThinkStripper  # noqa: E402


def _strip(chunks: list[str]) -> str:
    s = ThinkStripper()
    return "".join(s.feed(c) for c in chunks) + s.finish()


@pytest.mark.parametrize("chunks,want", [
    (["Hello ", "world"], "Hello world"),
    (["<think>plan plan</think>The answer."], "The answer."),
    (["<think>plan", " plan</thi", "nk>\n\nThe ", "answer."], "The answer."),
    (["<", "thi", "nk>x</think>ok"], "ok"),
    (["  <think>x</think>  ok"], "ok"),
    (["<html>", "<body>hi</body>", "</html>"], "<html><body>hi</body></html>"),
    (["Use the <think> tag like this: <think>x</think>"], "Use the <think> tag like this: <think>x</think>"),
    (["<think>cut off while still thinking"], ""),
    (["<th"], "<th"),
    ([""], ""),
    (["   "], "   "),
    (["<think></think>"], ""),
])
def test_chain_of_thought_never_reaches_the_answer(chunks, want):
    assert _strip(chunks) == want


def _client(handler, *, think="off", thinking_model=lambda m: True) -> tuple[OllamaClient, list[dict]]:
    seen: list[dict] = []

    def h(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    c = OllamaClient(OllamaCfg(think=think))
    c.thinking_model = thinking_model
    c._client = httpx.AsyncClient(base_url=c.base_url, transport=httpx.MockTransport(h))
    return c, seen


def _stream(*objs: dict) -> httpx.Response:
    body = "".join(json.dumps(o) + "\n" for o in objs)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "application/x-ndjson"})


DONE = {"model": "m", "done": True, "done_reason": "stop", "eval_count": 5, "prompt_eval_count": 3}


@pytest.mark.asyncio
async def test_a_thinking_model_is_asked_not_to_think_and_its_thoughts_are_dropped():
    c, seen = _client(lambda r: _stream(
        {"message": {"role": "assistant", "thinking": "let me think about it"}},
        {"message": {"role": "assistant", "thinking": " more thoughts"}},
        {"message": {"role": "assistant", "content": "Paris."}},
        DONE))
    res = await c.chat("qwen3:14b", [{"role": "user", "content": "capital of France?"}])
    assert seen[0]["think"] is False
    assert res.content == "Paris."
    assert res.completion_tokens == 5


@pytest.mark.asyncio
async def test_a_model_without_a_thinking_mode_is_never_sent_the_field():
    c, seen = _client(lambda r: _stream({"message": {"content": "hi"}}, DONE), thinking_model=lambda m: False)
    await c.chat("llama3.2", [{"role": "user", "content": "hi"}])
    assert "think" not in seen[0]


@pytest.mark.asyncio
async def test_the_setting_can_leave_thinking_to_the_model():
    c, seen = _client(lambda r: _stream({"message": {"content": "hi"}}, DONE), think="model")
    await c.chat("qwen3:14b", [{"role": "user", "content": "hi"}])
    assert "think" not in seen[0]


@pytest.mark.asyncio
async def test_no_registry_means_no_field_and_a_broken_lookup_never_breaks_chat():
    c, seen = _client(lambda r: _stream({"message": {"content": "hi"}}, DONE), thinking_model=None)
    await c.chat("m", [{"role": "user", "content": "hi"}])
    assert "think" not in seen[0]

    def boom(_m):
        raise RuntimeError("registry exploded")
    c, seen = _client(lambda r: _stream({"message": {"content": "hi"}}, DONE), thinking_model=boom)
    assert (await c.chat("m", [{"role": "user", "content": "hi"}])).content == "hi"
    assert "think" not in seen[0]


@pytest.mark.asyncio
async def test_an_inline_think_block_split_over_stream_chunks_is_not_streamed_to_the_user():
    c, _ = _client(lambda r: _stream(
        {"message": {"content": "<think>hm"}}, {"message": {"content": "mm</think>"}},
        {"message": {"content": "\n\nHel"}}, {"message": {"content": "lo!"}}, DONE),
        thinking_model=lambda m: False)
    shown = []
    async for chunk in c.chat_stream("deepseek-r1:14b", [{"role": "user", "content": "hi"}]):
        if chunk.delta:
            shown.append(chunk.delta)
    assert "".join(shown) == "Hello!"
    assert "think" not in "".join(shown)


@pytest.mark.asyncio
async def test_an_answer_that_ran_out_of_budget_while_thinking_is_empty_not_garbage():
    c, _ = _client(lambda r: _stream(
        {"message": {"content": "<think>still thinking about this"}},
        {"model": "m", "done": True, "done_reason": "length", "eval_count": 1400}),
        thinking_model=lambda m: False)
    res = await c.chat("deepseek-r1", [{"role": "user", "content": "hi"}])
    assert res.content == "" and res.truncated


def test_the_engine_only_skips_thinking_for_thinking_capable_general_models(tmp_path):
    from app.engine import Engine

    class Info:
        def __init__(self, caps): self.capabilities = caps

    class Reg:
        models = {"qwen3.6:27b": Info(["completion", "thinking"]), "llama3.2": Info(["completion"]),
                  "deepseek-r1:32b": Info(["completion", "thinking"]), "old": Info(None)}
        def get(self, n): return self.models.get(n)

    e = Engine.__new__(Engine)
    e.registry = Reg()
    assert e._can_skip_thinking("qwen3.6:27b") is True
    assert e._can_skip_thinking("llama3.2") is False
    assert e._can_skip_thinking("deepseek-r1:32b") is False        # exists to think out loud
    assert e._can_skip_thinking("old") is False
    assert e._can_skip_thinking("not-installed") is False


def test_the_setting_exists_in_the_config_and_defaults_to_off():
    assert OllamaCfg().think == "off"
    assert OllamaCfg(think="model").think == "model"
    with pytest.raises(Exception):
        OllamaCfg(think="sometimes")
