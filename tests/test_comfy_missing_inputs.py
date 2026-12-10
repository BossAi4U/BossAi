"""
A custom node in ComfyUI grows new inputs when it is updated. Real case: the film failed with

    ComfyUI rejected the workflow (HTTP 400): ... "RIFE VFI" ... required_input_missing:
    torch_compile, batch_size, dtype

because video.sh installs the newest ComfyUI-Frame-Interpolation, whose RIFE VFI asks for three
inputs the workflow did not have. The client now reads the node's defaults from ComfyUI and sends
the workflow again - but only when "an input is missing" is the ONLY thing wrong.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.multimodal.comfyui_client import ComfyError, ComfyUIClient

RIFE_ERROR = {
    "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation",
              "details": "", "extra_info": {}},
    "node_errors": {"70": {"errors": [
        {"type": "required_input_missing", "message": "Required input is missing",
         "details": name, "extra_info": {"input_name": name}}
        for name in ("torch_compile", "batch_size", "dtype")],
        "dependent_outputs": ["58"], "class_type": "RIFE VFI"}},
}

# the node as ComfyUI describes it: classic combo list, and the newer {"options": [...]} form
RIFE_INFO = {"RIFE VFI": {"input": {"required": {
    "ckpt_name": [["rife47.pth", "rife49.pth"]],
    "frames": ["IMAGE"],
    "multiplier": ["INT", {"default": 2, "min": 1}],
    "torch_compile": ["BOOLEAN", {"default": False}],
    "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
    "dtype": [["float32", "float16", "bfloat16"]],
}}}}


def _workflow() -> dict:
    return {
        "58": {"class_type": "CreateVideo", "inputs": {"images": ["70", 0], "fps": 32}},
        "70": {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": "rife47.pth", "frames": ["9", 0], "multiplier": 2}},
    }


def _client(handler):
    sent: list[dict] = []

    def h(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent.append(json.loads(request.content)["prompt"])
        return handler(request, len(sent))

    c = ComfyUIClient("http://comfy.test", workflows_dir="x", output_dir="y")
    c._client = httpx.AsyncClient(base_url=c.base_url, transport=httpx.MockTransport(h))
    return c, sent


def _answers(first_error, info=RIFE_INFO, second_ok=True):
    def handler(request, n_posts):
        if request.method == "GET":
            cls = request.url.path.rsplit("/", 1)[-1].replace("%20", " ")
            return httpx.Response(200, json={cls: info[cls]} if cls in info else {})
        if n_posts == 1:
            return httpx.Response(400, json=first_error)
        return httpx.Response(200, json={"prompt_id": "abc"}) if second_ok else httpx.Response(400, json=first_error)
    return handler


@pytest.mark.asyncio
async def test_a_node_with_new_inputs_gets_their_defaults_and_the_film_goes_on():
    c, sent = _client(_answers(RIFE_ERROR))
    wf = _workflow()
    assert await c.queue(wf) == "abc"
    assert len(sent) == 2
    assert sent[0]["70"]["inputs"].keys() == {"ckpt_name", "frames", "multiplier"}
    got = sent[1]["70"]["inputs"]
    assert got["torch_compile"] is False and got["batch_size"] == 1 and got["dtype"] == "float32"
    # what the workflow already said is kept, and so is every other node
    assert got["ckpt_name"] == "rife47.pth" and got["frames"] == ["9", 0] and got["multiplier"] == 2
    assert sent[1]["58"] == _workflow()["58"]


@pytest.mark.asyncio
async def test_the_newer_combo_description_is_understood_too():
    info = {"RIFE VFI": {"input": {"required": {
        "torch_compile": ["BOOLEAN", {"default": False}],
        "batch_size": ["INT", {"default": 4}],
        "dtype": ["COMBO", {"options": ["float16", "float32"], "default": "float32"}],
    }}}}
    c, sent = _client(_answers(RIFE_ERROR, info))
    await c.queue(_workflow())
    got = sent[1]["70"]["inputs"]
    assert got["batch_size"] == 4 and got["dtype"] == "float32"


@pytest.mark.asyncio
async def test_without_a_default_the_first_choice_is_taken():
    info = {"RIFE VFI": {"input": {"required": {
        "torch_compile": ["BOOLEAN"], "batch_size": ["INT", {"min": 1}], "dtype": [["float16", "float32"]],
    }}}}
    c, sent = _client(_answers(RIFE_ERROR, info))
    await c.queue(_workflow())
    got = sent[1]["70"]["inputs"]
    assert got["torch_compile"] is False and got["batch_size"] == 1 and got["dtype"] == "float16"


@pytest.mark.asyncio
async def test_it_does_not_guess_when_something_else_is_wrong_too():
    error = json.loads(json.dumps(RIFE_ERROR))
    error["node_errors"]["70"]["errors"].append(
        {"type": "value_not_in_list", "message": "Value not in list", "details": "ckpt_name: 'x'",
         "extra_info": {"input_name": "ckpt_name"}})
    c, sent = _client(_answers(error))
    with pytest.raises(ComfyError, match="HTTP 400"):
        await c.queue(_workflow())
    assert len(sent) == 1, "the workflow must not be sent again"


@pytest.mark.asyncio
async def test_an_input_that_must_be_wired_cannot_be_invented():
    error = json.loads(json.dumps(RIFE_ERROR))
    error["node_errors"]["70"]["errors"] = [
        {"type": "required_input_missing", "message": "x", "details": "frames",
         "extra_info": {"input_name": "frames"}}]
    wf = _workflow()
    del wf["70"]["inputs"]["frames"]
    c, sent = _client(_answers(error))
    with pytest.raises(ComfyError, match="HTTP 400"):
        await c.queue(wf)
    assert len(sent) == 1 and "frames" not in wf["70"]["inputs"]


@pytest.mark.asyncio
async def test_it_tries_once_only():
    c, sent = _client(_answers(RIFE_ERROR, second_ok=False))
    with pytest.raises(ComfyError, match="required_input_missing"):
        await c.queue(_workflow())
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_a_workflow_that_is_accepted_costs_no_extra_request():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"prompt_id": "ok"})

    c = ComfyUIClient("http://comfy.test", workflows_dir="x", output_dir="y")
    c._client = httpx.AsyncClient(base_url=c.base_url, transport=httpx.MockTransport(handler))
    assert await c.queue(_workflow()) == "ok"
    assert calls == ["POST /prompt"]


@pytest.mark.asyncio
async def test_other_errors_still_say_what_comfyui_said():
    c, sent = _client(lambda request, n: httpx.Response(500, text="boom"))
    with pytest.raises(ComfyError, match="HTTP 500.*boom"):
        await c.queue(_workflow())
