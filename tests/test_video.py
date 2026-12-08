"""
Video studio: the shipped Wan 2.2 workflows, parameter rules, workflow choice,
the hidden engine's VRAM not counting as foreign, and the setup endpoints.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.multimodal.comfyui_client import ComfyUIClient  # noqa: E402
from app.multimodal.media import WAN_NEGATIVE, VideoAdapter  # noqa: E402
from app.gpu_probe import GpuReading  # noqa: E402
from app.video_setup import VideoSetup  # noqa: E402

WF_DIR = ROOT / "config" / "workflows"


def _adapter(tmp_path, workflows_dir=WF_DIR):
    comfy = ComfyUIClient("http://127.0.0.1:1", workflows_dir=workflows_dir, output_dir=tmp_path)
    return VideoAdapter(comfy, arbiter=None, output_dir=tmp_path)


def test_shipped_workflows_are_valid_api_format():
    for name in ("wan22-video-t2v.json", "wan22-video-i2v.json"):
        wf = json.loads((WF_DIR / name).read_text("utf-8"))
        assert all("class_type" in n and "inputs" in n for n in wf.values()), name
        types = {n["class_type"] for n in wf.values()}
        assert {"UNETLoader", "CLIPLoader", "VAELoader", "KSampler", "SaveVideo",
                "Wan22ImageToVideoLatent"} <= types
        # every link points at a node that exists
        for n in wf.values():
            for v in n["inputs"].values():
                if isinstance(v, list):
                    assert v[0] in wf, f"{name}: link to missing node {v[0]}"
    i2v = json.loads((WF_DIR / "wan22-video-i2v.json").read_text("utf-8"))
    assert any(n["class_type"] == "LoadImage" for n in i2v.values())


def test_every_placeholder_is_filled(tmp_path):
    a = _adapter(tmp_path)
    params = a.build_params({"prompt": "a cat", "image": "boss-x.png"})
    for name in ("wan22-video-t2v", "wan22-video-i2v"):
        _, missing = ComfyUIClient.fill(a.comfy.load_workflow(name), params)
        assert missing == [], (name, missing)


def test_build_params_follow_wan_rules(tmp_path):
    a = _adapter(tmp_path)
    p = a.build_params({"prompt": "x", "width": 1000, "height": 700, "frames": 100, "steps": 999})
    assert p["WIDTH"] % 32 == 0 and p["HEIGHT"] % 32 == 0
    assert (p["FRAMES"] - 1) % 4 == 0
    assert p["STEPS"] <= 60
    assert p["NEGATIVE"] == WAN_NEGATIVE
    d = a.build_params({"prompt": "x"})
    assert (d["WIDTH"], d["HEIGHT"], d["FPS"]) == (1280, 704, 24)


def test_photo_picks_image_to_video_and_text_never_does(tmp_path):
    a = _adapter(tmp_path)
    assert a.pick_workflow({"prompt": "x", "image": "boss-1.png"}) == "wan22-video-i2v"
    assert a.pick_workflow({"prompt": "x"}) == "wan22-video-t2v"


def test_own_video_engine_is_not_foreign_vram(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "comfyui.pid").write_text("4242")
    monkeypatch.setenv("BOSS_HOME", str(tmp_path))
    r = GpuReading(available=True, processes=[
        {"pid": 4242, "name": "python3", "used_mb": 15000},
        {"pid": 7, "name": "ollama", "used_mb": 9000},
        {"pid": 8, "name": "someone-else", "used_mb": 3000},
    ])
    assert r.foreign_vram_mb() == 3000


def test_setup_reports_unsupported_without_the_script(tmp_path):
    vs = VideoSetup(tmp_path, "http://127.0.0.1:1")
    st = asyncio.run(vs.status())
    assert st["installed"] is False and st["running"] is False
    assert st["supported"] is False and st["unsupported_reason"]
    with pytest.raises(RuntimeError):
        vs.start_setup()


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
def test_setup_streams_progress_and_finishes(tmp_path):
    (tmp_path / "video.sh").write_text(
        'echo "@@ 40 downloading Wan 2.2"\necho "a log line"\n'
        'mkdir -p data && touch data/video.ready\necho "@@ 100 video is ready"\n')
    changed = []

    async def on_change():
        changed.append(1)

    async def go():
        vs = VideoSetup(tmp_path, "http://127.0.0.1:1", on_change=on_change)
        vs.start_setup()
        await vs._task
        return vs

    vs = asyncio.run(go())
    assert vs.state["status"] == "done" and vs.state["progress"] == 100
    assert "a log line" in vs.state["log"]
    assert vs.installed and changed


# --- API -------------------------------------------------------------------

from tests.test_api import KEY, api  # noqa: E402,F401  (fixture reuse)


def test_video_status_endpoint(api):
    client, _, _ = api
    d = client.get("/v1/video/status", headers=KEY).json()
    assert d["installed"] is False
    assert "setup" in d and "video_available" in d


def test_video_setup_refuses_cleanly_when_it_cannot_run(api):
    client, _, _ = api
    # BOSS_HOME is a temp folder without video.sh (and Windows has no bash)
    r = client.post("/v1/video/setup", headers=KEY)
    assert r.status_code == 409
    assert client.post("/v1/video/engine/explode", headers=KEY).status_code in (409, 422)


def test_video_with_photo_needs_the_engine(api):
    client, _, _ = api
    r = client.post("/v1/multimodal/video", headers=KEY,
                    json={"prompt": "x", "image_b64": "data:image/png;base64,iVBORw0KGgo="})
    assert r.status_code == 503


# --- Running now: see and stop background work, core services protected ----


def test_running_now_lists_everything_and_core_services_have_no_stop(api):
    client, state, _ = api
    state.loaded.append("parked-model")
    d = client.get("/v1/background", headers=KEY).json()
    for k in ("working", "models_in_vram", "core", "other_gpu_programs", "gpu", "leases"):
        assert k in d
    assert d["working"] == []
    names = [c["name"] for c in d["core"]]
    assert any("server" in n for n in names) and any("Ollama" in n for n in names)
    assert any("tunnel" in n for n in names) and any("Watchdog" in n for n in names)
    # the services BOSS AI needs can never be stopped from the dashboard
    assert all(not c.get("stop") for c in d["core"])
    assert next(c for c in d["core"] if "Ollama" in c["name"])["state"] == "on"
    m = next(m for m in d["models_in_vram"] if m["name"] == "parked-model")
    assert m["in_use"] is False and m["stop"]["url"] == "/v1/background/unload"
    assert m["stop"]["body"] == {"model": "parked-model"}
    # the sidebar count only needs the work list
    assert set(client.get("/v1/background?light=1", headers=KEY).json()) == {"working"}


def test_unloading_a_parked_chat_model_frees_it_and_only_what_is_loaded(api):
    client, state, _ = api
    state.loaded.append("parked-model")
    r = client.post("/v1/background/unload", headers=KEY, json={"model": "parked-model"})
    assert r.status_code == 200 and "parked-model" not in state.loaded
    again = client.post("/v1/background/unload", headers=KEY, json={"model": "parked-model"})
    assert again.status_code == 404
    assert client.post("/v1/background/unload", headers=KEY, json={}).status_code == 404


def test_a_model_that_is_answering_cannot_be_unloaded(api, monkeypatch):
    client, state, main = api
    state.loaded.append("busy-model")
    monkeypatch.setattr(main.engine.arbiter, "snapshot",
                        lambda: {"available": False, "leases": [{"model": "busy-model", "lease_type": "SHARED"}]})
    d = client.get("/v1/background", headers=KEY).json()
    m = next(m for m in d["models_in_vram"] if m["name"] == "busy-model")
    assert m["in_use"] is True and m["stop"] is None
    r = client.post("/v1/background/unload", headers=KEY, json={"model": "busy-model"})
    assert r.status_code == 409 and "busy-model" in state.loaded


def test_running_now_needs_the_key(api):
    client, _, _ = api
    assert client.get("/v1/background").status_code == 401
    assert client.post("/v1/background/unload", json={"model": "x"}).status_code == 401
