"""
Character Studio + Story Studio: workflows, planning, ffmpeg commands, the
trainer, and the whole story pipeline run end-to-end against a fake GPU.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.multimodal.comfyui_client import ComfyUIClient  # noqa: E402
from app.studio import media_tools as mt  # noqa: E402
from app.studio import planning as pl  # noqa: E402
from app.studio import studio as studio_mod  # noqa: E402
from app.studio import workflows as wfs  # noqa: E402
from app.studio.studio import Studio, kohya_dataset, train_cmd  # noqa: E402


# --- workflows -------------------------------------------------------------

def test_sdxl_plain_workflow_is_linked():
    wf = wfs.sdxl_image("a cat", batch=4)
    assert wfs.links_ok(wf)
    assert wf["6"]["inputs"]["model"] == ["1", 0]
    assert wf["5"]["inputs"]["batch_size"] == 4


def test_sdxl_with_loras_and_reference_chains_the_model():
    wf = wfs.sdxl_image("x", loras=[("a.safetensors", 0.8), ("b.safetensors", 0.8)], ref_image="boss-1.png")
    assert wfs.links_ok(wf)
    assert wf["21"]["inputs"]["model"] == ["20", 0]          # second LoRA after the first
    assert wf["13"]["inputs"]["model"] == ["21", 0]          # IP-Adapter after the LoRAs
    assert wf["6"]["inputs"]["model"] == ["13", 0]           # sampler uses the end of the chain
    assert wf["3"]["inputs"]["clip"] == ["21", 1]
    ipa = wf["13"]["inputs"]
    assert {"ipadapter", "image", "weight", "weight_type", "combine_embeds", "start_at",
            "end_at", "embeds_scaling"} <= set(ipa)


# --- planning ----------------------------------------------------------------

def test_json_array_survives_think_fences_and_chatter():
    text = '<think>hmm [not this]</think>Sure!\n```json\n[{"n": 1, "narration": "علی [خوش] ہے", "visual": "Ali smiles"}]\n```'
    got = pl.extract_json_array(text)
    assert got[0]["narration"] == "علی [خوش] ہے"
    with pytest.raises(ValueError):
        pl.extract_json_array("no list here")


def test_beats_script_and_counts():
    assert pl.parse_beats("Here:\n1. Ali wakes up\n2) He runs\nScene 3: The end\n") == \
        ["Ali wakes up", "He runs", "The end"]
    assert pl.split_script("پہلا منظر\n\nدوسرا منظر") == ["پہلا منظر", "دوسرا منظر"]
    assert pl.split_script("ایک\nدو\nتین") == ["ایک", "دو", "تین"]
    assert pl.scene_count(10) == 75 and pl.scene_count(0.1) == 3
    assert pl.clip_count(3) == 1 and pl.clip_count(7) == 2 and pl.clip_count(60) == 3


def test_image_prompt_puts_the_trigger_next_to_the_name():
    chars = [{"name": "Ali", "trigger": "bc123456"}, {"name": "Sara", "trigger": "bc999999"}]
    present = pl.characters_in("Ali and Sara fly a kite", chars)
    assert [c["name"] for c in present] == ["Ali", "Sara"]
    p = pl.image_prompt("Ali and Sara fly a kite", present, "2D cartoon")
    assert "bc123456 Ali" in p and "bc999999 Sara" in p


# --- ffmpeg commands -----------------------------------------------------------

def test_scene_command_joins_clips_and_holds_for_the_voice(tmp_path):
    cmd = mt.scene_cmd([tmp_path / "a.mp4", tmp_path / "b.mp4"], tmp_path / "v.wav", 9.5,
                       tmp_path / "out.mp4", 1280, 704)
    assert cmd.count("-i") == 3
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=2" in fc and "tpad=stop_mode=clone" in fc and "[2:a]" in fc
    assert cmd[cmd.index("-t") + 1] == "9.500"
    silent = mt.scene_cmd([tmp_path / "a.mp4"], None, 4, tmp_path / "o.mp4", 704, 1280)
    assert "anullsrc=channel_layout=stereo:sample_rate=44100" in silent


def test_srt_and_final_command(tmp_path):
    srt = mt.make_srt([(0.1, 4.8, "پہلا جملہ"), (5.0, 9.0, ""), (9.1, 3725.25, "آخری")])
    assert "1\n00:00:00,100 --> 00:00:04,800\nپہلا جملہ" in srt
    assert "2\n00:00:09,100 --> 01:02:05,250\nآخری" in srt        # empty lines are skipped
    cmd = mt.final_cmd(tmp_path / "l.txt", tmp_path / "s.srt", tmp_path / "f.mp4")
    assert "mov_text" in cmd and "language=urd" in cmd
    assert "file '" in mt.concat_list([tmp_path / "it's.mp4"]) and "'\\''" in mt.concat_list([tmp_path / "it's.mp4"])


# --- trainer -------------------------------------------------------------------

def test_train_command_and_dataset_layout(tmp_path):
    cmd = train_cmd(Path("/s/py"), Path("/k"), Path("/m/sdxl.safetensors"), Path("/d/img"), Path("/d/out"), "boss_x")
    for flag in ("--network_train_unet_only", "--cache_text_encoder_outputs", "--network_module",
                 "--no_half_vae", "--max_train_steps"):
        assert flag in cmd
    assert cmd[1].replace("\\", "/").endswith("k/sdxl_train_network.py")

    (tmp_path / "dataset").mkdir()
    for i in range(3):
        (tmp_path / "dataset" / f"p{i}.png").write_bytes(b"png")
    rec = {"trigger": "bcabc123", "description": "a boy", "style": "cartoon", "dataset": [
        {"file": "dataset/p0.png", "pose": "standing", "use": True},
        {"file": "dataset/p1.png", "pose": "running", "use": False},
        {"file": "dataset/p2.png", "pose": "sitting", "use": True}]}
    img = kohya_dataset(tmp_path, rec)
    sub = img / "10_bcabc123"
    assert sorted(p.name for p in sub.iterdir()) == ["000.png", "000.txt", "001.png", "001.txt"]
    assert (sub / "001.txt").read_text("utf-8").startswith("bcabc123, a boy, sitting")


# --- the whole pipeline against a fake GPU -----------------------------------

class FakeArbiter:
    @contextlib.asynccontextmanager
    async def lease(self, **kw):
        yield None


class FakeComfy(ComfyUIClient):
    def __init__(self, out: Path):
        super().__init__("http://127.0.0.1:1", workflows_dir=ROOT / "config" / "workflows", output_dir=out)
        self.queued = []

    async def upload_image(self, data, filename):
        return "boss-up.png"

    async def free(self):
        pass

    async def has_node(self, class_type):
        return True


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def chat(self, model, messages, **kw):
        self.calls += 1
        user = messages[-1]["content"]
        if "numbered lines" in user:
            text = "\n".join(f"{i}. Ali does thing {i}" for i in range(1, 6))
        else:
            nums = [int(x) for x in __import__("re").findall(r"^(\d+)\. ", user, flags=8)]
            # even scenes are "talking" scenes: a still picture is enough
            text = json.dumps([{"n": n, "narration": f"منظر {n}", "visual": f"Ali in place {n}",
                                "moving": n % 2 == 1} for n in nums], ensure_ascii=False)
        return SimpleNamespace(content=text)


def make_studio(tmp_path, installed=True):
    (tmp_path / "data").mkdir(exist_ok=True)
    if installed:
        (tmp_path / "data" / "studio.ready").touch()
        (tmp_path / "data" / "video.ready").touch()
    eng = SimpleNamespace(
        arbiter=FakeArbiter(), comfy=FakeComfy(tmp_path / "media"), client=FakeLLM(),
        registry=SimpleNamespace(resolve_role=lambda r: ("qwen3:14b", []), get=lambda m: None),
    )

    async def free():
        pass
    eng._free_vram_for_video = free
    st = Studio(eng, tmp_path, tmp_path / "media", "http://127.0.0.1:1")

    async def up():
        return True
    st.setup.engine_up = up
    return st


def test_not_set_up_is_refused(tmp_path):
    st = make_studio(tmp_path, installed=False)
    with pytest.raises(RuntimeError):
        asyncio.run(st.create_character("Ali", "a boy", "cartoon"))
    with pytest.raises(ValueError):
        asyncio.run(st.create_story(title="x"))


@pytest.fixture
def gpu(tmp_path, monkeypatch):
    """A Studio with a trained character 'Ali' and a fake GPU / ffmpeg that log what they did."""
    st = make_studio(tmp_path)
    cid = "abcdef1234"
    st.chars.save({"id": cid, "name": "Ali", "description": "a boy", "style": "cartoon",
                   "trigger": "bcabcdef", "status": "ready", "master": "master.png",
                   "lora": "boss_abcdef1234.safetensors", "candidates": [], "dataset": [],
                   "created_at": 1})
    (st.chars.dir(cid) / "master.png").write_bytes(b"png")
    (tmp_path / "studio" / "venv" / "bin").mkdir(parents=True)
    st.spy.write_text("")
    up = st.comfy_dir / "models" / "upscale_models"
    up.mkdir(parents=True)
    (up / wfs.UPSCALE_MODEL).write_bytes(b"x")
    monkeypatch.setattr(mt, "have_ffmpeg", lambda: True)
    log = SimpleNamespace(rendered=[], ran=[])

    async def fake_render(wf, dest, *, label, timeout=1800):
        dest.mkdir(parents=True, exist_ok=True)
        log.rendered.append((label, wf))
        f = dest / (f"{label}_{len(log.rendered)}." + ("mp4" if label == "clip" else "png"))
        f.write_bytes(b"x")
        return [f]

    async def fake_voices(sid):
        s = st.stories.get(sid)
        for x in s["scenes"]:
            x.update(audio=f"audio/scene_{x['n']:03d}.wav", seconds=7.0)   # 7 s -> 2 clips
        st.stories.save(s)

    async def fake_run(cmd, timeout=1800):
        log.ran.append(cmd)
        Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[-1]).write_bytes(b"x")
        return ""

    async def fake_duration(p):
        return 5.04

    monkeypatch.setattr(st, "_render", fake_render)
    monkeypatch.setattr(st, "_voices", fake_voices)
    monkeypatch.setattr(studio_mod.mt, "run", fake_run)
    monkeypatch.setattr(studio_mod.mt, "duration", fake_duration)
    return st, cid, log


def _make(st, cid, stage="all", **kw):
    async def go():
        s = await st.create_story(title="Ali ki patang", idea="Ali flies a kite",
                                  characters=[cid], minutes=0.5, **kw)
        await st.tasks[f"s:{s['id']}"]
        planned = st.story(s["id"])
        assert planned["status"] == "planned" and len(planned["scenes"]) == 4      # 0.5 min -> 4 scenes
        assert planned["scenes"][0]["narration"] == "منظر 1"
        await st.render_story(s["id"], stage)
        await st.tasks[f"s:{s['id']}"]
        return st.story(s["id"])
    return asyncio.run(go())


def test_fast_hd_story_batches_the_gpu_work_and_keeps_faces(gpu):
    st, cid, log = gpu
    done = _make(st, cid)
    assert done["status"] == "done", done.get("error")
    assert done["render"] == "smart" and done["motion"] == "all"
    assert all(x["status"] == "done" and len(x["clips"]) == 2 for x in done["scenes"])
    labels = [label for label, _ in log.rendered]
    # all pictures first, then clip 1 of every scene, refreshes, clip 2 of every scene
    assert labels == ["keyframe"] * 4 + ["clip"] * 4 + ["refresh"] * 4 + ["clip"] * 4
    key = log.rendered[0][1]
    assert key["20"]["inputs"]["lora_name"] == "boss_abcdef1234.safetensors"
    assert "bcabcdef Ali" in key["3"]["inputs"]["text"]
    # clip 2 starts from clip 1's last frame, pulled back to Ali's trained look
    assert any("-sseof" in c for c in log.ran)
    refresh = log.rendered[8][1]
    assert refresh["20"]["inputs"]["lora_name"] == "boss_abcdef1234.safetensors"
    assert refresh["6"]["inputs"]["denoise"] == pytest.approx(0.3)
    assert wfs.links_ok(refresh)
    # Fast HD: small, half the frames, then RIFE + 2x upscaler before the video is saved
    clip = log.rendered[4][1]
    latent = next(n for n in clip.values() if n["class_type"] == "Wan22ImageToVideoLatent")["inputs"]
    assert (latent["width"], latent["height"], latent["length"]) == (832, 480, 61)
    assert clip["70"]["class_type"] == "RIFE VFI" and clip["72"]["inputs"]["image"] == ["70", 0]
    create = next(n for n in clip.values() if n["class_type"] == "CreateVideo")
    assert create["inputs"]["images"] == ["72", 0] and wfs.links_ok(clip)
    # scenes are 1080p, clips cross-fade
    scene = [c for c in log.ran if "xfade" in " ".join(c)]
    assert len(scene) == 4 and "crop=1920:1080" in " ".join(scene[0])
    assert (st.stories.dir(done["id"]) / "subtitles_ur.srt").exists()
    assert list((st.media_dir / "stories").glob("*.mp4"))
    # the real times were measured, so estimates now use this GPU's speed
    assert st._speed("standard", "smart")["measured"] and not st._speed("high", "smart")["measured"]
    assert st.story(done["id"])["estimate"]["clips_left"] == 0


def _planned_story(st, cid):
    async def go():
        s = await st.create_story(title="Ali ki patang", idea="Ali flies a kite",
                                  characters=[cid], minutes=0.5)
        await st.tasks[f"s:{s['id']}"]
        return s["id"]
    return asyncio.run(go())


def test_a_restart_continues_the_story_by_itself(gpu):
    st, cid, log = gpu
    sid = _planned_story(st, cid)
    rec = st.stories.get(sid)
    rec.update(status="rendering", render_stage="all")     # the server died mid-render
    st.stories.save(rec)

    st._recover()                                           # what a fresh engine does at start-up
    paused = st.stories.get(sid)
    assert paused["status"] == "paused" and paused["auto_resume"] is True
    assert "continues by itself" in paused["message"]
    assert st._resume == [sid]

    async def go():
        await st._auto_resume(poll_s=0)
        await st.tasks[f"s:{sid}"]
    asyncio.run(go())
    done = st.stories.get(sid)
    assert done["status"] == "done", done.get("error")
    assert done["auto_resume"] is False and st._resume == []
    assert list((st.media_dir / "stories").glob("*.mp4"))


def test_a_story_the_user_paused_is_not_started_by_a_restart(gpu):
    st, cid, log = gpu
    sid = _planned_story(st, cid)
    rec = st.stories.get(sid)
    rec.update(status="paused", message="paused")          # the user pressed Pause
    st.stories.save(rec)
    st._recover()
    assert st._resume == [] and st.stories.get(sid)["status"] == "paused"

    # and one the user already continued by hand is not started twice
    rec.update(status="rendering", render_stage="all")
    st.stories.save(rec)
    st._recover()
    rec = st.stories.get(sid)
    rec.update(auto_resume=False, status="paused")
    st.stories.save(rec)
    asyncio.run(st._auto_resume(poll_s=0))
    assert f"s:{sid}" not in st.tasks and log.rendered == []


def test_auto_resume_gives_up_cleanly_when_the_video_engine_stays_off(gpu):
    st, cid, log = gpu
    sid = _planned_story(st, cid)
    rec = st.stories.get(sid)
    rec.update(status="assembling", render_stage="all")
    st.stories.save(rec)
    st._recover()

    async def down():
        return False
    st.setup.engine_up = down
    asyncio.run(st._auto_resume(wait_s=0, poll_s=0))
    s = st.stories.get(sid)
    assert s["status"] == "paused" and s["auto_resume"] is False
    assert "press Continue" in s["message"] and "video engine is not running" in s["message"]
    assert st._resume == [] and log.rendered == []


def test_pictures_first_stops_for_a_check_then_continues(gpu):
    st, cid, log = gpu
    s = _make(st, cid, stage="pictures")
    assert s["status"] == "pictures" and all(x["keyframe"] for x in s["scenes"])
    assert [label for label, _ in log.rendered] == ["keyframe"] * 4          # no video yet
    # one picture looks wrong: only that one is drawn again
    st.redo_scene(s["id"], 2, new_picture=True)
    log.rendered.clear()

    async def go():
        await st.render_story(s["id"], "all")
        await st.tasks[f"s:{s['id']}"]
    asyncio.run(go())
    assert [label for label, _ in log.rendered][0] == "keyframe"
    assert [label for label, _ in log.rendered].count("keyframe") == 1
    assert st.story(s["id"])["status"] == "done"


def test_mix_animates_only_the_moving_scenes(gpu):
    st, cid, log = gpu
    done = _make(st, cid, motion="mix")
    assert done["status"] == "done", done.get("error")
    moving = {x["n"]: x["moving"] for x in done["scenes"]}
    assert moving == {1: True, 2: False, 3: True, 4: False}
    assert [len(x["clips"]) for x in done["scenes"]] == [2, 0, 2, 0]
    stills = [c for c in log.ran if "zoompan" in " ".join(c)]
    assert len(stills) == 2
    assert done["estimate"]["still_scenes"] == 2
    # turning animation on for a still scene keeps its picture, makes clips next time
    s = st.update_scene(done["id"], 2, moving=True)
    x2 = next(x for x in s["scenes"] if x["n"] == 2)
    assert x2["keyframe"] and x2["status"] == "new" and s["status"] == "paused"


def test_full_mode_keeps_wan_native_size(gpu):
    st, cid, log = gpu
    done = _make(st, cid, render="full")
    clip = next(wf for label, wf in log.rendered if label == "clip")
    latent = next(n for n in clip.values() if n["class_type"] == "Wan22ImageToVideoLatent")["inputs"]
    assert (latent["width"], latent["height"], latent["length"]) == (1280, 704, 121)
    assert "70" not in clip and done["status"] == "done"


def test_best_quality_needs_its_download(gpu):
    st, cid, log = gpu

    async def go():
        s = await st.create_story(title="t", idea="Ali flies a kite", characters=[cid],
                                  minutes=0.5, render="best")
        await st.tasks[f"s:{s['id']}"]
        with pytest.raises(RuntimeError, match="Best quality is not installed"):
            await st.render_story(s["id"])
    asyncio.run(go())
    assert st.status.__self__.best_status()["installed"] is False


def test_best_quality_uses_wan_14b_with_lightning_and_rife(gpu, tmp_path):
    st, cid, log = gpu
    (tmp_path / "data" / "studio_best.ready").touch()
    done = _make(st, cid, render="best", quality="standard")
    assert done["status"] == "done", done.get("error")
    clip = next(wf for label, wf in log.rendered if label == "clip")
    assert wfs.links_ok(clip)
    i2v = clip["12"]["inputs"]
    assert clip["12"]["class_type"] == "WanImageToVideo"
    assert (i2v["width"], i2v["height"], i2v["length"]) == (1280, 720, 81)
    assert clip["3"]["inputs"]["lora_name"] == wfs.WAN14_LORA_HIGH
    assert clip["4"]["inputs"]["lora_name"] == wfs.WAN14_LORA_LOW
    hi, lo = clip["13"]["inputs"], clip["14"]["inputs"]
    assert hi["steps"] == lo["steps"] == 6 and hi["end_at_step"] == lo["start_at_step"] == 3
    assert hi["cfg"] == lo["cfg"] == 1.0 and lo["latent_image"] == ["13", 0]
    # RIFE doubles 16 fps to 32 fps so the clip keeps its 5 s; no extra upscaler at 720p
    assert clip["70"]["class_type"] == "RIFE VFI" and "72" not in clip
    assert clip["16"]["inputs"] == {"fps": 32, "images": ["70", 0]}
    assert any("crop=1920:1080" in " ".join(c) for c in log.ran)


def test_estimate_for_a_ten_minute_story(tmp_path):
    st = make_studio(tmp_path)
    scenes = [Studio._scene(i + 1, "x", "y") for i in range(pl.scene_count(10))]
    full = {"quality": "standard", "render": "full", "scenes": scenes}
    e = st._estimate(full)
    assert e["clips_total"] == 150 and not e["measured"]
    assert e["minutes_total"] == round((150 * 240 + 75 * (20 + 5)) / 60)   # ~10.5 hours, first guess
    smart = st._estimate({**full, "render": "smart"})
    assert smart["minutes_total"] < e["minutes_total"] / 2                  # Fast HD
    mix = st._estimate({**full, "render": "smart", "motion": "mix",
                        "scenes": [{**x, "moving": x["n"] % 2 == 0} for x in scenes]})
    assert mix["clips_total"] == 74 and mix["still_scenes"] == 38
    st._record_speed("clip_full_standard", 120.0)                          # this GPU is faster
    e2 = st._estimate(full)
    assert e2["measured"] and e2["minutes_total"] < e["minutes_total"]
    scenes[0].update(status="done")
    scenes[1].update(clips=["a.mp4"])                                       # half made
    e3 = st._estimate(full)
    assert e3["clips_left"] == 150 - 2 - 1


def test_media_commands_for_fast_hd(tmp_path):
    cmd = mt.scene_cmd([tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "c.mp4"], None, 14,
                       tmp_path / "o.mp4", 1920, 1080, durations=[5.04, 5.04, 5.04])
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fade:duration=0.3:offset=4.740[x1]" in fc
    assert "[x1][v2]xfade=transition=fade:duration=0.3:offset=9.480[vc]" in fc
    st = mt.still_cmd(tmp_path / "k.png", tmp_path / "v.wav", 6.5, tmp_path / "s.mp4", 1920, 1080)
    vf = st[st.index("-filter_complex") + 1]
    assert "d=156:" in vf and "s=1920x1080" in vf and "scale=3840:2160" in vf


def test_image_generation_turns_on_with_the_sdxl_model(tmp_path):
    from app.multimodal.media import ImageAdapter, VideoAdapter

    class Comfy(ComfyUIClient):
        ckpts: list | None = []

        async def reachable(self):
            return True, None

        async def choices(self, class_type, input_name):
            return self.ckpts

    comfy = Comfy("http://127.0.0.1:1", workflows_dir=ROOT / "config" / "workflows", output_dir=tmp_path)
    img = ImageAdapter(comfy, None, output_dir=tmp_path)
    st = asyncio.run(img.probe())                       # bundled workflow, model not downloaded
    assert not st.available and "Story Studio" in st.reason and "ComfyUI" not in st.reason
    comfy.ckpts = ["sd_xl_base_1.0.safetensors"]
    st = asyncio.run(img.probe())
    assert st.available and st.detail["workflows"] == ["sdxl-image"]
    wf, missing = comfy.fill(comfy.load_workflow("sdxl-image"), img.build_params({"prompt": "a cat"}))
    assert not missing and wfs.links_ok(wf)
    # the video side never picks up the picture workflow
    assert not VideoAdapter(comfy, None, output_dir=tmp_path)._matches("sdxl-image")


def test_fast_hd_workflow_pieces():
    wf = wfs.sdxl_refresh("frame.png", "Ali", width=1344, height=768, denoise=0.3,
                          loras=[("a.safetensors", 0.85)], ref_image="ref.png")
    assert wfs.links_ok(wf) and "5" not in wf
    assert wf["6"]["inputs"]["latent_image"] == ["32", 0]
    assert wf["31"]["inputs"]["width"] == 1344


def test_editing_a_scene_invalidates_only_what_changed(tmp_path):
    st = make_studio(tmp_path)
    sid = "0123456789"
    scene = Studio._scene(1, "پرانا", "old picture")
    scene.update(status="done", audio="a.wav", seconds=4, keyframe="k.png", clips=["c.mp4"], video="v.mp4")
    st.stories.save({"id": sid, "title": "t", "scenes": [scene], "status": "done", "characters": [],
                     "created_at": 1})
    s = st.update_scene(sid, 1, visual="new picture")
    x = s["scenes"][0]
    assert x["audio"] == "a.wav" and x["keyframe"] is None and x["status"] == "new"
    s = st.update_scene(sid, 1, narration="نیا")
    assert s["scenes"][0]["audio"] is None


def test_restart_pauses_a_running_story_and_files_stay_inside(tmp_path):
    st = make_studio(tmp_path)
    st.stories.save({"id": "0123456789", "title": "t", "scenes": [], "status": "rendering",
                     "characters": [], "created_at": 1})
    st2 = make_studio(tmp_path)
    assert st2.stories.get("0123456789")["status"] == "paused"
    with pytest.raises(KeyError):
        st2.file("../../data/studio.ready")
    with pytest.raises(KeyError):
        st2.chars.dir("../etc")


# --- API -------------------------------------------------------------------

from tests.test_api import KEY, api  # noqa: E402,F401  (fixture reuse)


def test_studio_endpoints_refuse_cleanly_before_setup(api):
    client, _, _ = api
    d = client.get("/v1/studio/status", headers=KEY).json()
    assert d["installed"] is False and "styles" in d
    r = client.post("/v1/studio/characters", headers=KEY,
                    json={"name": "Ali", "description": "a boy", "style": "cartoon"})
    assert r.status_code == 409
    assert client.post("/v1/studio/setup", headers=KEY).status_code == 409
    assert client.post("/v1/studio/best/setup", headers=KEY).status_code == 409
    assert d["best"]["installed"] is False
    assert client.get("/v1/studio/file", params={"path": "../../.env"}, headers=KEY).status_code == 404
    assert client.get("/v1/studio/stories/zzz", headers=KEY).status_code == 404
