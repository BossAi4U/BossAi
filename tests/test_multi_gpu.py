"""
More than one GPU — verified without a GPU.

What it must do (the owner's choice for a 2 x RTX 3090 server):
* every card makes its own video, so two videos (or two Story Studio scenes)
  render at the same time; a third waits for a card;
* chat never waits for a video: it runs on a free card, and while EVERY card is
  making a video it answers on the CPU (slower) instead;
* a server with one GPU behaves exactly as before.

What these tests CANNOT prove: real NVML readings of two cards, two ComfyUI
engines sharing one machine's RAM, or how fast Ollama answers on the CPU.
Those need the server.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import GpuCfg, OllamaCfg  # noqa: E402
from app.engine import _port_plus  # noqa: E402
from app.gpu_probe import GpuReading, _managed_pids  # noqa: E402
from app.multimodal.comfyui_client import ComfyUIClient  # noqa: E402
from app.multimodal.media import VideoAdapter  # noqa: E402
from app.ollama_client import OllamaClient  # noqa: E402
from app.resource_manager import GpuArbiter, GpuBusyError, lease_on_cpu  # noqa: E402
from app.schemas import LeaseType  # noqa: E402
from tests.mock_ollama import mock_ollama  # noqa: E402

EX, SH = LeaseType.EXCLUSIVE, LeaseType.SHARED
CHAT_ON = {"pid": 4242, "name": "ollama", "used_mb": 9000}


class FakeCards:
    """Stand-in for GpuProbe on a server with several cards."""

    def __init__(self, n: int = 2, total_mb: int = 24576, used_mb: int = 600) -> None:
        self.n = n
        self.total = total_mb
        self.used = {k: used_mb for k in range(n)}
        self.procs: dict[int, list] = {k: [] for k in range(n)}
        self.processes_supported = True

    def init(self) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    @property
    def available(self) -> bool:
        return True

    @property
    def init_error(self):
        return None

    def register_own_pid(self, pid: int) -> None:
        pass

    def device_count(self) -> int:
        return self.n

    def read_device(self, k: int, *, with_processes: bool = True) -> GpuReading:
        return GpuReading(available=True, index=k, name="FAKE RTX 3090",
                          vram_total_mb=self.total, vram_used_mb=self.used[k],
                          vram_free_mb=self.total - self.used[k],
                          processes_supported=self.processes_supported,
                          processes=list(self.procs[k]))

    def read(self, *, with_processes: bool = True) -> GpuReading:
        return self.read_device(0, with_processes=with_processes)


def cfg(**kw) -> GpuCfg:
    base = dict(enabled=True, reserve_mb=2048, max_concurrent_inference=2, lease_ttl_s=600.0,
                admission_timeout_s=2.0, poll_interval_s=0.02, oom_cooldown_s=1.0,
                oom_cooldown_concurrency=1, foreign_process_block_mb=2048,
                sequential_only_threshold_mb=20480)
    base.update(kw)
    return GpuCfg(**base)


async def _arbiter(probe, **kw) -> GpuArbiter:
    a = GpuArbiter(cfg(**kw), probe)  # type: ignore[arg-type]
    await a.start()
    return a


@pytest.fixture(autouse=True)
def _no_card_cap(monkeypatch):
    monkeypatch.delenv("BOSS_VIDEO_CARDS", raising=False)


# --- the arbiter ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_videos_render_side_by_side_and_a_third_waits_for_a_card():
    a = await _arbiter(FakeCards(2))
    try:
        assert a.multi and a.cards == 2
        v1 = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v1")
        v2 = await asyncio.wait_for(a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v2"), 1)
        assert {v1.device, v2.device} == {0, 1}, "both cards must be working at once"

        v3 = asyncio.create_task(a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v3",
                                           timeout_s=5))
        await asyncio.sleep(0.15)
        assert not v3.done(), "a third video must wait: both cards are busy"
        await a.release(v1)
        got = await asyncio.wait_for(v3, 2)
        assert got.device == v1.device, "it takes the card that came free"
        await a.release(v2)
        await a.release(got)
        assert a.busy_cards() == set()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_chat_uses_a_free_card_and_the_cpu_only_while_every_card_makes_a_video():
    a = await _arbiter(FakeCards(2))
    try:
        v1 = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v1")
        async with a.lease(vram_mb=9000, model="qwen3:14b") as c:
            assert not c.cpu and lease_on_cpu() is False
            assert not a.chat_on_cpu_now(), "one card is free: chat stays on the GPU"

        v2 = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v2")
        t0 = time.monotonic()
        async with a.lease(vram_mb=9000, model="qwen3:14b", timeout_s=0.5) as c:
            assert time.monotonic() - t0 < 0.4, "chat must not wait for a video"
            assert c.cpu and c.vram_mb == 0
            assert lease_on_cpu() is True and a.chat_on_cpu_now()
            assert a.leases_info()[-1].on_cpu
        assert lease_on_cpu() is None
        assert a.chat_on_cpu_now(), "outside a lease the cards decide: both still busy"

        await a.release(v2)
        assert not a.chat_on_cpu_now(), "a card came free: chat goes back to the GPU"
        await a.release(v1)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_video_goes_to_the_card_without_a_chat_model():
    p = FakeCards(2)
    p.procs[0] = [CHAT_ON]
    p.used[0] = 9600
    a = await _arbiter(p)
    try:
        v = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v")
        assert v.device == 1, "card 0 holds the chat model: the video must use card 1"
        await a.release(v)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_running_chat_answers_finish_first_but_new_chat_cannot_starve_the_video():
    p = FakeCards(2)
    p.procs[0] = [CHAT_ON]
    p.procs[1] = [CHAT_ON]
    a = await _arbiter(p)
    try:
        chat1 = await a.acquire(vram_mb=1000, lease_type=SH, model="m")
        video = asyncio.create_task(a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v",
                                              timeout_s=5))
        await asyncio.sleep(0.15)
        assert not video.done(), "an answer may be running on that card: it finishes first"
        assert a.busy_cards() == {0}, "the card is promised to the video meanwhile"

        chat2 = await asyncio.wait_for(a.acquire(vram_mb=1000, lease_type=SH, model="m"), 1)
        assert not chat2.cpu, "card 1 is still free"
        await a.release(chat1)
        v = await asyncio.wait_for(video, 2)   # chat2 is still answering: it does not block
        assert v.device == 0
        await a.release(chat2)
        await a.release(v)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_devices_limits_the_cards_and_a_timeout_gives_the_promise_back():
    p = FakeCards(2)
    a = await _arbiter(p)
    try:
        v = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v", devices=[1])
        assert v.device == 1
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:w", devices=[1],
                            timeout_s=0.2)
        assert "every GPU is making a video" in str(ei.value)
        assert a.busy_cards() == {1}

        # promised a card, then timed out waiting for a chat answer on it
        p.procs[0] = [CHAT_ON]
        chat = await a.acquire(vram_mb=1000, lease_type=SH, model="m")
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:x", timeout_s=0.2)
        assert a._reserved == {}, "a timed-out job must give its promised card back"
        assert a.busy_cards() == {1}
        await a.release(chat)
        await a.release(v)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_measuring_a_chat_model_holds_every_card():
    a = await _arbiter(FakeCards(2))
    try:
        v = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v")
        whole = asyncio.create_task(a.acquire(vram_mb=9000, lease_type=EX, model="m",
                                              whole=True, timeout_s=5))
        await asyncio.sleep(0.15)
        assert not whole.done(), "a measurement needs every card free"
        await a.release(v)
        w = await asyncio.wait_for(whole, 2)
        assert w.devices == (0, 1)
        assert a.all_cards_busy()
        await a.release(w)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_snapshot_shows_each_card_and_adds_them_up():
    p = FakeCards(2)
    p.used[1] = 20000
    a = await _arbiter(p)
    try:
        v = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:wan")
        snap = a.snapshot()
        cards = snap["cards"]
        assert [c["index"] for c in cards] == [0, 1]
        assert cards[v.device]["state"] == "video" and cards[v.device]["job"] == "comfyui:wan"
        assert cards[1 - v.device]["state"] == "free"
        assert snap["name"] == "2 × FAKE RTX 3090"
        assert snap["vram_total_mb"] == 2 * 24576
        assert snap["vram_used_mb"] == 600 + 20000
        assert snap["chat_on_cpu"] is False
        assert snap["leases"][0]["gpus"] == [v.device]
        assert a.used_mb(1) == 20000 and a.used_mb() == 20600
        await a.release(v)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_one_gpu_behaves_exactly_as_before():
    a = await _arbiter(FakeCards(1))
    try:
        assert not a.multi and a.cards == 1
        v = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v")
        assert v.devices == () and v.device is None
        with pytest.raises(GpuBusyError):      # chat waits for the video, as it always did
            await a.acquire(vram_mb=9000, lease_type=SH, model="m", timeout_s=0.2)
        assert not a.chat_on_cpu_now()
        await a.release(v)
        async with a.lease(vram_mb=9000, model="m") as c:
            assert not c.cpu and lease_on_cpu() is False
        assert "cards" not in a.snapshot()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_boss_video_cards_1_turns_side_by_side_off(monkeypatch):
    monkeypatch.setenv("BOSS_VIDEO_CARDS", "1")
    a = await _arbiter(FakeCards(2))
    try:
        assert a.cards == 1 and not a.multi
    finally:
        await a.stop()


# --- the Ollama client -----------------------------------------------------------


def _ocfg() -> OllamaCfg:
    return OllamaCfg(connect_timeout_s=2.0, read_timeout_s=10.0, total_timeout_s=15.0,
                     max_retries=1, retry_backoff_s=0.05)


@pytest.mark.asyncio
async def test_ollama_is_asked_for_the_cpu_only_while_every_card_is_busy():
    a = await _arbiter(FakeCards(2))
    try:
        with mock_ollama() as (url, st):
            async with OllamaClient(_ocfg(), base_url=url) as c:
                c.cpu_check = a.chat_on_cpu_now
                v1 = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v1")
                async with a.lease(vram_mb=5000, model="qwen3:8b"):
                    await c.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
                assert "num_gpu" not in (st.calls[-1]["options"] or {})

                v2 = await a.acquire(vram_mb=20000, lease_type=EX, model="comfyui:v2")
                async with a.lease(vram_mb=5000, model="qwen3:8b"):
                    res = await c.chat("qwen3:8b", [{"role": "user", "content": "hi"}],
                                       keep_alive="30m")
                assert res.content
                assert st.calls[-1]["options"]["num_gpu"] == 0
                assert st.calls[-1]["keep_alive"] == OllamaClient.CPU_KEEP_ALIVE

                await a.release(v2)
                await a.release(v1)
                async with a.lease(vram_mb=5000, model="qwen3:8b"):
                    await c.chat("qwen3:8b", [{"role": "user", "content": "hi"}])
                assert "num_gpu" not in (st.calls[-1]["options"] or {})
    finally:
        await a.stop()


# --- video engines: one per card -----------------------------------------------


def test_each_card_has_its_own_engine_address():
    assert _port_plus("http://127.0.0.1:8188", 0) == "http://127.0.0.1:8188"
    assert _port_plus("http://127.0.0.1:8188", 1) == "http://127.0.0.1:8189"
    assert _port_plus("http://127.0.0.1:8188/", 3) == "http://127.0.0.1:8191"


def test_every_engine_pid_counts_as_ours(tmp_path, monkeypatch):
    monkeypatch.setenv("BOSS_HOME", str(tmp_path))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "comfyui.pid").write_text("111")
    (tmp_path / "data" / "comfyui_gpu1.pid").write_text("222\n")
    assert _managed_pids() == {111, 222}
    r = GpuReading(available=True, processes=[
        {"pid": 222, "name": "python", "used_mb": 15000},
        {"pid": 9, "name": "ollama", "used_mb": 8000}])
    assert r.foreign_vram_mb() == 0, "card 1's engine is ours, not someone else's"
    assert r.ollama_vram_mb() == 8000


def test_chat_memory_on_a_card_is_unknown_when_it_cannot_be_told(tmp_path, monkeypatch):
    monkeypatch.setenv("BOSS_HOME", str(tmp_path))
    assert GpuReading(available=True, processes_supported=False).ollama_vram_mb() is None
    nameless = GpuReading(available=True, processes=[{"pid": 77, "name": None, "used_mb": 9000}])
    assert nameless.ollama_vram_mb() is None
    assert GpuReading(available=True, processes=[]).ollama_vram_mb() == 0


class RecComfy(ComfyUIClient):
    """A ComfyUI that records what it was asked to render."""

    def __init__(self, out: Path, name: str):
        super().__init__(f"http://{name}:1", workflows_dir=ROOT / "config" / "workflows",
                         output_dir=out)
        self.queued: list[dict] = []
        self.out = out

    async def queue(self, workflow):
        self.queued.append(workflow)
        await asyncio.sleep(0.05)
        return f"p{len(self.queued)}"

    async def wait(self, prompt_id, *, timeout_s=1800.0, job=None):
        return {"outputs": {"9": {"videos": [{"filename": f"{prompt_id}.mp4", "subfolder": "",
                                               "type": "output"}]}}}

    async def download(self, item, dest_dir):
        dest_dir.mkdir(parents=True, exist_ok=True)
        f = dest_dir / item["filename"]
        f.write_bytes(b"x")
        return f

    async def interrupt(self):
        pass


class CardArbiter:
    """Hands out the card the test says, and records what it was asked."""

    def __init__(self, device: int):
        self.device = device
        self.asked: list[dict] = []

    @contextlib.asynccontextmanager
    async def lease(self, **kw):
        self.asked.append(kw)
        yield SimpleNamespace(device=self.device, devices=(self.device,))

    def used_mb(self, device=None):
        return 1000


@pytest.mark.asyncio
async def test_a_video_job_renders_on_the_engine_of_the_card_it_was_given(tmp_path):
    engines = {0: RecComfy(tmp_path / "o0", "gpu0"), 1: RecComfy(tmp_path / "o1", "gpu1")}

    async def ready():
        return [0, 1]

    cards = SimpleNamespace(video_cards_ready=ready, comfy_for=lambda k: engines[k])
    freed = []

    async def before_run(devices=()):
        freed.append(devices)

    arb = CardArbiter(device=1)
    ad = VideoAdapter(engines[0], arb, output_dir=tmp_path / "media", before_run=before_run,
                      cards=cards)
    res = await ad.run({"prompt": "a cat on a roof", "workflow": "wan22-video-t2v"})
    assert res.ok, res.error
    assert arb.asked[0]["devices"] == [0, 1]
    assert len(engines[1].queued) == 1 and not engines[0].queued
    assert freed == [(1,)], "only the card the video uses is cleared of chat models"


# --- Story Studio: two scenes at a time ----------------------------------------


def _studio(tmp_path, cards):
    from tests.test_studio import make_studio
    st = make_studio(tmp_path)

    async def ready():
        return cards

    st.engine.video_cards_ready = ready
    return st


@pytest.mark.asyncio
async def test_story_scenes_render_two_at_a_time_on_two_cards(tmp_path):
    st = _studio(tmp_path, [0, 1])
    running, peak, done = 0, 0, []

    async def fn(n):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        done.append(n)

    await st._each("s1", [1, 2, 3, 4, 5], fn)
    assert peak == 2 and sorted(done) == [1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_story_scenes_go_one_by_one_with_one_card(tmp_path):
    st = _studio(tmp_path, None)
    running, peak = 0, 0

    async def fn(n):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    await st._each("s1", [1, 2, 3], fn)
    assert peak == 1


@pytest.mark.asyncio
async def test_pause_lets_the_running_scenes_finish_and_starts_no_new_one(tmp_path):
    st = _studio(tmp_path, [0, 1])
    done = []

    async def fn(n):
        await asyncio.sleep(0.01)
        if n == 1:
            st._pause.add("s1")
        await asyncio.sleep(0.05)
        done.append(n)

    with pytest.raises(asyncio.CancelledError):
        await st._each("s1", [1, 2, 3, 4], fn)
    assert sorted(done) == [1, 2], "both renders finish (their work is kept), nothing new starts"
    assert "s1" not in st._pause


@pytest.mark.asyncio
async def test_a_failed_scene_stops_new_ones_but_keeps_the_other_card_s_work(tmp_path):
    st = _studio(tmp_path, [0, 1])
    done = []

    async def fn(n):
        await asyncio.sleep(0.01 if n == 2 else 0.05)
        if n == 2:
            raise RuntimeError("scene 2 broke")
        done.append(n)

    with pytest.raises(RuntimeError, match="scene 2 broke"):
        await st._each("s1", [1, 2, 3, 4], fn)
    assert done == [1]


@pytest.mark.asyncio
async def test_a_studio_step_renders_on_the_card_it_was_given(tmp_path):
    st = _studio(tmp_path, [0, 1])
    engines = {1: RecComfy(tmp_path / "o1", "gpu1")}
    st.engine.comfy_for = lambda k: engines.get(k)
    st.engine.arbiter = CardArbiter(device=1)
    freed = []

    async def free(devices=()):
        freed.append(devices)

    st.engine._free_vram_for_video = free
    files = await st._render({"1": {}}, tmp_path / "scene_001", label="clip")
    assert files and files[0].exists()
    assert len(engines[1].queued) == 1
    assert st.engine.arbiter.asked[0]["devices"] == [0, 1]
    assert freed == [(1,)]


def test_story_estimate_shares_the_gpu_work_between_the_cards(tmp_path):
    st = _studio(tmp_path, [0, 1])
    s = {"quality": "standard", "render": "smart", "scenes": [
        {"n": i, "narration": "x", "seconds": 8.0, "status": "new"} for i in range(1, 11)]}
    one = st._estimate(s)["minutes_left"]
    st.engine.arbiter = SimpleNamespace(multi=True, cards=2)
    two = st._estimate(s)
    assert two["gpus"] == 2
    assert two["minutes_left"] < one and two["minutes_left"] >= one / 2 - 1
