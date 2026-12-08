"""
Autopilot tests.

The autopilot runs unattended, so the question is not "does it work" but
"what can it do when nobody is watching". These tests pin the boundaries:

  * it must never touch the GPU while the card is busy — including when
    somebody ELSE's process is on it
  * a `once` chore must stay done across a restart
  * one failing chore must not stop the rest
  * it must never pull, train, change routing, or delete
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.autopilot import Autopilot, Chore  # noqa: E402
from app.config import AutopilotCfg  # noqa: E402


# ---------------------------------------------------------------------------
# a minimal engine stand-in
# ---------------------------------------------------------------------------


class _Snap(dict):
    pass


class _Arbiter:
    def __init__(self, **snap):
        self._snap = {"leases": [], "queue_depth": 0, "exclusive_waiting": 0,
                      "foreign_vram_mb": 0, **snap}

        class _Probe:
            available = True
        self.probe = _Probe()

    def snapshot(self):
        return dict(self._snap)

    def set(self, **kw):
        self._snap.update(kw)


class _Queue:
    def __init__(self, active=0, depth=0):
        self._a, self._d = active, depth
        self.jobs = {}

    def active(self):
        return self._a

    def depth(self):
        return self._d


class _Registry:
    def __init__(self, infos=None):
        self._infos = infos or []
        self.models = {i.name: i for i in self._infos}
        self.roles = {"general": "a:8b", "reasoning": "b:8b"}
        self.measured = []

    def list_info(self):
        return list(self._infos)

    async def measure_model(self, name):
        self.measured.append(name)
        return 7000

    async def discover(self):
        pass


class _Info:
    def __init__(self, name, measured=None, enabled=True):
        self.name = name
        self.measured_vram_mb = measured
        self.enabled = enabled


class _Media:
    def __init__(self, caps=None):
        self._caps = caps or {"vision": {"available": True},
                              "video_generation": {"available": False}}
        self.probes = 0

    def capabilities(self):
        return {k: dict(v) for k, v in self._caps.items()}

    async def probe_all(self):
        self.probes += 1

    def set(self, cap, available):
        self._caps[cap] = {"available": available}


class _Sandbox:
    class _St:
        available = False
    status = _St()

    async def probe(self):
        return self.status


class _Settings:
    class gpu:
        foreign_process_block_mb = 2048

    class agent:
        enabled = False


class _Engine:
    def __init__(self, tmp_path, cfg, **kw):
        self.settings = _Settings()
        self.settings.autopilot = cfg
        self.settings.data_dir = tmp_path
        self.settings.base_dir = tmp_path
        self.arbiter = kw.get("arbiter") or _Arbiter()
        self.queue = kw.get("queue") or _Queue()
        self.registry = kw.get("registry") or _Registry()
        self.media = kw.get("media") or _Media()
        self.sandbox = _Sandbox()
        self.tools = None
        self.workspaces = None
        self.dataset = None


def cfg(**kw) -> AutopilotCfg:
    base = dict(enabled=True, startup_delay_s=0.0, tick_interval_s=0.05,
                measure_vram=False, reprobe_runtimes=False,
                rediscover_models=False, first_eval=False, dataset_report=False,
                idle_before_measure_s=0.1)
    base.update(kw)
    return AutopilotCfg(**base)


# ---------------------------------------------------------------------------
# idleness — the rule that protects the user's GPU
# ---------------------------------------------------------------------------


def test_gpu_is_busy_when_we_hold_a_lease(tmp_path):
    arb = _Arbiter(leases=[{"lease_id": "x"}])
    ap = Autopilot(_Engine(tmp_path, cfg(), arbiter=arb))
    assert ap._gpu_busy() is True


def test_gpu_is_busy_when_a_job_is_queued(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg(), queue=_Queue(active=0, depth=3)))
    assert ap._gpu_busy() is True


def test_gpu_is_busy_when_someone_elses_process_is_on_the_card(tmp_path):
    """
    The important one. The user's video system must never find a maintenance
    chore competing with it.
    """
    arb = _Arbiter(foreign_vram_mb=8100)
    ap = Autopilot(_Engine(tmp_path, cfg(), arbiter=arb))
    assert ap._gpu_busy() is True

    arb.set(foreign_vram_mb=100)      # below the block threshold
    assert ap._gpu_busy() is False


def test_unreadable_gpu_counts_as_busy(tmp_path):
    """Cannot tell -> assume busy. That is the safe way to be wrong."""
    class _Broken(_Arbiter):
        def snapshot(self):
            raise RuntimeError("nvml exploded")

    ap = Autopilot(_Engine(tmp_path, cfg(), arbiter=_Broken()))
    assert ap._gpu_busy() is True


def test_idle_chore_waits_for_the_required_quiet(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg()))
    chore = Chore("c", "", lambda: None, needs_idle_s=60.0)
    assert ap._due(chore, idle=10.0) is False
    assert "waiting for the GPU to be idle" in chore.skipped_reason
    assert ap._due(chore, idle=61.0) is True


# ---------------------------------------------------------------------------
# scheduling
# ---------------------------------------------------------------------------


def test_once_chore_runs_once_and_stays_done_across_a_restart(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg()))
    chore = Chore("first_eval", "", lambda: None, once=True)
    ap.chores = [chore]

    assert ap._due(chore, idle=999) is True
    chore.last_run = time.time()
    ap._done_once.add("first_eval")
    ap._save_state()
    assert ap._due(chore, idle=999) is False

    # a fresh Autopilot on the same data dir must remember
    ap2 = Autopilot(_Engine(tmp_path, cfg()))
    fresh = Chore("first_eval", "", lambda: None, once=True)
    assert ap2._due(fresh, idle=999) is False
    assert "once only" in fresh.skipped_reason


def test_interval_chore_respects_its_gap(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg()))
    chore = Chore("c", "", lambda: None, every_s=300.0)
    assert ap._due(chore, idle=999) is True
    chore.last_run = time.time()
    assert ap._due(chore, idle=999) is False
    chore.last_run = time.time() - 301
    assert ap._due(chore, idle=999) is True


@pytest.mark.asyncio
async def test_a_failing_chore_does_not_stop_the_others(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg()))
    ran = []

    async def boom():
        raise RuntimeError("chore exploded")

    async def fine():
        ran.append(1)
        return {"ok": True}

    bad = Chore("bad", "", boom)
    good = Chore("good", "", fine)
    await ap._run_chore(bad)
    await ap._run_chore(good)

    assert bad.last_error and "chore exploded" in bad.last_error
    assert bad.runs == 0
    assert good.runs == 1 and ran == [1]


# ---------------------------------------------------------------------------
# the chores themselves
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_measure_vram_takes_one_model_per_pass(tmp_path):
    """One at a time: each measurement takes an EXCLUSIVE lease."""
    reg = _Registry([_Info("a:8b"), _Info("b:14b"), _Info("c:7b", measured=6000)])
    ap = Autopilot(_Engine(tmp_path, cfg(measure_vram=True), registry=reg))
    chore = next(c for c in ap.chores if c.name == "measure_vram")

    r1 = await chore.run()
    assert r1["model"] in ("a:8b", "b:14b")
    assert r1["remaining"] == 1
    assert reg.measured == [r1["model"]]


@pytest.mark.asyncio
async def test_measure_vram_refuses_when_the_gpu_is_unreadable(tmp_path):
    """It must not invent a number, and must say why it did nothing."""
    arb = _Arbiter()
    arb.probe.available = False
    reg = _Registry([_Info("a:8b")])
    ap = Autopilot(_Engine(tmp_path, cfg(measure_vram=True), registry=reg, arbiter=arb))
    chore = next(c for c in ap.chores if c.name == "measure_vram")

    r = await chore.run()
    assert "invented" in r["skipped"]
    assert reg.measured == []


@pytest.mark.asyncio
async def test_measure_vram_skips_embedding_models(tmp_path):
    reg = _Registry([_Info("nomic-embed-text:latest")])
    ap = Autopilot(_Engine(tmp_path, cfg(measure_vram=True), registry=reg))
    chore = next(c for c in ap.chores if c.name == "measure_vram")
    r = await chore.run()
    assert r.get("done") is True
    assert reg.measured == []


@pytest.mark.asyncio
async def test_reprobe_reports_a_capability_turning_on(tmp_path):
    """Start ComfyUI later and video generation switches on by itself."""
    media = _Media({"video_generation": {"available": False},
                    "vision": {"available": True}})
    ap = Autopilot(_Engine(tmp_path, cfg(reprobe_runtimes=True), media=media))
    chore = next(c for c in ap.chores if c.name == "reprobe_runtimes")

    r1 = await chore.run()
    assert r1["changed"] is None

    # ComfyUI comes up, so the NEXT probe is the thing that discovers it —
    # the change must be observed by probe_all(), not before it.
    async def probe_finds_comfyui():
        media.probes += 1
        media.set("video_generation", True)
    media.probe_all = probe_finds_comfyui

    r2 = await chore.run()
    assert r2["changed"] == {"video_generation": True}
    assert "video_generation" in r2["available"]


@pytest.mark.asyncio
async def test_rediscover_reports_a_model_you_pulled(tmp_path):
    reg = _Registry([_Info("a:8b")])
    ap = Autopilot(_Engine(tmp_path, cfg(rediscover_models=True), registry=reg))
    chore = next(c for c in ap.chores if c.name == "rediscover_models")

    assert (await chore.run())["added"] is None

    async def discover_with_new():
        reg._infos.append(_Info("qwen2.5-coder:7b"))
        reg.models = {i.name: i for i in reg._infos}
    reg.discover = discover_with_new

    r = await chore.run()
    assert r["added"] == ["qwen2.5-coder:7b"]
    assert r["total"] == 2


@pytest.mark.asyncio
async def test_first_eval_needs_two_distinct_models(tmp_path):
    reg = _Registry()
    reg.roles = {"general": "a:8b", "reasoning": "a:8b"}   # the same model twice
    ap = Autopilot(_Engine(tmp_path, cfg(first_eval=True), registry=reg))
    chore = next(c for c in ap.chores if c.name == "first_eval")
    r = await chore.run()
    assert "fewer than two" in r["skipped"]


@pytest.mark.asyncio
async def test_first_eval_does_not_rerun_when_a_report_exists(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "report.md").write_text("# already run")
    ap = Autopilot(_Engine(tmp_path, cfg(first_eval=True)))
    chore = next(c for c in ap.chores if c.name == "first_eval")
    r = await chore.run()
    assert "already been run" in r["skipped"]


# ---------------------------------------------------------------------------
# the boundaries
# ---------------------------------------------------------------------------


def test_status_states_what_it_will_never_do(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg(measure_vram=True, first_eval=True)))
    st = ap.status()
    never = " ".join(st["will_never_do"]).lower()
    for forbidden in ("pull a model", "train", "routing", "delete"):
        assert forbidden in never
    assert st["enabled"] is True
    assert [c["name"] for c in st["chores"]]


def test_no_chore_can_pull_train_or_delete(tmp_path):
    """
    A guard against someone adding a convenient-but-dangerous chore later.
    If this fails, read the new chore carefully before changing the test.
    """
    ap = Autopilot(_Engine(tmp_path, cfg(
        measure_vram=True, reprobe_runtimes=True, rediscover_models=True,
        first_eval=True, dataset_report=True)))
    allowed = {"measure_vram", "reprobe_runtimes", "rediscover_models",
               "first_eval", "dataset_report", "housekeeping"}
    assert {c.name for c in ap.chores} <= allowed, (
        "a new autopilot chore appeared — confirm it cannot pull, train, "
        "change routing or delete anything of the user's"
    )


def test_disabled_autopilot_starts_nothing(tmp_path):
    ap = Autopilot(_Engine(tmp_path, cfg(enabled=False)))
    assert ap.status()["enabled"] is False
    assert ap.status()["running"] is False


@pytest.mark.asyncio
async def test_loop_runs_a_chore_and_stops_cleanly(tmp_path):
    ran = []

    ap = Autopilot(_Engine(tmp_path, cfg()))

    async def chore():
        ran.append(1)
        return {"ok": True}

    ap.chores = [Chore("t", "", chore, every_s=0.01)]
    await ap.start()
    await asyncio.sleep(0.3)
    await ap.stop()
    assert ran, "the loop never ran a due chore"
    assert ap.status()["running"] is False
