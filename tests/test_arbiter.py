"""
GPU Arbiter tests — Section 6 behaviour, verified without a GPU.

A FakeProbe stands in for NVML so every admission path can be driven
deterministically: VRAM pressure, foreign processes, unreadable GPU, OOM
cooldown, lease expiry and exclusive/shared interaction.

What these tests CANNOT prove:
real VRAM footprints, real NVML behaviour on Blackwell, and whether Ollama
actually survives the concurrency we allow. Those need the server.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import GpuCfg  # noqa: E402
from app.gpu_probe import GpuReading  # noqa: E402
from app.resource_manager import GpuArbiter, GpuBusyError  # noqa: E402
from app.schemas import LeaseType  # noqa: E402


class FakeProbe:
    """Controllable stand-in for GpuProbe."""

    def __init__(
        self,
        *,
        total_mb: int = 32768,
        used_mb: int = 1000,
        available: bool = True,
        processes: list | None = None,
        processes_supported: bool = True,
    ) -> None:
        self.total_mb = total_mb
        self.used_mb = used_mb
        self._available = available
        self.processes = processes or []
        self.processes_supported = processes_supported
        self.init_calls = 0
        self.read_calls = 0

    # GpuProbe interface
    def init(self) -> bool:
        self.init_calls += 1
        return self._available

    def shutdown(self) -> None:
        pass

    @property
    def available(self) -> bool:
        return self._available

    @property
    def init_error(self) -> str | None:
        return None if self._available else "fake: no device"

    def register_own_pid(self, pid: int) -> None:
        pass

    def read(self, *, with_processes: bool = True) -> GpuReading:
        self.read_calls += 1
        if not self._available:
            return GpuReading(available=False, error="fake: no device")
        return GpuReading(
            available=True,
            name="FAKE RTX 5090",
            compute_capability="12.0",
            vram_total_mb=self.total_mb,
            vram_used_mb=self.used_mb,
            vram_free_mb=max(0, self.total_mb - self.used_mb),
            processes_supported=self.processes_supported,
            processes=list(self.processes),
        )


def cfg(**kw) -> GpuCfg:
    base = dict(
        enabled=True,
        reserve_mb=3072,
        max_concurrent_inference=2,
        lease_ttl_s=600.0,
        admission_timeout_s=2.0,
        poll_interval_s=0.02,
        oom_cooldown_s=1.0,
        oom_cooldown_concurrency=1,
        foreign_process_block_mb=2048,
        sequential_only_threshold_mb=20480,
    )
    base.update(kw)
    return GpuCfg(**base)


async def _arbiter(c: GpuCfg, probe: FakeProbe) -> GpuArbiter:
    a = GpuArbiter(c, probe)  # type: ignore[arg-type]
    await a.start()
    return a


# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_basic_acquire_and_release():
    a = await _arbiter(cfg(), FakeProbe())
    try:
        async with a.lease(vram_mb=5000, model="m1", owner="t") as l:
            assert l.lease_type is LeaseType.SHARED
            assert len(a.leases_info()) == 1
        assert a.leases_info() == []
        assert a.stats()["granted_shared"] == 1
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_concurrency_limit_enforced():
    """Third SHARED request must wait even though VRAM is plentiful."""
    a = await _arbiter(cfg(max_concurrent_inference=2, admission_timeout_s=0.3), FakeProbe())
    try:
        l1 = await a.acquire(vram_mb=1000, model="m1")
        l2 = await a.acquire(vram_mb=1000, model="m2")
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=1000, model="m3")
        assert "concurrency limit" in ei.value.reason
        await a.release(l1)
        l3 = await a.acquire(vram_mb=1000, model="m3")  # now it fits
        await a.release(l2)
        await a.release(l3)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_vram_budget_enforced_with_reserve():
    """32 GB total, 3 GB reserve, 1 GB already used -> a 29 GB model must not fit."""
    a = await _arbiter(cfg(admission_timeout_s=0.3), FakeProbe(total_mb=32768, used_mb=1000))
    try:
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=29000, model="huge")
        assert "VRAM budget" in ei.value.reason
        # 28 GB: 1000 used + 28000 + 3072 reserve = 32072 <= 32768 -> fits
        l = await a.acquire(vram_mb=28000, model="big")
        await a.release(l)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_chat_that_does_not_fit_frees_cached_vram_and_then_runs():
    """
    The real failure: 24 GB card, the idle video engine (--highvram) caches
    7.9 GB, an 18 GB chat model waited until it timed out. Now the arbiter asks
    for the cache to be freed, keeping the models leases are using.
    """
    probe = FakeProbe(total_mb=24467, used_mb=7942)
    a = await _arbiter(cfg(admission_timeout_s=2.0), probe)
    calls = []

    async def reclaim(keep):
        calls.append(set(keep))
        probe.used_mb = 600                       # the video engine let go
    a.reclaim = reclaim
    try:
        busy = await a.acquire(vram_mb=500, model="small")      # a chat already running
        l = await a.acquire(vram_mb=18321, model="qwen:27b")
        assert calls == [{"small", "qwen:27b"}]
        await a.release(l)
        await a.release(busy)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_model_already_in_vram_is_not_counted_twice_on_one_card():
    """24 GB card, an 18 GB chat model Ollama still holds from the last message: the next
    request for that SAME model needs only what it adds, not 18 GB on top of its own copy."""
    probe = FakeProbe(total_mb=24467, used_mb=19000, processes=[
        {"pid": 10, "name": "ollama", "used_mb": 18500, "used_known": True, "is_own": False}])
    a = await _arbiter(cfg(admission_timeout_s=0.3), probe)
    try:
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18300, model="qwen:27b")

        async def resident(model):
            return 18500 if model == "qwen:27b" else 0
        a.resident_probe = resident
        l = await a.acquire(vram_mb=18300, model="qwen:27b")
        await a.release(l)
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18300, model="llama:70b")
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_waiting_request_does_not_free_the_same_caches_every_poll():
    """
    Server log: a 27B model that did not fit polled every 0.25 s, and every poll
    asked every video engine to free its cache again — about 8 log lines a second
    for the whole 120 s wait. Once per gap is enough; a different model still gets
    its own first reclaim at once.
    """
    probe = FakeProbe(total_mb=24467, used_mb=20000)          # nothing the reclaim can free
    a = await _arbiter(cfg(admission_timeout_s=0.5, poll_interval_s=0.02), probe)
    calls = []

    async def reclaim(keep):
        calls.append(set(keep))
    a.reclaim = reclaim
    try:
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18000, model="qwen:27b")
        assert calls == [{"qwen:27b"}]                         # ~25 polls, one reclaim
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18000, model="llama:70b")
        assert calls == [{"qwen:27b"}, {"llama:70b"}]
        a.reclaim_gap_s = 0.0                                   # the gap is what limits it
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18000, model="qwen:27b")
        assert len(calls) > 3
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_no_reclaim_while_a_video_really_uses_the_gpu():
    probe = FakeProbe(total_mb=24467, used_mb=20000)
    a = await _arbiter(cfg(admission_timeout_s=0.3), probe)
    calls = []

    async def reclaim(keep):
        calls.append(keep)
    a.reclaim = reclaim
    try:
        video = await a.acquire(vram_mb=20000, lease_type=LeaseType.EXCLUSIVE, model="comfyui:wan")
        with pytest.raises(GpuBusyError):
            await a.acquire(vram_mb=18000, model="qwen:27b")
        assert calls == []
        await a.release(video)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_committed_vram_counts_before_model_loads():
    """
    The bug this guards against: NVML still reports the old `used` because the
    first model has not finished loading, so a second large model is admitted
    and both OOM. Committed leases must count.
    """
    probe = FakeProbe(total_mb=32768, used_mb=500)  # NVML unaware of any load
    a = await _arbiter(cfg(max_concurrent_inference=4, admission_timeout_s=0.3), probe)
    try:
        l1 = await a.acquire(vram_mb=15000, model="a")
        # used is still 500 in NVML, but 15000 is committed.
        # 15000 + 15000 + 3072 = 33072 > 32768 -> must be refused
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=15000, model="b")
        assert "committed 15000" in ei.value.reason
        await a.release(l1)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_exclusive_waits_for_shared_to_drain():
    a = await _arbiter(cfg(admission_timeout_s=2.0), FakeProbe())
    try:
        l1 = await a.acquire(vram_mb=1000, model="chat")

        async def release_soon():
            await asyncio.sleep(0.15)
            await a.release(l1)

        task = asyncio.create_task(release_soon())
        lx = await a.acquire(
            vram_mb=20000, lease_type=LeaseType.EXCLUSIVE, model="video", owner="vid"
        )
        await task
        assert lx.lease_type is LeaseType.EXCLUSIVE
        assert a.stats()["granted_exclusive"] == 1
        await a.release(lx)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_exclusive_blocks_new_shared():
    a = await _arbiter(cfg(admission_timeout_s=0.3), FakeProbe())
    try:
        lx = await a.acquire(vram_mb=20000, lease_type=LeaseType.EXCLUSIVE, model="video")
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=500, model="chat")
        assert "exclusive job" in ei.value.reason
        await a.release(lx)
        l = await a.acquire(vram_mb=500, model="chat")
        await a.release(l)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_waiting_exclusive_gets_writer_preference():
    """
    Without writer preference a steady trickle of chat requests starves a video
    job forever. A waiting EXCLUSIVE must block new SHARED admissions.
    """
    a = await _arbiter(cfg(max_concurrent_inference=4, admission_timeout_s=1.5), FakeProbe())
    try:
        held = await a.acquire(vram_mb=1000, model="chat1")

        # EXCLUSIVE starts waiting (cannot be granted: `held` is active)
        exc_task = asyncio.create_task(
            a.acquire(vram_mb=20000, lease_type=LeaseType.EXCLUSIVE, model="video")
        )
        await asyncio.sleep(0.1)  # let it register as waiting

        # a new chat request must now be refused, even though concurrency allows it
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=500, model="chat2", timeout_s=0.2)
        assert "exclusive job is waiting" in ei.value.reason

        await a.release(held)
        lx = await exc_task
        assert lx.lease_type is LeaseType.EXCLUSIVE
        await a.release(lx)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_foreign_process_blocks_exclusive():
    """The user's existing video system has priority. We must wait, not compete."""
    probe = FakeProbe(
        total_mb=32768,
        used_mb=9000,
        processes=[{"pid": 4242, "name": "python3 comfyui", "used_mb": 8500, "used_known": True, "is_own": False}],
    )
    a = await _arbiter(cfg(admission_timeout_s=0.3, foreign_process_block_mb=2048), probe)
    try:
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=10000, lease_type=LeaseType.EXCLUSIVE, model="video")
        assert "has priority" in ei.value.reason
        # SHARED inference is still allowed alongside it, if VRAM permits
        l = await a.acquire(vram_mb=5000, model="chat")
        await a.release(l)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_ollama_process_is_not_foreign():
    probe = FakeProbe(
        total_mb=32768,
        used_mb=9000,
        processes=[{"pid": 10, "name": "ollama", "used_mb": 8500, "used_known": True, "is_own": False}],
    )
    a = await _arbiter(cfg(admission_timeout_s=0.3), probe)
    try:
        lx = await a.acquire(vram_mb=10000, lease_type=LeaseType.EXCLUSIVE, model="video")
        await a.release(lx)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_exclusive_refused_when_gpu_unreadable():
    """An expensive exclusive job must not start blind."""
    a = await _arbiter(cfg(admission_timeout_s=0.3), FakeProbe(available=False))
    try:
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=20000, lease_type=LeaseType.EXCLUSIVE, model="video")
        assert "blind" in ei.value.reason
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_degraded_mode_still_honours_concurrency():
    """No NVML: VRAM checks are skipped, but we must not stampede Ollama."""
    a = await _arbiter(
        cfg(max_concurrent_inference=2, admission_timeout_s=0.3), FakeProbe(available=False)
    )
    try:
        assert a.degraded is True
        l1 = await a.acquire(vram_mb=99_999_999, model="m1")  # absurd size ignored
        l2 = await a.acquire(vram_mb=99_999_999, model="m2")
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=1, model="m3")
        assert "concurrency limit" in ei.value.reason
        await a.release(l1)
        await a.release(l2)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_oom_reduces_concurrency_then_recovers():
    a = await _arbiter(
        cfg(max_concurrent_inference=3, oom_cooldown_s=0.4, oom_cooldown_concurrency=1,
            admission_timeout_s=0.2),
        FakeProbe(),
    )
    try:
        assert a.effective_concurrency() == 3
        await a.note_oom(model="big")
        assert a.in_oom_cooldown is True
        assert a.effective_concurrency() == 1

        l1 = await a.acquire(vram_mb=1000, model="m1")
        with pytest.raises(GpuBusyError) as ei:
            await a.acquire(vram_mb=1000, model="m2")
        assert "OOM cooldown" in ei.value.reason
        await a.release(l1)

        await asyncio.sleep(0.45)
        assert a.in_oom_cooldown is False
        assert a.effective_concurrency() == 3
        assert a.stats()["ooms"] == 1
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_lease_ttl_reaper_frees_a_leaked_lease():
    """A crashed holder must not deadlock the card forever."""
    a = await _arbiter(
        cfg(max_concurrent_inference=1, lease_ttl_s=0.3, admission_timeout_s=3.0), FakeProbe()
    )
    try:
        leaked = await a.acquire(vram_mb=1000, model="leaker")
        assert len(a.leases_info()) == 1
        # never released; the reaper must take it back
        l2 = await a.acquire(vram_mb=1000, model="next")
        assert a.stats()["expired_leases"] >= 1
        assert leaked.lease_id not in {x.lease_id for x in a.leases_info()}
        await a.release(l2)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_context_manager_releases_on_exception():
    a = await _arbiter(cfg(max_concurrent_inference=1, admission_timeout_s=0.3), FakeProbe())
    try:
        with pytest.raises(ValueError):
            async with a.lease(vram_mb=1000, model="m1"):
                raise ValueError("inference blew up")
        assert a.leases_info() == []
        l = await a.acquire(vram_mb=1000, model="m2")  # card is free again
        await a.release(l)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_context_manager_releases_on_cancellation():
    a = await _arbiter(cfg(max_concurrent_inference=1, admission_timeout_s=0.5), FakeProbe())
    try:
        started = asyncio.Event()

        async def worker():
            async with a.lease(vram_mb=1000, model="m1"):
                started.set()
                await asyncio.sleep(10)

        t = asyncio.create_task(worker())
        await started.wait()
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.05)
        assert a.leases_info() == []
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_waiter_is_woken_by_release_not_just_poll():
    """Latency check: a freed lease should wake a waiter promptly."""
    a = await _arbiter(
        cfg(max_concurrent_inference=1, poll_interval_s=5.0, admission_timeout_s=3.0),
        FakeProbe(),
    )
    try:
        l1 = await a.acquire(vram_mb=1000, model="m1")

        async def release_after():
            await asyncio.sleep(0.1)
            await a.release(l1)

        asyncio.create_task(release_after())
        t0 = asyncio.get_event_loop().time()
        l2 = await a.acquire(vram_mb=1000, model="m2")
        waited = asyncio.get_event_loop().time() - t0
        # poll_interval is 5s; if we only woke on the poll this would be ~5s
        assert waited < 1.0, f"waiter not woken by release (waited {waited:.2f}s)"
        await a.release(l2)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_snapshot_shape():
    a = await _arbiter(cfg(), FakeProbe())
    try:
        async with a.lease(vram_mb=4000, model="m1", owner="chat"):
            s = a.snapshot()
        assert s["available"] is True
        assert s["vram_total_mb"] == 32768
        assert s["reserve_mb"] == 3072
        assert s["concurrency_limit"] == 2
        assert s["compute_capability"] == "12.0"
        assert "stats" in s and "leases" in s
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_many_concurrent_waiters_all_resolve():
    """No deadlock and no lost wakeups under contention."""
    a = await _arbiter(
        cfg(max_concurrent_inference=2, admission_timeout_s=5.0, poll_interval_s=0.02),
        FakeProbe(),
    )
    try:
        done = []

        async def one(i: int):
            async with a.lease(vram_mb=1000, model=f"m{i}"):
                await asyncio.sleep(0.01)
            done.append(i)

        await asyncio.gather(*(one(i) for i in range(20)))
        assert len(done) == 20
        assert a.leases_info() == []
        assert a.stats()["granted_shared"] == 20
        assert a.stats()["timeouts"] == 0
    finally:
        await a.stop()
