"""
BOSS AI MODEL V2 — GPU Arbiter
Build By @Ali

Section 6 of the spec. Nothing in this system touches the GPU without a lease
from here.

Why this exists
---------------
One RTX 5090, 32 GB. Five models cannot be loaded at once, and the user's
EXISTING video generation system already lives on this card and has priority.
Without a single component that owns admission, the failure mode is an OOM that
takes down Ollama mid-request, or a video job and three LLMs fighting over the
last 2 GB.

Two lease types
---------------
SHARED     — LLM inference. Several may coexist, up to the concurrency limit
             and the VRAM budget.
EXCLUSIVE  — image/video generation, model measurement, training. Waits for all
             SHARED leases to drain, then holds the card alone.

EXCLUSIVE gets *writer preference*: once one is waiting, new SHARED leases are
refused. Without that, a steady trickle of chat requests would starve a video
job forever.

The VRAM accounting rule
------------------------
NVML's `free` reflects memory that is *actually allocated*. A lease granted a
moment ago, whose model has not finished loading, is invisible to it. Equally,
Ollama may already hold models we never leased (loaded before startup, or kept
warm by keep_alive).

So admission uses the pessimistic maximum of both views:

    effective_used = max(actual_used_mb, committed_mb + foreign_mb)
    admit if  effective_used + request_mb + reserve_mb <= total_mb

where `committed_mb` is the sum of active leases and `foreign_mb` is VRAM held
by non-Ollama processes. Taking the worse of the two covers the
not-yet-loaded case and the already-loaded case without double counting.

Being wrong in the conservative direction costs latency. Being wrong in the
other direction costs a crashed inference server.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator

from app.config import GpuCfg
from app.gpu_probe import GpuProbe, GpuReading
from app.schemas import LeaseInfo, LeaseType

log = logging.getLogger("boss.arbiter")


class GpuBusyError(RuntimeError):
    """Admission timed out. Carries the reason the request could not be admitted."""

    def __init__(self, message: str, *, waited_s: float, reason: str) -> None:
        super().__init__(message)
        self.waited_s = waited_s
        self.reason = reason


class GpuUnavailableError(RuntimeError):
    """An EXCLUSIVE lease was requested but the GPU cannot be read at all."""


@dataclass
class Lease:
    lease_id: str
    lease_type: LeaseType
    vram_mb: int
    owner: str
    model: str | None = None
    acquired_at: float = field(default_factory=time.monotonic)
    ttl_s: float = 600.0
    released: bool = False

    @property
    def expires_at(self) -> float:
        return self.acquired_at + self.ttl_s

    def held_for_s(self) -> float:
        return max(0.0, time.monotonic() - self.acquired_at)

    def expires_in_s(self) -> float:
        return self.expires_at - time.monotonic()


class GpuArbiter:
    """
    Single owner of GPU admission decisions.

    LIMITATION (documented, not hidden): this arbiter is in-process. With more
    than one uvicorn worker each process would admit independently and
    overcommit the card. `config.py` therefore refuses to start with
    `server.workers > 1` unless a shared backend is configured. A Redis-backed
    distributed arbiter is NOT implemented in Phase 2.
    """

    def __init__(self, cfg: GpuCfg, probe: GpuProbe | None = None) -> None:
        self.cfg = cfg
        self.probe = probe or GpuProbe()

        self._leases: dict[str, Lease] = {}
        self._cond = asyncio.Condition()
        self._exclusive_waiting = 0
        self._queue_depth = 0
        # Set by the engine: frees VRAM that is only *cached* (an idle video
        # engine's models, chat models nobody is using) when a chat request does
        # not fit. Called with the set of models that must stay loaded.
        self.reclaim = None
        self._reclaim_task: asyncio.Task | None = None

        self._oom_until = 0.0
        self._oom_count = 0

        self._reaper_task: asyncio.Task | None = None
        self._stopping = False

        # cache the reading briefly: during an admission storm we would
        # otherwise hammer NVML once per waiter per poll interval
        self._reading: GpuReading | None = None
        self._reading_at = 0.0
        self._reading_max_age_s = 0.20

        self._stats = {
            "granted_shared": 0,
            "granted_exclusive": 0,
            "timeouts": 0,
            "ooms": 0,
            "expired_leases": 0,
            "total_wait_ms": 0,
        }

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        if self.cfg.enabled:
            ok = self.probe.init()
            if not ok:
                log.warning(
                    "GPU arbiter starting in DEGRADED mode: %s. VRAM admission "
                    "checks are DISABLED; only the concurrency limit applies.",
                    self.probe.init_error,
                )
        else:
            log.info("GPU arbiter disabled by config (gpu.enabled=false)")
        self._stopping = False
        self._reaper_task = asyncio.create_task(self._reaper(), name="gpu-lease-reaper")

    async def stop(self) -> None:
        self._stopping = True
        if self._reaper_task:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        async with self._cond:
            self._cond.notify_all()
        self.probe.shutdown()

    # -- introspection -----------------------------------------------------

    @property
    def degraded(self) -> bool:
        """True when VRAM cannot be read, so admission is concurrency-only."""
        return self.cfg.enabled and not self.probe.available

    def _reading_now(self) -> GpuReading | None:
        if not self.cfg.enabled:
            return None
        now = time.monotonic()
        if self._reading is not None and (now - self._reading_at) < self._reading_max_age_s:
            return self._reading
        r = self.probe.read(with_processes=True)
        self._reading = r
        self._reading_at = now
        return r

    def invalidate_reading(self) -> None:
        self._reading = None

    def _committed_mb(self) -> int:
        return sum(l.vram_mb for l in self._leases.values() if not l.released)

    def _shared_count(self) -> int:
        return sum(
            1
            for l in self._leases.values()
            if l.lease_type == LeaseType.SHARED and not l.released
        )

    def _has_exclusive(self) -> bool:
        return any(
            l.lease_type == LeaseType.EXCLUSIVE and not l.released
            for l in self._leases.values()
        )

    def effective_concurrency(self) -> int:
        if time.monotonic() < self._oom_until:
            return self.cfg.oom_cooldown_concurrency
        return self.cfg.max_concurrent_inference

    @property
    def in_oom_cooldown(self) -> bool:
        return time.monotonic() < self._oom_until

    def leases_info(self) -> list[LeaseInfo]:
        return [
            LeaseInfo(
                lease_id=l.lease_id,
                lease_type=l.lease_type,
                model=l.model,
                owner=l.owner,
                vram_mb=l.vram_mb,
                acquired_at=time.time() - l.held_for_s(),
                held_for_s=round(l.held_for_s(), 2),
                expires_in_s=round(l.expires_in_s(), 2),
            )
            for l in self._leases.values()
            if not l.released
        ]

    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    # -- admission ---------------------------------------------------------

    def _can_admit(self, vram_mb: int, lease_type: LeaseType) -> tuple[bool, str]:
        """Pure decision function. Caller must hold self._cond."""
        if not self.cfg.enabled:
            # GPU management off: still honour the concurrency limit so we do
            # not stampede Ollama, but skip VRAM maths entirely.
            if lease_type == LeaseType.SHARED and self._shared_count() >= self.effective_concurrency():
                return False, f"concurrency limit ({self.effective_concurrency()}) reached"
            if lease_type == LeaseType.EXCLUSIVE and self._leases:
                return False, f"waiting for {len(self._leases)} lease(s) to drain"
            return True, ""

        reading = self._reading_now()

        if lease_type == LeaseType.EXCLUSIVE:
            active = [l for l in self._leases.values() if not l.released]
            if active:
                return False, f"waiting for {len(active)} active lease(s) to drain"
            if reading is None or not reading.available:
                # An EXCLUSIVE job is expensive and long. Refusing to start one
                # blind is the right call.
                return False, (
                    "cannot read GPU state, so an exclusive job would be running "
                    f"blind ({reading.error if reading else 'no reading'})"
                )
            foreign = reading.foreign_vram_mb()
            if foreign > self.cfg.foreign_process_block_mb:
                return False, (
                    f"another process holds {foreign} MB of VRAM (likely your existing "
                    "video/image system, which has priority) — waiting for it to finish"
                )
            if not reading.processes_supported:
                log.warning(
                    "granting EXCLUSIVE lease without per-process VRAM visibility: "
                    "NVML cannot enumerate processes in this container, so a foreign "
                    "GPU user would be invisible"
                )
            return True, ""

        # ---- SHARED ----
        if self._has_exclusive():
            return False, "an exclusive job (image/video/training) holds the GPU"
        if self._exclusive_waiting > 0:
            # writer preference — otherwise exclusive jobs starve
            return False, "an exclusive job is waiting; not admitting new inference"

        limit = self.effective_concurrency()
        if self._shared_count() >= limit:
            extra = " (reduced: OOM cooldown)" if self.in_oom_cooldown else ""
            return False, f"concurrency limit ({limit}) reached{extra}"

        if reading is None or not reading.available:
            # Degraded: concurrency-only admission. Logged once per grant by the
            # caller rather than here, to avoid flooding during polling.
            return True, ""

        total = reading.vram_total_mb
        if total <= 0:
            return True, ""

        committed = self._committed_mb()
        foreign = reading.foreign_vram_mb()
        effective_used = max(reading.vram_used_mb, committed + foreign)
        needed = effective_used + vram_mb + self.cfg.reserve_mb

        if needed > total:
            return False, (
                f"VRAM budget: need {vram_mb} MB, effective used {effective_used} MB "
                f"(actual {reading.vram_used_mb}, committed {committed}, foreign {foreign}), "
                f"reserve {self.cfg.reserve_mb} MB, total {total} MB"
            )
        return True, ""

    async def acquire(
        self,
        *,
        vram_mb: int,
        lease_type: LeaseType = LeaseType.SHARED,
        owner: str = "unknown",
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> Lease:
        """
        Wait for and return a lease. Raises GpuBusyError on timeout.

        Prefer `lease()` (the async context manager) so a lease can never be
        leaked by an early return or an exception.
        """
        vram_mb = max(0, int(vram_mb))
        timeout = timeout_s if timeout_s is not None else self.cfg.admission_timeout_s
        deadline = time.monotonic() + timeout
        t0 = time.monotonic()
        last_reason = "unknown"

        is_exclusive = lease_type == LeaseType.EXCLUSIVE

        async with self._cond:
            self._queue_depth += 1
            if is_exclusive:
                self._exclusive_waiting += 1
            try:
                while True:
                    self.invalidate_reading()
                    ok, reason = self._can_admit(vram_mb, lease_type)
                    if ok:
                        lease = Lease(
                            lease_id=uuid.uuid4().hex[:12],
                            lease_type=lease_type,
                            vram_mb=vram_mb,
                            owner=owner,
                            model=model,
                            ttl_s=self.cfg.lease_ttl_s,
                        )
                        self._leases[lease.lease_id] = lease
                        waited_ms = int((time.monotonic() - t0) * 1000)
                        self._stats["total_wait_ms"] += waited_ms
                        self._stats[
                            "granted_exclusive" if is_exclusive else "granted_shared"
                        ] += 1
                        log.info(
                            "lease %s granted type=%s model=%s vram=%dMB owner=%s waited=%dms "
                            "active=%d%s",
                            lease.lease_id,
                            lease_type.value,
                            model,
                            vram_mb,
                            owner,
                            waited_ms,
                            len([l for l in self._leases.values() if not l.released]),
                            " DEGRADED(no-vram-check)" if self.degraded else "",
                        )
                        return lease

                    last_reason = reason
                    if reason.startswith("VRAM budget"):
                        self._start_reclaim(model)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._stats["timeouts"] += 1
                        log.warning(
                            "lease DENIED after %.1fs type=%s model=%s vram=%dMB: %s",
                            time.monotonic() - t0,
                            lease_type.value,
                            model,
                            vram_mb,
                            reason,
                        )
                        raise GpuBusyError(
                            f"GPU unavailable after {timeout:.0f}s: {reason}",
                            waited_s=time.monotonic() - t0,
                            reason=reason,
                        )
                    # Wake on either a release (notify) or the poll interval,
                    # because free VRAM can change without any lease changing
                    # (e.g. Ollama unloading a model on keep_alive expiry).
                    wait_for = min(self.cfg.poll_interval_s, remaining)
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._cond.wait(), timeout=wait_for)
            finally:
                self._queue_depth -= 1
                if is_exclusive:
                    self._exclusive_waiting -= 1
                    self._cond.notify_all()

    def _start_reclaim(self, model: str | None) -> None:
        """
        Ask the engine to free cached VRAM, in the background (the HTTP calls
        must not run under self._cond); the admission loop sees the freed
        memory on its next poll. At most one at a time.
        """
        if self.reclaim is None or self._has_exclusive():
            return                       # a video/image job is really using the GPU
        if self._reclaim_task is not None and not self._reclaim_task.done():
            return
        keep = {l.model for l in self._leases.values() if not l.released and l.model}
        if model:
            keep.add(model)
        log.info("VRAM is short for %s: freeing cached models (keeping %s)", model, sorted(keep))
        self._reclaim_task = asyncio.create_task(self.reclaim(keep))

    async def release(self, lease: Lease | str) -> None:
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        async with self._cond:
            l = self._leases.pop(lease_id, None)
            if l is None:
                log.debug("release called for unknown lease %s (already gone)", lease_id)
            else:
                l.released = True
                log.info(
                    "lease %s released type=%s model=%s held=%.1fs",
                    l.lease_id,
                    l.lease_type.value,
                    l.model,
                    l.held_for_s(),
                )
            self.invalidate_reading()
            self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def lease(
        self,
        *,
        vram_mb: int,
        lease_type: LeaseType = LeaseType.SHARED,
        owner: str = "unknown",
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> AsyncIterator[Lease]:
        """
        The only way GPU work should be done:

            async with arbiter.lease(vram_mb=9000, model="qwen3:8b") as l:
                ...call Ollama...

        The lease is released even if the body raises or the task is cancelled.
        """
        acquired = await self.acquire(
            vram_mb=vram_mb,
            lease_type=lease_type,
            owner=owner,
            model=model,
            timeout_s=timeout_s,
        )
        try:
            yield acquired
        finally:
            await self.release(acquired)

    # -- failure handling --------------------------------------------------

    async def note_oom(self, *, model: str | None = None) -> None:
        """
        Called when an inference fails with an out-of-memory error.

        Drops the concurrency ceiling for a cooldown window. The caller is
        expected to retry the request SEQUENTIALLY once — never in parallel,
        which would reproduce the OOM immediately.
        """
        async with self._cond:
            self._oom_count += 1
            self._stats["ooms"] += 1
            self._oom_until = time.monotonic() + self.cfg.oom_cooldown_s
            log.error(
                "GPU OOM reported (model=%s, total so far=%d). Concurrency reduced to %d "
                "for %.0fs.",
                model,
                self._oom_count,
                self.cfg.oom_cooldown_concurrency,
                self.cfg.oom_cooldown_s,
            )
            self.invalidate_reading()
            self._cond.notify_all()

    async def _reaper(self) -> None:
        """
        Force-release leases that outlived their TTL.

        A crashed or cancelled holder that never released would otherwise
        deadlock the card permanently. Expiry is always a bug somewhere, so it
        is logged at ERROR with the holder's identity.
        """
        interval = max(1.0, min(15.0, self.cfg.lease_ttl_s / 10))
        try:
            while not self._stopping:
                await asyncio.sleep(interval)
                expired: list[Lease] = []
                async with self._cond:
                    for lid, l in list(self._leases.items()):
                        if l.expires_in_s() <= 0:
                            expired.append(l)
                            del self._leases[lid]
                            l.released = True
                    if expired:
                        self._stats["expired_leases"] += len(expired)
                        self.invalidate_reading()
                        self._cond.notify_all()
                for l in expired:
                    log.error(
                        "lease %s EXPIRED after %.0fs (type=%s model=%s owner=%s) — "
                        "force-released. The holder did not release it: this is a bug.",
                        l.lease_id,
                        l.held_for_s(),
                        l.lease_type.value,
                        l.model,
                        l.owner,
                    )
        except asyncio.CancelledError:
            raise

    # -- snapshot for monitoring / dashboard -------------------------------

    def snapshot(self) -> dict:
        reading = self._reading_now()
        base = {
            "available": bool(reading and reading.available),
            "reserve_mb": self.cfg.reserve_mb,
            "admitted_vram_mb": self._committed_mb(),
            "queue_depth": self._queue_depth,
            "concurrency_limit": self.effective_concurrency(),
            "in_oom_cooldown": self.in_oom_cooldown,
            "exclusive_waiting": self._exclusive_waiting,
            "degraded": self.degraded,
            "leases": [l.model_dump() for l in self.leases_info()],
            "stats": self.stats(),
        }
        if reading is None:
            base["error"] = "gpu management disabled (gpu.enabled=false)"
            return base
        if not reading.available:
            base["error"] = reading.error
            return base
        base.update(
            {
                "name": reading.name,
                "vram_total_mb": reading.vram_total_mb,
                "vram_used_mb": reading.vram_used_mb,
                "vram_free_mb": reading.vram_free_mb,
                "utilization_pct": reading.utilization_pct,
                "temperature_c": reading.temperature_c,
                "power_w": reading.power_w,
                "power_limit_w": reading.power_limit_w,
                "compute_capability": reading.compute_capability,
                "driver_version": reading.driver_version,
                "processes_supported": reading.processes_supported,
                "foreign_vram_mb": reading.foreign_vram_mb(),
                "processes": reading.processes,
            }
        )
        return base
