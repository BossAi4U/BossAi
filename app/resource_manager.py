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

More than one GPU
-----------------
With two or more cards (and `BOSS_VIDEO_CARDS` not set to 1) every card runs
its own video engine, so EXCLUSIVE no longer means "the whole GPU" but "one
card": each video job is given a card nobody else is making a video on, and
two jobs render side by side. Chat (SHARED) is never held up by a video:

* while at least one card is free, chat runs there on the GPU as usual;
* while EVERY card is making a video, chat is admitted at once but marked
  `on_cpu` — the Ollama client then asks for `num_gpu: 0`, so the answer comes
  slowly from the CPU instead of pushing a running video out of memory.

A video job that is handed a card where a chat answer may still be running
(Ollama holds memory there) first lets those answers finish; new chat goes
elsewhere meanwhile, so it cannot be starved. With one GPU nothing here
changes: EXCLUSIVE holds the card alone and chat waits, exactly as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterable

from app.config import GpuCfg
from app.gpu_probe import GpuProbe, GpuReading
from app.schemas import LeaseInfo, LeaseType

log = logging.getLogger("boss.arbiter")

# Inside a lease: True when that lease's work must run on the CPU (every card
# is making a video). Outside any lease: None. The Ollama client reads this.
_ON_CPU: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "boss_gpu_on_cpu", default=None
)


def lease_on_cpu() -> bool | None:
    """Whether the lease the current task holds runs on the CPU (None: no lease)."""
    return _ON_CPU.get()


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
    # more than one GPU: the card(s) an EXCLUSIVE lease holds ...
    devices: tuple[int, ...] = ()
    # ... and a SHARED lease admitted while every card makes a video
    cpu: bool = False

    @property
    def device(self) -> int | None:
        """The card this lease holds (None: one-GPU server, or chat)."""
        return self.devices[0] if self.devices else None

    @property
    def expires_at(self) -> float:
        return self.acquired_at + self.ttl_s

    def held_for_s(self) -> float:
        return max(0.0, time.monotonic() - self.acquired_at)

    def expires_in_s(self) -> float:
        return self.expires_at - time.monotonic()


@dataclass
class _Claim:
    """A waiting video job's promise of card(s), on a server with more than one GPU."""

    token: str
    cards: tuple[int, ...] = ()
    wait_for: set[str] = field(default_factory=set)   # chat leases that may be on them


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
        # when the last reclaim for a model started: a waiting request polls every
        # 0.25 s, and freeing the same caches 4 times a second helps nobody
        self._reclaim_at: dict[str | None, float] = {}
        self.reclaim_gap_s = 10.0
        # Set by the engine: async (model) -> MB of that model Ollama holds in VRAM right now
        # (0: not loaded). Ollama keeps a chat model for minutes after its last answer, so the
        # next request for the SAME model would otherwise be counted on top of its own copy and
        # wait for itself until the timeout. Only asked when a request does not fit; a failure
        # means "no credit", the strict old behaviour.
        self.resident_probe = None
        self._resident_cache: dict[str, tuple[float, int]] = {}

        self._oom_until = 0.0
        self._oom_count = 0

        self._reaper_task: asyncio.Task | None = None
        self._stopping = False

        # cache the reading briefly: during an admission storm we would
        # otherwise hammer NVML once per waiter per poll interval
        self._reading: GpuReading | None = None
        self._reading_at = 0.0
        self._reading_max_age_s = 0.20

        # more than one GPU (set in start()): how many cards make videos, which
        # card each waiting video job has been promised, and per-card readings
        self.cards = 1
        self.gpu_count = 1            # the GPUs the machine really has (BOSS_VIDEO_CARDS can use fewer)
        self._reserved: dict[int, str] = {}
        self._card_readings: dict[int, GpuReading] = {}
        self._card_readings_at = 0.0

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
        self.cards = self._count_cards()
        if self.multi:
            log.info(
                "%d GPUs: one video job per card at a time, side by side; chat runs on a "
                "free card, or on the CPU while every card is making a video", self.cards,
            )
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
        self._card_readings = {}

    # -- more than one GPU -------------------------------------------------

    def _count_cards(self) -> int:
        """Cards that make videos: every GPU NVML sees, at most BOSS_VIDEO_CARDS."""
        if not self.cfg.enabled or not self.probe.available:
            return 1
        counter = getattr(self.probe, "device_count", None)
        try:
            n = int(counter()) if callable(counter) else 1
        except Exception:  # noqa: BLE001
            n = 1
        self.gpu_count = max(1, n)
        cap = (os.environ.get("BOSS_VIDEO_CARDS") or "").strip()
        if cap.isdigit() and int(cap) > 0:
            n = min(n, int(cap))
        return max(1, n)

    @property
    def multi(self) -> bool:
        """More than one card makes videos (one job per card, chat never waits)."""
        return self.cards > 1 and self.cfg.enabled

    def card_reading(self, k: int) -> GpuReading:
        """One card's reading, cached as briefly as the main one."""
        now = time.monotonic()
        if now - self._card_readings_at >= self._reading_max_age_s:
            self._card_readings = {}
            self._card_readings_at = now
        r = self._card_readings.get(k)
        if r is None:
            reader = getattr(self.probe, "read_device", None)
            if reader is not None:
                r = reader(k, with_processes=True)
            elif k == 0:
                r = self.probe.read(with_processes=True)
            else:
                r = GpuReading(available=False, index=k, error="this probe reads one GPU only")
            self._card_readings[k] = r
        return r

    def _active(self) -> list[Lease]:
        return [l for l in self._leases.values() if not l.released]

    def busy_cards(self) -> set[int]:
        """Cards a video job holds or has been promised."""
        busy = {d for l in self._active() if l.lease_type == LeaseType.EXCLUSIVE
                for d in l.devices}
        return busy | set(self._reserved)

    def free_cards(self) -> list[int]:
        busy = self.busy_cards()
        return [k for k in range(self.cards) if k not in busy]

    def all_cards_busy(self) -> bool:
        """Every card is making a video, so chat has to use the CPU."""
        return self.multi and not self.free_cards()

    def chat_on_cpu_now(self) -> bool:
        """
        For the Ollama client: run this call on the CPU? Inside a lease the
        lease decides (so a call never lands on a card a video was promised
        after the lease was granted); outside one, the cards' state right now.
        """
        v = _ON_CPU.get()
        if v is not None:
            return v
        return self.all_cards_busy()

    def ollama_on_card(self, k: int) -> int | None:
        """MB of chat models on card k (None: cannot tell)."""
        r = self.card_reading(k)
        if not r.available:
            return None
        return r.ollama_vram_mb()

    def used_mb(self, device: int | None = None) -> int | None:
        """Real VRAM in use now: one card, or every card added up."""
        self.invalidate_reading()
        if self.multi:
            ks = [device] if device is not None else list(range(self.cards))
            rs = [self.card_reading(k) for k in ks]
            if not all(r.available for r in rs):
                return None
            return sum(r.vram_used_mb for r in rs)
        r = self._reading_now()
        return r.vram_used_mb if r is not None and r.available else None

    def _card_blocked(self, k: int) -> str | None:
        """Why a video job must not start on card k right now (None: it may)."""
        r = self.card_reading(k)
        if not r.available:
            return f"cannot read GPU {k} ({r.error})"
        foreign = r.foreign_vram_mb()
        if foreign > self.cfg.foreign_process_block_mb:
            return (f"another process holds {foreign} MB of VRAM on GPU {k} (likely your "
                    "existing video/image system, which has priority) — waiting for it to finish")
        return None

    def _claim_cards(self, claim: "_Claim", devices: list[int] | None,
                     whole: bool) -> tuple[bool, str]:
        """
        EXCLUSIVE admission with more than one card. Caller holds self._cond.

        First a free card is promised to this job (so other jobs pick another
        one, and new chat stops going there); then the chat answers that may be
        running on it are allowed to finish. Only those: chat that starts later
        runs on another card or the CPU, so this job cannot be starved.
        """
        if not claim.cards:
            allowed = [k for k in (range(self.cards) if devices is None else devices)
                       if 0 <= k < self.cards]
            if not allowed:
                return False, "no video engine is running on any GPU"
            busy = self.busy_cards()
            if whole:
                if any(k in busy for k in allowed):
                    return False, "waiting for every GPU to be free"
                options = [tuple(allowed)]
            else:
                free = [k for k in allowed if k not in busy]
                if not free:
                    return False, (f"every GPU is making a video ({len(allowed)} busy) — "
                                   "waiting for one to finish")
                # a card without chat models first (nothing to unload); then the
                # lowest number, so one user's videos keep reusing a warm engine
                free.sort(key=lambda k: (1 if (self.ollama_on_card(k) or 0) > 0 else 0, k))
                options = [(k,) for k in free]
            why = ""
            for cards in options:
                why = next((w for w in (self._card_blocked(k) for k in cards) if w), "")
                if why:
                    continue
                claim.cards = cards
                for k in cards:
                    self._reserved[k] = claim.token
                if any(self.ollama_on_card(k) != 0 for k in cards):
                    claim.wait_for = {l.lease_id for l in self._active()
                                      if l.lease_type == LeaseType.SHARED and not l.cpu}
                break
            else:
                return False, why
        claim.wait_for &= {l.lease_id for l in self._active()}
        if claim.wait_for:
            gpus = ", ".join(str(k) for k in claim.cards)
            return False, (f"letting {len(claim.wait_for)} chat answer(s) on GPU {gpus} "
                           "finish first")
        return True, ""

    @staticmethod
    def _credit_on(r: GpuReading, resident_mb: int) -> int:
        """How much of an already-loaded model's memory sits on this card (never more than
        what Ollama holds there; when NVML cannot tell, never more than the card has in use)."""
        if resident_mb <= 0:
            return 0
        mine = r.ollama_vram_mb()
        return max(0, min(resident_mb, r.vram_used_mb if mine is None else mine))

    async def _resident_credit(self, model: str | None) -> int:
        """
        MB of `model` that Ollama already holds in VRAM (0: unknown or not loaded). Never
        raises and never takes long: it runs while a request waits for admission.
        """
        probe = self.resident_probe
        if probe is None or not model:
            return 0
        now = time.monotonic()
        hit = self._resident_cache.get(model)
        if hit is not None and now < hit[0]:
            return hit[1]
        try:
            mb = max(0, int(await asyncio.wait_for(probe(model), timeout=2.0)))
            keep_for = 1.0
        except Exception as e:  # noqa: BLE001 - a broken probe must only mean "no credit"
            log.debug("could not ask what %s already holds in VRAM: %s", model, e)
            mb, keep_for = 0, 10.0
        if len(self._resident_cache) > 64:
            self._resident_cache = {m: v for m, v in self._resident_cache.items() if v[0] > now}
        self._resident_cache[model] = (now + keep_for, mb)
        return mb

    def _admit_shared_multi(self, vram_mb: int, resident_mb: int = 0) -> tuple[bool, str, bool]:
        """
        SHARED admission with more than one card: (ok, reason, on_cpu).
        Never waits for a video: with every card busy the answer goes to the CPU.
        `resident_mb`: memory of this same model that Ollama already holds (not counted twice).
        """
        limit = self.effective_concurrency()
        if self._shared_count() >= limit:
            extra = " (reduced: OOM cooldown)" if self.in_oom_cooldown else ""
            return False, f"concurrency limit ({limit}) reached{extra}", False
        free = self.free_cards()
        if not free:
            return True, "", True
        # Ollama loads a model onto the card with the most free memory
        best: GpuReading | None = None
        readings: list[GpuReading] = []
        for k in free:
            r = self.card_reading(k)
            if r.available:
                readings.append(r)
            if r.available and (best is None or r.vram_free_mb > best.vram_free_mb):
                best = r
        if best is None or best.vram_total_mb <= 0:
            return True, "", False                      # unreadable: concurrency only
        # What the chat models that hold a lease take, PER CARD: with several cards they sit
        # on different ones, so a new model only has to fit beside the ones on its own card
        # (adding them all up and holding that against one card kept three small models
        # from running side by side on four cards).
        per_card = self._committed_per_card(free)
        committed = sum(per_card.values())
        foreign = best.foreign_vram_mb()
        effective_used = max(best.vram_used_mb, per_card.get(best.index, 0) + foreign)
        for r in sorted(readings, key=lambda x: -x.vram_free_mb):
            if r.vram_total_mb <= 0:
                continue
            used = max(r.vram_used_mb, per_card.get(r.index, 0) + r.foreign_vram_mb())
            if used + vram_mb + self.cfg.reserve_mb <= r.vram_total_mb:
                return True, "", False
        if resident_mb > 0:
            # the model is already loaded: it fits where its own copy sits (that card is
            # usually not the emptiest one), counting that copy once
            for r in readings:
                if r.vram_total_mb <= 0:
                    continue
                used = max(r.vram_used_mb - self._credit_on(r, resident_mb),
                           per_card.get(r.index, 0) + r.foreign_vram_mb())
                if used + vram_mb + self.cfg.reserve_mb <= r.vram_total_mb:
                    return True, "", False
        # Too big for any one card (a 20 GB model on 12 GB cards). Ollama splits such a model
        # over several cards by itself, and it picks the ones with the most free memory, so a
        # card a video is running on (little left) is left alone as long as the FREE cards
        # together can hold the model. It may use every card that makes no video right now.
        too_big_for_one = vram_mb + self.cfg.reserve_mb > max(r.vram_total_mb for r in readings)
        if len(free) >= 2 and too_big_for_one:
            rs = [self.card_reading(k) for k in free]
            if all(r.available and r.vram_total_mb > 0 for r in rs):
                total = sum(r.vram_total_mb for r in rs)
                actual = sum(r.vram_used_mb for r in rs)
                foreign_all = sum(r.foreign_vram_mb() for r in rs)
                credit = min(resident_mb, sum(self._credit_on(r, resident_mb) for r in rs))
                used_all = max(actual - credit, committed + foreign_all)
                reserve = self.cfg.reserve_mb * len(rs)
                if used_all + vram_mb + reserve <= total:
                    return True, "", False
                again = f"; {credit} MB of this model already loaded, counted once" if credit else ""
                return False, (
                    f"VRAM budget: need {vram_mb} MB spread over {len(rs)} GPUs, effective "
                    f"used {used_all} MB (actual {actual}, committed {committed}, foreign "
                    f"{foreign_all}), reserve {reserve} MB, total {total} MB{again}"
                ), False
        return False, (
            f"VRAM budget: need {vram_mb} MB on GPU {best.index}, effective used "
            f"{effective_used} MB (actual {best.vram_used_mb}, committed {committed}, "
            f"foreign {foreign}), reserve {self.cfg.reserve_mb} MB, total "
            f"{best.vram_total_mb} MB"
        ), False

    def _committed_per_card(self, cards: list[int]) -> dict[int, int]:
        """
        Where the chat models that hold a lease probably are, in MB per card. Ollama puts a
        model on the card with the most room left, so the biggest models go first, each onto the
        card with the least already assigned (a model bigger than a card is spread evenly).
        A guess, kept on the careful side: a model is never assumed to sit on a card it would
        not fit.
        """
        per = {k: 0 for k in cards}
        totals = {k: max(1, self.card_reading(k).vram_total_mb) for k in cards}
        if not per:
            return per
        biggest = max(totals.values())
        for lease in sorted((l for l in self._active()
                             if l.lease_type == LeaseType.SHARED and not l.cpu),
                            key=lambda x: -x.vram_mb):
            if lease.vram_mb > biggest:
                share = lease.vram_mb // len(per)
                for k in per:
                    per[k] += share
                continue
            k = max(per, key=lambda c: (totals[c] - per[c], -c))
            per[k] += lease.vram_mb
        return per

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
        # the configured number is per card: every extra card can answer more at once (the
        # memory check still decides whether a model really fits)
        return self.cfg.max_concurrent_inference * (self.cards if self.multi else 1)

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
                gpus=list(l.devices),
                on_cpu=l.cpu,
            )
            for l in self._leases.values()
            if not l.released
        ]

    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    # -- admission ---------------------------------------------------------

    def _can_admit(self, vram_mb: int, lease_type: LeaseType,
                   resident_mb: int = 0) -> tuple[bool, str]:
        """Pure decision function. Caller must hold self._cond.
        `resident_mb`: memory of this same model Ollama already holds (counted once)."""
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
        if self.multi:
            ok, reason, _cpu = self._admit_shared_multi(vram_mb)
            return ok, reason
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
        credit = self._credit_on(reading, resident_mb)
        effective_used = max(reading.vram_used_mb - credit, committed + foreign)
        needed = effective_used + vram_mb + self.cfg.reserve_mb

        if needed > total:
            again = f"; {credit} MB of this model already loaded, counted once" if credit else ""
            return False, (
                f"VRAM budget: need {vram_mb} MB, effective used {effective_used} MB "
                f"(actual {reading.vram_used_mb}, committed {committed}, foreign {foreign}), "
                f"reserve {self.cfg.reserve_mb} MB, total {total} MB{again}"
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
        devices: Iterable[int] | None = None,
        whole: bool = False,
    ) -> Lease:
        """
        Wait for and return a lease. Raises GpuBusyError on timeout.

        Prefer `lease()` (the async context manager) so a lease can never be
        leaked by an early return or an exception.

        More than one GPU only (ignored with one): `devices` limits which cards
        an EXCLUSIVE lease may get (those whose video engine is running);
        `whole=True` takes every card at once (measuring a chat model).
        """
        vram_mb = max(0, int(vram_mb))
        timeout = timeout_s if timeout_s is not None else self.cfg.admission_timeout_s
        deadline = time.monotonic() + timeout
        t0 = time.monotonic()
        last_reason = "unknown"

        is_exclusive = lease_type == LeaseType.EXCLUSIVE
        allowed = None if devices is None else [int(d) for d in devices]
        claim = _Claim(token=uuid.uuid4().hex[:12])

        async with self._cond:
            self._queue_depth += 1
            if is_exclusive:
                self._exclusive_waiting += 1
            try:
                while True:
                    self.invalidate_reading()
                    cpu = False
                    if self.multi and is_exclusive:
                        ok, reason = self._claim_cards(claim, allowed, whole)
                    elif self.multi:
                        ok, reason, cpu = self._admit_shared_multi(vram_mb)
                        if not ok and reason.startswith("VRAM budget"):
                            credit = await self._resident_credit(model)
                            if credit:
                                ok, reason, cpu = self._admit_shared_multi(vram_mb, credit)
                    else:
                        ok, reason = self._can_admit(vram_mb, lease_type)
                        if (not ok and lease_type == LeaseType.SHARED
                                and reason.startswith("VRAM budget")):
                            credit = await self._resident_credit(model)
                            if credit:
                                ok, reason = self._can_admit(vram_mb, lease_type, credit)
                    if ok:
                        lease = Lease(
                            lease_id=claim.token,
                            lease_type=lease_type,
                            vram_mb=0 if cpu else vram_mb,
                            owner=owner,
                            model=model,
                            ttl_s=self.cfg.lease_ttl_s,
                            devices=claim.cards,
                            cpu=cpu,
                        )
                        self._leases[lease.lease_id] = lease
                        for k in claim.cards:
                            self._reserved.pop(k, None)
                        claim.cards = ()
                        waited_ms = int((time.monotonic() - t0) * 1000)
                        self._stats["total_wait_ms"] += waited_ms
                        self._stats[
                            "granted_exclusive" if is_exclusive else "granted_shared"
                        ] += 1
                        log.info(
                            "lease %s granted type=%s model=%s vram=%dMB owner=%s waited=%dms "
                            "active=%d%s%s",
                            lease.lease_id,
                            lease_type.value,
                            model,
                            vram_mb,
                            owner,
                            waited_ms,
                            len([l for l in self._leases.values() if not l.released]),
                            " DEGRADED(no-vram-check)" if self.degraded else "",
                            (f" gpu={','.join(map(str, lease.devices))}" if lease.devices
                             else " ON-CPU(every card is making a video)" if cpu else ""),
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
                # a job that timed out or was cancelled gives its promised card back
                for k in claim.cards:
                    if self._reserved.get(k) == claim.token:
                        del self._reserved[k]
                if is_exclusive:
                    self._exclusive_waiting -= 1
                    self._cond.notify_all()

    def _start_reclaim(self, model: str | None) -> None:
        """
        Ask the engine to free cached VRAM, in the background (the HTTP calls
        must not run under self._cond); the admission loop sees the freed
        memory on its next poll. At most one at a time.
        """
        if self.reclaim is None:
            return
        if self.multi:
            if not self.free_cards():
                return                   # every card is really making a video
        elif self._has_exclusive():
            return                       # a video/image job is really using the GPU
        if self._reclaim_task is not None and not self._reclaim_task.done():
            return
        now = time.monotonic()
        last = self._reclaim_at.get(model)
        if last is not None and now - last < self.reclaim_gap_s:
            return                       # just did this for this model; give it time to take effect
        if len(self._reclaim_at) > 64:
            self._reclaim_at = {m: t for m, t in self._reclaim_at.items()
                                if now - t < self.reclaim_gap_s}
        self._reclaim_at[model] = now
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
        devices: Iterable[int] | None = None,
        whole: bool = False,
    ) -> AsyncIterator[Lease]:
        """
        The only way GPU work should be done:

            async with arbiter.lease(vram_mb=9000, model="qwen3:8b") as l:
                ...call Ollama...

        The lease is released even if the body raises or the task is cancelled.
        While it is held, `lease_on_cpu()` tells the Ollama client whether this
        work runs on the CPU (more than one GPU, every card making a video).
        """
        acquired = await self.acquire(
            vram_mb=vram_mb,
            lease_type=lease_type,
            owner=owner,
            model=model,
            timeout_s=timeout_s,
            devices=devices,
            whole=whole,
        )
        token = _ON_CPU.set(acquired.cpu)
        try:
            yield acquired
        finally:
            try:
                _ON_CPU.reset(token)
            except ValueError:            # closed from another context (a dropped stream)
                pass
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
            # BOSS_VIDEO_CARDS in .env makes BOSS AI use fewer cards than the machine has;
            # say so, so a "24 GB" panel on a 4-card server is never a mystery
            "gpu_count": self.gpu_count,
            "video_cards": self.cards,
            "cards_capped": self.gpu_count > self.cards,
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
        if self.multi:
            self._add_cards(base)
        return base

    def _add_cards(self, base: dict) -> None:
        """More than one GPU: each card on its own, and the totals of all of them."""
        holders: dict[int, Lease] = {}
        for l in self._active():
            if l.lease_type == LeaseType.EXCLUSIVE:
                for d in l.devices:
                    holders[d] = l
        cards, readable = [], []
        for k in range(self.cards):
            r = self.card_reading(k)
            h = holders.get(k)
            state = "video" if h else ("starting a video" if k in self._reserved else "free")
            card = {"index": k, "available": r.available, "state": state,
                    "job": h.model if h else None, "owner": h.owner if h else None}
            if r.available:
                readable.append(r)
                card.update({
                    "name": r.name, "vram_total_mb": r.vram_total_mb,
                    "vram_used_mb": r.vram_used_mb, "vram_free_mb": r.vram_free_mb,
                    "utilization_pct": r.utilization_pct, "temperature_c": r.temperature_c,
                    "power_w": r.power_w, "chat_mb": r.ollama_vram_mb(),
                })
            else:
                card["error"] = r.error
            cards.append(card)
        base["cards"] = cards
        base["chat_on_cpu"] = self.all_cards_busy()
        if not readable:
            return
        names = [r.name or "GPU" for r in readable]
        utils = [r.utilization_pct for r in readable if r.utilization_pct is not None]
        temps = [r.temperature_c for r in readable if r.temperature_c is not None]
        power = [r.power_w for r in readable if r.power_w is not None]
        limits = [r.power_limit_w for r in readable if r.power_limit_w is not None]
        base.update({
            "name": (f"{len(readable)} × {names[0]}" if len(set(names)) == 1
                     else " + ".join(names)),
            "vram_total_mb": sum(r.vram_total_mb for r in readable),
            # a video or picture is made on ONE card, never split over several, so
            # what it has to fit into is the biggest single card, not the sum
            "max_card_vram_mb": max(r.vram_total_mb for r in readable),
            "vram_used_mb": sum(r.vram_used_mb for r in readable),
            "vram_free_mb": sum(r.vram_free_mb for r in readable),
            "utilization_pct": round(sum(utils) / len(utils)) if utils else None,
            "temperature_c": max(temps) if temps else None,
            "power_w": round(sum(power), 1) if power else None,
            "power_limit_w": round(sum(limits), 1) if limits else None,
            "processes_supported": all(r.processes_supported for r in readable),
            "foreign_vram_mb": sum(r.foreign_vram_mb() for r in readable),
            "processes": [{**p, "gpu": r.index} for r in readable for p in r.processes],
        })
