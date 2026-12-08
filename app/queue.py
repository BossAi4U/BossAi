"""
BOSS AI MODEL V8 — job queue
Build By Ali Raja

Section 7.2. Everything that takes minutes goes through here: video and image
generation, debate rounds, model measurement, agent runs, training jobs.

Redis when it is reachable, in-process otherwise — discovery never confirmed
Redis exists on this server, and the engine must still work without it.

Cancellation is real: it cancels the asyncio task, which propagates
CancelledError into the HTTP call and releases the GPU lease. A job marked
"cancelled" that is still burning GPU would be worse than no cancel button.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.config import QueueCfg
from app.schemas import JobInfo, JobStatus

log = logging.getLogger("boss.queue")

JobHandler = Callable[["Job"], Awaitable[Any]]


@dataclass
class Job:
    job_id: str
    kind: str
    payload: dict[str, Any]
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    current_step: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    user_id: str | None = None
    priority: int = 5  # lower runs first
    _task: asyncio.Task | None = field(default=None, repr=False, compare=False)
    _steps_total: int = 0
    _steps_done: int = 0

    def elapsed_s(self) -> float:
        end = self.finished_at or time.time()
        return round(end - (self.started_at or self.created_at), 2)

    def eta_s(self) -> float | None:
        if self.progress <= 0 or self.status != JobStatus.RUNNING:
            return None
        spent = self.elapsed_s()
        return round(spent / self.progress - spent, 1)

    def set_progress(self, fraction: float, step: str | None = None) -> None:
        self.progress = max(0.0, min(1.0, float(fraction)))
        if step:
            self.current_step = step

    def begin_steps(self, total: int) -> None:
        self._steps_total = max(1, total)
        self._steps_done = 0

    def step_done(self, step_name: str | None = None) -> None:
        self._steps_done += 1
        self.set_progress(self._steps_done / self._steps_total, step_name)

    def add_artifact(self, path: str, kind: str, size_bytes: int = 0, **extra) -> None:
        self.artifacts.append(
            {"path": path, "kind": kind, "size_bytes": size_bytes, **extra}
        )

    def info(self) -> JobInfo:
        return JobInfo(
            job_id=self.job_id,
            kind=self.kind,
            status=self.status,
            progress=round(self.progress, 3),
            current_step=self.current_step,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            elapsed_s=self.elapsed_s(),
            eta_s=self.eta_s(),
            result=self.result,
            error=self.error,
            artifacts=self.artifacts,
        )

    def to_json(self) -> str:
        d = self.info().model_dump()
        d["payload"] = self.payload
        d["user_id"] = self.user_id
        return json.dumps(d, default=str)


class JobQueue:
    def __init__(self, cfg: QueueCfg, *, redis_client: Any | None = None) -> None:
        self.cfg = cfg
        self.redis = redis_client
        self.handlers: dict[str, JobHandler] = {}
        self.jobs: dict[str, Job] = {}
        self._pending: asyncio.PriorityQueue | None = None
        self._workers: list[asyncio.Task] = []
        self._seq = 0
        self._stopping = False
        self.stats = {"submitted": 0, "done": 0, "failed": 0, "cancelled": 0, "rejected": 0}

    @property
    def backend(self) -> str:
        return "redis" if self.redis is not None else "memory"

    def register(self, kind: str, handler: JobHandler) -> None:
        self.handlers[kind] = handler

    async def start(self) -> None:
        self._pending = asyncio.PriorityQueue()
        self._stopping = False
        for i in range(self.cfg.workers):
            self._workers.append(
                asyncio.create_task(self._worker(i), name=f"job-worker-{i}")
            )
        log.info("job queue started: %d worker(s), backend=%s", self.cfg.workers, self.backend)

    async def stop(self) -> None:
        self._stopping = True
        for j in self.jobs.values():
            if j._task and not j._task.done():
                j._task.cancel()
        for w in self._workers:
            w.cancel()
        for w in self._workers:
            try:
                await w
            except asyncio.CancelledError:
                pass
        self._workers.clear()

    # -- submit / inspect / cancel ----------------------------------------

    async def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        user_id: str | None = None,
        priority: int = 5,
        job_id: str | None = None,
    ) -> Job:
        if kind not in self.handlers:
            raise ValueError(f"no handler registered for job kind '{kind}'")
        queued = sum(1 for j in self.jobs.values() if j.status == JobStatus.QUEUED)
        if queued >= self.cfg.max_queued:
            self.stats["rejected"] += 1
            raise RuntimeError(
                f"the queue is full ({queued} jobs waiting). Try again shortly."
            )
        job = Job(
            job_id=job_id or uuid.uuid4().hex[:16],
            kind=kind,
            payload=payload,
            user_id=user_id,
            priority=priority,
        )
        self.jobs[job.job_id] = job
        self.stats["submitted"] += 1
        self._seq += 1
        assert self._pending is not None, "JobQueue.start() was never called"
        await self._pending.put((priority, self._seq, job.job_id))
        await self._persist(job)
        log.info("job %s submitted (kind=%s, priority=%d)", job.job_id, kind, priority)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    async def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if job.status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED):
            return False
        job.status = JobStatus.CANCELLED
        job.finished_at = time.time()
        job.error = "cancelled by request"
        if job._task and not job._task.done():
            # This is the part that matters: cancelling the task propagates
            # into the in-flight HTTP call and releases the GPU lease.
            job._task.cancel()
        self.stats["cancelled"] += 1
        await self._persist(job)
        log.info("job %s cancelled", job_id)
        return True

    def list_jobs(self, *, status: JobStatus | None = None, limit: int = 100) -> list[JobInfo]:
        items = sorted(self.jobs.values(), key=lambda j: -j.created_at)
        if status:
            items = [j for j in items if j.status == status]
        return [j.info() for j in items[:limit]]

    def depth(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status == JobStatus.QUEUED)

    def active(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status == JobStatus.RUNNING)

    # -- worker ------------------------------------------------------------

    async def _worker(self, index: int) -> None:
        assert self._pending is not None
        while not self._stopping:
            try:
                _prio, _seq, job_id = await self._pending.get()
            except asyncio.CancelledError:
                raise
            job = self.jobs.get(job_id)
            if job is None or job.status != JobStatus.QUEUED:
                continue

            handler = self.handlers.get(job.kind)
            if handler is None:
                job.status = JobStatus.FAILED
                job.error = f"no handler for kind '{job.kind}'"
                job.finished_at = time.time()
                self.stats["failed"] += 1
                continue

            job.status = JobStatus.RUNNING
            job.started_at = time.time()
            await self._persist(job)

            async def run() -> None:
                result = await handler(job)
                job.result = result if isinstance(result, dict) else {"value": result}

            job._task = asyncio.create_task(run(), name=f"job:{job.job_id}")
            try:
                await job._task
                if job.status != JobStatus.CANCELLED:
                    job.status = JobStatus.DONE
                    job.progress = 1.0
                    self.stats["done"] += 1
            except asyncio.CancelledError:
                if job.status != JobStatus.CANCELLED:
                    job.status = JobStatus.CANCELLED
                    job.error = "cancelled"
                    self.stats["cancelled"] += 1
                log.info("job %s was cancelled mid-flight", job.job_id)
                if self._stopping:
                    raise
            except Exception as e:  # noqa: BLE001 - one bad job must not kill the worker
                job.status = JobStatus.FAILED
                job.error = f"{type(e).__name__}: {e}"
                self.stats["failed"] += 1
                log.exception("job %s failed", job.job_id)
            finally:
                job.finished_at = time.time()
                job._task = None
                await self._persist(job)
                self._sweep()

    def _sweep(self) -> None:
        """Expire finished jobs past their TTL so memory does not grow forever."""
        now = time.time()
        for jid in list(self.jobs):
            j = self.jobs[jid]
            if j.finished_at and now - j.finished_at > self.cfg.job_ttl_s:
                del self.jobs[jid]

    async def _persist(self, job: Job) -> None:
        """
        Best-effort snapshot to Redis so a restart does not lose job history.
        Resuming interrupted work is a Phase 4 concern, with the agent layer.
        """
        if self.redis is None:
            return
        try:
            await self.redis.set(
                f"boss:job:{job.job_id}", job.to_json(), ex=self.cfg.job_ttl_s
            )
        except Exception as e:
            log.warning("redis persist failed for job %s: %s", job.job_id, e)
            self.redis = None


async def make_redis(cfg: QueueCfg):
    """
    Returns a connected async Redis client, or None.

    `backend: auto` means "use Redis if it is actually there", which is the only
    sane default when we were never told whether it is installed.
    """
    if cfg.backend == "memory":
        return None
    try:
        import redis.asyncio as aioredis
    except ImportError:
        if cfg.backend == "redis":
            raise RuntimeError(
                "queue.backend is 'redis' but the redis package is not installed. "
                "Install it (pip install redis) or set queue.backend to 'auto'."
            )
        log.info("redis package not installed; using the in-process queue and cache")
        return None

    try:
        client = aioredis.from_url(cfg.redis_url, decode_responses=True)
        await asyncio.wait_for(client.ping(), timeout=3.0)
        log.info("redis connected at %s", cfg.redis_url)
        return client
    except Exception as e:
        if cfg.backend == "redis":
            raise RuntimeError(
                f"queue.backend is 'redis' but {cfg.redis_url} is not reachable: {e}"
            ) from e
        log.info(
            "redis not reachable at %s (%s); using the in-process queue and cache. "
            "This is fine for a single worker.",
            cfg.redis_url,
            type(e).__name__,
        )
        return None
