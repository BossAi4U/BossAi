"""
BOSS AI MODEL V8 — monitoring
Build By Ali Raja

Section 15. Real values only. Every number here comes from NVML, psutil, or
the engine's own counters. Nothing is hardcoded, and a metric that cannot be
read is reported as None so the dashboard can show "—" rather than a
convincing zero.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections import deque
from typing import Any

from app.config import MonitoringCfg

log = logging.getLogger("boss.monitoring")

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

try:
    from prometheus_client import (
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    _PROM = True
except ImportError:  # pragma: no cover
    _PROM = False


class Metrics:
    """Prometheus metrics, with a no-op fallback if the library is absent."""

    def __init__(self) -> None:
        self.enabled = _PROM
        if not _PROM:
            log.info("prometheus_client not installed; /metrics will be unavailable")
            return
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "boss_requests_total", "Requests handled",
            ["mode", "path", "class", "outcome"], registry=self.registry,
        )
        self.latency = Histogram(
            "boss_request_seconds", "End-to-end request latency",
            ["mode", "path"],
            buckets=(0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300),
            registry=self.registry,
        )
        self.model_latency = Histogram(
            "boss_model_seconds", "Per-model inference latency", ["model", "role"],
            buckets=(0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300),
            registry=self.registry,
        )
        self.model_errors = Counter(
            "boss_model_errors_total", "Per-model failures", ["model", "status"],
            registry=self.registry,
        )
        self.synthesis = Counter(
            "boss_synthesis_total", "Synthesis outcomes", ["status"], registry=self.registry
        )
        self.cache_events = Counter(
            "boss_cache_total", "Cache hits and misses", ["kind"], registry=self.registry
        )
        self.gpu_vram_used = Gauge(
            "boss_gpu_vram_used_mb", "GPU VRAM in use", registry=self.registry
        )
        self.gpu_vram_total = Gauge(
            "boss_gpu_vram_total_mb", "GPU VRAM total", registry=self.registry
        )
        self.gpu_util = Gauge(
            "boss_gpu_utilization_pct", "GPU utilization", registry=self.registry
        )
        self.gpu_temp = Gauge(
            "boss_gpu_temperature_c", "GPU temperature", registry=self.registry
        )
        self.gpu_leases = Gauge(
            "boss_gpu_leases", "Active GPU leases", ["type"], registry=self.registry
        )
        self.queue_depth = Gauge(
            "boss_queue_depth", "Jobs waiting", registry=self.registry
        )
        self.jobs_active = Gauge(
            "boss_jobs_active", "Jobs running", registry=self.registry
        )

    def render(self) -> bytes:
        if not self.enabled:
            return b"# prometheus_client is not installed on this server\n"
        return generate_latest(self.registry)

    # guarded helpers so callers never need to check .enabled
    def note_request(self, *, mode, path, cls, outcome, seconds) -> None:
        if not self.enabled:
            return
        with contextlib.suppress(Exception):
            self.requests.labels(mode, path, cls, outcome).inc()
            self.latency.labels(mode, path).observe(seconds)

    def note_model(self, *, model, role, seconds, status) -> None:
        if not self.enabled:
            return
        with contextlib.suppress(Exception):
            if status in ("ok", "truncated"):
                self.model_latency.labels(model, role).observe(seconds)
            else:
                self.model_errors.labels(model, status).inc()

    def note_synthesis(self, status: str) -> None:
        if not self.enabled:
            return
        with contextlib.suppress(Exception):
            self.synthesis.labels(status).inc()

    def note_cache(self, kind: str) -> None:
        if not self.enabled:
            return
        with contextlib.suppress(Exception):
            self.cache_events.labels(kind).inc()


class SystemMonitor:
    """
    Samples GPU and host metrics on a timer and keeps a short rolling history
    for the dashboard's sparklines.
    """

    def __init__(
        self,
        cfg: MonitoringCfg,
        *,
        arbiter=None,
        queue=None,
        registry=None,
        metrics: Metrics | None = None,
    ) -> None:
        self.cfg = cfg
        self.arbiter = arbiter
        self.queue = queue
        self.registry = registry
        self.metrics = metrics
        self.started_at = time.time()
        self._task: asyncio.Task | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=cfg.history_points)
        self._proc = psutil.Process(os.getpid()) if psutil else None

    async def start(self) -> None:
        if not self.cfg.metrics_enabled:
            return
        self._task = asyncio.create_task(self._loop(), name="system-monitor")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    @property
    def uptime_s(self) -> float:
        return round(time.time() - self.started_at, 1)

    async def _loop(self) -> None:
        try:
            while True:
                try:
                    self._sample()
                except Exception:
                    log.debug("monitor sample failed", exc_info=True)
                await asyncio.sleep(self.cfg.sample_interval_s)
        except asyncio.CancelledError:
            raise

    def _sample(self) -> None:
        point: dict[str, Any] = {"t": time.time()}
        gpu = self.arbiter.snapshot() if self.arbiter else {}
        if gpu.get("available"):
            point["vram_used_mb"] = gpu.get("vram_used_mb")
            point["vram_total_mb"] = gpu.get("vram_total_mb")
            point["gpu_util"] = gpu.get("utilization_pct")
            point["gpu_temp"] = gpu.get("temperature_c")
            point["gpu_power_w"] = gpu.get("power_w")
            if self.metrics and self.metrics.enabled:
                with contextlib.suppress(Exception):
                    self.metrics.gpu_vram_used.set(gpu.get("vram_used_mb") or 0)
                    self.metrics.gpu_vram_total.set(gpu.get("vram_total_mb") or 0)
                    if gpu.get("utilization_pct") is not None:
                        self.metrics.gpu_util.set(gpu["utilization_pct"])
                    if gpu.get("temperature_c") is not None:
                        self.metrics.gpu_temp.set(gpu["temperature_c"])
                    shared = sum(1 for l in gpu.get("leases", []) if l.get("lease_type") == "SHARED")
                    excl = sum(1 for l in gpu.get("leases", []) if l.get("lease_type") == "EXCLUSIVE")
                    self.metrics.gpu_leases.labels("SHARED").set(shared)
                    self.metrics.gpu_leases.labels("EXCLUSIVE").set(excl)

        if psutil is not None:
            point["cpu_pct"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            point["ram_used_mb"] = int(vm.used / 2**20)
            point["ram_total_mb"] = int(vm.total / 2**20)
            point["ram_pct"] = vm.percent

        if self.queue is not None:
            point["queue_depth"] = self.queue.depth()
            point["jobs_active"] = self.queue.active()
            if self.metrics and self.metrics.enabled:
                with contextlib.suppress(Exception):
                    self.metrics.queue_depth.set(point["queue_depth"])
                    self.metrics.jobs_active.set(point["jobs_active"])

        self._history.append(point)

    # -- the dashboard payload --------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        gpu = self.arbiter.snapshot() if self.arbiter else {"available": False}

        host: dict[str, Any] = {}
        if psutil is not None:
            vm = psutil.virtual_memory()
            host = {
                "cpu_pct": psutil.cpu_percent(interval=None),
                "cpu_count": psutil.cpu_count(),
                "ram_used_mb": int(vm.used / 2**20),
                "ram_total_mb": int(vm.total / 2**20),
                "ram_pct": vm.percent,
                "load_avg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            }
            with contextlib.suppress(Exception):
                du = psutil.disk_usage(str(getattr(self.registry, "data_dir", "/")))
                host["disk_free_gb"] = round(du.free / 2**30, 1)
                host["disk_total_gb"] = round(du.total / 2**30, 1)
            if self._proc is not None:
                with contextlib.suppress(Exception):
                    host["process_rss_mb"] = int(self._proc.memory_info().rss / 2**20)
        else:
            host = {"error": "psutil is not installed; host metrics unavailable"}

        models: list[dict[str, Any]] = []
        if self.registry is not None:
            for info in self.registry.list_info():
                st = self.registry.stats.get(info.name)
                models.append(
                    {
                        "name": info.name,
                        "roles": info.roles,
                        "loaded": info.loaded,
                        "est_vram_mb": info.est_vram_mb,
                        "measured_vram_mb": info.measured_vram_mb,
                        "requests": info.requests,
                        "errors": info.errors,
                        "error_rate": st.error_rate if st else 0.0,
                        "p50_ms": info.p50_ms,
                        "p95_ms": info.p95_ms,
                    }
                )

        jobs: dict[str, Any] = {}
        if self.queue is not None:
            jobs = {
                "backend": self.queue.backend,
                "depth": self.queue.depth(),
                "active": self.queue.active(),
                "stats": dict(self.queue.stats),
                "recent": [j.model_dump() for j in self.queue.list_jobs(limit=15)],
            }

        return {
            "uptime_s": self.uptime_s,
            "build_by": "Ali Raja",
            "gpu": gpu,
            "host": host,
            "models": models,
            "jobs": jobs,
            "history": list(self._history),
        }
