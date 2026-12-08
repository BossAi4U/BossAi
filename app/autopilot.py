"""
BOSS AI MODEL V8 — autopilot
Build By Ali Raja

Run the installer once; the rest happens on its own.

This is the background worker that does the chores a human would otherwise
have to remember: measuring each model's real VRAM, noticing that ComfyUI or
Docker appeared, running the first evaluation, refreshing the training dataset
report, and sweeping expired state.

Two rules shape everything here
-------------------------------
1. **Chores wait for an idle GPU.** The card belongs to the user's requests and
   to their video system. A maintenance task that makes a chat request slow has
   made the system worse, not better, however useful the task is.

2. **Nothing irreversible, nothing that costs money, nothing that needs
   judgement.** The autopilot never pulls a model (a download onto someone's
   disk is their decision), never trains, and never applies a routing change
   the eval recommended — it reports the recommendation and leaves the call to
   a human.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

log = logging.getLogger("boss.autopilot")


@dataclass
class Chore:
    name: str
    description: str
    run: Callable[[], Awaitable[dict[str, Any]]]
    # how long the GPU must have been idle before this may start
    needs_idle_s: float = 0.0
    # minimum gap between runs; 0 = run once and never again
    every_s: float = 0.0
    once: bool = False

    last_run: float | None = None
    last_result: dict[str, Any] | None = None
    last_error: str | None = None
    runs: int = 0
    skipped_reason: str | None = None

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "runs": self.runs,
            "last_run": self.last_run,
            "last_result": self.last_result,
            "last_error": self.last_error,
            "skipped_reason": self.skipped_reason,
            "once": self.once,
            "every_s": self.every_s or None,
            "needs_idle_s": self.needs_idle_s or None,
        }


class Autopilot:
    def __init__(self, engine) -> None:
        self.engine = engine
        self.cfg = engine.settings.autopilot
        self.chores: list[Chore] = []
        self._task: asyncio.Task | None = None
        self._stop = False
        self.started_at: float | None = None
        self.ticks = 0
        self._last_busy = time.monotonic()
        self.state_path = engine.settings.data_dir / "autopilot_state.json"
        self._done_once: set[str] = set()
        self._load_state()
        self._build()

    # -- persistence: a "once" chore must stay done across restarts --------

    def _load_state(self) -> None:
        try:
            if self.state_path.exists():
                data = json.loads(self.state_path.read_text("utf-8"))
                self._done_once = set(data.get("done_once") or [])
        except Exception as e:
            log.warning("could not read autopilot state: %s", e)

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"done_once": sorted(self._done_once)}, indent=2), "utf-8")
            tmp.replace(self.state_path)
        except Exception as e:
            log.warning("could not write autopilot state: %s", e)

    # -- idleness ----------------------------------------------------------

    def _gpu_busy(self) -> bool:
        """
        Busy means: our own leases, queued work, or ANOTHER process on the card.
        That last one matters most — the user's video system must never find
        itself competing with a maintenance chore.
        """
        try:
            snap = self.engine.arbiter.snapshot()
        except Exception:
            return True  # cannot tell -> assume busy, which is the safe way to be wrong
        if snap.get("leases"):
            return True
        if (snap.get("queue_depth") or 0) > 0 or (snap.get("exclusive_waiting") or 0) > 0:
            return True
        if self.engine.queue.active() or self.engine.queue.depth():
            return True
        if (snap.get("foreign_vram_mb") or 0) > self.engine.settings.gpu.foreign_process_block_mb:
            return True
        return False

    def idle_for_s(self) -> float:
        return max(0.0, time.monotonic() - self._last_busy)

    # -- the chores --------------------------------------------------------

    def _build(self) -> None:
        c = self.cfg
        e = self.engine

        # 1 ── measure real VRAM, one model at a time ----------------------
        async def measure_vram() -> dict[str, Any]:
            unmeasured = [
                i.name for i in e.registry.list_info()
                if i.measured_vram_mb is None and i.enabled
                and "embed" not in i.name.lower()
            ]
            if not unmeasured:
                return {"done": True, "note": "every model has been measured"}
            if not e.arbiter.probe.available:
                return {"skipped": "the GPU is not readable, so a measurement would be invented"}

            name = unmeasured[0]      # one per tick: each takes an EXCLUSIVE lease
            log.info("autopilot: measuring %s (%d left after this)", name, len(unmeasured) - 1)
            measured = await e.registry.measure_model(name)
            return {
                "model": name,
                "measured_vram_mb": measured,
                "remaining": len(unmeasured) - 1,
                "note": None if measured else "could not measure; the estimate stands",
            }

        # 2 ── notice that a runtime appeared ------------------------------
        async def reprobe() -> dict[str, Any]:
            before = {k: v["available"] for k, v in e.media.capabilities().items()}
            sandbox_before = e.sandbox.status.available
            await e.media.probe_all()
            if e.settings.agent.enabled:
                await e.sandbox.probe()
                if e.tools is not None:
                    pass  # the registry reads the sandbox status live
            after = {k: v["available"] for k, v in e.media.capabilities().items()}
            changed = {k: after[k] for k in after if after[k] != before.get(k)}
            if e.sandbox.status.available != sandbox_before:
                changed["code_execution"] = e.sandbox.status.available
            if changed:
                log.info("autopilot: capabilities changed: %s", changed)
            return {"changed": changed or None,
                    "available": sorted(k for k, v in after.items() if v)}

        # 3 ── re-discover models, so an `ollama pull` is picked up ---------
        async def rediscover() -> dict[str, Any]:
            before = set(e.registry.models)
            await e.registry.discover()
            after = set(e.registry.models)
            added, removed = sorted(after - before), sorted(before - after)
            if added or removed:
                log.info("autopilot: models changed — added %s, removed %s", added, removed)
            return {"added": added or None, "removed": removed or None, "total": len(after)}

        # 4 ── the first evaluation ----------------------------------------
        async def first_eval() -> dict[str, Any]:
            filled = [n for n in e.registry.roles.values() if n]
            if len(set(filled)) < 2:
                return {"skipped": "fewer than two distinct models are available to compare"}
            report = e.settings.base_dir / "eval" / "report.md"
            if report.exists():
                return {"skipped": "an evaluation has already been run"}

            log.warning(
                "autopilot: starting the first evaluation (quick). This uses the GPU "
                "for several minutes, and only runs because the card has been idle."
            )
            script = e.settings.base_dir / "eval.sh"
            if not script.is_file():
                return {"skipped": "eval.sh is not present"}
            proc = await asyncio.create_subprocess_exec(
                "bash", str(script), "--quick", "--modes", "standard,collective",
                cwd=str(e.settings.base_dir),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            try:
                out, _ = await asyncio.wait_for(
                    proc.communicate(), timeout=c.first_eval_timeout_s
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {"error": f"the evaluation exceeded {c.first_eval_timeout_s:.0f}s and was stopped"}

            tail = out.decode("utf-8", "replace")[-1200:]
            ok = report.exists()
            verdict = None
            if ok:
                try:
                    body = report.read_text("utf-8")
                    for line in body.splitlines():
                        if line.startswith("- OVERALL"):
                            verdict = line[2:].strip()
                            break
                except Exception:
                    pass
                log.warning("autopilot: first evaluation finished. %s", verdict or "see eval/report.md")
            return {"completed": ok, "verdict": verdict,
                    "note": "The report is advice, not a change — no routing was altered.",
                    "tail": tail if not ok else None}

        # 5 ── refresh the training dataset report -------------------------
        async def dataset_report() -> dict[str, Any]:
            report, train, test = await asyncio.to_thread(e.dataset.build)
            return {"interactions": report.total_interactions,
                    "promoted": report.promoted, "train": report.train,
                    "test": report.test, "ready": report.ready,
                    "verdict": report.verdict}

        # 6 ── housekeeping -------------------------------------------------
        async def housekeeping() -> dict[str, Any]:
            swept = e.workspaces.sweep() if e.workspaces else 0
            return {"workspaces_swept": swept,
                    "jobs_tracked": len(e.queue.jobs)}

        if c.measure_vram:
            self.chores.append(Chore(
                "measure_vram",
                "Measure each model's real VRAM footprint, one at a time, so admission "
                "stops relying on estimates.",
                measure_vram, needs_idle_s=c.idle_before_measure_s,
                every_s=c.measure_interval_s))
        if c.reprobe_runtimes:
            self.chores.append(Chore(
                "reprobe_runtimes",
                "Notice when ComfyUI, Docker or a TTS engine appears, so a capability "
                "turns on without anyone re-running a command.",
                reprobe, every_s=c.reprobe_interval_s))
        if c.rediscover_models:
            self.chores.append(Chore(
                "rediscover_models",
                "Pick up a model you pulled yourself, without a restart.",
                rediscover, every_s=c.rediscover_interval_s))
        if c.first_eval:
            self.chores.append(Chore(
                "first_eval",
                "Run the evaluation once, on an idle GPU, to answer whether collective "
                "mode actually beats a single model.",
                first_eval, needs_idle_s=c.idle_before_eval_s, once=True))
        if c.dataset_report:
            self.chores.append(Chore(
                "dataset_report",
                "Rebuild the training dataset report so you can see Track B filling up.",
                dataset_report, every_s=c.dataset_interval_s))
        self.chores.append(Chore(
            "housekeeping",
            "Expire old workspaces and finished jobs.",
            housekeeping, every_s=3600.0))

    # -- loop --------------------------------------------------------------

    async def start(self) -> None:
        if not self.cfg.enabled:
            log.info("autopilot is disabled by config")
            return
        self.started_at = time.time()
        self._stop = False
        self._task = asyncio.create_task(self._loop(), name="autopilot")
        log.info(
            "autopilot on: %d chore(s) — %s",
            len(self.chores), ", ".join(c.name for c in self.chores),
        )

    async def stop(self) -> None:
        self._stop = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        # Let the engine settle, and let a human send the first request before
        # any chore touches the card.
        await asyncio.sleep(self.cfg.startup_delay_s)
        try:
            while not self._stop:
                self.ticks += 1
                busy = self._gpu_busy()
                if busy:
                    self._last_busy = time.monotonic()

                idle = self.idle_for_s()
                for chore in self.chores:
                    if self._stop:
                        break
                    if not self._due(chore, idle):
                        continue
                    await self._run_chore(chore)

                await asyncio.sleep(self.cfg.tick_interval_s)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("autopilot loop crashed; it will not run again this session")

    def _due(self, chore: Chore, idle: float) -> bool:
        if chore.once and chore.name in self._done_once:
            chore.skipped_reason = "already done (once only)"
            return False
        if chore.needs_idle_s and idle < chore.needs_idle_s:
            chore.skipped_reason = (
                f"waiting for the GPU to be idle for {chore.needs_idle_s:.0f}s "
                f"(currently {idle:.0f}s)"
            )
            return False
        if chore.last_run is not None:
            if chore.once:
                chore.skipped_reason = "already done"
                return False
            if chore.every_s and (time.time() - chore.last_run) < chore.every_s:
                chore.skipped_reason = None
                return False
        chore.skipped_reason = None
        return True

    async def _run_chore(self, chore: Chore) -> None:
        t0 = time.monotonic()
        try:
            result = await chore.run()
            chore.last_result = result
            chore.last_error = None
            chore.runs += 1
            chore.last_run = time.time()
            if chore.once and not result.get("skipped"):
                self._done_once.add(chore.name)
                self._save_state()
            level = logging.INFO if chore.name != "housekeeping" else logging.DEBUG
            log.log(level, "autopilot: %s finished in %.1fs — %s",
                    chore.name, time.monotonic() - t0,
                    json.dumps(result, default=str)[:300])
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one bad chore must not stop the rest
            chore.last_error = f"{type(e).__name__}: {e}"
            chore.last_run = time.time()
            log.warning("autopilot: %s failed: %s", chore.name, chore.last_error)

    # -- status ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.cfg.enabled,
            "running": bool(self._task and not self._task.done()),
            "started_at": self.started_at,
            "ticks": self.ticks,
            "gpu_busy": self._gpu_busy() if self.cfg.enabled else None,
            "gpu_idle_s": round(self.idle_for_s(), 1),
            "chores": [c.status() for c in self.chores],
            "will_never_do": [
                "pull a model — a multi-gigabyte download onto your disk is your decision",
                "train — hours of exclusive GPU time, and promoting the result needs judgement",
                "apply a routing change the eval recommended — it reports, you decide",
                "delete anything of yours",
            ],
        }
