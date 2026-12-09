"""
BOSS AI MODEL V2 — engine
Build By @Ali

The single object that owns the whole pipeline and wires the components
together, so main.py stays a thin HTTP layer and the pipeline can be driven
directly from tests, the eval harness, and job workers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from app.agent.planner import AgentBudget, Executor, Plan, PlanError, Planner, needs_plan
from app.agent.sandbox import Sandbox, SandboxUnavailable
from app.agent.tools import ToolRegistry
from app.agent.workspace import WorkspaceManager
from app.autopilot import Autopilot
from app.cache import ResponseCache
from app.config import Settings, get_models_cfg, get_routing
from app.debate import DebateEngine
from app.gpu_probe import GpuProbe
from app.memory import MemoryStore
from app.model_registry import ModelRegistry
from app.monitoring import Metrics, SystemMonitor
from app.multimodal.audio import SpeechToTextAdapter, TextToSpeechAdapter
from app.multimodal.base import Capability, MultimodalRegistry
from app.multimodal.comfyui_client import ComfyUIClient
from app.multimodal.media import ImageAdapter, VideoAdapter
from app.multimodal.vision import VisionAdapter
from app.video_setup import VideoSetup
from app.ollama_client import OllamaClient, OllamaUnavailableError
from app.orchestrator import Orchestrator
from app.queue import JobQueue, make_redis
from app.resource_manager import GpuArbiter
from app.router import Router
from app.schemas import (
    ChatMode,
    CollectiveChatResponse,
    SpecialistResult,
    SpecialistStatus,
    SynthesisStatus,
    Trace,
    Usage,
)
from app.security import ApiKeyStore, RateLimiter
from app.synthesizer import Synthesizer
from app.training.dataset import DatasetBuilder
from app.training.logger import TrainingLogger

log = logging.getLogger("boss.engine")


def _port_plus(url: str, k: int) -> str:
    """The video engine of card k: the same address as card 0's, port + k."""
    from urllib.parse import urlsplit, urlunsplit
    p = urlsplit(url.rstrip("/"))
    port = (p.port or (443 if p.scheme == "https" else 80)) + k
    return urlunsplit((p.scheme, f"{p.hostname}:{port}", p.path, "", ""))


class Engine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        s = settings

        self.probe = GpuProbe()
        self.arbiter = GpuArbiter(s.gpu, self.probe)
        self.arbiter.reclaim = self._reclaim_vram
        self.arbiter.resident_probe = self._resident_mb
        self.client = OllamaClient(s.ollama)
        # more than one GPU: chat answers on the CPU while every card makes a video
        self.client.cpu_check = self.arbiter.chat_on_cpu_now
        self.client.thinking_model = self._can_skip_thinking
        self.registry = ModelRegistry(
            self.client,
            get_models_cfg(),
            data_dir=s.data_dir,
            arbiter=self.arbiter,
            sequential_only_threshold_mb=s.gpu.sequential_only_threshold_mb,
        )
        self.router = Router(s.router, get_routing(), self.registry, self.client)
        self.orchestrator = Orchestrator(
            s.orchestrator, s.ollama, self.client, self.registry, self.arbiter
        )
        self.synthesizer = Synthesizer(
            s.synthesizer,
            self.client,
            self.registry,
            self.arbiter,
            keep_alive=s.ollama.keep_alive,
            keep_alive_large=s.ollama.keep_alive_large,
        )
        self.debate = DebateEngine(s.debate, self.orchestrator)

        self.redis: Any | None = None
        self.queue = JobQueue(s.queue)
        self.cache = ResponseCache(s.cache)
        self.memory = MemoryStore(s.memory, data_dir=s.data_dir)
        self.metrics = Metrics()
        self.monitor = SystemMonitor(
            s.monitoring,
            arbiter=self.arbiter,
            queue=self.queue,
            registry=self.registry,
            metrics=self.metrics,
        )
        self.keys = ApiKeyStore(s.api_keys)
        self.rate_limiter = RateLimiter(s.security)

        self.autopilot: Autopilot | None = None

        # ---- Track B: collect from day one, train much later ----
        self.training = TrainingLogger(s.data_dir, enabled=s.training.enabled)
        self.dataset = DatasetBuilder(s.data_dir, dedupe_threshold=s.training.dedupe_threshold)

        # ---- agent layer (Phase 4B) ----
        # The sandbox is constructed first and probed before any tool exists,
        # because the tool registry asks it whether code execution is possible.
        self.sandbox = Sandbox(
            image=s.agent.sandbox_image,
            cpus=s.agent.sandbox_cpus,
            memory_mb=s.agent.sandbox_memory_mb,
            default_timeout_s=s.agent.step_timeout_s,
        )
        self.workspaces = WorkspaceManager(
            s.data_dir / "workspaces", ttl_s=s.agent.workspace_ttl_s
        )
        self.tools: ToolRegistry | None = None
        self.planner: Planner | None = None
        self.executor: Executor | None = None

        # ---- multimodal (Phase 4A) ----
        self.media = MultimodalRegistry()
        self.comfy: ComfyUIClient | None = None
        # one video engine per GPU (card -> its client); card 0 is self.comfy
        self.comfy_pool: dict[int, ComfyUIClient] = {}
        self._cards_ready: tuple[float, list[int]] | None = None
        self.video: VideoSetup | None = None
        # extra video models installed from Video Studio (name -> its setup)
        self.video_addons: dict[str, VideoSetup] = {}
        self.studio = None              # app.studio.Studio, set up with multimodal
        self._media_measurements_path = s.data_dir / "media_vram_measurements.json"
        self._media_measurements: dict[str, dict[str, int]] = {}

        self.startup_errors: list[str] = []
        self.started_at = time.time()
        self._ready = False

    # -- lifecycle ---------------------------------------------------------

    async def startup(self) -> None:
        s = self.settings
        for d in (s.data_dir, s.logs_dir):
            Path(d).mkdir(parents=True, exist_ok=True)

        await self.arbiter.start()

        # Ollama: discovered, not assumed. A failure here is recorded and the
        # app still starts, so /health can explain what is wrong instead of the
        # process dying with a traceback nobody sees.
        try:
            await self.client.discover_base_url()
        except OllamaUnavailableError as e:
            self.startup_errors.append(str(e))
            log.error("STARTUP: %s", e)

        await self.registry.discover()
        if self.registry.discovery_error:
            self.startup_errors.append(f"model discovery: {self.registry.discovery_error}")

        # embeddings enable both memory and the semantic cache
        embed_model = self.registry.model_for_role("embedding")
        if embed_model:
            async def embed(texts: list[str]) -> list[list[float]]:
                return await self.client.embed(embed_model, texts)

            self.cache.embed_fn = embed
            self.memory.embed_fn = embed
            if self.settings.cache.semantic_enabled:
                log.info("semantic cache enabled using %s", embed_model)
        else:
            if self.settings.cache.semantic_enabled:
                log.warning(
                    "cache.semantic_enabled is true but no embedding model is "
                    "installed — the semantic layer stays off. Install one: "
                    "ollama pull nomic-embed-text"
                )
            if self.settings.memory.enabled:
                log.warning(
                    "memory.enabled is true but no embedding model is installed — "
                    "memory stays off"
                )

        self.redis = await make_redis(s.queue)
        self.queue.redis = self.redis
        self.cache.redis = self.redis

        self.memory.init()
        await self._setup_multimodal()
        await self._setup_agent()
        # more than one GPU: a worker per card for videos side by side, and one
        # more so other jobs never wait behind them
        if self.arbiter.multi and self.queue.cfg.workers < self.arbiter.cards + 1:
            try:
                self.queue.cfg.workers = self.arbiter.cards + 1
                log.info("job queue: %d workers (one per GPU, plus one)", self.queue.cfg.workers)
            except Exception as e:  # noqa: BLE001
                log.warning("could not raise the job workers for %d GPUs: %s", self.arbiter.cards, e)
        await self.queue.start()
        self._register_job_handlers()
        await self.monitor.start()

        # Autopilot last: it needs the registry, arbiter and queue in place.
        self.autopilot = Autopilot(self)
        await self.autopilot.start()

        self._ready = not self.startup_errors
        log.info(
            "engine started in %.2fs: %d model(s), queue=%s, memory=%s, semantic_cache=%s%s",
            time.time() - self.started_at,
            len(self.registry.models),
            self.queue.backend,
            self.memory.available,
            self.cache.semantic_available,
            f", {len(self.startup_errors)} startup error(s)" if self.startup_errors else "",
        )

    # -- multimodal --------------------------------------------------------

    def _load_media_measurements(self) -> None:
        try:
            if self._media_measurements_path.exists():
                raw = json.loads(self._media_measurements_path.read_text("utf-8"))
                if isinstance(raw, dict):
                    self._media_measurements = {
                        k: {kk: int(vv) for kk, vv in v.items()}
                        for k, v in raw.items() if isinstance(v, dict)
                    }
        except Exception as e:
            log.warning("could not read %s: %s", self._media_measurements_path, e)

    def save_media_measurements(self) -> None:
        try:
            self._media_measurements_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._media_measurements_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._media_measurements, indent=2), "utf-8")
            tmp.replace(self._media_measurements_path)
        except Exception as e:
            log.warning("could not write media measurements: %s", e)

    async def _setup_multimodal(self) -> None:
        s = self.settings
        if not s.multimodal.enabled:
            log.info("multimodal is disabled by config")
            return

        self._load_media_measurements()
        media_out = Path(s.multimodal.output_dir)
        if not media_out.is_absolute():
            media_out = s.base_dir / media_out
        workflows = Path(s.multimodal.workflows_dir)
        if not workflows.is_absolute():
            workflows = s.base_dir / workflows
        media_out.mkdir(parents=True, exist_ok=True)

        # vision runs on the existing Ollama — the cheapest capability
        self.media.register(
            VisionAdapter(self.client, self.registry, self.arbiter,
                          keep_alive=s.ollama.keep_alive)
        )

        self.comfy = ComfyUIClient(
            s.multimodal.comfyui_url,
            workflows_dir=workflows,
            output_dir=media_out,
            poll_interval_s=s.multimodal.comfyui_poll_interval_s,
        )
        # more than one GPU: video.sh runs an engine on every card, card k on
        # the same address with port + k
        self.comfy_pool = {0: self.comfy}
        if self.arbiter.multi:
            for k in range(1, self.arbiter.cards):
                self.comfy_pool[k] = ComfyUIClient(
                    _port_plus(s.multimodal.comfyui_url, k),
                    workflows_dir=workflows,
                    output_dir=media_out,
                    poll_interval_s=s.multimodal.comfyui_poll_interval_s,
                )
            log.info("video engines: %s", ", ".join(
                f"GPU {k} at {c.base_url}" for k, c in self.comfy_pool.items()))
        self.media.register(
            ImageAdapter(self.comfy, self.arbiter, output_dir=media_out,
                         measurements=self._media_measurements.setdefault("image", {}),
                         cards=self)
        )
        self.media.register(
            VideoAdapter(self.comfy, self.arbiter, output_dir=media_out,
                         measurements=self._media_measurements.setdefault("video", {}),
                         before_run=self._free_vram_for_video, cards=self)
        )
        self.video = VideoSetup(s.base_dir, s.multimodal.comfyui_url,
                                on_change=self.media.probe_all)
        self.video_addons = {
            name: VideoSetup(s.base_dir, s.multimodal.comfyui_url, on_change=self.media.probe_all,
                             script=f"{name}.sh", name=name)
            for name in ("ltx", "s2v", "animate")
        }
        try:
            from app.studio.studio import Studio
            self.studio = Studio(self, s.base_dir, media_out, s.multimodal.comfyui_url)
            self.studio.start_auto_resume()     # stories a restart stopped carry on by themselves
        except Exception as e:  # noqa: BLE001 — the studio must never stop the engine
            log.error("Story Studio could not start: %s", e)
        self.media.register(
            SpeechToTextAdapter(self.arbiter,
                                model_size=s.multimodal.whisper_model_size,
                                compute_type=s.multimodal.whisper_compute_type,
                                output_dir=media_out)
        )
        self.media.register(
            TextToSpeechAdapter(self.arbiter, output_dir=media_out,
                                voice_path=s.multimodal.tts_voice_path)
        )
        await self.media.probe_all()

    # -- more than one GPU ---------------------------------------------------

    def comfy_for(self, device: int | None) -> ComfyUIClient | None:
        """The video engine on this card (card 0's for None or an unknown card)."""
        if device is not None and device in self.comfy_pool:
            return self.comfy_pool[device]
        return self.comfy

    async def video_cards_ready(self) -> list[int] | None:
        """
        Cards whose video engine answers right now, so a job is never given a
        card with nothing running on it. None with one GPU (nothing to choose).
        """
        if not self.arbiter.multi or len(self.comfy_pool) < 2:
            return None
        now = time.monotonic()
        if self._cards_ready is not None and now - self._cards_ready[0] < 10.0:
            return list(self._cards_ready[1])
        checks = await asyncio.gather(*(c.reachable() for c in self.comfy_pool.values()))
        ready = [k for k, (ok, _err) in zip(self.comfy_pool, checks) if ok]
        # none answering: behave as with one card (the job reports the real error)
        ready = ready or [0]
        self._cards_ready = (now, ready)
        return list(ready)

    async def _free_vram_for_video(self, devices: tuple[int, ...] = ()) -> None:
        """
        A video needs most of the card. Chat models Ollama keeps resident
        (keep_alive) are unloaded first; they reload on the next chat message.
        With more than one GPU only when a chat model really sits on the card
        the video was given (or that cannot be told) — a chat model on the
        other card stays where it is.
        """
        devices = tuple(devices or ())
        if devices and self.arbiter.multi:
            held = [self.arbiter.ollama_on_card(k) for k in devices]
            if all(h == 0 for h in held):
                log.info("no chat model on GPU %s: nothing to unload for this video",
                         ", ".join(map(str, devices)))
                return
        try:
            loaded = await self.client.loaded_models()
        except Exception as e:  # noqa: BLE001
            log.debug("could not list loaded Ollama models: %s", e)
            return
        for m in loaded:
            name = m.get("name") or m.get("model")
            if not name:
                continue
            try:
                await self.client.unload(name)
                log.info("unloaded %s from VRAM to make room for a video", name)
            except Exception as e:  # noqa: BLE001
                log.warning("could not unload %s: %s", name, e)

    # models that only exist to think out loud: asking them not to think would defeat them
    _ALWAYS_THINKS = ("deepseek-r1", "qwq", "marco-o1", "r1-", "reasoning")

    def _can_skip_thinking(self, model: str) -> bool:
        """
        True for a model Ollama itself reports as having a thinking mode (/api/show
        capabilities) that is a general chat model. Such a model is asked not to think, so
        its answer budget is not spent on thoughts and it cannot come back empty.
        """
        info = self.registry.get(model)
        if info is None or "thinking" not in (info.capabilities or []):
            return False
        return not any(k in model.lower() for k in self._ALWAYS_THINKS)

    async def _resident_mb(self, model: str) -> int:
        """
        MB of `model` Ollama holds in VRAM right now (0: not loaded). The arbiter uses it so a
        chat model still loaded from the last message is not counted twice for the next one.
        """
        def norm(n: str | None) -> str:
            return (n or "").removesuffix(":latest")
        want = norm(model)
        for m in await self.client.loaded_models():
            if want in (norm(m.get("name")), norm(m.get("model"))):
                return int(int(m.get("size_vram") or 0) / 1048576)
        return 0

    async def _reclaim_vram(self, keep: set[str]) -> None:
        """
        A chat model does not fit next to what is cached on the card. The
        arbiter calls this only while no video/image job holds the GPU, so the
        video engine's models are idle cache (--highvram keeps them loaded for
        speed): drop them, and any chat model no request is using. Both come
        back by themselves on the next video / message. With more than one GPU
        only the engines of cards that are not making a video are asked.
        """
        pool = getattr(self, "comfy_pool", None) or {}
        if self.arbiter.multi and len(pool) > 1:
            busy = self.arbiter.busy_cards()
            for k, c in pool.items():
                if k not in busy and await c.free(quiet=True):
                    log.info("asked the video engine on GPU %d to free its cached VRAM "
                             "for a chat model", k)
        else:
            comfy = getattr(self, "comfy", None)
            if comfy is not None and await comfy.free(quiet=True):
                log.info("asked the video engine to free its cached VRAM for a chat model")
        try:
            loaded = await self.client.loaded_models()
        except Exception as e:  # noqa: BLE001
            log.debug("could not list loaded Ollama models: %s", e)
            return
        for m in loaded:
            name = m.get("name") or m.get("model")
            if not name or name in keep:
                continue
            try:
                await self.client.unload(name)
                log.info("unloaded idle %s from VRAM to make room for another model", name)
            except Exception as e:  # noqa: BLE001
                log.warning("could not unload %s: %s", name, e)

    # -- agent -------------------------------------------------------------

    async def _setup_agent(self) -> None:
        s = self.settings
        if not s.agent.enabled:
            log.info("the agent layer is disabled by config")
            return
        # Sandbox BEFORE tools. The registry reports code execution as
        # unavailable unless this probe succeeded, and there is no host
        # fallback — running model-written code on this machine is the thing
        # the sandbox exists to prevent.
        st = await self.sandbox.probe(pull_if_missing=s.agent.pull_sandbox_image)
        if not st.available:
            log.warning(
                "agent code execution DISABLED: %s", st.reason
            )
        self.tools = ToolRegistry(self)
        self.planner = Planner(self, self.tools)
        self.executor = Executor(self, self.tools)
        avail = self.tools.availability()
        usable = [n for n, i in avail.items() if i["available"]]
        log.info("agent ready: %d/%d tool(s) usable (%s)",
                 len(usable), len(avail), ", ".join(sorted(usable)))

    def agent_status(self) -> dict[str, Any]:
        """What /v1/capabilities and the planner both read."""
        if not self.settings.agent.enabled or self.tools is None:
            return {
                "available": False,
                "code_execution": False,
                "reason": "the agent layer is disabled in config/settings.yaml",
                "tools": {},
                "sandbox": self.sandbox.status.to_dict(),
            }
        avail = self.tools.availability()
        usable = [n for n, i in avail.items() if i["available"]]
        sb = self.sandbox.status
        return {
            "available": bool(usable),
            "code_execution": sb.available,
            "reason": None if usable else "no tools are usable",
            "tools": avail,
            "tools_usable": sorted(usable),
            "sandbox": sb.to_dict(),
            "budget": {
                "max_steps": self.settings.agent.max_steps,
                "max_wall_clock_s": self.settings.agent.max_wall_clock_s,
                "max_exclusive_gpu_steps": self.settings.agent.max_exclusive_gpu_steps,
            },
        }

    async def run_agent(self, prompt: str, job, *, force: bool = False) -> dict[str, Any]:
        """
        Plan and execute. Raises nothing the caller cannot report: every failure
        comes back as a result with `ok: false` and the reason.
        """
        if self.planner is None or self.executor is None or self.tools is None:
            raise RuntimeError("the agent layer is not initialised")

        if not force:
            ok, why = needs_plan(prompt)
            if not ok:
                return {
                    "ok": False,
                    "skipped": True,
                    "reason": (
                        f"this does not need the agent: {why}. Agent mode adds a whole "
                        "planning inference, so a question is cheaper answered directly."
                    ),
                }

        budget = AgentBudget(
            max_steps=self.settings.agent.max_steps,
            max_wall_clock_s=self.settings.agent.max_wall_clock_s,
            max_exclusive_gpu_steps=self.settings.agent.max_exclusive_gpu_steps,
        )
        workspace = self.workspaces.create(job.job_id)
        job.set_progress(0.05, "planning")

        try:
            plan = await self.planner.make_plan(prompt, max_steps=budget.max_steps)
        except PlanError as e:
            return {"ok": False, "error": str(e), "stage": "planning",
                    "workspace": workspace.summary()}

        job.payload["plan"] = plan.to_dict()
        job.set_progress(0.1, f"running {len(plan.steps)} step(s)")

        outcome = await self.executor.run(plan, workspace, budget=budget, job=job)
        if outcome.zip_path:
            zp = Path(outcome.zip_path)
            if zp.is_file():
                job.add_artifact(str(zp), "archive", zp.stat().st_size)
        self.workspaces.sweep()
        return outcome.to_dict()

    async def _talk_voice(self, job) -> None:
        """
        A talking video (Wan 2.2 S2V) asked with typed words instead of a voice
        file: record them with Story Studio's Urdu voice first, then hand the
        file to the video engine like an uploaded voice.
        """
        p = job.payload
        text = str(p.get("speech_text") or "").strip()
        if not text or p.get("audio"):
            return
        if self.studio is None or self.comfy is None:
            raise RuntimeError("the Urdu voice needs Story Studio — upload a voice file instead")
        job.set_progress(0.01, "recording the Urdu voice…")
        wav, seconds = await self.studio.speak(text)
        p["audio"] = await self.comfy.upload_media(wav.read_bytes(), wav.name, "audio")
        p["audio_seconds"] = seconds

    def _register_job_handlers(self) -> None:
        """
        Image, video, transcription and speech all run as queued jobs.

        Video in particular takes minutes, so it must never hold an HTTP
        connection; the client polls GET /v1/jobs/{id} instead.
        """

        def make(cap: Capability):
            async def handler(job):
                adapter = self.media.get(cap)   # raises CapabilityUnavailable
                if cap is Capability.VIDEO_GEN:
                    await self._talk_voice(job)
                result = await adapter.run(job.payload, job=job)
                if result.ok and result.peak_vram_mb and cap in (
                    Capability.IMAGE_GEN, Capability.VIDEO_GEN
                ):
                    self.save_media_measurements()
                if not result.ok:
                    raise RuntimeError(result.error or "the job produced no result")
                return result.to_dict()

            return handler

        for cap, kind in (
            (Capability.IMAGE_GEN, "image"),
            (Capability.VIDEO_GEN, "video"),
            (Capability.VISION, "vision"),
            (Capability.STT, "transcribe"),
            (Capability.TTS, "speak"),
        ):
            self.queue.register(kind, make(cap))

        async def agent_handler(job):
            return await self.run_agent(
                job.payload.get("prompt") or "", job,
                force=bool(job.payload.get("force")),
            )

        self.queue.register("agent", agent_handler)

    async def shutdown(self) -> None:
        if self.studio is not None:
            self.studio.stop_auto_resume()
        if self.autopilot is not None:
            await self.autopilot.stop()
        await self.monitor.stop()
        if self.comfy is not None:
            await self.comfy.aclose()
        for k, c in self.comfy_pool.items():
            if k != 0:
                await c.aclose()
        await self.queue.stop()
        self.memory.close()
        await self.client.aclose()
        await self.arbiter.stop()
        if self.redis is not None:
            try:
                await self.redis.aclose()
            except Exception:
                pass

    # -- health ------------------------------------------------------------

    async def health(self) -> dict[str, Any]:
        ollama = await self.client.health()
        gpu = self.arbiter.snapshot()
        checks = {
            "ollama": ollama,
            "gpu": {
                "available": gpu.get("available"),
                "name": gpu.get("name"),
                "vram_total_mb": gpu.get("vram_total_mb"),
                # several cards: the biggest one (a video never spans cards); one card: its total
                "max_card_vram_mb": gpu.get("max_card_vram_mb") or gpu.get("vram_total_mb"),
                "gpu_count": gpu.get("gpu_count"),
                "video_cards": gpu.get("video_cards"),
                "cards_capped": gpu.get("cards_capped"),
                "vram_free_mb": gpu.get("vram_free_mb"),
                "compute_capability": gpu.get("compute_capability"),
                "degraded": gpu.get("degraded"),
                "error": gpu.get("error"),
            },
            "registry": {
                "models": len(self.registry.models),
                "unfilled_roles": [
                    r for r, n in self.registry.roles.items() if not n
                ],
                "error": self.registry.discovery_error,
            },
            "queue": {"backend": self.queue.backend, "depth": self.queue.depth()},
            "cache": self.cache.stats(),
            "memory": self.memory.status(),
            "auth": {"required": self.settings.security.auth_required,
                     "keys_configured": self.keys.configured},
        }
        problems = []
        if not ollama.get("reachable"):
            problems.append("ollama unreachable")
        if not self.registry.models:
            problems.append("no models")
        if self.settings.security.auth_required and not self.keys.configured:
            problems.append("auth required but no API keys configured")

        status = "ok" if not problems else ("error" if "no models" in problems else "degraded")
        return {
            "status": status,
            "version": self.settings.version,
            "build_by": self.settings.build_by,
            "uptime_s": self.monitor.uptime_s,
            "problems": problems,
            "startup_errors": self.startup_errors,
            "checks": checks,
        }

    # -- the main pipeline -------------------------------------------------

    def _params(self, req) -> dict[str, Any]:
        return {
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "mode": req.mode.value,
        }

    async def _augment(self, req, trace: Trace) -> list[dict[str, str]]:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        if req.use_memory and self.memory.available and req.user_id:
            block, hits = await self.memory.build_context(req.user_id, req.prompt)
            if block:
                trace.memory_hits = hits
                if messages and messages[0]["role"] == "system":
                    messages[0]["content"] = messages[0]["content"] + "\n\n" + block
                else:
                    messages.insert(0, {"role": "system", "content": block})
        return messages

    async def run_chat(
        self, req, *, on_event=None, extra_warnings: list[str] | None = None
    ) -> CollectiveChatResponse:
        """
        Non-streaming path. Returns the final answer plus a full trace.
        Used by /v1/collective/chat, the eval harness and job workers.
        """
        t0 = time.monotonic()
        job_id = uuid.uuid4().hex[:16]
        in_thread = sum(1 for m in req.messages if m.role == "user") > 1

        has_image = any(
            getattr(m, "images", None) for m in req.messages
        )
        decision = await self.router.route(
            req.prompt,
            mode=req.mode.value,
            has_image=has_image,
            requested_models=req.models,
            requested_roles=[r.value for r in req.roles] if req.roles else None,
        )

        trace = Trace(
            job_id=job_id,
            mode=req.mode,
            path=decision.path,  # type: ignore[arg-type]
            classification=decision.classification,
            fallbacks=decision.fallbacks,
            # warnings carried in from an earlier stage (e.g. agent mode
            # deciding this request did not need a plan) must survive into the
            # trace, or the user cannot see why the mode they asked for was
            # not the mode that ran
            warnings=list(extra_warnings or []) + list(decision.warnings),
        )

        # ---- agent mode ---------------------------------------------------
        if req.mode == ChatMode.AGENT:
            return await self._handle_agent(req, decision, trace, job_id, t0)

        # ---- multimodal ---------------------------------------------------
        if decision.path == "multimodal":
            return await self._handle_multimodal(req, decision, trace, job_id, t0)

        if not decision.models:
            trace.total_ms = int((time.monotonic() - t0) * 1000)
            trace.degraded = True
            trace.degraded_reason = "no model available"
            return CollectiveChatResponse(
                job_id=job_id,
                answer=(
                    "No model is available to answer this. Check `bash status.sh` — "
                    "Ollama may be down, or no model is installed for the role this "
                    "request needs."
                ),
                mode=req.mode,
                trace=trace if req.include_trace else None,
                degraded=True,
            )

        # ---- cache -------------------------------------------------------
        params = self._params(req)
        if req.use_cache:
            hit = await self.cache.get(
                req.prompt, decision.models, params,
                request_class=decision.request_class, in_thread=in_thread,
            )
            if hit is not None:
                trace.cached = hit.kind  # type: ignore[assignment]
                trace.total_ms = int((time.monotonic() - t0) * 1000)
                self.metrics.note_cache(hit.kind)
                return CollectiveChatResponse(
                    job_id=job_id,
                    answer=hit.answer,
                    mode=req.mode,
                    models_used=hit.models_used or decision.models,
                    trace=trace if req.include_trace else None,
                )
            self.metrics.note_cache("miss")

        messages = await self._augment(req, trace)

        # ---- run ---------------------------------------------------------
        do_debate, debate_why = self.debate.should_debate(
            decision, requested=(req.mode == ChatMode.DEBATE or decision.debate)
        )
        if not do_debate and debate_why not in ("not requested", ""):
            trace.warnings.append(debate_why)

        if do_debate:
            outcome = await self.debate.run(
                decision, messages, rounds=req.debate_rounds, on_event=on_event
            )
            results = outcome.for_synthesis()
            trace.debate_rounds_run = outcome.rounds_run
            if outcome.aborted_reason:
                trace.warnings.append(outcome.aborted_reason)
        elif decision.path == "fast":
            results = await self.orchestrator.run_collective(
                decision, messages,
                max_tokens=req.max_tokens, temperature=req.temperature,
                on_event=on_event,
            )
        else:
            results = await self.orchestrator.run_collective(
                decision, messages,
                max_tokens=req.max_tokens, temperature=req.temperature,
                on_event=on_event,
            )

        trace.specialists = results
        trace.gpu_wait_ms = max((r.queue_wait_ms for r in results), default=0)
        for r in results:
            self.metrics.note_model(
                model=r.model, role=r.role, seconds=r.total_ms / 1000, status=r.status.value
            )

        # ---- synthesize --------------------------------------------------
        synth = await self.synthesizer.synthesize(req.prompt, results, decision)
        trace.synthesis = synth.status
        trace.synthesis_model = synth.model
        trace.synthesis_ms = synth.elapsed_ms
        self.metrics.note_synthesis(synth.status.value)
        if synth.fallback_reason:
            trace.warnings.append(synth.fallback_reason)

        answer = synth.answer
        if synth.status == SynthesisStatus.FAILED or not answer.strip():
            trace.degraded = True
            trace.degraded_reason = synth.fallback_reason or "no usable answer"
            detail = "; ".join(
                f"{r.model} ({r.role}): {r.status.value}"
                + (f" — {r.error}" if r.error else "")
                for r in results
            )
            answer = (
                "I could not get a usable answer from any model.\n\n"
                f"What happened: {detail}\n\n"
                "Check `bash status.sh` and `bash logs.sh`. I am not going to "
                "invent an answer."
            )
        elif synth.status in (SynthesisStatus.FALLBACK, SynthesisStatus.SKIPPED):
            usable = [r for r in results if r.usable]
            if len(usable) < len(results):
                trace.degraded = True
                trace.degraded_reason = (
                    f"{len(usable)} of {len(results)} specialists produced a usable answer"
                )

        # ---- usage, cache, memory ----------------------------------------
        usage = Usage()
        for r in results:
            usage.prompt_tokens += r.tokens_in
            usage.completion_tokens += r.tokens_out
            usage.per_model[r.model] = {
                "prompt_tokens": r.tokens_in,
                "completion_tokens": r.tokens_out,
                "ms": r.total_ms,
            }
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

        if req.use_cache and answer.strip() and not trace.degraded:
            await self.cache.put(
                req.prompt, decision.models, params, answer,
                request_class=decision.request_class, in_thread=in_thread,
            )

        if (
            self.memory.available
            and req.user_id
            and req.use_memory
            and not trace.degraded
            and len(req.messages) >= self.settings.memory.summary_after_turns
        ):
            # Fire and forget: a memory write must never delay the answer.
            asyncio.create_task(
                self.memory.add(
                    req.user_id,
                    f"Q: {req.prompt[:600]}\nA: {answer[:1200]}",
                    kind="summary",
                    session_id=req.session_id,
                )
            )

        trace.total_ms = int((time.monotonic() - t0) * 1000)
        response = CollectiveChatResponse(
            job_id=job_id,
            answer=answer,
            mode=req.mode,
            models_used=decision.models,
            usage=usage,
            trace=trace if req.include_trace else None,
            degraded=trace.degraded,
        )
        if self.training.enabled:
            # Fire and forget: a logging problem must never delay an answer.
            try:
                self.training.log_interaction(req, response, trace)
            except Exception:
                log.debug("training log failed", exc_info=True)

        self.metrics.note_request(
            mode=req.mode.value,
            path=decision.path,
            cls=decision.request_class,
            outcome="degraded" if trace.degraded else "ok",
            seconds=trace.total_ms / 1000,
        )
        log.info(
            "job %s %s/%s %s in %dms (synthesis=%s, models=%s)",
            job_id,
            req.mode.value,
            decision.path,
            decision.request_class,
            trace.total_ms,
            synth.status.value,
            ",".join(decision.models),
        )
        return response

    async def _handle_agent(self, req, decision, trace, job_id, t0):
        """
        Agent mode in chat. Queues the run and returns the job id — a build can
        take minutes, so it must not hold the message open.
        """
        trace.path = "agent"
        status = self.agent_status()
        trace.total_ms = int((time.monotonic() - t0) * 1000)

        if not status["available"]:
            trace.degraded = True
            trace.degraded_reason = status.get("reason") or "the agent layer is unavailable"
            return CollectiveChatResponse(
                job_id=job_id,
                answer=(
                    "I cannot run that as an agent task right now.\n\n"
                    f"**Why:** {trace.degraded_reason}\n\n"
                    "Nothing was built."
                ),
                mode=req.mode, trace=trace if req.include_trace else None, degraded=True,
            )

        ok, why = needs_plan(req.prompt)
        if not ok:
            # Fall through to the normal pipeline rather than paying for a plan.
            # The reason is carried forward so the trace shows that agent mode
            # was asked for and deliberately not used.
            req.mode = ChatMode.AUTOMATIC
            return await self.run_chat(
                req, extra_warnings=[f"agent mode skipped: {why}"]
            )

        try:
            job = await self.queue.submit(
                "agent", {"prompt": req.prompt}, user_id=req.user_id, priority=4
            )
        except Exception as e:
            trace.degraded = True
            trace.degraded_reason = str(e)
            return CollectiveChatResponse(
                job_id=job_id, answer=f"I could not queue the agent run: {e}",
                mode=req.mode, trace=trace if req.include_trace else None, degraded=True,
            )

        no_code = ""
        if not status["code_execution"]:
            no_code = (
                "\n\n**Note:** code execution is disabled on this server "
                f"({status['sandbox'].get('reason', 'no sandbox')}), so I can write "
                "files but cannot run or test them. Anything I produce will be marked "
                "as untested."
            )
        return CollectiveChatResponse(
            job_id=job.job_id,
            answer=(
                f"Started an agent run — **`{job.job_id}`**.\n\n"
                "I will plan it, build the files and package them as a ZIP. Open **Build "
                "Studio** (or Running now) to follow it; when it is done, press **Download "
                f"project ZIP** there. Cancel with `POST /v1/jobs/{job.job_id}/cancel`.{no_code}"
            ),
            mode=req.mode, trace=trace if req.include_trace else None,
        )

    async def _handle_multimodal(self, req, decision, trace, job_id, t0):
        """
        A chat message that wants an image, a video, a transcription or speech.

        The honest answer in chat is a job: these take seconds to minutes, so we
        enqueue, tell the user the job id, and never block the message. If the
        capability is not available, we say exactly why and generate nothing.
        """
        cap_map = {
            "vision": Capability.VISION,
            "image": Capability.IMAGE_GEN,
            "video": Capability.VIDEO_GEN,
            "audio": Capability.STT,
        }
        cap = cap_map.get(decision.capability or "")
        trace.total_ms = int((time.monotonic() - t0) * 1000)

        if cap is None:
            trace.degraded = True
            trace.degraded_reason = f"unknown capability {decision.capability!r}"
            return CollectiveChatResponse(
                job_id=job_id, answer=f"I do not have a capability called {decision.capability!r}.",
                mode=req.mode, trace=trace if req.include_trace else None, degraded=True,
            )

        status = self.media.status(cap)
        if status is None or not status.available:
            reason = (status.reason if status else None) or "it is not configured on this server"
            trace.degraded = True
            trace.degraded_reason = f"{cap.value} unavailable: {reason}"
            return CollectiveChatResponse(
                job_id=job_id,
                answer=(
                    f"This is a {cap.value.replace('_', ' ')} request, and I cannot do it "
                    f"right now.\n\n**Why:** {reason}\n\n"
                    "Nothing was generated, and I am not going to describe output that "
                    "does not exist."
                ),
                mode=req.mode, trace=trace if req.include_trace else None, degraded=True,
            )

        kind = {"vision": "vision", "image_generation": "image",
                "video_generation": "video", "speech_to_text": "transcribe"}[cap.value]
        payload: dict[str, Any] = {"prompt": req.prompt}
        try:
            job = await self.queue.submit(
                kind, payload, user_id=req.user_id,
                priority=3 if cap is Capability.VIDEO_GEN else 5,
            )
        except Exception as e:
            trace.degraded = True
            trace.degraded_reason = str(e)
            return CollectiveChatResponse(
                job_id=job_id, answer=f"I could not queue that job: {e}",
                mode=req.mode, trace=trace if req.include_trace else None, degraded=True,
            )

        eta = "a few minutes" if cap is Capability.VIDEO_GEN else "under a minute, usually"
        extra = ""
        if cap in (Capability.IMAGE_GEN, Capability.VIDEO_GEN):
            extra = (
                "\n\nIt needs exclusive use of the GPU, so it will wait if anything else "
                "is using the card — including your own video system, which has priority."
            )
        return CollectiveChatResponse(
            job_id=job.job_id,
            answer=(
                f"Queued as a {cap.value.replace('_', ' ')} job — **`{job.job_id}`**.\n\n"
                f"This runs in the background and takes {eta}. Track it with "
                f"`GET /v1/jobs/{job.job_id}`, or cancel it with "
                f"`POST /v1/jobs/{job.job_id}/cancel`.{extra}"
            ),
            mode=req.mode,
            trace=trace if req.include_trace else None,
        )

    async def stream_chat(self, req) -> AsyncIterator[dict[str, Any]]:
        """
        Streaming path. Yields dicts the HTTP layer turns into SSE events:

          {"type": "start", ...}
          {"type": "status", "event": "specialist_started", ...}
          {"type": "delta", "text": "..."}
          {"type": "done", "trace": {...}, "usage": {...}}

        On the fast path, deltas come straight from the model. On the
        collective path, status events keep the user informed during the wait,
        then the final answer is streamed out in chunks.
        """
        t0 = time.monotonic()
        job_id = uuid.uuid4().hex[:16]
        has_image = any(getattr(m, "images", None) for m in req.messages)

        decision = await self.router.route(
            req.prompt,
            mode=req.mode.value,
            has_image=has_image,
            requested_models=req.models,
            requested_roles=[r.value for r in req.roles] if req.roles else None,
        )
        yield {
            "type": "start",
            "job_id": job_id,
            "path": decision.path,
            "class": decision.request_class,
            "models": decision.models,
            "warnings": decision.warnings,
        }

        # fast path: genuine token streaming, which is what makes chat feel alive
        if decision.path == "fast" and decision.models and req.mode != ChatMode.DEBATE:
            trace = Trace(
                job_id=job_id, mode=req.mode, path="fast",
                classification=decision.classification,
                fallbacks=decision.fallbacks, warnings=list(decision.warnings),
                synthesis=SynthesisStatus.SKIPPED,
            )
            messages = await self._augment(req, trace)
            text_parts: list[str] = []
            try:
                async for chunk in self.orchestrator.run_fast_stream(
                    decision, messages,
                    max_tokens=req.max_tokens, temperature=req.temperature,
                ):
                    if chunk.delta:
                        text_parts.append(chunk.delta)
                        yield {"type": "delta", "text": chunk.delta}
                    if chunk.done and chunk.final is not None:
                        f = chunk.final
                        trace.specialists = [
                            SpecialistResult(
                                model=f.model,
                                role=decision.roles[0] if decision.roles else "general",
                                status=(
                                    SpecialistStatus.OK
                                    if f.content.strip()
                                    else SpecialistStatus.EMPTY
                                ),
                                answer=f.content,
                                ttft_ms=f.ttft_ms,
                                total_ms=f.total_ms,
                                tokens_in=f.prompt_tokens,
                                tokens_out=f.completion_tokens,
                                truncated=f.truncated,
                            )
                        ]
            except Exception as e:  # noqa: BLE001
                log.exception("fast-path stream failed")
                yield {"type": "error", "error": f"{type(e).__name__}: {e}"}
                return

            trace.total_ms = int((time.monotonic() - t0) * 1000)
            answer = "".join(text_parts)
            if req.use_cache and answer.strip():
                await self.cache.put(
                    req.prompt, decision.models, self._params(req), answer,
                    request_class=decision.request_class,
                    in_thread=sum(1 for m in req.messages if m.role == "user") > 1,
                )
            self.metrics.note_request(
                mode=req.mode.value, path="fast", cls=decision.request_class,
                outcome="ok" if answer.strip() else "degraded",
                seconds=trace.total_ms / 1000,
            )
            yield {
                "type": "done",
                "job_id": job_id,
                "trace": trace.model_dump() if req.include_trace else None,
                "models_used": decision.models,
            }
            return

        # collective path: status events during the wait, then the answer
        events: asyncio.Queue = asyncio.Queue()

        async def on_event(kind: str, payload: dict) -> None:
            await events.put({"type": "status", "event": kind, **payload})

        task = asyncio.create_task(self.run_chat(req, on_event=on_event))
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.05)
            while not events.empty():
                yield events.get_nowait()
            if done:
                break
        while not events.empty():
            yield events.get_nowait()

        try:
            result = await task
        except Exception as e:  # noqa: BLE001
            log.exception("collective stream failed")
            yield {"type": "error", "error": f"{type(e).__name__}: {e}"}
            return

        # Chunk the final answer so the client renders progressively rather
        # than snapping a wall of text into place.
        text = result.answer
        step = 48
        for i in range(0, len(text), step):
            yield {"type": "delta", "text": text[i : i + step]}
            await asyncio.sleep(0)

        yield {
            "type": "done",
            "job_id": result.job_id,
            "trace": result.trace.model_dump() if result.trace else None,
            "usage": result.usage.model_dump(),
            "models_used": result.models_used,
            "degraded": result.degraded,
        }
