"""
BOSS AI MODEL V8 — image and video adapters
Build By Ali Raja

Both run through an EXISTING ComfyUI instance and both take an **EXCLUSIVE**
GPU lease, because they consume nearly the whole card for minutes.

Three rules that are not negotiable here
---------------------------------------
1. **Video is always a queued job.** Never inside a chat request. A 720p clip
   takes minutes on a 32 GB card, and holding a chat connection open for that
   is not a design, it is a timeout.
2. **The user's existing video system has priority.** The arbiter refuses an
   EXCLUSIVE lease while a non-Ollama process holds VRAM, so this waits rather
   than competing with whatever they already run on the card.
3. **Peak VRAM is measured, not estimated.** The first real run of each
   workflow records what it actually used, and that number is what the arbiter
   admits against afterwards.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from pathlib import Path
from typing import Any

from app.multimodal.base import (
    AdapterStatus,
    Capability,
    CapabilityUnavailable,
    MediaResult,
)
from app.multimodal.comfyui_client import ComfyError, ComfyUIClient
from app.schemas import LeaseType

log = logging.getLogger("boss.multimodal.media")


class _ComfyAdapterBase:
    """Shared machinery for the image and video adapters."""

    capability: Capability
    runtime = "comfyui"
    default_workflow_names: tuple[str, ...] = ()
    default_timeout_s = 900.0
    fallback_vram_mb = 12000

    def __init__(
        self,
        comfy: ComfyUIClient,
        arbiter,
        *,
        output_dir: Path,
        measurements: dict[str, int] | None = None,
        before_run=None,
    ) -> None:
        self.comfy = comfy
        self.arbiter = arbiter
        self.output_dir = Path(output_dir)
        self.measurements = measurements if measurements is not None else {}
        # async callable run once the exclusive lease is held, before ComfyUI
        # starts (the engine uses it to unload chat models from VRAM)
        self.before_run = before_run

    # -- probe -------------------------------------------------------------

    async def probe(self) -> AdapterStatus:
        reachable, err = await self.comfy.reachable()
        if not reachable:
            return AdapterStatus(
                available=False,
                runtime=self.runtime,
                reason=(
                    "the hidden ComfyUI engine is not running. Set it up with one click "
                    "on the Video Studio page, or turn it on there if it is installed. "
                    f"({err})"
                ),
            )

        workflows = self.comfy.list_workflows()
        mine = [n for n in workflows if self._matches(n)]
        if not mine:
            return AdapterStatus(
                available=False,
                runtime=self.runtime,
                reason=(
                    f"the video engine is running, but no {self.capability.value.replace('_', ' ')} "
                    f"workflow is installed (config/workflows, a name containing one of: "
                    f"{', '.join(self.default_workflow_names)})."
                ),
                detail={"workflows_found": sorted(workflows)},
            )

        stats = self.comfy.system_stats or {}
        detail: dict[str, Any] = {"workflows": mine}
        devices = stats.get("devices") or []
        if devices:
            d0 = devices[0]
            detail["comfy_device"] = d0.get("name")
            detail["comfy_vram_total_mb"] = int((d0.get("vram_total") or 0) / 2**20)
            detail["comfy_vram_free_mb"] = int((d0.get("vram_free") or 0) / 2**20)
        measured = {k: v for k, v in self.measurements.items() if k in mine}
        if measured:
            detail["measured_peak_vram_mb"] = measured
        else:
            detail["vram_note"] = (
                "no workflow has been measured yet; the first run records its real "
                "peak and the arbiter uses that number afterwards"
            )
        return AdapterStatus(available=True, runtime=self.runtime, detail=detail)

    def _matches(self, workflow_name: str) -> bool:
        low = workflow_name.lower()
        return any(tag in low for tag in self.default_workflow_names)

    def lease_type(self) -> LeaseType:
        return LeaseType.EXCLUSIVE

    def est_vram_mb(self, request: dict[str, Any]) -> int:
        wf = request.get("workflow")
        if wf and wf in self.measurements:
            return self.measurements[wf]
        if self.measurements:
            # No measurement for this workflow yet: assume the worst one we know.
            return max(self.measurements.values())
        return self.fallback_vram_mb

    def pick_workflow(self, request: dict[str, Any]) -> str:
        wanted = request.get("workflow")
        available = [n for n in self.comfy.list_workflows() if self._matches(n)]
        if wanted:
            if wanted not in available:
                raise CapabilityUnavailable(
                    self.capability,
                    f"no {self.capability.value} workflow named {wanted!r}. "
                    f"Available: {available or 'none'}",
                )
            return wanted
        if not available:
            raise CapabilityUnavailable(
                self.capability,
                f"no {self.capability.value} workflow is installed in "
                f"{self.comfy.workflows_dir}",
            )
        return sorted(available)[0]

    # -- run ---------------------------------------------------------------

    def build_params(self, request: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    async def run(self, request: dict[str, Any], job=None) -> MediaResult:
        t0 = time.monotonic()
        prompt = (request.get("prompt") or "").strip()
        if not prompt:
            raise CapabilityUnavailable(self.capability, "no prompt was provided")

        wf_name = self.pick_workflow(request)
        workflow = self.comfy.load_workflow(wf_name)
        params = self.build_params(request)
        filled, missing = self.comfy.fill(workflow, params)
        if missing:
            raise CapabilityUnavailable(
                self.capability,
                f"workflow {wf_name!r} uses placeholders this request cannot fill: "
                f"{', '.join('{{%s}}' % m for m in missing)}. Supported here: "
                f"{', '.join(sorted(params))}",
            )

        vram = self.est_vram_mb({**request, "workflow": wf_name})
        timeout = float(request.get("timeout_s") or self.default_timeout_s)

        if job is not None:
            job.set_progress(0.02, f"waiting for exclusive GPU access ({wf_name})")

        peak: int | None = None
        try:
            async with self.arbiter.lease(
                vram_mb=vram,
                lease_type=LeaseType.EXCLUSIVE,
                owner=f"multimodal.{self.capability.value}",
                model=f"comfyui:{wf_name}",
                timeout_s=float(request.get("admission_timeout_s") or 600.0),
            ):
                if self.before_run is not None:
                    try:
                        await self.before_run()
                    except Exception as e:  # noqa: BLE001 — best effort
                        log.warning("before_run hook failed: %s", e)
                if job is not None:
                    job.set_progress(0.05, "queued in ComfyUI")

                sampler = _PeakSampler(self.arbiter)
                async with sampler:
                    prompt_id = await self.comfy.queue(filled)
                    try:
                        entry = await self.comfy.wait(prompt_id, timeout_s=timeout, job=job)
                    except asyncio.CancelledError:
                        # a cancelled job must not leave ComfyUI rendering
                        await self.comfy.interrupt()
                        raise
                peak = sampler.peak

                items = self.comfy.collect_outputs(entry)
                if not items:
                    return MediaResult(
                        ok=False, capability=self.capability, runtime=self.runtime,
                        error=(
                            f"workflow {wf_name!r} completed but produced no output "
                            "files. Check that it ends in a Save node."
                        ),
                        elapsed_ms=int((time.monotonic() - t0) * 1000),
                        peak_vram_mb=peak, meta={"workflow": wf_name, "prompt_id": prompt_id},
                    )

                if job is not None:
                    job.set_progress(0.96, "downloading output")
                dest = self.output_dir / time.strftime("%Y-%m-%d")
                files = [str(await self.comfy.download(i, dest)) for i in items]

        except CapabilityUnavailable:
            raise
        except asyncio.CancelledError:
            raise
        except (ComfyError, Exception) as e:  # noqa: BLE001
            return MediaResult(
                ok=False, capability=self.capability, runtime=self.runtime,
                error=f"{type(e).__name__}: {e}",
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                peak_vram_mb=peak, meta={"workflow": wf_name},
            )

        # record the measured peak so the arbiter stops guessing
        if peak:
            previous = self.measurements.get(wf_name)
            self.measurements[wf_name] = max(peak, previous or 0)
            if previous is None:
                log.info(
                    "MEASURED %s workflow %r peak VRAM: %d MB (estimate was %d MB)",
                    self.capability.value, wf_name, peak, vram,
                )

        elapsed = int((time.monotonic() - t0) * 1000)
        if job is not None:
            job.set_progress(1.0, "done")
            for f in files:
                p = Path(f)
                job.add_artifact(str(p), self.capability.value,
                                 p.stat().st_size if p.exists() else 0)

        log.info("%s produced %d file(s) in %.1fs via %r",
                 self.capability.value, len(files), elapsed / 1000, wf_name)
        return MediaResult(
            ok=True, capability=self.capability, runtime=self.runtime,
            files=files, elapsed_ms=elapsed, peak_vram_mb=peak,
            meta={"workflow": wf_name, "params": {k: v for k, v in params.items()
                                                  if k != "PROMPT"}},
        )


class _PeakSampler:
    """Samples real VRAM during a generation. None, never zero, when unreadable."""

    def __init__(self, arbiter, interval_s: float = 1.0) -> None:
        self.arbiter = arbiter
        self.interval = interval_s
        self.peak: int | None = None
        self._task: asyncio.Task | None = None
        self._stop = False

    async def _loop(self) -> None:
        while not self._stop:
            try:
                self.arbiter.invalidate_reading()
                snap = self.arbiter.snapshot()
                if snap.get("available") and snap.get("vram_used_mb") is not None:
                    u = int(snap["vram_used_mb"])
                    self.peak = u if self.peak is None else max(self.peak, u)
            except Exception:
                pass
            await asyncio.sleep(self.interval)

    async def __aenter__(self) -> "_PeakSampler":
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc) -> None:
        self._stop = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


class ImageAdapter(_ComfyAdapterBase):
    capability = Capability.IMAGE_GEN
    default_workflow_names = ("image", "sdxl", "flux", "txt2img", "sd")
    default_timeout_s = 600.0
    fallback_vram_mb = 12000

    async def probe(self) -> AdapterStatus:
        """
        "on" only when a workflow's picture model is really on disk. The bundled
        sdxl-image workflow uses the SDXL model that Story Studio's setup adds.
        """
        st = await super().probe()
        if not st.available:
            return st
        on_disk = await self.comfy.choices("CheckpointLoaderSimple", "ckpt_name")
        if on_disk is None:            # could not ask: do not claim it is broken
            return st
        usable, wanted = [], set()
        for name in (st.detail or {}).get("workflows", []):
            try:
                wf = self.comfy.load_workflow(name)
            except Exception:  # noqa: BLE001
                continue
            ckpts = {str(n.get("inputs", {}).get("ckpt_name")) for n in wf.values()
                     if isinstance(n, dict) and n.get("class_type") == "CheckpointLoaderSimple"}
            wanted |= ckpts
            if ckpts <= set(on_disk):
                usable.append(name)
        if usable:
            st.detail["workflows"] = usable
            return st
        return AdapterStatus(
            available=False, runtime=self.runtime,
            reason=("the picture model is not installed yet — it comes with Story Studio: "
                    "open Story Studio and press Setup Story Studio. "
                    f"(needs: {', '.join(sorted(wanted)) or 'a checkpoint'})"),
            detail={"workflows": (st.detail or {}).get("workflows", [])},
        )

    def build_params(self, request: dict[str, Any]) -> dict[str, Any]:
        return {
            "PROMPT": request["prompt"],
            "NEGATIVE": request.get("negative") or "",
            "WIDTH": int(request.get("width") or 1024),
            "HEIGHT": int(request.get("height") or 1024),
            "STEPS": int(request.get("steps") or 25),
            "CFG": float(request.get("cfg") or 7.0),
            "SEED": int(request.get("seed") if request.get("seed") is not None
                        else random.randint(1, 2**31 - 1)),
            "BATCH": int(request.get("batch") or 1),
        }


# The negative prompt Wan 2.2 was trained with (from the official workflow).
# Used when the request gives none; Wan follows it far better than English.
WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


class VideoAdapter(_ComfyAdapterBase):
    capability = Capability.VIDEO_GEN
    default_workflow_names = ("video", "wan", "ltx", "hunyuan", "cogvideo", "svd", "animate")
    default_timeout_s = 2400.0     # minutes per clip is normal
    fallback_vram_mb = 22000       # quantized video models are heavy

    def pick_workflow(self, request: dict[str, Any]) -> str:
        """
        With a start image, prefer an image-to-video workflow ("i2v" in the
        name); without one, never pick it — its LoadImage node would fail.
        """
        if request.get("workflow"):
            return super().pick_workflow(request)
        available = sorted(n for n in self.comfy.list_workflows() if self._matches(n))
        i2v = [n for n in available if "i2v" in n.lower()]
        t2v = [n for n in available if "i2v" not in n.lower()]
        if request.get("image"):
            if i2v:
                return i2v[0]
            raise CapabilityUnavailable(
                self.capability, "a start image was given, but no image-to-video "
                "workflow (name containing 'i2v') is installed")
        if t2v:
            return t2v[0]
        return super().pick_workflow(request)

    def build_params(self, request: dict[str, Any]) -> dict[str, Any]:
        def clamp(v, lo, hi):
            return max(lo, min(hi, v))
        # Wan needs width/height in multiples of 32 and length = 4n + 1 frames.
        w = clamp(int(request.get("width") or 1280), 256, 1920) // 32 * 32
        h = clamp(int(request.get("height") or 704), 256, 1920) // 32 * 32
        frames = clamp(int(request.get("frames") or 121), 5, 241)
        frames = (frames - 1) // 4 * 4 + 1
        return {
            "PROMPT": request["prompt"],
            "NEGATIVE": request.get("negative") or WAN_NEGATIVE,
            "WIDTH": w,
            "HEIGHT": h,
            "FRAMES": frames,
            "FPS": clamp(int(request.get("fps") or 24), 8, 60),
            "STEPS": clamp(int(request.get("steps") or 20), 4, 60),
            "CFG": float(request.get("cfg") or 5.0),
            "SEED": int(request.get("seed") if request.get("seed") is not None
                        else random.randint(1, 2**31 - 1)),
            "IMAGE": request.get("image") or "",
        }
