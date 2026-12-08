"""
BOSS AI MODEL V2 — image and video adapters
Build By @Ali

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
import copy
import logging
import math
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
        cards=None,
    ) -> None:
        self.comfy = comfy
        self.arbiter = arbiter
        self.output_dir = Path(output_dir)
        self.measurements = measurements if measurements is not None else {}
        # async callable run once the exclusive lease is held, before ComfyUI
        # starts (the engine uses it to unload chat models from VRAM); it is
        # given the card(s) the job holds
        self.before_run = before_run
        # more than one GPU: the engine, which knows each card's video engine
        # (video_cards_ready() and comfy_for(card)); None renders on self.comfy
        self.cards = cards

    async def _ready_cards(self) -> list[int] | None:
        if self.cards is None:
            return None
        try:
            return await self.cards.video_cards_ready()
        except Exception as e:  # noqa: BLE001 — fall back to the first card
            log.warning("could not check which GPUs have a video engine: %s", e)
            return None

    def _engine_for(self, lease) -> ComfyUIClient:
        device = getattr(lease, "device", None)
        if self.cards is None or device is None:
            return self.comfy
        return self.cards.comfy_for(device) or self.comfy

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

    def prepare(self, workflow: dict[str, Any], params: dict[str, Any],
                request: dict[str, Any]) -> dict[str, Any]:
        """Last change to the filled workflow before it is queued."""
        return workflow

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
        filled = self.prepare(filled, params, request)

        vram = self.est_vram_mb({**request, "workflow": wf_name})
        timeout = float(request.get("timeout_s") or self.default_timeout_s)

        if job is not None:
            job.set_progress(0.02, f"waiting for exclusive GPU access ({wf_name})")

        peak: int | None = None
        cards = await self._ready_cards()
        try:
            async with self.arbiter.lease(
                vram_mb=vram,
                lease_type=LeaseType.EXCLUSIVE,
                owner=f"multimodal.{self.capability.value}",
                model=f"comfyui:{wf_name}",
                timeout_s=float(request.get("admission_timeout_s") or 600.0),
                **({"devices": cards} if cards is not None else {}),
            ) as lease:
                comfy = self._engine_for(lease)
                devices = tuple(getattr(lease, "devices", ()) or ())
                if self.before_run is not None:
                    try:
                        await (self.before_run(devices) if devices else self.before_run())
                    except Exception as e:  # noqa: BLE001 — best effort
                        log.warning("before_run hook failed: %s", e)
                if job is not None:
                    job.set_progress(0.05, "queued in ComfyUI"
                                     + (f" on GPU {devices[0]}" if devices else ""))

                sampler = _PeakSampler(self.arbiter, device=devices[0] if devices else None)
                async with sampler:
                    prompt_id = await comfy.queue(filled)
                    try:
                        entry = await comfy.wait(prompt_id, timeout_s=timeout, job=job)
                    except asyncio.CancelledError:
                        # a cancelled job must not leave ComfyUI rendering
                        await comfy.interrupt()
                        raise
                peak = sampler.peak

                items = comfy.collect_outputs(entry)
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
                files = [str(await comfy.download(i, dest)) for i in items]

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

    def __init__(self, arbiter, interval_s: float = 1.0, device: int | None = None) -> None:
        self.arbiter = arbiter
        self.interval = interval_s
        # more than one GPU: only the card this job renders on counts
        self.device = device
        self.peak: int | None = None
        self._task: asyncio.Task | None = None
        self._stop = False

    def _used_now(self) -> int | None:
        if self.device is not None and hasattr(self.arbiter, "used_mb"):
            return self.arbiter.used_mb(self.device)
        self.arbiter.invalidate_reading()
        snap = self.arbiter.snapshot()
        if snap.get("available") and snap.get("vram_used_mb") is not None:
            return int(snap["vram_used_mb"])
        return None

    async def _loop(self) -> None:
        while not self._stop:
            try:
                u = self._used_now()
                if u is not None:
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

# ── Wan 2.2 S2V (photo + voice) and Animate (photo + motion video) ─────────
# Each pass makes 77 frames at 16 fps. The workflow files hold the first pass
# and ONE extend pass (the node ids below); prepare() repeats the extend pass.
TALK_PASS_FRAMES = 77
TALK_FPS = 16
TALK_MAX_PASSES = 10            # ~48 s
TALK_AREA = 640 * 640           # pixels per frame the 14B models get on 24 GB
S2V_EXTEND = ("200", "201", "202")                    # extend, sampler, concat
ANIMATE_EXTEND = ("300", "301", "302", "303", "304", "305")   # … decode, join


def _is_talk(name: str) -> bool:
    return "s2v" in name or "animate" in name


def _cls(wf: dict[str, Any], node_id: str) -> str:
    return str((wf.get(node_id) or {}).get("class_type") or "")


def talk_passes(seconds: Any, overlap: int = 0) -> int:
    """How many 77-frame passes cover `seconds` (each later pass re-uses
    `overlap` frames of the one before). Unknown length: one pass."""
    try:
        s = float(seconds or 0)
    except (TypeError, ValueError):
        s = 0.0
    frames = s * TALK_FPS
    if frames <= TALK_PASS_FRAMES:
        return 1
    more = math.ceil((frames - TALK_PASS_FRAMES) / (TALK_PASS_FRAMES - overlap))
    return max(1, min(TALK_MAX_PASSES, 1 + more))


def _relink(wf: dict[str, Any], old: list, new: list) -> None:
    for node in wf.values():
        ins = node.get("inputs") or {}
        for k, v in ins.items():
            if v == old:
                ins[k] = list(new)


def _clone_pass(wf: dict[str, Any], template: dict[str, dict], n: int) -> dict[str, str]:
    """Copy the extend pass as pass n; links inside the pass follow the copy."""
    ids = {old: str(1000 * n + i) for i, old in enumerate(template)}
    for old, node in template.items():
        new = copy.deepcopy(node)
        new["inputs"] = {k: ([ids[v[0]], v[1]] if isinstance(v, list) and len(v) == 2
                             and v[0] in ids else v)
                         for k, v in new["inputs"].items()}
        wf[ids[old]] = new
    return ids


def expand_s2v(workflow: dict[str, Any], passes: int, seed: int) -> dict[str, Any]:
    """Pass n continues from everything made so far (video_latent) and adds
    77 frames: extend -> sampler -> concat(so far, new)."""
    wf = copy.deepcopy(workflow)
    template = {k: wf.pop(k) for k in S2V_EXTEND}
    ext, ks, cat = S2V_EXTEND
    prev = list(template[cat]["inputs"]["samples1"])          # the first pass
    for n in range(1, passes):
        ids = _clone_pass(wf, template, n)
        wf[ids[ext]]["inputs"]["video_latent"] = prev
        wf[ids[ks]]["inputs"]["seed"] = seed + n
        wf[ids[cat]]["inputs"]["samples1"] = prev
        prev = [ids[cat], 0]
    _relink(wf, [cat, 0], prev)
    return wf


def expand_animate(workflow: dict[str, Any], passes: int, seed: int) -> dict[str, Any]:
    """Pass n starts where the moves left off (video_frame_offset), continues
    the motion from the frames made so far, and its frames are appended."""
    wf = copy.deepcopy(workflow)
    template = {k: wf.pop(k) for k in ANIMATE_EXTEND}
    anim, ks, _trim, _dec, _cut, join = ANIMATE_EXTEND
    prev_frames = list(template[join]["inputs"]["image1"])    # the first pass
    prev_anim = template[anim]["inputs"]["video_frame_offset"][0]
    for n in range(1, passes):
        ids = _clone_pass(wf, template, n)
        a = wf[ids[anim]]["inputs"]
        a["continue_motion"] = prev_frames
        a["video_frame_offset"] = [prev_anim, 5]
        wf[ids[ks]]["inputs"]["seed"] = seed + n
        wf[ids[join]]["inputs"]["image1"] = prev_frames
        prev_frames, prev_anim = [ids[join], 0], ids[anim]
    _relink(wf, [join, 0], prev_frames)
    return wf


class VideoAdapter(_ComfyAdapterBase):
    capability = Capability.VIDEO_GEN
    default_workflow_names = ("video", "wan", "ltx", "hunyuan", "cogvideo", "svd", "animate")
    default_timeout_s = 2400.0     # minutes per clip is normal
    fallback_vram_mb = 22000       # quantized video models are heavy
    AUTO_WORKFLOWS = ("wan22-video-t2v", "wan22-video-i2v")

    def pick_workflow(self, request: dict[str, Any]) -> str:
        """
        With a start image, prefer an image-to-video workflow ("i2v" in the
        name); without one, never pick it — its LoadImage node would fail.
        """
        if request.get("workflow"):
            name = super().pick_workflow(request)
            low = name.lower()
            if _is_talk(low) and not request.get("image"):
                raise CapabilityUnavailable(
                    self.capability, "this model needs a photo of the person or character")
            if "s2v" in low and not request.get("audio"):
                raise CapabilityUnavailable(
                    self.capability, "Wan 2.2 S2V needs a voice: upload a voice file, "
                    "or type the words for the Urdu voice")
            if "animate" in low and not request.get("motion"):
                raise CapabilityUnavailable(
                    self.capability, "Wan 2.2 Animate needs a motion video to copy the moves from")
            return name
        # Auto means the bundled Wan 2.2 5B pair. Other models (14B, LTX-2.5…)
        # are only used when picked: they may need files not installed yet.
        # Talking (S2V) and Animate need a voice or a motion video: never Auto.
        available = sorted(n for n in self.comfy.list_workflows()
                           if self._matches(n) and not _is_talk(n.lower()))
        available.sort(key=lambda n: n not in self.AUTO_WORKFLOWS)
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
        # S2V and Animate (14B, several passes) work at about 640x640 worth of
        # pixels on a 24 GB card; keep the picture's shape, multiples of 32.
        scale = min(1.0, math.sqrt(TALK_AREA / (w * h)))
        extra = {k: request[v] for k, v in (("AUDIO", "audio"), ("MOTION", "motion"))
                 if request.get(v)}
        return {
            **extra,
            "TALK_WIDTH": max(256, int(w * scale) // 32 * 32),
            "TALK_HEIGHT": max(256, int(h * scale) // 32 * 32),
            # LTX-2.5 renders at half size, then its x2 upscaler; its frame
            # count must be 8n + 1 (49, 81, 121 already are)
            "HALF_WIDTH": max(64, w // 2 // 32 * 32),
            "HALF_HEIGHT": max(64, h // 2 // 32 * 32),
            "FRAMES_LTX": max(9, (frames - 1) // 8 * 8 + 1),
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

    def prepare(self, workflow: dict[str, Any], params: dict[str, Any],
                request: dict[str, Any]) -> dict[str, Any]:
        """S2V and Animate make one pass of 77 frames (~4.8 s at 16 fps) and
        one extend pass; repeat the extend pass until the voice / motion video
        is covered."""
        seed = int(params["SEED"])
        if S2V_EXTEND[0] in workflow and _cls(workflow, S2V_EXTEND[0]) == "WanSoundImageToVideoExtend":
            return expand_s2v(workflow, talk_passes(request.get("audio_seconds")), seed)
        if ANIMATE_EXTEND[0] in workflow and _cls(workflow, ANIMATE_EXTEND[0]) == "WanAnimateToVideo":
            return expand_animate(workflow, talk_passes(request.get("motion_seconds"), overlap=5), seed)
        return workflow
