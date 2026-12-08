"""
BOSS AI MODEL V2 — Character Studio + Story Studio
Build By @Ali

Character Studio
  1. pictures   SDXL draws 4 candidates from the user's description
  2. pick       the user chooses one: the character's master picture
  3. dataset    16 poses drawn with IP-Adapter from the master picture
  4. review     the user unticks the ones that do not look right
  5. train      a LoRA (kohya sd-scripts) learns the character; ~10-30 min
  -> ready      the LoRA + master picture are used in every scene

Story Studio
  1. plan       the chat model writes Urdu narration + English picture
                descriptions, scene by scene (or uses the user's own script)
  2. edit       the user can change any scene before rendering
  3. render     per scene: Urdu voice (MMS-TTS) -> first frame (SDXL + the
                characters' LoRAs + IP-Adapter) -> 1-3 Wan 2.2 clips, each new
                clip starting from the last frame of the one before -> scene MP4
  4. assemble   all scenes + Urdu subtitles -> one MP4

Everything runs one job at a time on the GPU (asyncio lock + EXCLUSIVE lease),
every step is saved to disk, and an interrupted story continues where it
stopped.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from app.schemas import LeaseType
from app.studio import media_tools as mt
from app.studio import planning as pl
from app.studio import workflows as wfs
from app.studio.store import Store
from app.video_setup import VideoSetup

log = logging.getLogger("boss.studio")

POSES = [
    "standing, front view, full body",
    "standing, three-quarter view, full body",
    "standing, side view, full body",
    "walking, full body",
    "running happily, full body",
    "sitting on a chair",
    "waving hand and smiling",
    "close-up portrait, smiling",
    "close-up portrait, surprised expression",
    "close-up portrait, sad expression",
    "laughing",
    "thinking, hand on chin",
    "pointing at something",
    "holding a book",
    "jumping with joy, full body",
    "looking back over the shoulder",
]

TRAIN_STEPS = 1500
MIN_DATASET = 8
# "full": Wan's own 720p size, 121 frames.  "smart" (Fast HD): made small with
# half the frames, then RIFE doubles the frames and Real-ESRGAN doubles the
# size; ffmpeg delivers 1080p.
SHAPES = {"landscape": (1280, 704), "portrait": (704, 1280), "square": (960, 960)}
SMART_GEN = {"landscape": (832, 480), "portrait": (480, 832), "square": (640, 640)}
SMART_OUT = {"landscape": (1920, 1080), "portrait": (1080, 1920), "square": (1440, 1440)}
# "best": Wan 2.2 14B image-to-video at 720p with the 4-step lightx2v LoRAs
# (installed separately, ~31 GB), RIFE to smooth it, ffmpeg delivers 1080p.
BEST_GEN = {"landscape": (1280, 720), "portrait": (720, 1280), "square": (960, 960)}
BEST_STEPS = {"fast": 4, "standard": 6, "high": 8}
RENDERS = ("smart", "full", "best")
MOTIONS = ("all", "mix")      # mix: only scenes that need movement are animated
KEYFRAME_SIZE = {"landscape": (1344, 768), "portrait": (768, 1344), "square": (1024, 1024)}
QUALITY_STEPS = {"fast": 12, "standard": 20, "high": 30}
REFRESH_DENOISE = 0.3         # how much the face refresh may change a frame
# Rough guesses for an RTX 5090 until real work is timed; after that the
# measured speed (data/studio/speed.json) is used instead.
GUESS_CLIP_S = {"full": {"fast": 150.0, "standard": 240.0, "high": 360.0},
                "smart": {"fast": 60.0, "standard": 95.0, "high": 140.0},
                "best": {"fast": 120.0, "standard": 170.0, "high": 220.0}}
GUESS_PICTURE_S = 20.0        # one scene picture with SDXL
REFRESH_SHARE = 0.6           # a face refresh costs about this much of a picture
JOIN_S = 5.0                  # ffmpeg, per scene
RESUME_WAIT_S = 3600.0        # after a restart, wait this long for the video engine to come back
RESUME_POLL_S = 30.0          # and check this often
_STEP_RE = re.compile(r"(\d+)/(\d+) \[")


def train_cmd(spy: Path, kohya: Path, ckpt: Path, train_dir: Path, out_dir: Path,
              name: str, steps: int = TRAIN_STEPS) -> list[str]:
    """kohya sd-scripts SDXL LoRA, UNet only, fits a 24-32 GB card."""
    return [
        str(spy), str(kohya / "sdxl_train_network.py"),
        "--pretrained_model_name_or_path", str(ckpt),
        "--train_data_dir", str(train_dir), "--output_dir", str(out_dir),
        "--output_name", name, "--save_model_as", "safetensors",
        "--network_module", "networks.lora", "--network_dim", "16", "--network_alpha", "8",
        "--network_train_unet_only", "--cache_text_encoder_outputs", "--cache_latents",
        "--resolution", "1024,1024", "--enable_bucket",
        "--min_bucket_reso", "512", "--max_bucket_reso", "1536",
        "--train_batch_size", "1", "--max_train_steps", str(int(steps)),
        "--learning_rate", "1e-4", "--lr_scheduler", "constant", "--optimizer_type", "AdamW",
        "--mixed_precision", "bf16", "--save_precision", "fp16",
        "--gradient_checkpointing", "--sdpa", "--no_half_vae",
        "--caption_extension", ".txt", "--seed", "42", "--max_data_loader_n_workers", "0",
    ]


def kohya_dataset(cdir: Path, rec: dict[str, Any]) -> Path:
    """
    kohya's layout: <img>/<repeats>_<name>/ with an image + .txt caption each.
    Returns the <img> folder to pass as --train_data_dir.
    """
    img = cdir / "kohya" / "img"
    if img.exists():
        shutil.rmtree(img)
    sub = img / f"10_{rec['trigger']}"
    sub.mkdir(parents=True)
    for i, d in enumerate(x for x in rec.get("dataset", []) if x.get("use")):
        src = cdir / d["file"]
        dst = sub / f"{i:03d}{src.suffix}"
        shutil.copyfile(src, dst)
        dst.with_suffix(".txt").write_text(
            f"{rec['trigger']}, {rec['description']}, {d['pose']}, {wfs.style_text(rec['style'])}",
            "utf-8")
    return img


class Studio:
    def __init__(self, engine, base_dir: Path, media_dir: Path, comfy_url: str) -> None:
        self.engine = engine
        self.base = Path(base_dir)
        self.media_dir = Path(media_dir)
        self.data = self.base / "data" / "studio"
        self.chars = Store(self.data / "characters", "character.json")
        self.stories = Store(self.data / "stories", "story.json")
        self.setup = VideoSetup(self.base, comfy_url, script="studio.sh", name="studio")
        self.best = VideoSetup(self.base, comfy_url, script="studio_best.sh", name="studio_best")
        self.comfy_dir = self.base / "comfyui" / "ComfyUI"
        self.spy = self.base / "studio" / "venv" / "bin" / "python"
        self.kohya = self.base / "studio" / "sd-scripts"
        self.lock = asyncio.Lock()
        self.tasks: dict[str, asyncio.Task] = {}
        self.busy: str | None = None
        self._pause: set[str] = set()
        self._resume: list[str] = []          # stories a restart stopped, continued by themselves
        self._resume_task: asyncio.Task | None = None
        self._replan: list[str] = []          # long films whose scenes a restart cut off
        self._recover()

    # ── infrastructure ───────────────────────────────────────────────────

    def _recover(self) -> None:
        """Work that was running when the engine stopped is marked, not lost."""
        for c in self.chars.all():
            if c.get("status") in ("drawing", "posing", "training"):
                c.update(status=c.get("resume_status") or "draft", working=False,
                         message="interrupted by a restart — press the button again")
                self.chars.save(c)
        for s in self.stories.all():
            if s.get("status") in ("planning",) and s.get("auto_render"):
                # a long Video Studio film: nobody is waiting at the screen to
                # press anything, so the scenes are simply written again
                s.update(message="stopped by a restart — writing the scenes again…")
                self.stories.save(s)
                self._replan.append(s["id"])
            elif s.get("status") in ("planning",):
                s.update(status="failed", error="planning was interrupted by a restart")
                self.stories.save(s)
            elif s.get("status") in ("rendering", "assembling"):
                # A restart (server reboot, crash, update) is not the user's
                # choice: the story continues by itself once the video engine
                # is back. Only a story the user paused stays paused.
                s.update(status="paused", auto_resume=True,
                         message="stopped by a restart — it continues by itself as soon as "
                                 "the video engine is running again")
                self.stories.save(s)
                self._resume.append(s["id"])

    # ── continue after a restart ─────────────────────────────────────────

    def start_auto_resume(self) -> None:
        """Called at engine start-up (inside the running event loop), and again
        whenever a long film is waiting for the video engine."""
        while self._replan:
            sid = self._replan.pop(0)
            self._spawn(f"s:{sid}", self._plan(sid), self._story_fail(sid, "failed"))
        if self._resume and (self._resume_task is None or self._resume_task.done()):
            self._resume_task = asyncio.create_task(self._auto_resume(), name="studio-auto-resume")

    def stop_auto_resume(self) -> None:
        if self._resume_task is not None and not self._resume_task.done():
            self._resume_task.cancel()

    async def _auto_resume(self, wait_s: float | None = None, poll_s: float | None = None) -> None:
        """
        After a reboot ComfyUI takes a few minutes to come up (boot.sh and the
        watchdog start it). Wait for it, then continue every story a restart
        stopped, in order; they run one at a time behind the GPU lock. If the
        engine is not back within wait_s, say so and leave Continue to the user.
        """
        wait_s = RESUME_WAIT_S if wait_s is None else wait_s
        poll_s = RESUME_POLL_S if poll_s is None else poll_s
        deadline = time.monotonic() + wait_s
        while self._resume:
            try:
                await self._require()
            except RuntimeError as e:
                if time.monotonic() >= deadline:
                    for sid in self._resume:
                        self._resume_note(sid, f"could not continue by itself ({e}) — press Continue")
                    self._resume.clear()
                    return
                await asyncio.sleep(poll_s)
                continue
            sid = self._resume.pop(0)
            try:
                s = self.stories.get(sid)
            except KeyError:
                continue                                  # deleted in the meantime
            if s.get("status") != "paused" or not s.get("auto_resume"):
                continue                                  # the user already pressed Continue / Pause
            try:
                await self.render_story(sid, s.get("render_stage") or "all")
                log.info("story %s continues after a restart", sid)
            except (RuntimeError, ValueError) as e:
                self._resume_note(sid, f"could not continue by itself ({e}) — press Continue")

    def _resume_note(self, sid: str, message: str) -> None:
        try:
            s = self.stories.get(sid)
        except KeyError:
            return
        s.update(auto_resume=False, message=message)
        self.stories.save(s)

    @property
    def comfy(self):
        return self.engine.comfy

    async def status(self) -> dict[str, Any]:
        st = await self.setup.status()
        video_ready = (self.base / "data" / "video.ready").exists()
        engine_up = await self.setup.engine_up() if video_ready else False
        return {
            **st,
            "video_installed": video_ready,
            "engine_running": engine_up,
            "ffmpeg": mt.have_ffmpeg(),
            "busy": self.busy,
            "styles": list(wfs.STYLES),
            "shapes": list(SHAPES),
            "qualities": list(QUALITY_STEPS),
            "speed": {r: {q: self._speed(q, r) for q in QUALITY_STEPS} for r in RENDERS},
            "seconds_per_scene": pl.SECONDS_PER_SCENE,
            "max_scenes": pl.MAX_SCENES,
            "smart_ready": self.smart_ready(),
            "best": self.best_status(),
            # more than one GPU: scenes render side by side, one per card
            "gpus": len(await self._ready_cards() or [0]),
        }

    def best_status(self) -> dict[str, Any]:
        st = self.best.state
        return {"installed": self.best.installed,
                "setup": {k: v for k, v in st.items() if k != "log"},
                "log": st.get("log", [])[-40:]}

    def smart_ready(self) -> bool:
        """Were Fast HD's parts installed (older installs need Setup run once more)?"""
        return ((self.comfy_dir / "models" / "upscale_models" / wfs.UPSCALE_MODEL).exists()
                and (self.comfy_dir / "custom_nodes" / "ComfyUI-Frame-Interpolation").is_dir())

    # ── speed: measured on this GPU, used for every time estimate ────────

    def _speed_file(self) -> Path:
        return self.data / "speed.json"

    def _speeds(self) -> dict[str, Any]:
        try:
            return json.loads(self._speed_file().read_text("utf-8"))
        except (OSError, ValueError):
            return {}

    def _speed(self, quality: str, render: str = "smart") -> dict[str, Any]:
        """Seconds per clip and per picture, and whether the clip time was measured here."""
        m = self._speeds()
        clip = m.get(f"clip_{render}_{quality}")
        guess = GUESS_CLIP_S.get(render, GUESS_CLIP_S["smart"]).get(quality, 240.0)
        return {"clip_s": round(clip or guess, 1),
                "picture_s": round(m.get("picture") or GUESS_PICTURE_S, 1),
                "refresh_share": REFRESH_SHARE, "join_s": JOIN_S,
                "measured": bool(clip)}

    def _record_speed(self, key: str, seconds: float) -> None:
        m = self._speeds()
        old = m.get(key)
        m[key] = seconds if not old else old * 0.7 + seconds * 0.3   # smooth, follow changes
        self.data.mkdir(parents=True, exist_ok=True)
        tmp = self._speed_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(m), "utf-8")
        os.replace(tmp, self._speed_file())

    async def _require(self) -> None:
        if not self.setup.installed:
            raise RuntimeError("Story Studio is not set up yet — press Setup on the Story Studio page")
        if self.comfy is None or not await self.setup.engine_up():
            raise RuntimeError("the video engine is not running — turn it on in Video Studio")

    def _spawn(self, key: str, coro, on_error) -> None:
        t = self.tasks.get(key)
        if t is not None and not t.done():
            coro.close()
            raise RuntimeError("this is already being worked on")

        async def wrap():
            try:
                await coro
            except asyncio.CancelledError:
                on_error("cancelled")
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("studio task %s failed", key)
                on_error(f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e))
            finally:
                self.tasks.pop(key, None)

        self.tasks[key] = asyncio.create_task(wrap())

    # ── more than one GPU: one step per card at a time ───────────────────

    async def _ready_cards(self) -> list[int] | None:
        """Cards whose video engine answers (None: one GPU, nothing to choose)."""
        fn = getattr(self.engine, "video_cards_ready", None)
        if fn is None:
            return None
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            log.warning("could not check which GPUs have a video engine: %s", e)
            return None

    def _comfy_on(self, lease):
        """The video engine of the card a lease holds (card 0's otherwise)."""
        device = getattr(lease, "device", None)
        fn = getattr(self.engine, "comfy_for", None)
        if device is None or fn is None:
            return self.comfy
        return fn(device) or self.comfy

    async def _each(self, sid: str, items: list[Any], fn) -> None:
        """
        fn(item) for every item — as many at a time as there are GPUs with a
        video engine, one after another with one GPU. After a failure or a
        Pause no new item starts; the ones already rendering are allowed to
        finish (their work is kept), then the failure / pause goes on up.
        """
        items = list(items)
        cards = await self._ready_cards() if len(items) > 1 else None
        width = min(len(cards), len(items)) if cards else 1
        if width <= 1:
            for it in items:
                await fn(it)
            return
        queue, errors = list(items), []

        async def worker() -> None:
            while queue and not errors and sid not in self._pause:
                it = queue.pop(0)
                try:
                    await fn(it)
                except Exception as e:  # noqa: BLE001
                    errors.append(e)
                    return

        tasks = [asyncio.create_task(worker()) for _ in range(width)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if errors:
            raise errors[0]
        self._check_pause(sid)

    async def _render(self, wf: dict[str, Any], dest: Path, *, label: str,
                      timeout: float = 1800) -> list[Path]:
        """Run one ComfyUI workflow with a whole card; returns the files it made."""
        cards = await self._ready_cards()
        async with self.engine.arbiter.lease(
            vram_mb=24000, lease_type=LeaseType.EXCLUSIVE, owner="studio",
            model=f"comfyui:{label}", timeout_s=3600,
            **({"devices": cards} if cards is not None else {}),
        ) as lease:
            comfy = self._comfy_on(lease)
            devices = tuple(getattr(lease, "devices", ()) or ())
            if devices:
                await self.engine._free_vram_for_video(devices)
            else:
                await self.engine._free_vram_for_video()
            pid = await comfy.queue(wf)
            try:
                entry = await comfy.wait(pid, timeout_s=timeout)
            except asyncio.CancelledError:
                await comfy.interrupt()
                raise
            items = comfy.collect_outputs(entry)
            if not items:
                raise RuntimeError(f"the {label} step finished but produced no file")
            return [await comfy.download(i, dest) for i in items]

    async def _upload(self, path: Path) -> str:
        # Every card's engine reads the same input folder. Two scenes can send
        # a file with the same name at the same moment (last_1.png of scene 3
        # and of scene 4), so the name carries where the file came from.
        tag = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
        return await self.comfy.upload_image(path.read_bytes(), f"{tag}_{path.name}")

    async def _llm(self, messages: list[dict[str, str]], max_tokens: int = 3000) -> str:
        model, _ = self.engine.registry.resolve_role("creative")
        if not model:
            raise RuntimeError("no chat model is installed — pull one in Model Hub (e.g. qwen3:14b)")
        info = self.engine.registry.get(model)
        async with self.engine.arbiter.lease(
            vram_mb=info.vram_mb if info else 0, lease_type=LeaseType.SHARED,
            owner="studio.plan", model=model,
        ):
            res = await self.engine.client.chat(model, messages, max_tokens=max_tokens,
                                                temperature=0.8, timeout_s=900)
        return pl.clean_llm(res.content or "")

    # ── characters ───────────────────────────────────────────────────────

    def character_list(self) -> list[dict[str, Any]]:
        return [self._char_view(c) for c in self.chars.all()]

    def character(self, cid: str) -> dict[str, Any]:
        return self._char_view(self.chars.get(cid))

    def _char_view(self, c: dict[str, Any]) -> dict[str, Any]:
        c = dict(c)
        c["working"] = c["id"] in self.tasks
        return c

    def _char_fail(self, cid: str, back: str):
        def f(err: str) -> None:
            try:
                c = self.chars.get(cid)
            except KeyError:
                return
            c.update(status=back, error=err, message="")
            self.chars.save(c)
        return f

    async def create_character(self, name: str, description: str, style: str) -> dict[str, Any]:
        name = " ".join((name or "").split())[:40]
        description = " ".join((description or "").split())[:400]
        if not name or not description:
            raise ValueError("a character needs a name and a description")
        if style not in wfs.STYLES:
            style = "cartoon"
        if any(c["name"].lower() == name.lower() for c in self.chars.all()):
            raise ValueError(f"there is already a character called {name}")
        await self._require()
        cid = Store.new_id()
        rec = {
            "id": cid, "name": name, "description": description, "style": style,
            "trigger": f"bc{cid[:6]}", "status": "draft", "message": "", "error": None,
            "progress": 0, "candidates": [], "master": None, "dataset": [],
            "lora": None, "created_at": time.time(),
        }
        self.chars.save(rec)
        self._spawn(cid, self._draw_candidates(cid), self._char_fail(cid, "draft"))
        return rec

    async def more_candidates(self, cid: str) -> None:
        c = self.chars.get(cid)
        await self._require()
        self._spawn(cid, self._draw_candidates(cid), self._char_fail(cid, c["status"]))

    async def _draw_candidates(self, cid: str) -> None:
        async with self.lock:
            c = self.chars.get(cid)
            self.busy = f"drawing {c['name']}"
            c.update(status="drawing", resume_status=c["status"] if c["status"] != "drawing" else "draft",
                     message="drawing 4 pictures…", error=None)
            self.chars.save(c)
            try:
                prompt = (f"character design of {c['name']}, {c['description']}, full body, "
                          f"standing, front view, plain white background, "
                          f"{wfs.style_text(c['style'])}, high quality")
                wf = wfs.sdxl_image(prompt, width=832, height=1216, batch=4,
                                    seed=random.randint(1, 2**31 - 1), prefix=f"boss/char_{cid}")
                files = await self._render(wf, self.chars.dir(cid) / "candidates", label="character")
            finally:
                self.busy = None
            c = self.chars.get(cid)
            c["candidates"] += [f"candidates/{f.name}" for f in files]
            c.update(status="choose", message="pick the picture that looks right")
            self.chars.save(c)

    def pick(self, cid: str, file: str) -> dict[str, Any]:
        c = self.chars.get(cid)
        if file not in c["candidates"]:
            raise ValueError("that picture is not one of this character's candidates")
        if cid in self.tasks:
            raise RuntimeError("wait for the current step to finish")
        d = self.chars.dir(cid)
        shutil.copyfile(d / file, d / "master.png")
        c.update(master="master.png", status="picked", message="", error=None)
        return self.chars.save(c)

    async def build_dataset(self, cid: str) -> None:
        c = self.chars.get(cid)
        if not c.get("master"):
            raise ValueError("pick the character's picture first")
        await self._require()
        self._spawn(cid, self._draw_dataset(cid), self._char_fail(cid, c["status"]))

    async def _draw_dataset(self, cid: str) -> None:
        async with self.lock:
            c = self.chars.get(cid)
            self.busy = f"drawing poses of {c['name']}"
            c.update(status="posing", resume_status="picked", dataset=[], progress=0,
                     error=None, message="drawing the character in 16 poses…")
            self.chars.save(c)
            try:
                d = self.chars.dir(cid)
                ref = await self._upload(d / "master.png")
                for i, pose in enumerate(POSES):
                    prompt = (f"{c['name']}, {c['description']}, {pose}, simple plain background, "
                              f"{wfs.style_text(c['style'])}, high quality")
                    wf = wfs.sdxl_image(prompt, width=896, height=1152, ref_image=ref,
                                        ref_weight=0.8, seed=random.randint(1, 2**31 - 1),
                                        prefix=f"boss/pose_{cid}")
                    files = await self._render(wf, d / "dataset", label="pose")
                    c = self.chars.get(cid)
                    c["dataset"].append({"file": f"dataset/{files[0].name}", "pose": pose, "use": True})
                    c.update(progress=int((i + 1) * 100 / len(POSES)),
                             message=f"pose {i + 1} of {len(POSES)}")
                    self.chars.save(c)
            finally:
                self.busy = None
            c = self.chars.get(cid)
            c.update(status="review", message="untick the pictures that do not look like the character")
            self.chars.save(c)

    def toggle(self, cid: str, file: str, use: bool) -> dict[str, Any]:
        c = self.chars.get(cid)
        for d in c["dataset"]:
            if d["file"] == file:
                d["use"] = bool(use)
                return self.chars.save(c)
        raise ValueError("no such picture in this character's set")

    async def train(self, cid: str) -> None:
        c = self.chars.get(cid)
        n = sum(1 for d in c.get("dataset", []) if d.get("use"))
        if n < MIN_DATASET:
            raise ValueError(f"keep at least {MIN_DATASET} good pictures to train (now {n})")
        await self._require()
        if not self.spy.exists() or not (self.kohya / "sdxl_train_network.py").exists():
            raise RuntimeError("the character trainer is not installed — run the Story Studio setup again")
        self._spawn(cid, self._train(cid), self._char_fail(cid, "review"))

    async def _train(self, cid: str) -> None:
        async with self.lock:
            c = self.chars.get(cid)
            self.busy = f"training {c['name']}"
            c.update(status="training", resume_status="review", progress=0, error=None,
                     message="preparing the training pictures…")
            self.chars.save(c)
            d = self.chars.dir(cid)
            try:
                img = kohya_dataset(d, c)
                out = d / "kohya" / "out"
                out.mkdir(parents=True, exist_ok=True)
                name = f"boss_{cid}"
                cmd = train_cmd(self.spy, self.kohya,
                                self.comfy_dir / "models" / "checkpoints" / wfs.SDXL_CKPT,
                                img, out, name)
                cards = await self._ready_cards()
                async with self.engine.arbiter.lease(
                    vram_mb=24000, lease_type=LeaseType.EXCLUSIVE, owner="studio.train",
                    model="kohya:sdxl-lora", timeout_s=3600,
                    **({"devices": cards} if cards is not None else {}),
                ) as lease:
                    devices = tuple(getattr(lease, "devices", ()) or ())
                    if devices:
                        await self.engine._free_vram_for_video(devices)
                    else:
                        await self.engine._free_vram_for_video()
                    await self._comfy_on(lease).free()
                    await self._run_trainer(cid, cmd, d / "kohya" / "train.log",
                                            gpu=devices[0] if devices else None)
                lora = out / f"{name}.safetensors"
                if not lora.exists():
                    raise RuntimeError("training finished without writing the LoRA file — see kohya/train.log")
                dest = self.comfy_dir / "models" / "loras" / f"{name}.safetensors"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(lora, dest)
            finally:
                self.busy = None
            c = self.chars.get(cid)
            c.update(status="ready", lora=f"{name}.safetensors", progress=100,
                     message="ready — use this character in a story")
            self.chars.save(c)

    async def _run_trainer(self, cid: str, cmd: list[str], logfile: Path,
                           gpu: int | None = None) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HOME": str(self.base / "studio" / "hf")}
        if gpu is not None:
            # more than one GPU: train on the card this job was given, not on GPU 0
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(self.kohya), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        assert proc.stdout is not None
        tail = ""
        last = 0.0
        try:
            with logfile.open("w", encoding="utf-8") as lf:
                while True:
                    chunk = await proc.stdout.read(4096)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", "replace")
                    lf.write(text)
                    tail = (tail + text)[-4000:]
                    steps = [(int(a), int(b)) for a, b in _STEP_RE.findall(text) if int(b) >= 100]
                    if steps and time.monotonic() - last > 3:
                        a, b = steps[-1]
                        c = self.chars.get(cid)
                        c.update(progress=int(a * 100 / b), message=f"training step {a} of {b}")
                        self.chars.save(c)
                        last = time.monotonic()
            rc = await proc.wait()
        except asyncio.CancelledError:
            proc.kill()
            raise
        if rc != 0:
            lines = [l for l in re.split(r"[\r\n]+", tail) if l.strip()]
            raise RuntimeError("training failed: " + (lines[-1][:300] if lines else f"exit {rc}"))

    def delete_character(self, cid: str) -> None:
        t = self.tasks.get(cid)
        if t is not None and not t.done():
            t.cancel()
        c = self.chars.get(cid)
        if c.get("lora"):
            try:
                (self.comfy_dir / "models" / "loras" / c["lora"]).unlink()
            except OSError:
                pass
        self.chars.delete(cid)

    # ── stories ──────────────────────────────────────────────────────────

    def story_list(self) -> list[dict[str, Any]]:
        out = []
        for s in self.stories.all():
            v = {k: s.get(k) for k in ("id", "title", "status", "message", "error", "progress",
                                       "final", "created_at", "minutes", "style", "shape",
                                       "render", "motion")}
            v["scene_count"] = len(s.get("scenes", []))
            v["done_scenes"] = sum(1 for x in s.get("scenes", []) if x.get("status") == "done")
            v["working"] = f"s:{s['id']}" in self.tasks
            v["minutes_left"] = self._estimate(s)["minutes_left"]
            out.append(v)
        return out

    def story(self, sid: str) -> dict[str, Any]:
        s = dict(self.stories.get(sid))
        s["working"] = f"s:{sid}" in self.tasks
        s["estimate"] = self._estimate(s)
        return s

    # ── per-scene facts used by rendering, progress and estimates ─────────

    @staticmethod
    def _secs(x: dict[str, Any]) -> float:
        """How long the scene lasts: its voice, or a guess before the voice exists."""
        return x.get("seconds") or (pl.SECONDS_PER_SCENE if (x.get("narration") or "").strip() else 4.0)

    def _want(self, s: dict[str, Any], x: dict[str, Any]) -> int:
        """Clips this scene needs (0 = a still picture with a slow zoom)."""
        if s.get("motion") == "mix" and not x.get("moving", True):
            return 0
        return pl.clip_count(self._secs(x))

    def _progress(self, s: dict[str, Any]) -> int:
        total = done = 0.0
        for x in s.get("scenes", []):
            want = self._want(s, x)
            total += 1 + 4 * want + 0.5
            if x.get("status") == "done":
                done += 1 + 4 * want + 0.5
            else:
                done += (1 if x.get("keyframe") else 0) + 4 * min(want, len(x.get("clips") or []))
        return int(100 * done / total) if total else 0

    def _estimate(self, s: dict[str, Any]) -> dict[str, Any]:
        # stories made before Fast HD existed keep rendering at full size
        sp = self._speed(s.get("quality", "standard"), s.get("render", "full"))
        scenes = s.get("scenes", [])
        refresh = sp["picture_s"] * sp["refresh_share"] if s.get("characters") else 0.0

        # more than one GPU: the GPU work is shared between the cards (joining
        # the scenes with ffmpeg is not)
        arb = getattr(self.engine, "arbiter", None)
        cards = arb.cards if getattr(arb, "multi", False) else 1

        def cost(x, fresh: bool) -> tuple[int, float]:
            want = self._want(s, x)
            have = 0 if fresh else len(x.get("clips") or [])
            clips = max(0, want - have)
            refreshes = max(0, want - 1) - max(0, have - 1)
            gpu = (clips * sp["clip_s"] + max(0, refreshes) * refresh
                   + (sp["picture_s"] if fresh or not x.get("keyframe") else 0))
            return clips, gpu / cards + sp["join_s"]

        left = [cost(x, False) for x in scenes if x.get("status") != "done"]
        whole = [cost(x, True) for x in scenes]
        return {"clips_left": sum(c for c, _ in left), "clips_total": sum(c for c, _ in whole),
                "minutes_left": round(sum(t for _, t in left) / 60),
                "minutes_total": round(sum(t for _, t in whole) / 60),
                "video_minutes": round(sum(self._secs(x) for x in scenes) / 60, 1),
                "still_scenes": sum(1 for x in scenes if self._want(s, x) == 0),
                "measured": sp["measured"], "gpus": cards}

    def _story_fail(self, sid: str, status: str):
        def f(err: str) -> None:
            try:
                s = self.stories.get(sid)
            except KeyError:
                return
            s.update(status=status if err != "cancelled" else "paused", error=None if err == "cancelled" else err,
                     message="paused" if err == "cancelled" else "")
            self.stories.save(s)
        return f

    async def create_story(self, *, title: str, idea: str = "", script: str = "",
                           characters: list[str] | None = None, minutes: float = 2,
                           style: str = "cartoon", shape: str = "landscape",
                           quality: str = "standard", render: str = "smart",
                           motion: str = "all", auto_render: bool = False) -> dict[str, Any]:
        """auto_render: once the scenes are written, make the whole film by
        itself (Video Studio's long lengths) instead of stopping for a check."""
        title = " ".join((title or "").split())[:80] or "My story"
        idea, script = (idea or "").strip()[:4000], (script or "").strip()[:60000]
        if not idea and not script:
            raise ValueError("write a story idea, or paste your own Urdu script")
        chars = []
        for cid in characters or []:
            c = self.chars.get(cid)
            if c.get("status") != "ready":
                raise ValueError(f"{c['name']} is not trained yet")
            chars.append(cid)
        sid = Store.new_id()
        rec = {
            "id": sid, "title": title, "idea": idea, "script": script, "characters": chars,
            "minutes": max(0.25, min(30.0, float(minutes or 2))),
            "style": style if style in wfs.STYLES else "cartoon",
            "shape": shape if shape in SHAPES else "landscape",
            "quality": quality if quality in QUALITY_STEPS else "standard",
            "render": render if render in RENDERS else "smart",
            "motion": motion if motion in MOTIONS else "all",
            "auto_render": bool(auto_render),
            "status": "planning", "message": "writing the scenes…", "error": None,
            "progress": 0, "scenes": [], "final": None, "srt": None, "created_at": time.time(),
        }
        self.stories.save(rec)
        self._spawn(f"s:{sid}", self._plan(sid), self._story_fail(sid, "failed"))
        return rec

    def _story_chars(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for cid in s.get("characters", []):
            try:
                out.append(self.chars.get(cid))
            except KeyError:
                continue
        return out

    async def _plan(self, sid: str) -> None:
        async with self.lock:
            self.busy = "writing a story"
            try:
                s = self.stories.get(sid)
                chars = self._story_chars(s)
                names = [c["name"] for c in chars]
                style = s["style"]
                scenes: list[dict[str, Any]] = []
                if s["script"]:
                    lines = pl.split_script(s["script"])
                    for i in range(0, len(lines), 10):
                        part = list(enumerate(lines[i:i + 10], i + 1))
                        self._story_msg(sid, f"drawing up scenes {i + 1}–{i + len(part)} of {len(lines)}")
                        visuals = await self._ask_list(pl.visuals_prompt(part, names, style))
                        vmap = {int(v.get("n", 0)): v for v in visuals if isinstance(v, dict)}
                        for n, text in part:
                            v = vmap.get(n) or {}
                            scenes.append(self._scene(n, text, str(v.get("visual") or "") or text,
                                                      pl.as_bool(v.get("moving"))))
                else:
                    n = pl.scene_count(s["minutes"])
                    self._story_msg(sid, f"writing the outline ({n} scenes)…")
                    beats = pl.parse_beats(await self._llm(pl.outline_prompt(s["idea"], n, names, style),
                                                           max_tokens=6000))[:n]
                    if len(beats) < 3:
                        raise RuntimeError("the chat model did not return a usable outline — try again")
                    previous = ""
                    for i in range(0, len(beats), 8):
                        part = list(enumerate(beats[i:i + 8], i + 1))
                        self._story_msg(sid, f"writing Urdu scenes {i + 1}–{i + len(part)} of {len(beats)}")
                        got = await self._ask_list(pl.scenes_prompt(s["idea"], part, names, previous))
                        gmap = {int(g.get("n", 0)): g for g in got if isinstance(g, dict)}
                        for k, (num, beat) in enumerate(part):
                            g = gmap.get(num) or (got[k] if k < len(got) and isinstance(got[k], dict) else {})
                            scenes.append(self._scene(num, str(g.get("narration") or "").strip(),
                                                      str(g.get("visual") or beat).strip(),
                                                      pl.as_bool(g.get("moving"))))
                        previous = "; ".join(b for _, b in part)[-600:]
            finally:
                self.busy = None
            s = self.stories.get(sid)
            s.update(scenes=scenes, status="planned", error=None,
                     message="check the scenes, change anything you like, then make the pictures")
            self.stories.save(s)
        # outside the lock: _render_story takes it again
        if s.get("auto_render"):
            try:
                await self._render_checks(s, "all")
            except (RuntimeError, ValueError) as e:
                try:
                    await self._require()
                except RuntimeError:
                    # only the video engine is missing (off, or still starting):
                    # wait for it, like after a restart, instead of stopping here
                    s.update(status="paused", auto_resume=True, render_stage="all",
                             message="the scenes are written — the video starts by itself as soon "
                                     "as the video engine is running")
                    self.stories.save(s)
                    if sid not in self._resume:
                        self._resume.append(sid)
                    self.start_auto_resume()
                    return
                s.update(message=f"the scenes are written, but the video could not start by itself: {e}")
                self.stories.save(s)
                return
            self._mark_rendering(s, "all")
            await self._render_story(sid, "all")

    async def _ask_list(self, messages: list[dict[str, str]]) -> list[Any]:
        last_err: Exception | None = None
        for _ in range(2):
            try:
                return pl.extract_json_array(await self._llm(messages))
            except ValueError as e:
                last_err = e
        raise RuntimeError(f"the chat model's answer could not be read ({last_err}) — try again")

    @staticmethod
    def _scene(n: int, narration: str, visual: str, moving: bool = True) -> dict[str, Any]:
        return {"n": n, "narration": narration, "visual": visual, "moving": bool(moving),
                "status": "new", "seconds": None, "audio": None, "keyframe": None,
                "clips": [], "starts": {}, "video": None, "error": None}

    def _story_msg(self, sid: str, msg: str, **kw) -> None:
        s = self.stories.get(sid)
        s.update(message=msg, **kw)
        self.stories.save(s)

    def update_scene(self, sid: str, n: int, *, narration: str | None = None,
                     visual: str | None = None, moving: bool | None = None) -> dict[str, Any]:
        if f"s:{sid}" in self.tasks:
            raise RuntimeError("pause the story before changing scenes")
        s = self.stories.get(sid)
        redo = {"clips": [], "starts": {}, "video": None, "status": "new"}
        for x in s["scenes"]:
            if x["n"] == n:
                if narration is not None and narration.strip() != x["narration"]:
                    x.update(narration=narration.strip()[:600], audio=None, seconds=None, **redo)
                if visual is not None and visual.strip() != x["visual"]:
                    x.update(visual=visual.strip()[:600], keyframe=None, **redo)
                if moving is not None and bool(moving) != x.get("moving", True):
                    x.update(moving=bool(moving), **redo)     # the picture stays
                s["final"] = None
                if s["status"] == "done":
                    s.update(status="paused", message="press Continue to remake the changed scenes")
                return self.stories.save(s)
        raise ValueError("no such scene")

    def delete_scene(self, sid: str, n: int) -> dict[str, Any]:
        if f"s:{sid}" in self.tasks:
            raise RuntimeError("pause the story before changing scenes")
        s = self.stories.get(sid)
        s["scenes"] = [x for x in s["scenes"] if x["n"] != n]
        s["final"] = None
        return self.stories.save(s)

    def redo_scene(self, sid: str, n: int, new_picture: bool = True) -> dict[str, Any]:
        if f"s:{sid}" in self.tasks:
            raise RuntimeError("pause the story first")
        s = self.stories.get(sid)
        for x in s["scenes"]:
            if x["n"] == n:
                x.update(clips=[], starts={}, video=None, status="new", error=None)
                if new_picture:
                    x["keyframe"] = None
                s["final"] = None
                if s["status"] == "done":
                    s["status"] = "paused"
                    s["message"] = "press Continue to remake the changed scenes"
                return self.stories.save(s)
        raise ValueError("no such scene")

    async def render_story(self, sid: str, stage: str = "all") -> None:
        """stage "pictures": voices + every scene's picture, then stop for a check.
        stage "all": whatever is missing, through to the finished film."""
        s = self.stories.get(sid) if stage in ("all", "pictures") else None
        await self._render_checks(s, stage)
        self._mark_rendering(s, stage)
        self._spawn(f"s:{sid}", self._render_story(sid, stage), self._story_fail(sid, "failed"))

    async def _render_checks(self, s: dict[str, Any] | None, stage: str) -> None:
        if stage not in ("all", "pictures") or s is None:
            raise ValueError("stage must be 'all' or 'pictures'")
        if not s.get("scenes"):
            raise ValueError("this story has no scenes yet")
        await self._require()
        if not mt.have_ffmpeg():
            raise RuntimeError("ffmpeg is missing — run the Story Studio setup again")
        if not self.spy.exists():
            raise RuntimeError("the Urdu voice is not installed — run the Story Studio setup again")
        if s.get("render") == "best" and not self.best.installed:
            raise RuntimeError("Best quality is not installed yet — press Add Best quality on the "
                               "Story Studio page (or choose Fast HD for this story)")

    def _mark_rendering(self, s: dict[str, Any], stage: str) -> None:
        self._pause.discard(s["id"])
        # render_stage lets a restart continue the same kind of run
        s.update(status="rendering", error=None, message="waiting for the GPU…",
                 render_stage=stage, auto_resume=False)
        self.stories.save(s)

    def pause_story(self, sid: str) -> None:
        self.stories.get(sid)
        self._pause.add(sid)

    def _check_pause(self, sid: str) -> None:
        if sid in self._pause:
            self._pause.discard(sid)
            raise asyncio.CancelledError()

    async def _render_story(self, sid: str, stage: str = "all") -> None:
        """
        Work in batches so the GPU swaps models as rarely as possible: all
        pictures (SDXL), then clip 1 of every scene (Wan), then the face
        refresh of every start frame for clip 2 (SDXL), clip 2 (Wan), ...
        Every step is saved, so Pause / a restart lose at most one step.
        """
        async with self.lock:
            s = self.stories.get(sid)
            self.busy = f"making “{s['title']}”"
            try:
                await self._voices(sid)
                await self._pictures(sid)
                if stage == "pictures":
                    s = self.stories.get(sid)
                    s.update(status="pictures", progress=self._progress(s), error=None,
                             message="check every picture — press New picture on any that looks "
                                     "wrong, then press Make the video")
                    self.stories.save(s)
                    return
                tools = await self._tools(self.stories.get(sid))
                await self._clips(sid, tools)
                await self._scene_videos(sid)
                self._check_pause(sid)
                await self._assemble(sid)
            finally:
                self.busy = None

    async def _voices(self, sid: str) -> None:
        s = self.stories.get(sid)
        d = self.stories.dir(sid) / "audio"
        jobs = [{"text": x["narration"], "out": str(d / f"scene_{x['n']:03d}.wav")}
                for x in s["scenes"] if x["narration"] and not x.get("audio")]
        if not jobs:
            return
        self._story_msg(sid, f"recording the Urdu voice for {len(jobs)} scene(s)…")
        d.mkdir(parents=True, exist_ok=True)
        jf = self.stories.dir(sid) / "tts_jobs.json"
        results, err = await self._urdu_tts(jobs, jf)
        s = self.stories.get(sid)
        bad = 0
        for x in s["scenes"]:
            p = str(d / f"scene_{x['n']:03d}.wav")
            r = results.get(p)
            if r and "seconds" in r:
                x.update(audio=f"audio/scene_{x['n']:03d}.wav", seconds=float(r["seconds"]))
            elif r:
                bad += 1
                x["error"] = f"voice: {r.get('error')}"
        self.stories.save(s)
        if not results:
            tail = err.decode("utf-8", "replace").strip().splitlines()[-3:]
            raise RuntimeError("the Urdu voice failed: " + " ".join(tail))
        if bad:
            log.warning("story %s: %d scene voice(s) failed", sid, bad)

    async def _urdu_tts(self, jobs: list[dict], jf: Path) -> tuple[dict, bytes]:
        """Run tools/urdu_tts.py (MMS-TTS) on [{text, out}]; {out: result}."""
        jf.write_text(json.dumps(jobs, ensure_ascii=False), "utf-8")
        env = {**os.environ, "HF_HOME": str(self.base / "studio" / "hf"), "PYTHONUNBUFFERED": "1"}
        proc = await asyncio.create_subprocess_exec(
            str(self.spy), str(self.base / "tools" / "urdu_tts.py"), "--jobs", str(jf),
            env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate()
        results = {}
        for line in out.decode("utf-8", "replace").splitlines():
            try:
                r = json.loads(line)
                results[r["out"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
        return results, err

    async def speak(self, text: str) -> tuple[Path, float]:
        """
        One Urdu voice file for Video Studio's talking video (Wan 2.2 S2V):
        the same voice Story Studio narrates with. Returns (wav, seconds).
        """
        if not Path(self.spy).exists():
            raise RuntimeError("the Urdu voice is part of Story Studio — press Setup in "
                               "Story Studio once, or upload a voice file instead")
        d = self.base / "studio" / "talk"
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"talk-{uuid.uuid4().hex[:10]}.wav"
        results, err = await self._urdu_tts([{"text": text, "out": str(out)}],
                                            d / f"{out.stem}.json")
        r = results.get(str(out)) or {}
        if "seconds" not in r or not out.exists():
            tail = " ".join(err.decode("utf-8", "replace").strip().splitlines()[-3:])
            raise RuntimeError(f"the Urdu voice failed: {r.get('error') or tail or 'no output'}")
        return out, float(r["seconds"])

    # ── rendering steps ──────────────────────────────────────────────────

    def _has(self, sid: str, rel: str | None) -> bool:
        return bool(rel) and (self.stories.dir(sid) / rel).exists()

    def _scene_of(self, sid: str, n: int) -> dict[str, Any]:
        s = self.stories.get(sid)
        x = next((v for v in s["scenes"] if v["n"] == n), None)
        if x is None:
            raise KeyError("scene vanished")
        return x

    def _clips_of(self, sid: str, x: dict[str, Any]) -> list[str]:
        """The scene's clips that are really on disk, in order, stopping at a gap."""
        out = []
        for c in x.get("clips") or []:
            if not self._has(sid, c):
                break
            out.append(c)
        return out

    def _step(self, sid: str, msg: str) -> None:
        self._check_pause(sid)
        s = self.stories.get(sid)
        self._story_msg(sid, msg, progress=self._progress(s))

    async def _look(self, x: dict[str, Any], chars: list[dict[str, Any]]):
        """Who is in the scene, their LoRAs and the first one's reference picture."""
        present = pl.characters_in(x["visual"], chars)[:2]
        loras = [(c["lora"], 0.85) for c in present if c.get("lora")]
        ref = None
        if present and present[0].get("master"):
            ref = await self._upload(self.chars.dir(present[0]["id"]) / present[0]["master"])
        return present, loras, ref

    async def _tools(self, s: dict[str, Any]) -> dict[str, bool]:
        """What Fast HD can use on this server right now (missing parts are skipped)."""
        render = s.get("render", "full")
        if render == "full":
            return {"interpolate": False, "upscale": False}
        rife = await self.comfy.has_node(wfs.RIFE_NODE)
        if render == "best":     # already 720p: smooth it, ffmpeg makes the 1080p
            return {"interpolate": rife, "upscale": False}
        up = (self.comfy_dir / "models" / "upscale_models" / wfs.UPSCALE_MODEL).exists()
        if not (up and rife):
            log.warning("Fast HD: upscaler=%s interpolation=%s — run Story Studio setup again", up, rife)
        return {"interpolate": rife, "upscale": up}

    def _sizes(self, s: dict[str, Any]) -> tuple[tuple[int, int], tuple[int, int]]:
        shape = s["shape"]
        if s.get("render", "full") == "smart":
            return SMART_GEN[shape], SMART_OUT[shape]
        if s.get("render") == "best":
            return BEST_GEN[shape], SMART_OUT[shape]
        return SHAPES[shape], SHAPES[shape]

    async def _pictures(self, sid: str) -> None:
        """Step 1: the first picture of every unfinished scene, one SDXL batch."""
        s = self.stories.get(sid)
        chars = self._story_chars(s)
        style = wfs.style_text(s["style"])
        todo = [x["n"] for x in s["scenes"]
                if x["status"] != "done" and not self._has(sid, x.get("keyframe"))]

        async def picture(n: int) -> None:
            self._step(sid, f"drawing picture {todo.index(n) + 1} of {len(todo)} (scene {n})")
            x = self._scene_of(sid, n)
            present, loras, ref = await self._look(x, chars)
            kw, kh = KEYFRAME_SIZE[s["shape"]]
            wf = wfs.sdxl_image(pl.image_prompt(x["visual"], present, style),
                                width=kw, height=kh, loras=loras, ref_image=ref, ref_weight=0.45,
                                seed=random.randint(1, 2**31 - 1), prefix=f"boss/story_{sid}")
            t0 = time.monotonic()
            files = await self._render(wf, self.stories.dir(sid) / f"scene_{n:03d}", label="keyframe")
            self._record_speed("picture", time.monotonic() - t0)
            # a new picture makes the scene's old clips wrong
            self._set_scene(sid, n, keyframe=f"scene_{n:03d}/{files[0].name}",
                            clips=[], starts={}, video=None)

        await self._each(sid, todo, picture)    # two GPUs: two pictures at a time

    async def _clips(self, sid: str, tools: dict[str, bool]) -> None:
        """Step 2: clips in rounds — clip 1 of every scene, then clip 2, ..."""
        s = self.stories.get(sid)
        chars = self._story_chars(s)
        style = wfs.style_text(s["style"])
        (w, h), _ = self._sizes(s)
        render = s.get("render", "full")
        if render == "best":
            frames, steps = 81, BEST_STEPS[s["quality"]]   # 81 frames at 16 fps = 5 s
        else:
            frames = 61 if tools["interpolate"] else 121  # RIFE doubles 61 -> ~121
            steps = QUALITY_STEPS[s["quality"]]
        speed_key = f"clip_{s.get('render', 'full')}_{s['quality']}"
        root = self.stories.dir(sid)
        for rnd in range(1, pl.MAX_CLIPS_PER_SCENE + 1):
            s = self.stories.get(sid)
            todo = [x["n"] for x in s["scenes"]
                    if x["status"] != "done" and self._has(sid, x.get("keyframe"))
                    and self._want(s, x) >= rnd and len(self._clips_of(sid, x)) == rnd - 1]
            if not todo:
                continue
            # two GPUs: two scenes at a time (each scene's clips stay in order,
            # because a round only starts once the one before it is finished)
            async def ready(n: int, rnd: int = rnd, todo: list[int] = todo) -> None:
                self._step(sid, f"getting clip {rnd} ready, keeping faces the same "
                                f"({todo.index(n) + 1} of {len(todo)})")
                await self._start_frame(sid, n, rnd, chars, style)

            async def animate(n: int, rnd: int = rnd, todo: list[int] = todo) -> None:
                self._step(sid, f"animating clip {rnd} — {todo.index(n) + 1} of {len(todo)} "
                                f"(scene {n})")
                x = self._scene_of(sid, n)
                start = x["keyframe"] if rnd == 1 else (x.get("starts") or {}).get(str(rnd))
                if not self._has(sid, start):
                    raise RuntimeError(f"scene {n}: the start picture for clip {rnd} is missing — press Continue")
                name = await self._upload(root / start)
                wf = self._i2v(pl.video_prompt(x["visual"], style), name, w, h, steps, frames,
                               prefix=f"boss/story_{sid}", tools=tools, render=render)
                t0 = time.monotonic()
                files = await self._render(wf, root / f"scene_{n:03d}", label="clip", timeout=2400)
                self._record_speed(speed_key, time.monotonic() - t0)
                vids = [f for f in files if f.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv")] or files
                self._set_scene(sid, n, clips=self._clips_of(sid, x) + [f"scene_{n:03d}/{vids[0].name}"])

            if rnd > 1:   # start frames first: one SDXL batch for the whole round
                await self._each(sid, todo, ready)
            await self._each(sid, todo, animate)

    async def _start_frame(self, sid: str, n: int, rnd: int, chars: list[dict[str, Any]],
                           style: str) -> None:
        """The picture clip `rnd` starts from: the last frame of the clip before,
        with the characters' faces refreshed from their training."""
        x = self._scene_of(sid, n)
        starts = dict(x.get("starts") or {})
        if self._has(sid, starts.get(str(rnd))):
            return
        root = self.stories.dir(sid)
        sd = root / f"scene_{n:03d}"
        clips = self._clips_of(sid, x)
        last = sd / f"last_{rnd - 1}.png"
        await mt.run(mt.last_frame_cmd(root / clips[rnd - 2], last), timeout=120)
        rel = f"scene_{n:03d}/{last.name}"
        present, loras, ref = await self._look(x, chars)
        if loras:   # only a trained character has a look to pull the frame back to
            s = self.stories.get(sid)
            kw, kh = KEYFRAME_SIZE[s["shape"]]
            wf = wfs.sdxl_refresh(await self._upload(last), pl.image_prompt(x["visual"], present, style),
                                  width=kw, height=kh, denoise=REFRESH_DENOISE,
                                  seed=random.randint(1, 2**31 - 1), loras=loras, ref_image=ref,
                                  prefix=f"boss/story_{sid}")
            files = await self._render(wf, sd, label="refresh")
            rel = f"scene_{n:03d}/{files[0].name}"
        starts[str(rnd)] = rel
        self._set_scene(sid, n, starts=starts)

    async def _scene_videos(self, sid: str) -> None:
        """Step 3: each scene = its clips (cross-faded) or its picture (slow zoom) + voice."""
        s = self.stories.get(sid)
        _, (ow, oh) = self._sizes(s)
        root = self.stories.dir(sid)
        for x in [v for v in s["scenes"] if v["status"] != "done"]:
            n = x["n"]
            want, clips = self._want(s, x), self._clips_of(sid, x)
            if not self._has(sid, x.get("keyframe")) or len(clips) < want:
                raise RuntimeError(f"scene {n} is not finished — press Continue")
            self._step(sid, f"adding the voice to scene {n}")
            audio = root / x["audio"] if self._has(sid, x.get("audio")) else None
            out = root / f"scene_{n:03d}" / "scene.mp4"
            if want == 0:
                cmd = mt.still_cmd(root / x["keyframe"], audio, self._secs(x) + 0.4, out, ow, oh,
                                   zoom_in=n % 2 == 1)
            else:
                secs = x.get("seconds") or pl.CLIP_SECONDS * len(clips)
                durs = [await mt.duration(root / c) for c in clips]
                cmd = mt.scene_cmd([root / c for c in clips], audio, secs + 0.4, out, ow, oh,
                                   durations=durs)
            await mt.run(cmd)
            self._set_scene(sid, n, video=f"scene_{n:03d}/scene.mp4", status="done", error=None)

    def _set_scene(self, sid: str, n: int, **kw) -> dict[str, Any]:
        s = self.stories.get(sid)
        for x in s["scenes"]:
            if x["n"] == n:
                x.update(kw)
                self.stories.save(s)
                return x
        raise KeyError("scene vanished")

    def _i2v(self, prompt: str, image: str, w: int, h: int, steps: int, frames: int, *,
             prefix: str, tools: dict[str, bool] | None = None,
             render: str = "smart") -> dict[str, Any]:
        from app.multimodal.media import WAN_NEGATIVE
        tools = tools or {}
        if render == "best":
            smooth = bool(tools.get("interpolate"))
            # RIFE doubles the frames, so the clip plays at 32 fps and keeps its length
            wf = wfs.wan14b_i2v(prompt, WAN_NEGATIVE, image, width=w, height=h, frames=frames,
                                steps=steps, seed=random.randint(1, 2**31 - 1),
                                fps=wfs.WAN14_FPS * (2 if smooth else 1), prefix=prefix)
            if smooth:
                wfs.smooth_and_sharp(wf, interpolate=True, upscale=False)
            return wf
        wf, missing = self.comfy.fill(self.comfy.load_workflow("wan22-video-i2v"), {
            "PROMPT": prompt, "NEGATIVE": WAN_NEGATIVE, "WIDTH": w, "HEIGHT": h,
            "FRAMES": frames, "FPS": mt.FPS, "STEPS": steps, "CFG": 5.0,
            "SEED": random.randint(1, 2**31 - 1), "IMAGE": image,
        })
        if missing:
            raise RuntimeError(f"the image-to-video workflow needs: {', '.join(missing)}")
        for node in wf.values():
            if node.get("class_type") == "SaveVideo":
                node["inputs"]["filename_prefix"] = prefix
        if tools and (tools.get("interpolate") or tools.get("upscale")):
            wfs.smooth_and_sharp(wf, interpolate=bool(tools.get("interpolate")),
                                 upscale=bool(tools.get("upscale")))
        return wf

    async def _assemble(self, sid: str) -> None:
        s = self.stories.get(sid)
        s.update(status="assembling", message="joining all scenes into one video…", progress=99)
        self.stories.save(s)
        root = self.stories.dir(sid)
        files, entries, t = [], [], 0.0
        for x in s["scenes"]:
            if x.get("status") != "done" or not x.get("video"):
                continue
            p = root / x["video"]
            secs = await mt.duration(p)
            files.append(p)
            entries.append((t + 0.1, t + max(0.5, secs - 0.2), x.get("narration") or ""))
            t += secs
        if not files:
            raise RuntimeError("no finished scenes to join")
        (root / "list.txt").write_text(mt.concat_list(files), "utf-8")
        srt = root / "subtitles_ur.srt"
        srt.write_text(mt.make_srt(entries), "utf-8")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "-", s["title"]).strip("-")[:40] or "story"
        final = root / f"{safe}.mp4"
        await mt.run(mt.final_cmd(root / "list.txt", srt, final))
        gallery = self.media_dir / "stories"
        gallery.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(final, gallery / f"{safe}-{sid}.mp4")
        s = self.stories.get(sid)
        s.update(status="done", progress=100, final=final.name, srt=srt.name,
                 duration_s=round(t, 1), message=f"ready — {int(t // 60)} min {int(t % 60)} s")
        self.stories.save(s)

    def delete_story(self, sid: str) -> None:
        t = self.tasks.get(f"s:{sid}")
        if t is not None and not t.done():
            t.cancel()
        self.stories.delete(sid)

    # ── files ────────────────────────────────────────────────────────────

    def file(self, rel: str) -> Path:
        """A file inside data/studio, never outside it."""
        p = (self.data / rel).resolve()
        if self.data.resolve() not in p.parents or not p.is_file():
            raise KeyError("not found")
        return p
