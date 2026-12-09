"""
BOSS AI MODEL V2 — ComfyUI client
Build By @Ali

Talks to an EXISTING ComfyUI instance. It does not install one, does not add
custom nodes, and does not touch its models — the user already has a working
video system on this card and it has priority over everything here.

Workflows are not hardcoded
---------------------------
A ComfyUI workflow depends entirely on which nodes and checkpoints the user has
installed. Guessing one would produce a confident request that fails on their
machine. So workflows are loaded from `config/workflows/*.json` — the user
exports them from their own ComfyUI ("Save (API Format)") and drops them in.
If the directory is empty, image and video are reported as unavailable with
that exact instruction, rather than attempted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("boss.comfyui")

# Placeholders the caller fills in. A workflow uses them as literal values:
#   "text": "{{PROMPT}}"       "seed": "{{SEED}}"      "width": "{{WIDTH}}"
_PLACEHOLDER = re.compile(r"^\{\{([A-Z_]+)\}\}$")


class ComfyError(RuntimeError):
    pass


class ComfyUIClient:
    def __init__(
        self,
        base_url: str,
        *,
        workflows_dir: Path,
        output_dir: Path,
        connect_timeout_s: float = 4.0,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workflows_dir = Path(workflows_dir)
        self.output_dir = Path(output_dir)
        self.connect_timeout_s = connect_timeout_s
        self.poll_interval_s = poll_interval_s
        self._client: httpx.AsyncClient | None = None
        self.system_stats: dict[str, Any] | None = None

    # -- lifecycle ---------------------------------------------------------

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=self.connect_timeout_s, read=60.0,
                                      write=60.0, pool=self.connect_timeout_s),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    # -- probing -----------------------------------------------------------

    async def reachable(self) -> tuple[bool, str | None]:
        try:
            r = await self._http().get("/system_stats", timeout=self.connect_timeout_s)
            if r.status_code != 200:
                return False, f"HTTP {r.status_code} from {self.base_url}/system_stats"
            self.system_stats = r.json()
            return True, None
        except Exception as e:
            return False, f"{type(e).__name__}: {e} at {self.base_url}"

    def list_workflows(self) -> dict[str, Path]:
        """Workflow name -> path. Empty dict means the user has supplied none."""
        if not self.workflows_dir.is_dir():
            return {}
        out: dict[str, Path] = {}
        for p in sorted(self.workflows_dir.glob("*.json")):
            out[p.stem] = p
        return out

    def load_workflow(self, name: str) -> dict[str, Any]:
        paths = self.list_workflows()
        if name not in paths:
            raise ComfyError(
                f"no workflow named {name!r} in {self.workflows_dir}. "
                f"Available: {sorted(paths) or 'none'}."
            )
        try:
            data = json.loads(paths[name].read_text("utf-8"))
        except json.JSONDecodeError as e:
            raise ComfyError(f"{paths[name].name} is not valid JSON: {e}") from e
        if not isinstance(data, dict) or not data:
            raise ComfyError(
                f"{paths[name].name} does not look like an API-format workflow "
                "(expected a JSON object keyed by node id)"
            )
        return data

    # -- parameter substitution -------------------------------------------

    @staticmethod
    def fill(workflow: dict[str, Any], params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """
        Replace {{PLACEHOLDER}} values anywhere in the workflow.

        Returns the filled workflow and the list of placeholders that were
        present but had no value supplied — reported rather than left in place,
        because a literal "{{PROMPT}}" reaching ComfyUI produces a confusing
        failure deep inside a node.
        """
        missing: list[str] = []

        def walk(node: Any) -> Any:
            if isinstance(node, dict):
                return {k: walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [walk(v) for v in node]
            if isinstance(node, str):
                m = _PLACEHOLDER.match(node.strip())
                if m:
                    key = m.group(1)
                    if key in params:
                        return params[key]
                    missing.append(key)
                    return node
            return node

        return walk(workflow), sorted(set(missing))

    # -- running -----------------------------------------------------------

    async def queue(self, workflow: dict[str, Any]) -> str:
        client_id = uuid.uuid4().hex
        try:
            r = await self._http().post(
                "/prompt", json={"prompt": workflow, "client_id": client_id}
            )
        except Exception as e:
            raise ComfyError(f"could not reach ComfyUI: {type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            # ComfyUI returns a useful node-level error here; pass it through.
            raise ComfyError(f"ComfyUI rejected the workflow (HTTP {r.status_code}): {r.text[:800]}")
        data = r.json()
        pid = data.get("prompt_id")
        if not pid:
            raise ComfyError(f"ComfyUI did not return a prompt_id: {data}")
        log.info("queued ComfyUI prompt %s", pid)
        return pid

    async def wait(
        self, prompt_id: str, *, timeout_s: float = 1800.0, job=None
    ) -> dict[str, Any]:
        """
        Poll /history until the prompt completes. Cancellation propagates, so a
        cancelled job stops waiting (and the GPU lease is released by the
        caller's context manager).
        """
        deadline = time.monotonic() + timeout_s
        last_progress = 0.0
        while True:
            if time.monotonic() > deadline:
                raise ComfyError(
                    f"ComfyUI prompt {prompt_id} did not finish within {timeout_s:.0f}s. "
                    "It may still be running — check the ComfyUI UI."
                )
            try:
                r = await self._http().get(f"/history/{prompt_id}", timeout=20.0)
                if r.status_code == 200:
                    hist = r.json() or {}
                    entry = hist.get(prompt_id)
                    if entry:
                        status = (entry.get("status") or {})
                        if status.get("status_str") == "error" or status.get("completed") is False:
                            msgs = status.get("messages") or []
                            raise ComfyError(
                                f"ComfyUI reported an error for {prompt_id}: {json.dumps(msgs)[:600]}"
                            )
                        if entry.get("outputs"):
                            return entry
            except ComfyError:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.debug("history poll failed (will retry): %s", e)

            if job is not None:
                # Without real node-level progress we report elapsed fraction,
                # clearly as an estimate rather than a measurement.
                last_progress = min(0.95, last_progress + 0.02)
                job.set_progress(last_progress, "generating (ComfyUI)")
            await asyncio.sleep(self.poll_interval_s)

    def collect_outputs(self, entry: dict[str, Any]) -> list[dict[str, str]]:
        """Every file ComfyUI produced, as {filename, subfolder, type}."""
        out: list[dict[str, str]] = []
        for node_out in (entry.get("outputs") or {}).values():
            for key in ("images", "gifs", "videos", "audio", "files"):
                for item in node_out.get(key) or []:
                    if isinstance(item, dict) and item.get("filename"):
                        out.append({
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        })
        return out

    async def download(self, item: dict[str, str], dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = {
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        }
        r = await self._http().get("/view", params=params, timeout=300.0)
        if r.status_code != 200:
            raise ComfyError(
                f"could not download {item['filename']} from ComfyUI (HTTP {r.status_code})"
            )
        # The filename comes from ComfyUI, but it is still external input:
        # strip any path component so it cannot escape dest_dir.
        safe = Path(item["filename"]).name
        target = dest_dir / safe
        target.write_bytes(r.content)
        log.info("downloaded %s (%d bytes)", target.name, len(r.content))
        return target

    async def upload_image(self, data: bytes, filename: str) -> str:
        """
        Put a start image into ComfyUI's input folder; returns the name a
        LoadImage node uses. The name is ours (random), never the caller's.
        """
        ext = Path(filename).suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            ext = ".png"
        name = f"boss-{uuid.uuid4().hex[:12]}{ext}"
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp"}[ext]
        try:
            r = await self._http().post(
                "/upload/image",
                files={"image": (name, data, mime)},
                data={"overwrite": "true", "type": "input"},
                timeout=120.0,
            )
        except Exception as e:
            raise ComfyError(f"could not upload the image to ComfyUI: {type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            raise ComfyError(f"ComfyUI refused the image (HTTP {r.status_code}): {r.text[:300]}")
        info = r.json() if r.content else {}
        sub = info.get("subfolder") or ""
        got = info.get("name") or name
        return f"{sub}/{got}" if sub else got

    # what LoadAudio / LoadVideo accept, by extension
    AUDIO_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
                   ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".aac": "audio/aac",
                   ".opus": "audio/opus", ".webm": "audio/webm"}
    VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
                   ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".m4v": "video/mp4"}

    async def upload_media(self, data: bytes, filename: str, kind: str) -> str:
        """
        Put a voice ("audio") or a motion video ("video") into ComfyUI's input
        folder (the same /upload/image endpoint ComfyUI's own audio and video
        upload buttons use). Returns the name LoadAudio / LoadVideo take.
        """
        types = self.AUDIO_TYPES if kind == "audio" else self.VIDEO_TYPES
        ext = Path(filename).suffix.lower()
        if ext not in types:
            raise ComfyError(f"{ext or 'this file type'} is not supported here; use one of "
                             f"{', '.join(sorted(types))}")
        name = f"boss-{uuid.uuid4().hex[:12]}{ext}"
        try:
            r = await self._http().post(
                "/upload/image",
                files={"image": (name, data, types[ext])},
                data={"overwrite": "true", "type": "input"},
                timeout=300.0,
            )
        except Exception as e:
            raise ComfyError(f"could not upload the {kind} to ComfyUI: {type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            raise ComfyError(f"ComfyUI refused the {kind} (HTTP {r.status_code}): {r.text[:300]}")
        info = r.json() if r.content else {}
        sub = info.get("subfolder") or ""
        got = info.get("name") or name
        return f"{sub}/{got}" if sub else got

    async def free(self, quiet: bool = False) -> bool:
        """Ask ComfyUI to drop its models from VRAM (before LoRA training, or to make
        room for a chat model). True when it was asked; False when it did not answer
        (not installed or not running yet — `quiet` keeps that out of the warnings)."""
        try:
            await self._http().post("/free", json={"unload_models": True, "free_memory": True},
                                    timeout=30.0)
            return True
        except Exception as e:  # noqa: BLE001
            (log.debug if quiet else log.warning)("could not ask ComfyUI to free VRAM: %s", e)
            return False

    async def choices(self, class_type: str, input_name: str) -> list[str] | None:
        """The values a node's list input offers (e.g. the checkpoints on disk).
        None when ComfyUI could not be asked."""
        try:
            r = await self._http().get(f"/object_info/{class_type}", timeout=20.0)
            if r.status_code != 200:
                return None
            spec = (((r.json() or {}).get(class_type) or {}).get("input") or {})
            entry = (spec.get("required") or {}).get(input_name) \
                or (spec.get("optional") or {}).get(input_name)
            if not entry:
                return []
            first = entry[0]
            if isinstance(first, list):                     # classic: [[a, b, c], {...}]
                return [str(x) for x in first]
            if first == "COMBO" and len(entry) > 1 and isinstance(entry[1], dict):
                return [str(x) for x in entry[1].get("options") or []]   # newer ComfyUI
            return []
        except Exception as e:  # noqa: BLE001
            log.warning("could not ask ComfyUI for %s.%s: %s", class_type, input_name, e)
            return None

    async def has_node(self, class_type: str) -> bool:
        """Is this node type loaded in the running ComfyUI? (False when unsure.)"""
        try:
            r = await self._http().get(f"/object_info/{class_type}", timeout=20.0)
            return r.status_code == 200 and class_type in (r.json() or {})
        except Exception as e:  # noqa: BLE001
            log.warning("could not ask ComfyUI about %s: %s", class_type, e)
            return False

    async def interrupt(self) -> None:
        """Ask ComfyUI to stop the current job. Best effort."""
        try:
            await self._http().post("/interrupt", timeout=10.0)
            log.info("sent interrupt to ComfyUI")
        except Exception as e:
            log.warning("could not interrupt ComfyUI: %s", e)
