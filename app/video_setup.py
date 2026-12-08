"""
BOSS AI MODEL V8 — video engine setup and control
Build By Ali Raja

The dashboard's "Setup video" button lands here. It runs `video.sh setup` on
the GPU server in the background (ComfyUI + PyTorch + the Wan 2.2 files), and
streams its "@@ <percent> <text>" lines into a status the dashboard polls.
ComfyUI stays hidden on 127.0.0.1 — the dashboard is the only way in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

log = logging.getLogger("boss.video")

_PROGRESS = re.compile(r"^@@\s+(\d{1,3})\s+(.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class VideoSetup:
    def __init__(self, base_dir: Path, comfy_url: str,
                 on_change: Callable[[], Awaitable[Any]] | None = None, *,
                 script: str = "video.sh", name: str = "video") -> None:
        self.base = Path(base_dir)
        self.script = self.base / script
        self.name = name
        self.data = self.base / "data"
        self.comfy_url = comfy_url.rstrip("/")
        self.on_change = on_change
        self._task: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._state_file = self.data / f"{name}_setup.json"
        self.state: dict[str, Any] = {
            "status": "idle", "progress": 0, "message": "", "error": None,
            "log": [], "started_at": None, "finished_at": None,
        }
        try:
            saved = json.loads(self._state_file.read_text("utf-8"))
            if isinstance(saved, dict):
                self.state.update(saved)
                if self.state.get("status") == "running":
                    # the engine restarted mid-setup: that run is gone
                    self.state["status"] = "interrupted"
                    self.state["message"] = "setup was interrupted — press Setup again, it resumes"
        except (OSError, json.JSONDecodeError):
            pass

    # -- state ---------------------------------------------------------------

    @property
    def installed(self) -> bool:
        return (self.data / f"{self.name}.ready").exists()

    @property
    def stopped(self) -> bool:
        return (self.data / "comfyui.stopped").exists()

    @property
    def running_setup(self) -> bool:
        return self._task is not None and not self._task.done()

    def _save(self) -> None:
        try:
            self.data.mkdir(parents=True, exist_ok=True)
            self._state_file.write_text(json.dumps(self.state), "utf-8")
        except OSError:
            pass

    async def engine_up(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(f"{self.comfy_url}/system_stats")
                return r.status_code == 200
        except Exception:
            return False

    async def status(self) -> dict[str, Any]:
        up = await self.engine_up()
        return {
            "installed": self.installed,
            "running": up,
            "stopped_by_user": self.stopped,
            "setup": {k: v for k, v in self.state.items() if k != "log"},
            "log": self.state.get("log", [])[-40:],
            "supported": self._why_unsupported() is None,
            "unsupported_reason": self._why_unsupported(),
        }

    def _why_unsupported(self) -> str | None:
        if os.name == "nt" or shutil.which("bash") is None:
            return f"{self.name} setup runs on the Linux GPU server (bash not found here)"
        if not self.script.exists():
            return f"{self.script.name} is missing from the project folder"
        return None

    # -- setup ---------------------------------------------------------------

    def start_setup(self) -> None:
        if self.running_setup:
            raise RuntimeError(f"{self.name} setup is already running")
        why = self._why_unsupported()
        if why:
            raise RuntimeError(why)
        self.state.update({
            "status": "running", "progress": 0, "message": "starting…", "error": None,
            "log": [], "started_at": time.time(), "finished_at": None,
        })
        self._save()
        self._task = asyncio.create_task(self._run_setup())

    async def cancel_setup(self) -> bool:
        if not self.running_setup or self._proc is None:
            return False
        try:
            self._proc.terminate()
        except ProcessLookupError:
            pass
        return True

    async def _run_setup(self) -> None:
        last_line = ""
        try:
            self._proc = await asyncio.create_subprocess_exec(
                "bash", str(self.script), "setup",
                cwd=str(self.base),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            assert self._proc.stdout is not None
            last_save = 0.0
            reader = self._proc.stdout
            while True:
                # Do not wait for end-of-file alone: a process the script
                # started in the background can inherit the pipe and keep it
                # open forever. Once the script itself has exited, stop.
                try:
                    raw = await asyncio.wait_for(reader.readline(), timeout=5)
                except asyncio.TimeoutError:
                    if self._proc.returncode is not None:
                        break
                    continue
                if not raw:
                    break
                line = _ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
                if not line.strip():
                    continue
                m = _PROGRESS.match(line.strip())
                if m:
                    self.state["progress"] = min(100, int(m.group(1)))
                    self.state["message"] = m.group(2)
                else:
                    last_line = line.strip()
                    logs = self.state.setdefault("log", [])
                    logs.append(line)
                    del logs[:-200]
                if time.monotonic() - last_save > 5:
                    self._save(); last_save = time.monotonic()
            rc = self._proc.returncode
            if rc is None:
                rc = await self._proc.wait()
            if rc == 0:
                self.state.update(status="done", progress=100,
                                  message=f"{self.name} is ready")
            elif rc < 0:
                self.state.update(status="cancelled", message="setup was cancelled",
                                  error="cancelled")
            else:
                self.state.update(status="failed", error=last_line or f"exit code {rc}",
                                  message="setup failed — see the log below")
        except Exception as e:  # noqa: BLE001
            log.exception("video setup crashed")
            self.state.update(status="failed", error=f"{type(e).__name__}: {e}",
                              message="setup failed")
        finally:
            self._proc = None
            self.state["finished_at"] = time.time()
            self._save()
            await self._changed()

    # -- engine on/off ---------------------------------------------------------

    async def control(self, action: str) -> dict[str, Any]:
        if action not in {"start", "stop"}:
            raise ValueError("action must be start or stop")
        if self.running_setup:
            raise RuntimeError("wait for the setup to finish")
        why = self._why_unsupported()
        if why:
            raise RuntimeError(why)
        proc = await asyncio.create_subprocess_exec(
            "bash", str(self.script), action, cwd=str(self.base),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=360)
        text = _ANSI.sub("", out.decode("utf-8", "replace")).strip()
        await self._changed()
        return {"ok": proc.returncode == 0, "output": text.splitlines()[-12:]}

    async def _changed(self) -> None:
        if self.on_change is not None:
            try:
                await self.on_change()
            except Exception as e:  # noqa: BLE001
                log.warning("re-probe after a video change failed: %s", e)
