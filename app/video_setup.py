"""
BOSS AI MODEL V2 — video engine setup and control
Build By @Ali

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
import signal
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

log = logging.getLogger("boss.video")

_PROGRESS = re.compile(r"^@@\s+(\d{1,3})\s+(.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_TERM = signal.SIGTERM
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
# after Stop, how long pip / curl get to quit on their own before they are killed
_STOP_GRACE_S = 8.0


def _group_members(pgid: int) -> list[int]:
    """Linux: the pids whose process group is `pgid` (empty where /proc is missing)."""
    out: list[int] = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            stat = (d / "stat").read_text()
            # "pid (comm) state ppid pgrp …" — comm may hold spaces and brackets
            if int(stat[stat.rindex(")") + 2:].split()[2]) == pgid:
                out.append(int(d.name))
        except (OSError, ValueError, IndexError):
            continue
    return out


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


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
        self._own_group = False          # the setup runs in its own process group
        self._stop_at: float | None = None   # when Stop was pressed (monotonic)
        self._killed = False
        self._state_file = self.data / f"{name}_setup.json"
        # the setup's process group while it runs: if this server restarts
        # mid-setup, its pip or download would otherwise go on by itself
        self._pid_file = self.data / f"{name}_setup.pgid"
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
                    self._kill_leftover()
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

    @property
    def stopping(self) -> bool:
        return self.running_setup and self._stop_at is not None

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
        self._kill_leftover()
        self._stop_at = None
        self._killed = False
        self.state.update({
            "status": "running", "progress": 0, "message": "starting…", "error": None,
            "log": [], "started_at": time.time(), "finished_at": None,
        })
        self._save()
        self._task = asyncio.create_task(self._run_setup())

    async def cancel_setup(self) -> bool:
        """
        Stop the install for real. The script runs pip and curl as child
        processes; stopping only `bash` (what this used to do) left them
        downloading on their own while the dashboard said "stopped". The whole
        process group gets SIGTERM now, and SIGKILL a few seconds later if any
        of it is still there.
        """
        if not self.running_setup:
            return False
        if self._stop_at is None:
            self._stop_at = time.monotonic()
            self.state["message"] = "stopping the install…"
            self._save()
        if self._proc is not None:      # not started yet: _run_setup stops it on sight
            self._signal()
        return True

    def _signal(self, hard: bool = False) -> None:
        """Ask the setup and everything it started to stop (hard: kill it)."""
        proc = self._proc
        if proc is None:
            return
        killpg = getattr(os, "killpg", None)
        try:
            if self._own_group and killpg is not None:
                killpg(proc.pid, _KILL if hard else _TERM)
            elif hard:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def _kill_leftover(self) -> None:
        """
        A setup whose server went away mid-run (a restart) leaves its pip or
        curl running with nobody watching — and a new Setup would then fight
        it over the same files. Kill that group, but only if a process in it
        really belongs to this project (a pid number can be reused).
        """
        try:
            pgid = int(self._pid_file.read_text().strip())
        except (OSError, ValueError):
            return
        try:
            self._pid_file.unlink()
        except OSError:
            pass
        killpg = getattr(os, "killpg", None)
        if killpg is None or pgid <= 1 or (self._proc is not None and self._proc.pid == pgid):
            return
        try:
            if pgid == os.getpgid(0):
                return
        except OSError:
            return
        here = str(self.base)
        if not any(here in _cmdline(p) for p in _group_members(pgid)):
            return
        log.warning("%s setup: stopping what an earlier run left behind (process group %d)",
                    self.name, pgid)
        try:
            killpg(pgid, _KILL)
        except OSError:
            pass

    async def _run_setup(self) -> None:
        last_line = ""
        try:
            # own process group (POSIX): Stop can then reach pip and curl too
            self._own_group = os.name != "nt"
            self._proc = await asyncio.create_subprocess_exec(
                "bash", str(self.script), "setup",
                cwd=str(self.base),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                **({"start_new_session": True} if self._own_group else {}),
            )
            if self._own_group:
                try:
                    self._pid_file.write_text(str(self._proc.pid), "utf-8")
                except OSError:
                    pass
            if self._stop_at is not None:       # Stop was pressed while it was starting
                self._signal()
            assert self._proc.stdout is not None
            last_save = 0.0
            reader = self._proc.stdout
            while True:
                if self._stop_at is not None:
                    # once the script itself is gone, do not wait for its pipe;
                    # anything still holding it is killed below
                    if self._proc.returncode is not None:
                        break
                    if not self._killed and time.monotonic() - self._stop_at > _STOP_GRACE_S:
                        self._signal(hard=True)
                        self._killed = True
                # Do not wait for end-of-file alone: a process the script
                # started in the background can inherit the pipe and keep it
                # open forever. Once the script itself has exited, stop.
                try:
                    raw = await asyncio.wait_for(reader.readline(),
                                                 timeout=1 if self._stop_at is not None else 5)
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
                    if self._stop_at is None:   # keep "stopping…" on screen once Stop is pressed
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
            if self._stop_at is not None:
                self._signal(hard=True)       # anything of it that is still there
            if rc == 0:
                self.state.update(status="done", progress=100,
                                  message=f"{self.name} is ready")
            elif rc < 0 or self._stop_at is not None:
                self.state.update(status="cancelled", error="cancelled",
                                  message="install stopped — downloaded files are kept, "
                                          "press Setup again to continue")
            else:
                self.state.update(status="failed", error=last_line or f"exit code {rc}",
                                  message="setup failed — see the log below")
        except asyncio.CancelledError:
            # this server is shutting down: do not leave pip / curl running unwatched
            if self._proc is not None and self._proc.returncode is None:
                self._signal(hard=True)
            self.state.update(status="interrupted",
                              message="setup was interrupted — press Setup again, it resumes")
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("video setup crashed")
            if self._proc is not None and self._proc.returncode is None:
                self._signal(hard=True)       # never leave it running unwatched
            self.state.update(status="failed", error=f"{type(e).__name__}: {e}",
                              message="setup failed")
        finally:
            self._proc = None
            self._stop_at = None
            try:
                self._pid_file.unlink()
            except OSError:
                pass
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
