"""
BOSS AI MODEL V2 — Stop / Cancel really stops an install or a download
Build By @Ali

What went wrong before: "Stop install" only stopped `bash`, so the pip install
or curl download it had started kept going; and Model Hub's Cancel only raised
a flag that a stalled Ollama pull never looked at, while the dashboard already
hid the download. These tests pin the fixed behaviour without a GPU server:
fake processes stand in for bash/pip, a fake Ollama for the pull.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time

import httpx
import pytest

import app.video_setup as vsmod
from app.model_hub import ModelHub
from app.video_setup import VideoSetup


# --- the video / Story Studio / add-on installs -----------------------------------

class FakeSetupProc:
    """`bash video.sh setup`: prints progress; a child (pip) keeps the pipe open.

    ignore_term: the script does not quit on SIGTERM, only on SIGKILL."""

    def __init__(self, ignore_term: bool = False) -> None:
        self.pid = 4242
        self.returncode: int | None = None
        self.ignore_term = ignore_term
        self.signals: list[str] = []
        self.stdout = asyncio.StreamReader()
        self._feeder = asyncio.get_running_loop().create_task(self._feed())

    async def _feed(self) -> None:
        # like pip still printing after bash is gone: the pipe never closes
        n = 0
        while True:
            self.stdout.feed_data(f"@@ 6 installing PyTorch — {n} min so far\n".encode())
            n += 1
            await asyncio.sleep(0.05)

    def terminate(self) -> None:
        self.signals.append("TERM")
        if not self.ignore_term:
            self.returncode = -15

    def kill(self) -> None:
        self.signals.append("KILL")
        self.returncode = -9

    async def wait(self) -> int:
        while self.returncode is None:
            await asyncio.sleep(0.01)
        return self.returncode

    def close(self) -> None:
        self._feeder.cancel()


def _runnable(vs: VideoSetup) -> VideoSetup:
    vs._why_unsupported = lambda: None   # type: ignore[method-assign]  (bash is on the server)
    return vs


def _patch_spawn(monkeypatch, made: list, *, ignore_term: bool = False, delay: float = 0.0):
    async def fake_exec(*args, **kwargs):
        if delay:
            await asyncio.sleep(delay)
        p = FakeSetupProc(ignore_term=ignore_term)
        made.append((p, args, kwargs))
        return p
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)


def test_stop_install_ends_even_while_pip_keeps_the_pipe_open(tmp_path, monkeypatch):
    made: list = []
    _patch_spawn(monkeypatch, made)

    async def go():
        vs = _runnable(VideoSetup(tmp_path, "http://127.0.0.1:1"))
        vs.start_setup()
        await asyncio.sleep(0.3)
        assert vs.running_setup and vs.state["message"].startswith("installing PyTorch")
        assert await vs.cancel_setup() is True
        assert vs.stopping and vs.state["message"] == "stopping the install…"
        t0 = time.monotonic()
        await asyncio.wait_for(vs._task, 5)
        made[0][0].close()
        return vs, time.monotonic() - t0

    vs, took = asyncio.run(go())
    proc = made[0][0]
    assert "TERM" in proc.signals
    assert vs.state["status"] == "cancelled" and not vs.running_setup
    assert "downloaded files are kept" in vs.state["message"]
    assert took < 4, "the pipe stays open, but Stop must not wait for it"
    assert not (tmp_path / "data" / "video_setup.pgid").exists()


def test_a_script_that_ignores_stop_is_killed_after_the_grace_time(tmp_path, monkeypatch):
    made: list = []
    _patch_spawn(monkeypatch, made, ignore_term=True)
    monkeypatch.setattr(vsmod, "_STOP_GRACE_S", 0.3)

    async def go():
        vs = _runnable(VideoSetup(tmp_path, "http://127.0.0.1:1"))
        vs.start_setup()
        await asyncio.sleep(0.2)
        await vs.cancel_setup()
        await asyncio.wait_for(vs._task, 6)
        made[0][0].close()
        return vs

    vs = asyncio.run(go())
    assert made[0][0].signals[:1] == ["TERM"] and "KILL" in made[0][0].signals
    assert vs.state["status"] == "cancelled"


def test_stop_pressed_while_the_script_is_still_starting(tmp_path, monkeypatch):
    made: list = []
    _patch_spawn(monkeypatch, made, delay=0.3)

    async def go():
        vs = _runnable(VideoSetup(tmp_path, "http://127.0.0.1:1"))
        vs.start_setup()
        await asyncio.sleep(0.05)              # bash not there yet
        assert await vs.cancel_setup() is True  # used to answer False and do nothing
        await asyncio.wait_for(vs._task, 5)
        made[0][0].close()
        return vs

    vs = asyncio.run(go())
    assert "TERM" in made[0][0].signals
    assert vs.state["status"] == "cancelled"


def test_cancel_when_nothing_runs_says_so(tmp_path):
    vs = _runnable(VideoSetup(tmp_path, "http://127.0.0.1:1"))
    assert asyncio.run(vs.cancel_setup()) is False


def test_stop_reaches_the_whole_process_group(tmp_path, monkeypatch):
    """On the Linux server the setup runs in its own group: pip and curl get the signal too."""
    sent = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append((pgid, sig)), raising=False)
    vs = VideoSetup(tmp_path, "http://127.0.0.1:1")
    vs._proc = type("P", (), {"pid": 777, "returncode": None})()
    vs._own_group = True
    vs._signal()
    vs._signal(hard=True)
    assert sent == [(777, vsmod._TERM), (777, vsmod._KILL)]


def _leftover(tmp_path, monkeypatch, cmd: str):
    killed = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append((pgid, sig)), raising=False)
    monkeypatch.setattr(os, "getpgid", lambda pid: 1, raising=False)
    monkeypatch.setattr(vsmod, "_group_members", lambda pgid: [pgid, pgid + 1])
    monkeypatch.setattr(vsmod, "_cmdline", lambda pid: cmd)
    data = tmp_path / "data"
    data.mkdir()
    (data / "video_setup.json").write_text(json.dumps({"status": "running", "progress": 6}))
    (data / "video_setup.pgid").write_text("5150")
    vs = VideoSetup(tmp_path, "http://127.0.0.1:1")
    return vs, killed


def test_a_restart_mid_install_stops_the_pip_it_left_behind(tmp_path, monkeypatch):
    vs, killed = _leftover(tmp_path, monkeypatch,
                           f"{tmp_path}/comfyui/venv/bin/python -m pip install torch")
    assert vs.state["status"] == "interrupted"
    assert killed == [(5150, vsmod._KILL)]
    assert not (tmp_path / "data" / "video_setup.pgid").exists()


def test_a_reused_group_number_is_left_alone(tmp_path, monkeypatch):
    vs, killed = _leftover(tmp_path, monkeypatch, "/usr/sbin/sshd -D")
    assert vs.state["status"] == "interrupted"
    assert killed == []


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
def test_real_stop_kills_the_child_the_script_started(tmp_path):
    """Linux only: bash starts a long child; Stop must end both."""
    marker = tmp_path / "child.pid"
    (tmp_path / "video.sh").write_text(
        'echo "@@ 6 installing"\n'
        f'sleep 300 & echo $! > "{marker}"\n'
        'wait\n')

    async def go():
        vs = VideoSetup(tmp_path, "http://127.0.0.1:1")
        vs.start_setup()
        for _ in range(50):
            if marker.exists() and marker.read_text().strip():
                break
            await asyncio.sleep(0.1)
        await vs.cancel_setup()
        await asyncio.wait_for(vs._task, 15)
        return vs

    vs = asyncio.run(go())
    child = int(marker.read_text().strip())
    time.sleep(0.2)
    alive = subprocess.run(["kill", "-0", str(child)], capture_output=True).returncode == 0
    assert vs.state["status"] == "cancelled"
    assert not alive, "the child (pip / curl) must not outlive Stop"


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")
def test_fetch_resume_retries_a_stalled_download_from_where_it_stopped(tmp_path):
    """Linux only: a fake curl stalls twice, then finishes; each try resumes."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bindir = tmp_path / "bin"; bindir.mkdir()
    calls = tmp_path / "calls"
    (bindir / "curl").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{calls}"\n'
        'out=""; while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\n'
        f'n=$(wc -l < "{calls}")\n'
        'printf "x" >> "$out"\n'
        'if [ "$n" -lt 3 ]; then printf 000; exit 28; fi\n'
        'printf 200; exit 0\n')
    (bindir / "curl").chmod(0o755)
    (bindir / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bindir / "sleep").chmod(0o755)
    part = tmp_path / "f.part"
    script = tmp_path / "t.sh"      # _common.sh is sourced by a script, as on the server
    script.write_text(f'. "{here}/_common.sh"\nfetch_resume http://x/f "{part}" 0\n')
    r = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert part.read_text() == "xxx"
    assert all("-C -" in line and "--speed-time" in line for line in calls.read_text().splitlines())


# --- Model Hub downloads ------------------------------------------------------------

def _stalled_ollama(monkeypatch):
    """An Ollama that answers /api/version, sends one pull line, then goes silent."""
    async def body():
        yield b'{"status":"pulling manifest"}\n'
        await asyncio.sleep(3600)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.9"})
        return httpx.Response(200, content=body())

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: real(*a, transport=httpx.MockTransport(handler), **k))


def test_cancel_stops_a_stalled_ollama_pull_right_away(tmp_path, monkeypatch):
    _stalled_ollama(monkeypatch)

    async def go():
        hub = ModelHub(tmp_path)
        job = await hub.install("qwen3:4b", method="ollama")
        await asyncio.sleep(0.3)
        assert hub.jobs[job["job_id"]]["status"] == "downloading"
        t0 = time.monotonic()
        out = await hub.cancel(job["job_id"])
        return hub, job, out, time.monotonic() - t0

    hub, job, out, took = asyncio.run(go())
    assert out["status"] == "cancelled"
    assert took < 5, "a pull that sends nothing must still stop at once"
    assert job["job_id"] not in hub._tasks
    again = ModelHub(tmp_path)
    assert next(x for x in again.job_list() if x["job_id"] == job["job_id"])["status"] == "cancelled"


def test_cancel_of_a_download_nobody_runs_any_more(tmp_path):
    async def go():
        hub = ModelHub(tmp_path)
        hub.jobs["orphan1"] = {"job_id": "orphan1", "repo_id": "o/m", "status": "downloading",
                               "created_at": time.time(), "updated_at": time.time()}
        return await hub.cancel("orphan1")

    assert asyncio.run(go())["status"] == "cancelled"


def test_download_size_survives_files_that_vanish(tmp_path):
    real = tmp_path / "a.bin"
    real.write_bytes(b"x" * 10)
    assert ModelHub._size_of([real, tmp_path / "gone.incomplete"]) == 10


def test_a_failed_size_check_does_not_leave_the_downloader_running(tmp_path, monkeypatch):
    """Any error inside the progress loop stops the downloader before saying "failed"."""
    stopped = []

    class Proc:
        returncode = None
        def terminate(self):
            stopped.append("TERM"); self.returncode = -15
        def kill(self):
            self.returncode = -9
        async def wait(self):
            return self.returncode

    async def fake_exec(*a, **k):
        return Proc()

    async def go():
        hub = ModelHub(tmp_path)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        monkeypatch.setattr(ModelHub, "_files", staticmethod(lambda p: 1 / 0))
        job = await hub.install("owner/broken-progress")
        for _ in range(40):
            if hub.jobs[job["job_id"]]["status"] == "failed":
                break
            await asyncio.sleep(0.1)
        return hub.jobs[job["job_id"]]

    job = asyncio.run(go())
    assert job["status"] == "failed" and stopped == ["TERM"]
