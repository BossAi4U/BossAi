"""Hugging Face model catalog and safe download manager for BOSS AI MODEL V2.

Downloads are asynchronous jobs so the dashboard remains responsive. A model is
never reported runnable merely because its files were downloaded. This build
supports GGUF preparation through Ollama; other architectures are detected and
reported honestly until their dedicated runtime is installed.
"""
from __future__ import annotations

import asyncio
import os
import re
import json
import shutil
import subprocess
import sys
import time
import uuid
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from app.config import BASE_DIR

REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")
OLLAMA_RE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/)?[A-Za-z0-9][A-Za-z0-9_.-]{0,99}(?::[A-Za-z0-9_.-]{1,64})?$")


class ModelHub:
    def __init__(self, base_dir: Path):
        self.base = Path(base_dir).resolve()
        self.store = (self.base / "models" / "huggingface").resolve()
        self.store.mkdir(parents=True, exist_ok=True)
        self.wan_candidates = [self.base / "Wan2.2-TI2V-5B", self.base / "models" / "Wan2.2-TI2V-5B"]
        self.db_path = self.base / "data" / "model_jobs.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.base / "config" / "model_catalog.json"
        if not self.catalog_path.is_file(): self.catalog_path = Path(__file__).resolve().parent.parent / "config" / "model_catalog.json"
        self.jobs: dict[str, dict[str, Any]] = {}
        self._init_db()
        self._tasks: dict[str, asyncio.Task] = {}
        self._repo_jobs: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    def _init_db(self):
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)")
            for row in db.execute("SELECT payload FROM jobs ORDER BY updated_at DESC"):
                try:
                    job = json.loads(row[0])
                    if job.get("status") in {"queued", "downloading"}:
                        job.update(status="interrupted", error="Service restarted during download. Retry to resume/restart safely.")
                    self.jobs[job["job_id"]] = job
                except Exception:
                    continue
            for job in self.jobs.values(): self._persist(job)

    def _persist(self, job):
        with self._connect() as db:
            db.execute("INSERT INTO jobs(job_id,payload,updated_at) VALUES(?,?,?) ON CONFLICT(job_id) DO UPDATE SET payload=excluded.payload,updated_at=excluded.updated_at",
                       (job["job_id"], json.dumps(job), float(job.get("updated_at", time.time()))))

    def catalog(self):
        try:
            data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        installed = {x["id"] for x in self.local()}
        installed_repos = {x.replace("--", "/", 1) for x in installed}
        ollama_installed = ModelHub._ollama_names() or set()
        # "llama3.2" is stored by Ollama as "llama3.2:latest"
        ollama_installed |= {n[:-7] for n in ollama_installed if n.endswith(":latest")}
        ollama_installed = {n.lower() for n in ollama_installed}   # Ollama names ignore case
        video_ready = (BASE_DIR / "data" / "video.ready").exists()
        for item in data:
            if item.get("method") == "video_setup":
                # the video engine itself, or one of its add-ons (LTX-2.5, S2V, Animate):
                # an add-on is installed when its own marker exists, and it can only be
                # installed once the engine is
                addon = item.get("addon")
                ready = (BASE_DIR / "data" / f"{addon}.ready").exists() if addon else video_ready
                item["download_status"] = "downloaded" if ready else "not_downloaded"
                item["runtime_status"] = "ready" if video_ready else "runtime_not_installed"
                if addon:
                    item["engine_ready"] = video_ready
                continue
            item["download_status"] = "downloaded" if (item["id"] in installed or item["model_id"] in installed_repos or (item["method"] == "ollama" and item["model_id"].lower() in ollama_installed)) else "not_downloaded"
            item["runtime_status"] = self._runtime_status(item)
        return data

    @staticmethod
    def _runtime_status(item):
        method = item.get("method")
        if method == "ollama":
            return "ready" if ModelHub._ollama_ready() else "runtime_not_installed"
        modules = {"huggingface": "huggingface_hub", "image": "diffusers", "video": "diffusers", "audio": "transformers"}
        if method == "huggingface":
            try:
                import importlib.util
                if item.get("category") == "image" or item.get("category") == "video":
                    ok = importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("torch") is not None
                elif item.get("category") == "audio":
                    ok = importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None
                else: ok = importlib.util.find_spec("sentence_transformers") is not None or importlib.util.find_spec("transformers") is not None
                return "runtime_available" if ok else "runtime_not_installed"
            except (ImportError, ValueError): return "runtime_not_installed"
        return "runtime_not_installed"


    @staticmethod
    def _files(path: Path) -> list[Path]:
        return [x for x in path.rglob("*") if x.is_file() and not x.is_symlink()]

    @staticmethod
    def _format(files: list[Path]) -> str:
        if any(x.suffix.lower() == ".gguf" for x in files):
            return "GGUF"
        names = {x.name.lower() for x in files}
        if any(n in names for n in ("model_index.json", "scheduler_config.json")):
            return "Diffusers"
        if any(n in names for n in ("config.json", "model.safetensors", "pytorch_model.bin")) or any(x.suffix == ".safetensors" for x in files):
            return "Transformers"
        return "Unknown snapshot"

    _names_cache: tuple[float, set[str] | None] = (0.0, None)

    @staticmethod
    def _ollama_names() -> set[str] | None:
        """Installed Ollama model names via the HTTP API, cached for 5 s.
        None = Ollama not reachable. (This used to run `ollama list` once per
        model folder, blocking the whole server for seconds per page load.)"""
        ts, names = ModelHub._names_cache
        if time.time() - ts < 5:
            return names
        try:
            r = httpx.get(ModelHub._ollama_base() + "/api/tags", timeout=2)
            r.raise_for_status()
            names = {m.get("name") or m.get("model") for m in r.json().get("models", [])} - {None}
        except Exception:
            names = None
        ModelHub._names_cache = (time.time(), names)
        return names

    @staticmethod
    def _ollama_ready() -> bool:
        return ModelHub._ollama_names() is not None

    @staticmethod
    def _summary(path: Path, model_id: str) -> dict[str, Any]:
        files = ModelHub._files(path)
        fmt = ModelHub._format(files)
        verified = (path / ".boss-model-complete.json").is_file()
        ollama_ready = ModelHub._ollama_ready()
        prepared_name = "boss-" + re.sub(r"[^a-zA-Z0-9_.-]", "-", model_id).lower()[:100]
        prepared = False
        if fmt == "GGUF" and ollama_ready:
            names = ModelHub._ollama_names() or set()
            prepared = prepared_name in names or f"{prepared_name}:latest" in names
        runnable = fmt == "GGUF" and ollama_ready and prepared
        if runnable: note = None
        elif fmt == "GGUF" and not ollama_ready: note = "Ollama is not currently reachable; start its service before preparing this GGUF model."
        elif fmt == "GGUF": note = "GGUF snapshot downloaded. Use Prepare in Ollama to register it before it can run."
        else: note = "Downloaded/detected files do not prove runtime compatibility. A compatible inference runtime is required."
        return {"id": model_id, "path": str(path), "files": len(files),
                "size_bytes": sum(x.stat().st_size for x in files), "format": fmt,
                "status": "downloaded and verified" if verified else "detected locally (completion not verified)",
                "runnable": runnable, "runtime_note": note}

    def local(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.store.iterdir()) if self.store.exists() else []:
            if p.is_dir() and not p.name.startswith("."):
                out.append(self._summary(p, p.name))
        seen = {x["path"] for x in out}
        for p in self.wan_candidates:
            if p.is_dir() and str(p.resolve()) not in seen and self._files(p):
                item = self._summary(p, "Wan2.2-TI2V-5B")
                item.update({"format": "Wan2.2 / Diffusers", "status": "detected locally", "runnable": False,
                             "runtime_note": "Wan2.2 weights detected. Video inference runtime is not yet configured; this is not an executable Ollama model."})
                out.append(item)
        return out

    async def search(self, q: str, limit: int = 20, task: str | None = None):
        if not q or not q.strip():
            raise ValueError("Enter a model name or search term")
        params: dict[str, Any] = {"search": q.strip()[:120], "limit": max(1, min(int(limit), 50)),
                                  "sort": "downloads", "direction": -1}
        if task:
            params["pipeline_tag"] = task[:80]
        headers = {}
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
        async with httpx.AsyncClient(timeout=30, headers=headers) as client:
            response = await client.get("https://huggingface.co/api/models", params=params)
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data:
            safe = {"id": item.get("id"), "downloads": item.get("downloads", 0),
                    "likes": item.get("likes", 0), "pipeline_tag": item.get("pipeline_tag"),
                    "private": item.get("private", False), "gated": item.get("gated", False),
                    "tags": (item.get("tags") or [])[:12],
                    "size_bytes": (item.get("usedStorage") or (item.get("safetensors") or {}).get("total"))}
            results.append(safe)
        return results

    async def install(self, repo: str, method: str = "huggingface") -> dict[str, Any]:
        repo = repo.strip()
        if method == "ollama":
            # "name", "name:tag", or a community model "user/name[:tag]"
            if not OLLAMA_RE.fullmatch(repo):
                raise ValueError("Invalid Ollama model tag")
            return await self._install_ollama(repo)
        if method != "huggingface": raise ValueError("Unsupported download method")
        if not REPO_RE.fullmatch(repo):
            raise ValueError("Use a Hugging Face repo ID like owner/model-name.")
        free = shutil.disk_usage(self.store).free
        if free < 1024 * 1024 * 1024:
            raise RuntimeError("Less than 1 GiB free disk space is available in the model store.")
        dest = (self.store / repo.replace("/", "--")).resolve()
        if self.store not in dest.parents:
            raise ValueError("Invalid model destination")
        # A snapshot is the WHOLE repository (often several formats of the same
        # weights), so the real size can be far above the catalog's estimate.
        # Ask the Hub first; refuse when it cannot fit instead of filling the disk.
        total = await self._repo_size(repo)
        if total:
            have = self._files(dest) if dest.is_dir() else []
            need = max(0, total - self._size_of(have))
            if need * 1.05 > free:
                raise RuntimeError(
                    f"{repo} is {self._human_size(total)} on Hugging Face, but only "
                    f"{self._human_size(free)} is free in {self.store}. Free up space or "
                    f"enlarge the Vast.ai disk first.")
        async with self._lock:
            existing_job = self._repo_jobs.get(repo)
            if existing_job and self.jobs.get(existing_job, {}).get("status") in {"queued", "downloading"}:
                return dict(self.jobs[existing_job])
            if (dest / ".boss-model-complete.json").is_file():
                return {"status": "already_installed", "path": str(dest), "model": self._summary(dest, dest.name)}
            job_id = uuid.uuid4().hex[:12]
            self.jobs[job_id] = {"job_id": job_id, "repo_id": repo, "status": "queued", "progress": None,
                                 "downloaded_bytes": 0, "files": 0, "path": str(dest), "error": None,
                                 "total_bytes": total, "total_human": self._human_size(total) if total else None,
                                 "created_at": time.time(), "updated_at": time.time()}
            self._repo_jobs[repo] = job_id
            self._persist(self.jobs[job_id])
            self._tasks[job_id] = asyncio.create_task(self._download(job_id, repo, dest))
            return dict(self.jobs[job_id])

    async def _download(self, job_id: str, repo: str, dest: Path):
        log_path = self.store / f".download-{job_id}.log"
        dest.mkdir(parents=True, exist_ok=True)
        code = ("from huggingface_hub import snapshot_download; import os; "
                "snapshot_download(repo_id=os.environ['BOSS_HF_REPO'], local_dir=os.environ['BOSS_HF_DEST'], "
                "token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))")
        env = os.environ.copy()
        env.update(BOSS_HF_REPO=repo, BOSS_HF_DEST=str(dest))
        previous_bytes = 0
        previous_time = time.time()
        proc = None
        try:
            with log_path.open("wb") as log_file:
                proc = await asyncio.create_subprocess_exec(sys.executable, "-u", "-c", code, env=env,
                    stdout=log_file, stderr=asyncio.subprocess.STDOUT)
                self.jobs[job_id]["status"] = "downloading"
                self._persist(self.jobs[job_id])
                while proc.returncode is None:
                    await asyncio.sleep(1)
                    files = self._files(dest)
                    # files come and go while the downloader renames them: a
                    # vanished one must not end the job while the download runs on
                    current_bytes = self._size_of(files)
                    self.jobs[job_id].update(downloaded_bytes=current_bytes,
                                             files=len(files), updated_at=time.time())
                    now = time.time()
                    elapsed = max(now - previous_time, 0.001)
                    self.jobs[job_id]["download_speed_bytes_sec"] = max(0, current_bytes - previous_bytes) / elapsed
                    previous_bytes, previous_time = current_bytes, now
                    total = self.jobs[job_id].get("total_bytes")
                    self.jobs[job_id]["progress"] = (min(99.0, round(100.0 * current_bytes / total, 1))
                                                     if total else None)
                    self.jobs[job_id]["downloaded_human"] = self._human_size(current_bytes)
                    self._persist(self.jobs[job_id])
                    if self.jobs[job_id].get("cancel_requested"):
                        proc.terminate()
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=10)
                        except asyncio.TimeoutError:
                            proc.kill(); await proc.wait()
                        self.jobs[job_id]["status"] = "cancelled"
                        self.jobs[job_id]["updated_at"] = time.time(); self._persist(self.jobs[job_id])
                        return
                if proc.returncode:
                    tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
                    raise RuntimeError(tail or f"Hugging Face downloader exited with code {proc.returncode}")
            marker = dest / ".boss-model-complete.json"
            marker.write_text(json.dumps({"repo_id": repo, "completed_at": time.time()}), encoding="utf-8")
            model = self._summary(dest, dest.name)
            self.jobs[job_id].update(status="completed", progress=100, model=model, updated_at=time.time())
            self._persist(self.jobs[job_id])
        except asyncio.CancelledError:
            await self._stop_proc(proc)
            self.jobs[job_id].update(status="cancelled", updated_at=time.time()); self._persist(self.jobs[job_id])
            raise
        except Exception as exc:
            await self._stop_proc(proc)   # never leave the downloader running unwatched
            self.jobs[job_id].update(status="failed", error=str(exc)[-4000:], updated_at=time.time())
            self._persist(self.jobs[job_id])
        finally:
            self._tasks.pop(job_id, None)
            self._repo_jobs.pop(repo, None)
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _size_of(files: list[Path]) -> int:
        total = 0
        for x in files:
            try:
                total += x.stat().st_size
            except OSError:
                pass
        return total

    @staticmethod
    async def _stop_proc(proc) -> None:
        """Stop a downloader process: politely, then for sure."""
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
            await proc.wait()

    @staticmethod
    async def _repo_size(repo: str) -> int | None:
        """Total bytes of a Hub repository, or None if the Hub does not say."""
        headers = {}
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
        try:
            async with httpx.AsyncClient(timeout=15, headers=headers) as c:
                r = await c.get(f"https://huggingface.co/api/models/{repo}", params={"blobs": "true"})
                if r.status_code != 200:
                    return None
                sib = r.json().get("siblings") or []
                total = sum(int(s.get("size") or 0) for s in sib)
                return total or None
        except Exception:
            return None

    @staticmethod
    def _human_size(n):
        value=float(n)
        for unit in ("B","KB","MB","GB","TB"):
            if value < 1024 or unit == "TB": return f"{value:.1f} {unit}"
            value /= 1024

    @staticmethod
    def _ollama_base() -> str:
        url = os.environ.get("BOSS_OLLAMA_BASE_URL", "").strip()
        if not url:
            try:
                from app.config import get_settings
                url = get_settings().ollama.base_url
            except Exception:
                url = "http://127.0.0.1:11434"
        return url.rstrip("/")

    async def _install_ollama(self, model: str):
        import httpx
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                (await c.get(self._ollama_base() + "/api/version")).raise_for_status()
        except Exception:
            raise RuntimeError(f"Ollama is not reachable at {self._ollama_base()}. Start it with: bash ollama.sh --start-only")
        async with self._lock:
            for job in self.jobs.values():
                if job.get("repo_id") == model and job.get("status") in {"queued","downloading"}: return dict(job)
            jid=uuid.uuid4().hex[:12]
            job={"job_id":jid,"repo_id":model,"method":"ollama","status":"queued","progress":None,"downloaded_bytes":0,"files":0,"error":None,"created_at":time.time(),"updated_at":time.time()}
            self.jobs[jid]=job; self._persist(job); self._tasks[jid]=asyncio.create_task(self._ollama_pull(jid,model))
            return dict(job)

    async def _ollama_pull(self, jid, model):
        """Pull through Ollama's HTTP API (/api/pull): structured JSON progress,
        no dependence on CLI terminal output, and it lands in the same model
        store the running Ollama server uses (OLLAMA_MODELS on the GPU box)."""
        import httpx
        job = self.jobs[jid]
        last_persist = 0.0
        try:
            job["status"] = "downloading"; self._persist(job)
            timeout = httpx.Timeout(connect=10, read=600, write=30, pool=10)
            async with httpx.AsyncClient(timeout=timeout) as c:
                async with c.stream("POST", self._ollama_base() + "/api/pull",
                                    json={"model": model, "name": model, "stream": True}) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode(errors="replace")[:500]
                        raise RuntimeError(f"Ollama refused the pull ({resp.status_code}): {body}")
                    async for line in resp.aiter_lines():
                        if job.get("cancel_requested"):
                            job.update(status="cancelled", updated_at=time.time()); self._persist(job)
                            return  # closing the stream stops the pull; partial layers are kept
                        if not line.strip():
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if ev.get("error"):
                            raise RuntimeError(str(ev["error"]))
                        job["message"] = ev.get("status", "")
                        total, done = ev.get("total"), ev.get("completed")
                        if total and done is not None:
                            job["progress"] = round(100.0 * done / total, 1)
                            job["downloaded_bytes"] = done
                            job["downloaded_human"] = self._human_size(done)
                            job["total_human"] = self._human_size(total)
                        job["updated_at"] = time.time()
                        if time.time() - last_persist > 2 or ev.get("status") == "success":
                            self._persist(job); last_persist = time.time()
                        if ev.get("status") == "success":
                            break
                    else:
                        if job.get("message") != "success":
                            raise RuntimeError("the pull stream ended before Ollama reported success")
            # register it with the engine BEFORE reporting "completed", so the
            # dashboard never shows a finished pull that chat cannot use yet
            cb = getattr(self, "on_ollama_model_ready", None)
            if cb:
                job["message"] = "registering with the engine"
                try: await cb(model)
                except Exception: pass  # the autopilot rediscovers later anyway
            job.update(status="completed", progress=100, message="ready to use in chat",
                       updated_at=time.time()); self._persist(job)
        except asyncio.CancelledError:
            # Cancel: leaving the `async with` closed the connection, and Ollama
            # stops a pull whose client went away. Partial layers are kept.
            job.update(status="cancelled", message="cancelled", updated_at=time.time()); self._persist(job)
            raise
        except Exception as exc:
            job.update(status="failed", error=str(exc) or exc.__class__.__name__, updated_at=time.time()); self._persist(job)
        finally: self._tasks.pop(jid, None)

    async def retry(self, job_id):
        old=self.jobs.get(job_id)
        if not old: raise ValueError("Download job not found")
        if old.get("status") in {"queued","downloading"}: raise ValueError("This download is already active")
        return await self.install(old["repo_id"], old.get("method","huggingface"))

    def delete(self, model_id):
        if not MODEL_RE.fullmatch(model_id): raise ValueError("Invalid model ID")
        path=(self.store/model_id).resolve()
        if self.store not in path.parents or not path.is_dir(): raise ValueError("Installed model not found")
        shutil.rmtree(path)
        return {"deleted":model_id}

    def job_list(self) -> list[dict[str, Any]]:
        return [dict(j) for j in sorted(self.jobs.values(), key=lambda x: x["created_at"], reverse=True)]

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise ValueError("Download job not found")
        if job["status"] not in {"queued", "downloading"}:
            return dict(job)
        job["cancel_requested"] = True
        job["updated_at"] = time.time()
        task = self._tasks.get(job_id)
        if task is None or task.done():
            # nothing is running it any more: it is simply over
            job["status"] = "cancelled"
            self._persist(job)
            return dict(job)
        self._persist(job)
        # Stop it now. Only raising the flag (what this used to do) waited for
        # Ollama's next progress line — a stalled pull sends none, so the
        # dashboard hid the download while it went on (or hung) for good.
        task.cancel()
        await asyncio.wait({task}, timeout=15)   # its own handler records "cancelled"
        return dict(job)

    async def run(self, model_id: str):
        if not MODEL_RE.fullmatch(model_id):
            raise ValueError("Invalid model ID")
        path = (self.store / model_id).resolve()
        if self.store not in path.parents or not path.is_dir():
            raise ValueError("Installed model not found")
        ggufs = sorted(path.rglob("*.gguf"))
        if not ggufs:
            raise ValueError("This model is downloaded, but this build only prepares GGUF models through Ollama. Transformers and Diffusers execution are not enabled yet.")
        if not shutil.which("ollama"):
            raise RuntimeError("Ollama is not installed. Install/start it from the Runtime section first.")
        gguf = ggufs[0]
        name = "boss-" + re.sub(r"[^a-zA-Z0-9_.-]", "-", model_id).lower()[:100]
        modelfile = path / "Modelfile"
        modelfile.write_text(f'FROM "{gguf}"\n', encoding="utf-8")
        proc = await asyncio.create_subprocess_exec("ollama", "create", name, "-f", str(modelfile),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        output, _ = await proc.communicate()
        if proc.returncode:
            raise RuntimeError(output.decode(errors="replace")[-3000:] or "ollama create failed")
        return {"status": "prepared", "ollama_model": name,
                "message": "Model registered with Ollama. Select it in Chat to load and generate.",
                "output": output.decode(errors="replace")[-2000:]}
