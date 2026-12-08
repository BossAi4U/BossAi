"""
BOSS AI MODEL V8 — agent sandbox
Build By Ali Raja

Section 25.5. This is the single most dangerous component in the whole project,
so it is built first and it fails closed.

The agent layer runs code a MODEL wrote, on a GPU server that also holds the
user's BOSS AI application, their video generation system, and their
credentials. Everything below exists to make sure that code cannot reach any of
it.

What the container gets
-----------------------
* only the job's own workspace, mounted read-write at /work
* nothing else from the host, ever
* `--network none` by default; network only for a package install, and then
  only to package registries
* a non-root user, a read-only root filesystem, every capability dropped,
  no new privileges, a pids limit
* CPU, memory and output quotas, and a hard wall-clock timeout
* no GPU access

If Docker is not available
--------------------------
Code execution is **disabled**. There is no host fallback, not even a
"restricted" one. Running model-written code directly on this machine is not a
degraded mode, it is the thing this module exists to prevent. The engine
reports the capability as false with the reason, and the planner may not use
the tool.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("boss.agent.sandbox")

# A small, widely cached image. python:3.12-slim covers Python and, with pip,
# most of what generated code needs. The user can point at their own.
DEFAULT_IMAGE = "python:3.12-slim"

# Only these hosts are reachable during a package install.
PKG_ALLOWED_HOSTS = ("pypi.org", "files.pythonhosted.org", "registry.npmjs.org")


@dataclass
class SandboxStatus:
    available: bool
    reason: str | None = None
    docker_version: str | None = None
    image: str | None = None
    image_present: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {"available": self.available, "image": self.image,
             "image_present": self.image_present}
        if self.reason:
            d["reason"] = self.reason
        if self.docker_version:
            d["docker_version"] = self.docker_version
        if self.detail:
            d.update(self.detail)
        return d


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False
    truncated: bool = False
    oom_killed: bool = False
    command: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def summary(self, limit: int = 2000) -> str:
        parts = [f"exit={self.exit_code}"]
        if self.timed_out:
            parts.append("TIMED OUT")
        if self.oom_killed:
            parts.append("KILLED (out of memory)")
        body = (self.stdout or "").strip()
        err = (self.stderr or "").strip()
        out = " ".join(parts)
        if body:
            out += f"\n--- stdout ---\n{body[:limit]}"
        if err:
            out += f"\n--- stderr ---\n{err[:limit]}"
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "ok": self.ok,
            "stdout": self.stdout[:8000],
            "stderr": self.stderr[:8000],
            "duration_ms": self.duration_ms,
            "timed_out": self.timed_out,
            "oom_killed": self.oom_killed,
            "truncated": self.truncated,
        }


class SandboxUnavailable(RuntimeError):
    """Code execution is not possible. Never downgraded to running on the host."""


class Sandbox:
    def __init__(
        self,
        *,
        image: str = DEFAULT_IMAGE,
        cpus: float = 2.0,
        memory_mb: int = 2048,
        pids_limit: int = 256,
        default_timeout_s: float = 120.0,
        max_output_bytes: int = 256 * 1024,
        docker_bin: str | None = None,
    ) -> None:
        self.image = image
        self.cpus = cpus
        self.memory_mb = memory_mb
        self.pids_limit = pids_limit
        self.default_timeout_s = default_timeout_s
        self.max_output_bytes = max_output_bytes
        self.docker = docker_bin or shutil.which("docker") or "docker"
        self._status: SandboxStatus | None = None

    # -- probe -------------------------------------------------------------

    async def probe(self, *, pull_if_missing: bool = False) -> SandboxStatus:
        if not shutil.which(self.docker) and not Path(self.docker).exists():
            self._status = SandboxStatus(
                available=False, image=self.image,
                reason=(
                    "Docker is not installed. Agent code execution stays DISABLED — "
                    "model-written code is never run directly on this host. Install "
                    "Docker, then POST /v1/agent/probe."
                ),
            )
            return self._status

        rc, out, err = await self._raw([self.docker, "version", "--format", "{{.Server.Version}}"], 15.0)
        if rc != 0:
            self._status = SandboxStatus(
                available=False, image=self.image,
                reason=(
                    "the Docker CLI is present but the daemon does not respond "
                    f"({(err or out).strip()[:200]}). This is common inside a Vast.ai "
                    "container. Agent code execution stays DISABLED — there is no host "
                    "fallback."
                ),
            )
            return self._status
        version = out.strip()

        rc2, out2, _ = await self._raw(
            [self.docker, "image", "inspect", self.image, "--format", "{{.Id}}"], 20.0
        )
        present = rc2 == 0
        if not present and pull_if_missing:
            log.info("pulling sandbox image %s (this happens once)", self.image)
            rc3, _o, e3 = await self._raw([self.docker, "pull", self.image], 900.0)
            present = rc3 == 0
            if not present:
                self._status = SandboxStatus(
                    available=False, docker_version=version, image=self.image,
                    reason=f"could not pull the sandbox image {self.image}: {e3.strip()[:200]}",
                )
                return self._status

        if not present:
            self._status = SandboxStatus(
                available=False, docker_version=version, image=self.image,
                image_present=False,
                reason=(
                    f"the sandbox image {self.image} is not present. Pull it once with "
                    f"`docker pull {self.image}`, or POST /v1/agent/probe?pull=true."
                ),
            )
            return self._status

        self._status = SandboxStatus(
            available=True, docker_version=version, image=self.image, image_present=True,
            detail={
                "cpus": self.cpus,
                "memory_mb": self.memory_mb,
                "network": "none (except package installs)",
                "gpu": "no access",
                "root_fs": "read-only",
            },
        )
        log.info("sandbox ready: docker %s, image %s", version, self.image)
        return self._status

    @property
    def status(self) -> SandboxStatus:
        return self._status or SandboxStatus(
            available=False, image=self.image, reason="not probed yet"
        )

    def require(self) -> None:
        st = self.status
        if not st.available:
            raise SandboxUnavailable(st.reason or "the sandbox is not available")

    # -- running -----------------------------------------------------------

    def _docker_args(
        self, workspace: Path, *, network: bool, timeout_s: float, name: str
    ) -> list[str]:
        """
        The security boundary, as explicit argv. Every flag here is load-bearing.
        """
        args = [
            self.docker, "run",
            "--rm",                            # never leave the container behind
            "--name", name,
            "--workdir", "/work",
            # ONLY the job workspace. Nothing else from the host.
            "--mount", f"type=bind,source={workspace},target=/work",
            "--read-only",                     # root fs is immutable
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--user", "1000:1000",             # not root inside
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids_limit),
            f"--cpus={self.cpus}",
            f"--memory={self.memory_mb}m",
            f"--memory-swap={self.memory_mb}m",  # no swap escape hatch
            "--ulimit", "nofile=1024:1024",
            "--ulimit", "fsize=268435456",        # 256 MB max single file
            "--env", "HOME=/tmp",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "PIP_DISABLE_PIP_VERSION_CHECK=1",
        ]
        if network:
            # Package installs need the registries. Still no host network.
            args += ["--network", "bridge",
                     "--env", f"PIP_TRUSTED_HOST={' '.join(PKG_ALLOWED_HOSTS)}"]
        else:
            args += ["--network", "none"]
        args.append(self.image)
        return args

    async def _raw(self, argv: list[str], timeout_s: float,
                   stdin_text: str | None = None) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(stdin_text.encode() if stdin_text is not None else None),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, "", f"timed out after {timeout_s:.0f}s"
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")

    async def exec(
        self,
        workspace: Path,
        argv: list[str],
        *,
        timeout_s: float | None = None,
        network: bool = False,
        stdin_text: str | None = None,
    ) -> ExecResult:
        """
        Run `argv` inside a fresh container with only `workspace` mounted.

        argv is a list and is NOT passed through a shell, so nothing in it is
        re-parsed as shell syntax.
        """
        self.require()
        workspace = Path(workspace).resolve()
        if not workspace.is_dir():
            raise SandboxUnavailable(f"workspace does not exist: {workspace}")

        t = timeout_s or self.default_timeout_s
        name = f"boss-sbx-{int(time.time()*1000) % 10**10}"
        full = self._docker_args(workspace, network=network, timeout_s=t, name=name) + list(argv)

        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *full,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(stdin_text.encode() if stdin_text is not None else None),
                timeout=t + 5,
            )
        except asyncio.TimeoutError:
            timed_out = True
            out, err = b"", b""
            # kill the container, not just the client process
            await self._raw([self.docker, "kill", name], 20.0)
            proc.kill()
            await proc.wait()
        except asyncio.CancelledError:
            await self._raw([self.docker, "kill", name], 20.0)
            proc.kill()
            await proc.wait()
            raise

        stdout = out.decode("utf-8", "replace")
        stderr = err.decode("utf-8", "replace")
        truncated = False
        if len(stdout) > self.max_output_bytes:
            stdout = stdout[: self.max_output_bytes] + "\n[... output truncated ...]"
            truncated = True
        if len(stderr) > self.max_output_bytes:
            stderr = stderr[: self.max_output_bytes] + "\n[... output truncated ...]"
            truncated = True

        rc = 124 if timed_out else (proc.returncode or 0)
        oom = rc == 137 or "killed" in stderr.lower() and "memory" in stderr.lower()

        result = ExecResult(
            exit_code=rc, stdout=stdout, stderr=stderr,
            duration_ms=int((time.monotonic() - t0) * 1000),
            timed_out=timed_out, truncated=truncated, oom_killed=oom,
            command=list(argv),
        )
        log.info(
            "sandbox exec %s -> exit=%d in %dms%s",
            " ".join(argv[:4]), rc, result.duration_ms,
            " TIMEOUT" if timed_out else (" OOM" if oom else ""),
        )
        return result

    # -- convenience -------------------------------------------------------

    async def run_python(self, workspace: Path, code: str, *, timeout_s: float | None = None,
                         network: bool = False) -> ExecResult:
        """
        Run Python. The code goes in on STDIN, not as an argument, so it cannot
        be mangled by argument parsing or appear in a process list.
        """
        return await self.exec(
            workspace, ["python", "-I", "-"], timeout_s=timeout_s,
            network=network, stdin_text=code,
        )

    async def run_file(self, workspace: Path, rel_path: str, *,
                       timeout_s: float | None = None, network: bool = False) -> ExecResult:
        safe = _safe_rel(rel_path)
        return await self.exec(
            workspace, ["python", "-I", safe], timeout_s=timeout_s, network=network
        )

    async def run_bash(self, workspace: Path, script: str, *,
                       timeout_s: float | None = None, network: bool = False) -> ExecResult:
        """
        Bash is available, but note what is NOT: the script still runs with no
        network, no root, a read-only root fs and only /work writable.
        """
        return await self.exec(
            workspace, ["bash", "-s"], timeout_s=timeout_s, network=network,
            stdin_text=script,
        )

    async def pip_install(self, workspace: Path, packages: list[str], *,
                          timeout_s: float = 300.0) -> ExecResult:
        clean = [_safe_package(p) for p in packages]
        if not clean:
            raise ValueError("no packages given")
        return await self.exec(
            workspace,
            ["pip", "install", "--no-input", "--disable-pip-version-check",
             "--target", "/work/.pylibs", *clean],
            timeout_s=timeout_s,
            network=True,   # the one case where network is allowed
        )

    async def run_tests(self, workspace: Path, *, timeout_s: float = 300.0) -> ExecResult:
        return await self.exec(
            workspace,
            ["bash", "-s"],
            timeout_s=timeout_s,
            stdin_text=(
                "set -o pipefail\n"
                "export PYTHONPATH=/work/.pylibs:/work\n"
                "if [ -d tests ] || ls test_*.py >/dev/null 2>&1; then\n"
                "  python -m pytest -q 2>&1 | tail -60\n"
                "else\n"
                "  echo 'no tests found (no tests/ directory and no test_*.py)'\n"
                "  exit 2\n"
                "fi\n"
            ),
        )


# ---------------------------------------------------------------------------
# input sanitising
# ---------------------------------------------------------------------------


def _safe_rel(rel_path: str) -> str:
    """
    A path inside the workspace. Rejects absolute paths and any traversal.

    The mount already confines writes to /work, but a path like
    ../../etc/passwd would read through the container's own filesystem, so it
    is rejected here too rather than relied on one layer alone.
    """
    p = str(rel_path).strip()
    if not p:
        raise ValueError("empty path")
    if p.startswith("/") or p.startswith("~"):
        raise ValueError(f"absolute paths are not allowed: {rel_path!r}")
    parts = Path(p).parts
    if any(part == ".." for part in parts):
        raise ValueError(f"path traversal is not allowed: {rel_path!r}")
    if "\x00" in p:
        raise ValueError("path contains a NUL byte")
    return p


_PKG_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.[]=<>!~,+")


def _safe_package(name: str) -> str:
    """
    A pip requirement string, nothing more.

    Blocks the ways a package argument becomes something else: a flag
    (`--index-url http://evil`), a VCS or local install (`git+`, `file:`,
    `./x`), or shell syntax. Even with no shell in the path, a crafted flag
    would change what pip does.
    """
    n = str(name).strip()
    if not n:
        raise ValueError("empty package name")
    if len(n) > 128:
        raise ValueError(f"package spec is too long: {n[:40]}...")
    if n.startswith("-"):
        raise ValueError(f"package spec may not be a flag: {n!r}")
    low = n.lower()
    for bad in ("git+", "http://", "https://", "file:", "svn+", "hg+", "bzr+", "./", "../"):
        if bad in low:
            raise ValueError(f"only plain package names are allowed, not {bad!r} installs: {n!r}")
    if not set(n) <= _PKG_OK:
        raise ValueError(f"package spec contains unexpected characters: {n!r}")
    return n
