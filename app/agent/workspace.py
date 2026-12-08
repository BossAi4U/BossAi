"""
BOSS AI MODEL V8 — agent workspace
Build By Ali Raja

Section 25.7. One directory per job. Every file the agent writes lands here and
nowhere else, and the finished work is packaged as a zip the user can download.

Containment is enforced twice: once by this module (every path is resolved and
checked to be inside the workspace root) and once by the sandbox mount. One
layer is a bug away from a traversal; two is a design.
"""

from __future__ import annotations

import logging
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("boss.agent.workspace")

# Files the agent is never allowed to create, whatever it asks for. A generated
# .env or id_rsa inside a workspace that the user then downloads and copies is
# a real way to end up with a credential in the wrong place.
_FORBIDDEN_NAMES = {
    ".env", ".env.local", ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    "id_rsa", "id_ed25519", "credentials.json", ".aws", ".ssh",
}
_FORBIDDEN_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_WORKSPACE_BYTES = 512 * 1024 * 1024
MAX_FILES = 2000


class WorkspaceError(RuntimeError):
    pass


@dataclass
class Artifact:
    path: str          # relative to the workspace
    size_bytes: int
    kind: str
    step: str | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "size_bytes": self.size_bytes, "kind": self.kind,
            "step": self.step, "created_at": self.created_at,
        }


class Workspace:
    """
    `root` is the job's own directory. Nothing outside it is reachable through
    any method here.
    """

    def __init__(self, root: Path, job_id: str) -> None:
        self.root = Path(root).resolve()
        self.job_id = job_id
        self.artifacts: list[Artifact] = []
        self.root.mkdir(parents=True, exist_ok=True)

    # -- path containment --------------------------------------------------

    def resolve(self, rel: str) -> Path:
        """
        Turn a relative path into an absolute one inside the workspace, or
        refuse. This is the function that stops `../../etc/passwd`.
        """
        raw = str(rel).strip()
        if not raw:
            raise WorkspaceError("empty path")
        if "\x00" in raw:
            raise WorkspaceError("path contains a NUL byte")
        if raw.startswith(("/", "~")):
            raise WorkspaceError(f"absolute paths are not allowed: {rel!r}")

        candidate = (self.root / raw)
        # resolve() collapses .. and follows symlinks, so a symlink planted
        # inside the workspace cannot point out of it either
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError) as e:
            raise WorkspaceError(f"invalid path {rel!r}: {e}") from e

        if resolved != self.root and self.root not in resolved.parents:
            raise WorkspaceError(
                f"{rel!r} resolves outside the workspace — refused"
            )

        name = resolved.name.lower()
        if name in _FORBIDDEN_NAMES or resolved.suffix.lower() in _FORBIDDEN_SUFFIXES:
            raise WorkspaceError(
                f"refusing to create {resolved.name!r}: credential-shaped files are "
                "not written into a workspace that gets packaged and downloaded"
            )
        for part in resolved.relative_to(self.root).parts[:-1]:
            if part.lower() in _FORBIDDEN_NAMES:
                raise WorkspaceError(f"refusing to write inside {part!r}")
        return resolved

    # -- stats -------------------------------------------------------------

    def total_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def file_count(self) -> int:
        return sum(1 for f in self.root.rglob("*") if f.is_file())

    def _check_quota(self, incoming: int) -> None:
        if incoming > MAX_FILE_BYTES:
            raise WorkspaceError(
                f"that file would be {incoming / 2**20:.1f} MB; the per-file limit is "
                f"{MAX_FILE_BYTES / 2**20:.0f} MB"
            )
        if self.file_count() >= MAX_FILES:
            raise WorkspaceError(f"the workspace already holds {MAX_FILES} files")
        if self.total_bytes() + incoming > MAX_WORKSPACE_BYTES:
            raise WorkspaceError(
                f"the workspace would exceed its {MAX_WORKSPACE_BYTES / 2**20:.0f} MB budget"
            )

    # -- file operations ---------------------------------------------------

    def write(self, rel: str, content: str, *, step: str | None = None,
              kind: str | None = None) -> Artifact:
        """
        `kind` is inferred from the extension when not given. This matters: a
        .py file recorded as a generic "file" is invisible to the
        "code written but never run" check, which is the one thing that stops
        the agent reporting unverified code as finished.
        """
        target = self.resolve(rel)
        kind = kind or _kind_for(rel)
        data = content.encode("utf-8")
        self._check_quota(len(data))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        art = Artifact(path=str(target.relative_to(self.root)),
                       size_bytes=len(data), kind=kind, step=step)
        self._record(art)
        log.info("job %s wrote %s (%d bytes)", self.job_id, art.path, art.size_bytes)
        return art

    def read(self, rel: str, *, max_bytes: int = 256 * 1024) -> str:
        target = self.resolve(rel)
        if not target.is_file():
            raise WorkspaceError(f"no such file in the workspace: {rel}")
        raw = target.read_bytes()[:max_bytes]
        return raw.decode("utf-8", "replace")

    def list_files(self) -> list[dict[str, Any]]:
        out = []
        for f in sorted(self.root.rglob("*")):
            if f.is_file():
                rel = str(f.relative_to(self.root))
                if rel.startswith(".pylibs/"):
                    continue   # installed dependencies are noise, not output
                out.append({"path": rel, "size_bytes": f.stat().st_size})
        return out

    def exists(self, rel: str) -> bool:
        try:
            return self.resolve(rel).exists()
        except WorkspaceError:
            return False

    def _record(self, art: Artifact) -> None:
        self.artifacts = [a for a in self.artifacts if a.path != art.path]
        self.artifacts.append(art)

    def note_artifact(self, rel: str, kind: str, step: str | None = None) -> Artifact | None:
        """Register a file the sandbox produced, so it appears in the result."""
        try:
            target = self.resolve(rel)
        except WorkspaceError:
            return None
        if not target.is_file():
            return None
        art = Artifact(path=str(target.relative_to(self.root)),
                       size_bytes=target.stat().st_size, kind=kind, step=step)
        self._record(art)
        return art

    def discover_artifacts(self, step: str | None = None) -> list[Artifact]:
        """Pick up anything the sandbox created that we did not write ourselves."""
        known = {a.path for a in self.artifacts}
        found: list[Artifact] = []
        for item in self.list_files():
            if item["path"] in known:
                continue
            art = Artifact(path=item["path"], size_bytes=item["size_bytes"],
                           kind=_kind_for(item["path"]), step=step)
            self._record(art)
            found.append(art)
        return found

    # -- packaging ---------------------------------------------------------

    def package(self) -> Path | None:
        """
        Zip the workspace for download. Returns None when there is nothing to
        package — an empty zip presented as a deliverable would be a small lie.
        """
        files = [f for f in self.list_files()]
        if not files:
            return None
        zip_path = self.root.parent / f"{self.job_id}.zip"
        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for item in files:
                    z.write(self.root / item["path"], item["path"])
        except OSError as e:
            log.error("could not package workspace %s: %s", self.job_id, e)
            return None
        log.info("packaged job %s: %d file(s), %.1f KB",
                 self.job_id, len(files), zip_path.stat().st_size / 1024)
        return zip_path

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "root": str(self.root),
            "files": self.list_files(),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "total_bytes": self.total_bytes(),
            "file_count": self.file_count(),
        }


def _kind_for(rel: str) -> str:
    suffix = Path(rel).suffix.lower()
    if suffix in (".py", ".js", ".ts", ".sh", ".sql", ".go", ".rs", ".java", ".rb"):
        return "code"
    if suffix in (".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"):
        return "image"
    if suffix in (".mp4", ".webm", ".mov", ".gif"):
        return "video"
    if suffix in (".wav", ".mp3", ".ogg", ".flac"):
        return "audio"
    if suffix in (".md", ".txt", ".rst"):
        return "document"
    if suffix in (".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"):
        return "config"
    if suffix in (".csv", ".tsv", ".parquet"):
        return "data"
    return "file"


class WorkspaceManager:
    """Creates and finds job workspaces under a single root, with a TTL sweep."""

    def __init__(self, base_dir: Path, *, ttl_s: float = 7 * 24 * 3600) -> None:
        self.base = Path(base_dir).resolve()
        self.ttl_s = ttl_s
        self.base.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_job_id(job_id: str) -> str:
        """
        Job ids are generated hex strings, so anything that would change under
        sanitising is not a job id — it is someone trying something. Refuse it
        rather than silently rewriting "../../../etc" into "etc".
        """
        raw = str(job_id)
        safe = "".join(c for c in raw if c.isalnum() or c in "-_")
        if not safe or safe != raw or len(raw) > 40:
            raise WorkspaceError(
                f"unusable job id {job_id!r}: expected letters, digits, - and _ only"
            )
        return safe

    def create(self, job_id: str) -> Workspace:
        safe = self._safe_job_id(job_id)
        return Workspace(self.base / safe, safe)

    def get(self, job_id: str) -> Workspace | None:
        try:
            safe = self._safe_job_id(job_id)
        except WorkspaceError:
            return None
        root = self.base / safe
        return Workspace(root, safe) if root.is_dir() else None

    def sweep(self) -> int:
        now = time.time()
        removed = 0
        for child in self.base.iterdir():
            try:
                if now - child.stat().st_mtime > self.ttl_s:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        if removed:
            log.info("swept %d expired workspace(s)", removed)
        return removed
