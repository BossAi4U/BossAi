"""
BOSS AI MODEL V8 — agent tool registry
Build By Ali Raja

Section 25.3. Every tool the agent can call, with a JSON schema, a risk level,
and whether it needs the GPU exclusively.

Two rules
---------
* **No tool outside this registry.** A plan that names an unknown tool is
  rejected and re-planned; it is never improvised.
* **A tool whose runtime is unavailable is unavailable.** The registry asks the
  engine what actually works right now, so the planner cannot plan a video step
  on a server with no ComfyUI.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from app.agent.sandbox import Sandbox, SandboxUnavailable
from app.agent.workspace import Workspace, WorkspaceError
from app.multimodal.base import Capability, CapabilityUnavailable

log = logging.getLogger("boss.agent.tools")

Risk = str  # "low" | "medium" | "high"


@dataclass
class ToolResult:
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration_ms: int = 0
    artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "summary": self.summary, "data": self.data,
            "error": self.error, "duration_ms": self.duration_ms,
            "artifacts": self.artifacts,
        }


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    risk: Risk
    handler: Callable[..., Awaitable[ToolResult]]
    needs_sandbox: bool = False
    needs_capability: Capability | None = None
    exclusive_gpu: bool = False
    needs_approval: bool = False

    def spec(self) -> dict[str, Any]:
        """What the planner is shown."""
        return {
            "name": self.name,
            "description": self.description,
            "inputs": self.schema,
            "risk": self.risk,
            "exclusive_gpu": self.exclusive_gpu,
        }


class ToolRegistry:
    def __init__(self, engine) -> None:
        self.engine = engine
        self.tools: dict[str, Tool] = {}
        self._build()

    # -- availability ------------------------------------------------------

    def availability(self) -> dict[str, dict[str, Any]]:
        """Per tool: usable right now, and if not, why not."""
        out: dict[str, dict[str, Any]] = {}
        sandbox_st = self.engine.sandbox.status
        for name, tool in self.tools.items():
            reason: str | None = None
            ok = True
            if tool.needs_sandbox and not sandbox_st.available:
                ok = False
                reason = sandbox_st.reason or "the sandbox is not available"
            if tool.needs_capability is not None:
                cap_st = self.engine.media.status(tool.needs_capability)
                if cap_st is None or not cap_st.available:
                    ok = False
                    reason = (cap_st.reason if cap_st else None) or (
                        f"{tool.needs_capability.value} is not configured"
                    )
            out[name] = {"available": ok, "risk": tool.risk, "reason": reason}
        return out

    def available_tools(self) -> list[Tool]:
        avail = self.availability()
        return [t for n, t in self.tools.items() if avail[n]["available"]]

    def specs_for_planner(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.available_tools()]

    def get(self, name: str) -> Tool:
        tool = self.tools.get(name)
        if tool is None:
            raise KeyError(
                f"no tool named {name!r}. Available: {sorted(self.tools)}"
            )
        av = self.availability()[name]
        if not av["available"]:
            raise SandboxUnavailable(f"tool {name!r} is not usable: {av['reason']}")
        return tool

    # -- validation --------------------------------------------------------

    def validate_inputs(self, tool: Tool, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Check inputs against the tool's schema. Deliberately small — enough to
        catch a planner that invented a field or omitted a required one, which
        is what actually goes wrong.
        """
        schema = tool.schema
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        inputs = inputs or {}

        missing = [r for r in required if r not in inputs or inputs[r] in (None, "")]
        if missing:
            raise ValueError(
                f"tool {tool.name!r} is missing required input(s): {', '.join(missing)}"
            )
        unknown = [k for k in inputs if k not in props]
        if unknown:
            raise ValueError(
                f"tool {tool.name!r} has no input(s) called: {', '.join(unknown)}. "
                f"Valid: {', '.join(sorted(props))}"
            )
        clean: dict[str, Any] = {}
        for k, v in inputs.items():
            want = (props[k] or {}).get("type")
            if want == "string" and not isinstance(v, str):
                v = str(v)
            elif want == "integer" and not isinstance(v, bool):
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    raise ValueError(f"tool {tool.name!r}: {k} must be an integer, got {v!r}")
            elif want == "array" and not isinstance(v, list):
                raise ValueError(f"tool {tool.name!r}: {k} must be a list, got {type(v).__name__}")
            elif want == "boolean" and not isinstance(v, bool):
                v = str(v).lower() in ("1", "true", "yes")
            clean[k] = v
        return clean

    # -- the registry ------------------------------------------------------

    def _add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def _build(self) -> None:
        e = self.engine

        # ---------------- llm ----------------
        async def llm_ask(ws: Workspace, job, *, prompt: str, role: str = "general",
                          max_tokens: int = 1200) -> ToolResult:
            t0 = time.monotonic()
            from app.schemas import ChatMode, CollectiveChatRequest, Message
            req = CollectiveChatRequest(
                messages=[Message(role="user", content=prompt)],
                mode=ChatMode.STANDARD if role == "general" else ChatMode.AUTOMATIC,
                stream=False, include_trace=False, use_cache=False, use_memory=False,
                max_tokens=max_tokens,
            )
            res = await e.run_chat(req)
            return ToolResult(
                ok=bool(res.answer.strip()) and not res.degraded,
                summary=f"{len(res.answer)} chars from {', '.join(res.models_used) or 'no model'}",
                data={"text": res.answer, "models": res.models_used},
                error=None if res.answer.strip() else "the model returned nothing",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        self._add(Tool(
            name="llm.ask",
            description=(
                "Ask the LLM for text: a plan, a draft, code, an explanation. Use this "
                "for anything that is thinking rather than doing."
            ),
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "what to ask"},
                    "role": {"type": "string", "enum": ["general", "reasoning", "coding", "creative"]},
                    "max_tokens": {"type": "integer"},
                },
                "required": ["prompt"],
            },
            risk="low", handler=llm_ask,
        ))

        # ---------------- files ----------------
        async def fs_write(ws: Workspace, job, *, path: str, content: str) -> ToolResult:
            t0 = time.monotonic()
            try:
                art = ws.write(path, content, step=getattr(job, "current_step", None))
            except WorkspaceError as e2:
                return ToolResult(ok=False, summary="refused", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            return ToolResult(
                ok=True, summary=f"wrote {art.path} ({art.size_bytes} bytes)",
                data={"path": art.path, "size_bytes": art.size_bytes},
                artifacts=[art.path],
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        self._add(Tool(
            name="fs.write",
            description="Write a text file inside the job workspace. Paths are relative; "
                        "absolute paths and .. are refused.",
            schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "relative path, e.g. src/app.py"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            risk="low", handler=fs_write,
        ))

        async def fs_read(ws: Workspace, job, *, path: str) -> ToolResult:
            t0 = time.monotonic()
            try:
                text = ws.read(path)
            except WorkspaceError as e2:
                return ToolResult(ok=False, summary="not read", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            return ToolResult(ok=True, summary=f"read {path} ({len(text)} chars)",
                              data={"path": path, "content": text},
                              duration_ms=int((time.monotonic() - t0) * 1000))

        self._add(Tool(
            name="fs.read",
            description="Read a text file from the job workspace.",
            schema={"type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]},
            risk="low", handler=fs_read,
        ))

        async def fs_list(ws: Workspace, job) -> ToolResult:
            files = ws.list_files()
            return ToolResult(ok=True, summary=f"{len(files)} file(s)",
                              data={"files": files})

        self._add(Tool(
            name="fs.list",
            description="List the files currently in the job workspace.",
            schema={"type": "object", "properties": {}},
            risk="low", handler=fs_list,
        ))

        # ---------------- code execution (sandboxed) ----------------
        async def code_run(ws: Workspace, job, *, language: str = "python",
                           code: str = "", path: str = "",
                           timeout_s: int = 120) -> ToolResult:
            t0 = time.monotonic()
            if not code and not path:
                return ToolResult(ok=False, summary="nothing to run",
                                  error="give either `code` or `path`")
            try:
                if path:
                    res = await e.sandbox.run_file(ws.root, path, timeout_s=float(timeout_s))
                elif language == "bash":
                    res = await e.sandbox.run_bash(ws.root, code, timeout_s=float(timeout_s))
                else:
                    res = await e.sandbox.run_python(ws.root, code, timeout_s=float(timeout_s))
            except (SandboxUnavailable, Exception) as e2:  # noqa: BLE001
                return ToolResult(ok=False, summary="could not run", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            new = ws.discover_artifacts(step=getattr(job, "current_step", None))
            return ToolResult(
                ok=res.ok,
                summary=f"exit {res.exit_code} in {res.duration_ms}ms",
                data=res.to_dict(),
                error=None if res.ok else res.summary(800),
                duration_ms=res.duration_ms,
                artifacts=[a.path for a in new],
            )

        self._add(Tool(
            name="code.run",
            description=(
                "Run code in an isolated container. No network, no root, only the job "
                "workspace is writable, no GPU. Use it to verify that code you wrote "
                "actually works."
            ),
            schema={
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["python", "bash"]},
                    "code": {"type": "string", "description": "source to run on stdin"},
                    "path": {"type": "string", "description": "or a file already in the workspace"},
                    "timeout_s": {"type": "integer"},
                },
                "required": [],
            },
            risk="high", needs_sandbox=True, handler=code_run,
        ))

        async def pkg_install(ws: Workspace, job, *, packages: list) -> ToolResult:
            t0 = time.monotonic()
            try:
                res = await e.sandbox.pip_install(ws.root, [str(p) for p in packages])
            except (SandboxUnavailable, ValueError, Exception) as e2:  # noqa: BLE001
                return ToolResult(ok=False, summary="install refused", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            return ToolResult(
                ok=res.ok,
                summary=f"pip install {' '.join(str(p) for p in packages)[:80]} -> exit {res.exit_code}",
                data=res.to_dict(), error=None if res.ok else res.summary(600),
                duration_ms=res.duration_ms,
            )

        self._add(Tool(
            name="pkg.install",
            description=(
                "Install Python packages inside the sandbox, from PyPI only. Plain "
                "package names; VCS, URL and local installs are refused."
            ),
            schema={
                "type": "object",
                "properties": {"packages": {"type": "array", "items": {"type": "string"}}},
                "required": ["packages"],
            },
            risk="high", needs_sandbox=True, handler=pkg_install,
        ))

        async def test_run(ws: Workspace, job, *, timeout_s: int = 300) -> ToolResult:
            t0 = time.monotonic()
            try:
                res = await e.sandbox.run_tests(ws.root, timeout_s=float(timeout_s))
            except (SandboxUnavailable, Exception) as e2:  # noqa: BLE001
                return ToolResult(ok=False, summary="could not run tests", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            if res.exit_code == 2 and "no tests found" in res.stdout:
                return ToolResult(ok=False, summary="no tests found",
                                  error="there is no tests/ directory and no test_*.py files",
                                  data=res.to_dict(), duration_ms=res.duration_ms)
            return ToolResult(
                ok=res.ok,
                summary=("tests PASSED" if res.ok else "tests FAILED")
                        + f" (exit {res.exit_code})",
                data=res.to_dict(),
                error=None if res.ok else res.summary(1500),
                duration_ms=res.duration_ms,
            )

        self._add(Tool(
            name="test.run",
            description=(
                "Run the workspace's test suite in the sandbox. A failure returns the "
                "real pytest output so it can be fixed — never report tests as passing "
                "without running them."
            ),
            schema={"type": "object",
                    "properties": {"timeout_s": {"type": "integer"}},
                    "required": []},
            risk="high", needs_sandbox=True, handler=test_run,
        ))

        # ---------------- multimodal ----------------
        async def vision_describe(ws: Workspace, job, *, path: str,
                                  prompt: str = "Describe this image.") -> ToolResult:
            t0 = time.monotonic()
            try:
                adapter = e.media.get(Capability.VISION)
                target = ws.resolve(path)
                res = await adapter.run({"images": [str(target)], "prompt": prompt}, job=job)
            except (CapabilityUnavailable, WorkspaceError, Exception) as e2:  # noqa: BLE001
                return ToolResult(ok=False, summary="vision unavailable", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            return ToolResult(ok=res.ok, summary=f"described {path}",
                              data={"text": res.text}, error=res.error,
                              duration_ms=res.elapsed_ms)

        self._add(Tool(
            name="vision.describe",
            description="Look at an image in the workspace and describe it.",
            schema={"type": "object",
                    "properties": {"path": {"type": "string"},
                                   "prompt": {"type": "string"}},
                    "required": ["path"]},
            risk="low", needs_capability=Capability.VISION, handler=vision_describe,
        ))

        def _media_tool(name: str, cap: Capability, desc: str, props: dict,
                        required: list, exclusive: bool) -> None:
            async def handler(ws: Workspace, job, **kw) -> ToolResult:
                t0 = time.monotonic()
                try:
                    adapter = e.media.get(cap)
                    res = await adapter.run(dict(kw), job=job)
                except (CapabilityUnavailable, Exception) as e2:  # noqa: BLE001
                    return ToolResult(ok=False, summary=f"{cap.value} unavailable",
                                      error=str(e2),
                                      duration_ms=int((time.monotonic() - t0) * 1000))
                copied: list[str] = []
                for f in res.files:
                    src = Path(f)
                    if src.is_file():
                        try:
                            dest = ws.resolve(f"media/{src.name}")
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(src.read_bytes())
                            art = ws.note_artifact(f"media/{src.name}", cap.value,
                                                   getattr(job, "current_step", None))
                            if art:
                                copied.append(art.path)
                        except (WorkspaceError, OSError) as e3:
                            log.warning("could not copy %s into the workspace: %s", src, e3)
                return ToolResult(
                    ok=res.ok,
                    summary=f"{cap.value}: {len(copied)} file(s)" if res.ok else "failed",
                    data={"files": copied, "peak_vram_mb": res.peak_vram_mb,
                          "meta": res.meta},
                    error=res.error, duration_ms=res.elapsed_ms, artifacts=copied,
                )

            self._add(Tool(
                name=name, description=desc,
                schema={"type": "object", "properties": props, "required": required},
                risk="medium", needs_capability=cap, exclusive_gpu=exclusive,
                handler=handler,
            ))

        _media_tool(
            "image.generate", Capability.IMAGE_GEN,
            "Generate an image through your ComfyUI. Takes the GPU exclusively.",
            {"prompt": {"type": "string"}, "negative": {"type": "string"},
             "width": {"type": "integer"}, "height": {"type": "integer"},
             "steps": {"type": "integer"}, "seed": {"type": "integer"},
             "workflow": {"type": "string"}},
            ["prompt"], True,
        )
        _media_tool(
            "video.generate", Capability.VIDEO_GEN,
            "Generate a video clip through your ComfyUI. Takes the GPU exclusively and "
            "runs for minutes.",
            {"prompt": {"type": "string"}, "negative": {"type": "string"},
             "width": {"type": "integer"}, "height": {"type": "integer"},
             "frames": {"type": "integer"}, "fps": {"type": "integer"},
             "seed": {"type": "integer"}, "workflow": {"type": "string"},
             "image": {"type": "string"}},
            ["prompt"], True,
        )
        _media_tool(
            "tts.speak", Capability.TTS,
            "Turn text into a spoken .wav file.",
            {"text": {"type": "string"}}, ["text"], False,
        )
        _media_tool(
            "stt.transcribe", Capability.STT,
            "Transcribe an audio file to text.",
            {"audio": {"type": "string"}}, ["audio"], False,
        )

        # ---------------- ffmpeg ----------------
        async def media_ffmpeg(ws: Workspace, job, *, operation: str,
                               inputs: list, output: str,
                               extra: dict | None = None) -> ToolResult:
            t0 = time.monotonic()
            try:
                argv = build_ffmpeg_argv(ws, operation, [str(i) for i in inputs],
                                         output, extra or {})
            except (ValueError, WorkspaceError) as e2:
                return ToolResult(ok=False, summary="refused", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            try:
                res = await e.sandbox.exec(ws.root, argv, timeout_s=900.0)
            except (SandboxUnavailable, Exception) as e2:  # noqa: BLE001
                return ToolResult(ok=False, summary="ffmpeg could not run", error=str(e2),
                                  duration_ms=int((time.monotonic() - t0) * 1000))
            art = ws.note_artifact(output, _kind_of(output),
                                   getattr(job, "current_step", None))
            return ToolResult(
                ok=res.ok and art is not None,
                summary=f"ffmpeg {operation} -> {output}",
                data=res.to_dict(),
                error=None if (res.ok and art) else (res.summary(800) or "no output file produced"),
                duration_ms=res.duration_ms,
                artifacts=[art.path] if art else [],
            )

        self._add(Tool(
            name="media.ffmpeg",
            description=(
                "Stitch, mux, resize or thumbnail media in the workspace. Operations are "
                "fixed templates — a raw ffmpeg command line is not accepted."
            ),
            schema={
                "type": "object",
                "properties": {
                    "operation": {"type": "string",
                                  "enum": ["concat", "mux_audio", "resize", "thumbnail", "to_gif"]},
                    "inputs": {"type": "array", "items": {"type": "string"}},
                    "output": {"type": "string"},
                    "extra": {"type": "object"},
                },
                "required": ["operation", "inputs", "output"],
            },
            risk="medium", needs_sandbox=True, handler=media_ffmpeg,
        ))

        # ---------------- packaging ----------------
        async def artifact_package(ws: Workspace, job) -> ToolResult:
            ws.discover_artifacts(step=getattr(job, "current_step", None))
            zip_path = ws.package()
            if zip_path is None:
                return ToolResult(ok=False, summary="nothing to package",
                                  error="the workspace is empty")
            return ToolResult(
                ok=True,
                summary=f"packaged {ws.file_count()} file(s) into {zip_path.name}",
                data={"zip": str(zip_path), "files": ws.list_files(),
                      "size_bytes": zip_path.stat().st_size},
            )

        self._add(Tool(
            name="artifact.package",
            description="Zip the workspace so the user can download the result. Usually "
                        "the last step.",
            schema={"type": "object", "properties": {}},
            risk="low", handler=artifact_package,
        ))


# ---------------------------------------------------------------------------
# ffmpeg templates
# ---------------------------------------------------------------------------


def _kind_of(path: str) -> str:
    s = Path(path).suffix.lower()
    if s in (".mp4", ".webm", ".mov"):
        return "video"
    if s in (".wav", ".mp3", ".aac", ".ogg"):
        return "audio"
    if s in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
        return "image"
    return "file"


def build_ffmpeg_argv(
    ws: Workspace, operation: str, inputs: list[str], output: str, extra: dict
) -> list[str]:
    """
    Fixed argv templates, never a user-supplied command line.

    Every path goes through `ws.resolve`, so an input cannot point outside the
    workspace, and only a known operation is accepted. Accepting a raw ffmpeg
    string would hand over arbitrary file read and write through its many
    protocol handlers.
    """
    if not inputs:
        raise ValueError("no inputs given")
    for p in inputs:
        if not ws.exists(p):
            raise ValueError(f"input not found in the workspace: {p}")
    rel_in = [str(ws.resolve(p).relative_to(ws.root)) for p in inputs]
    rel_out = str(ws.resolve(output).relative_to(ws.root))
    base = ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]

    if operation == "concat":
        # a concat list file, written by us, not by the model
        listing = "\n".join(f"file '{p}'" for p in rel_in) + "\n"
        ws.write("_concat.txt", listing, kind="config")
        return base + ["-f", "concat", "-safe", "0", "-i", "_concat.txt",
                       "-c", "copy", rel_out]

    if operation == "mux_audio":
        if len(rel_in) != 2:
            raise ValueError("mux_audio needs exactly two inputs: [video, audio]")
        return base + ["-i", rel_in[0], "-i", rel_in[1], "-c:v", "copy",
                       "-c:a", "aac", "-shortest", rel_out]

    if operation == "resize":
        w = int(extra.get("width", 1280))
        h = int(extra.get("height", 720))
        if not (16 <= w <= 7680 and 16 <= h <= 4320):
            raise ValueError(f"resize dimensions out of range: {w}x{h}")
        return base + ["-i", rel_in[0], "-vf", f"scale={w}:{h}", rel_out]

    if operation == "thumbnail":
        at = float(extra.get("at_seconds", 1.0))
        if not 0 <= at <= 86400:
            raise ValueError("thumbnail at_seconds out of range")
        return base + ["-ss", str(at), "-i", rel_in[0], "-frames:v", "1", rel_out]

    if operation == "to_gif":
        fps = int(extra.get("fps", 12))
        width = int(extra.get("width", 480))
        if not (1 <= fps <= 60) or not (16 <= width <= 1920):
            raise ValueError("to_gif fps or width out of range")
        return base + ["-i", rel_in[0], "-vf",
                       f"fps={fps},scale={width}:-1:flags=lanczos", rel_out]

    raise ValueError(
        f"unknown ffmpeg operation {operation!r}. Supported: concat, mux_audio, "
        "resize, thumbnail, to_gif"
    )
