"""
BOSS AI MODEL V8 — audio adapters
Build By Ali Raja

Speech-to-text (faster-whisper) and text-to-speech (Piper, or espeak-ng as a
plain fallback). Both are cheap compared with video, so they take a SHARED
lease.

Subprocess, not library import
------------------------------
These run as subprocesses with an explicit argv list and a hard timeout, never
through a shell. The text to speak is passed on stdin, not interpolated into a
command line — a user's text must never be able to become part of a command.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from app.multimodal.base import (
    AdapterStatus,
    Capability,
    CapabilityUnavailable,
    MediaResult,
)
from app.schemas import LeaseType

log = logging.getLogger("boss.multimodal.audio")

_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".aac", ".opus"}
MAX_AUDIO_BYTES = 200 * 1024 * 1024


async def _run_argv(
    argv: list[str], *, timeout_s: float, stdin_text: str | None = None
) -> tuple[int, str, str]:
    """
    Run a command with no shell. argv is a list, so nothing in it is parsed as
    shell syntax, and user text goes in through stdin.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(stdin_text.encode("utf-8") if stdin_text is not None else None),
            timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise CapabilityUnavailable(
            Capability.TTS, f"{argv[0]} did not finish within {timeout_s:.0f}s"
        )
    return (
        proc.returncode or 0,
        out.decode("utf-8", "replace"),
        err.decode("utf-8", "replace"),
    )


def _validate_audio(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise CapabilityUnavailable(Capability.STT, f"no such audio file: {p}")
    if p.suffix.lower() not in _AUDIO_EXT:
        raise CapabilityUnavailable(
            Capability.STT,
            f"{p.suffix or 'that file type'} is not an accepted audio format "
            f"({', '.join(sorted(_AUDIO_EXT))})",
        )
    size = p.stat().st_size
    if size > MAX_AUDIO_BYTES:
        raise CapabilityUnavailable(
            Capability.STT,
            f"the file is {size / 2**20:.0f} MB; the limit is {MAX_AUDIO_BYTES / 2**20:.0f} MB",
        )
    return p


# ---------------------------------------------------------------------------
# speech to text
# ---------------------------------------------------------------------------


class SpeechToTextAdapter:
    capability = Capability.STT
    runtime = "faster-whisper"

    def __init__(self, arbiter, *, model_size: str = "base", compute_type: str = "auto",
                 output_dir: Path | None = None) -> None:
        self.arbiter = arbiter
        self.model_size = model_size
        self.compute_type = compute_type
        self.output_dir = Path(output_dir) if output_dir else None
        self._model = None
        self._import_error: str | None = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            self._import_error = str(e)
            raise CapabilityUnavailable(
                Capability.STT,
                "faster-whisper is not installed. Install it yourself with "
                "`./venv/bin/pip install faster-whisper` — the installer does not "
                "add it, because it pulls CUDA libraries you may not want.",
            ) from e
        device = "cuda" if self.arbiter.probe.available else "cpu"
        ct = self.compute_type
        if ct == "auto":
            ct = "float16" if device == "cuda" else "int8"
        log.info("loading faster-whisper %s on %s (%s)", self.model_size, device, ct)
        self._model = WhisperModel(self.model_size, device=device, compute_type=ct)
        return self._model

    async def probe(self) -> AdapterStatus:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return AdapterStatus(
                available=False,
                runtime=self.runtime,
                reason=(
                    "faster-whisper is not installed. `./venv/bin/pip install "
                    "faster-whisper` to enable transcription. It is not installed by "
                    "default because it pulls CUDA libraries."
                ),
            )
        if not shutil.which("ffmpeg"):
            return AdapterStatus(
                available=False,
                runtime=self.runtime,
                reason="ffmpeg is not on PATH; faster-whisper needs it to decode audio",
            )
        return AdapterStatus(
            available=True,
            runtime=self.runtime,
            detail={"model_size": self.model_size,
                    "device": "cuda" if self.arbiter.probe.available else "cpu"},
        )

    def lease_type(self) -> LeaseType:
        return LeaseType.SHARED

    def est_vram_mb(self, request: dict[str, Any]) -> int:
        return {"tiny": 400, "base": 700, "small": 1200,
                "medium": 2600, "large-v3": 4500}.get(self.model_size, 1200)

    async def run(self, request: dict[str, Any], job=None) -> MediaResult:
        t0 = time.monotonic()
        path = _validate_audio(request.get("audio") or "")
        language = request.get("language")

        if job is not None:
            job.set_progress(0.1, "loading the transcription model")

        try:
            async with self.arbiter.lease(
                vram_mb=self.est_vram_mb(request),
                lease_type=LeaseType.SHARED,
                owner="multimodal.stt",
                model=f"whisper:{self.model_size}",
            ):
                model = await asyncio.to_thread(self._load)
                if job is not None:
                    job.set_progress(0.3, "transcribing")

                def transcribe():
                    segments, info = model.transcribe(
                        str(path), language=language, vad_filter=True
                    )
                    parts, items = [], []
                    for s in segments:
                        parts.append(s.text)
                        items.append({"start": round(s.start, 2),
                                      "end": round(s.end, 2),
                                      "text": s.text.strip()})
                    return "".join(parts).strip(), items, info

                text, segs, info = await asyncio.to_thread(transcribe)
        except CapabilityUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            return MediaResult(
                ok=False, capability=self.capability, runtime=self.runtime,
                error=f"{type(e).__name__}: {e}",
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

        elapsed = int((time.monotonic() - t0) * 1000)
        if job is not None:
            job.set_progress(1.0, "done")
        return MediaResult(
            ok=bool(text),
            capability=self.capability,
            runtime=self.runtime,
            text=text,
            error=None if text else "no speech was detected in the audio",
            elapsed_ms=elapsed,
            meta={
                "segments": segs,
                "language": getattr(info, "language", None),
                "duration_s": round(getattr(info, "duration", 0.0), 2),
                "model_size": self.model_size,
            },
        )


# ---------------------------------------------------------------------------
# text to speech
# ---------------------------------------------------------------------------


class TextToSpeechAdapter:
    capability = Capability.TTS
    runtime = "piper"

    def __init__(self, arbiter, *, output_dir: Path, voice_path: str | None = None) -> None:
        self.arbiter = arbiter
        self.output_dir = Path(output_dir)
        self.voice_path = voice_path
        self._engine: str | None = None

    def _detect(self) -> tuple[str | None, str | None]:
        if shutil.which("piper"):
            if self.voice_path and Path(self.voice_path).is_file():
                return "piper", None
            return None, (
                "piper is installed but no voice model is configured. Download one "
                "(e.g. from the piper-voices release) and set "
                "multimodal.tts_voice_path in config/settings.yaml to the .onnx file."
            )
        if shutil.which("espeak-ng") or shutil.which("espeak"):
            return "espeak", None
        return None, (
            "no text-to-speech engine found. Install piper for good quality "
            "(and set multimodal.tts_voice_path), or `apt install espeak-ng` for a "
            "basic robotic voice. Neither is installed automatically."
        )

    async def probe(self) -> AdapterStatus:
        engine, reason = self._detect()
        self._engine = engine
        if engine is None:
            return AdapterStatus(available=False, runtime=self.runtime, reason=reason)
        return AdapterStatus(
            available=True,
            runtime=engine,
            detail={"engine": engine, "voice": self.voice_path} if engine == "piper"
            else {"engine": engine, "quality": "basic — espeak-ng fallback"},
        )

    def lease_type(self) -> LeaseType:
        return LeaseType.SHARED

    def est_vram_mb(self, request: dict[str, Any]) -> int:
        return 0  # both engines are CPU

    async def run(self, request: dict[str, Any], job=None) -> MediaResult:
        t0 = time.monotonic()
        text = (request.get("text") or "").strip()
        if not text:
            raise CapabilityUnavailable(Capability.TTS, "no text was provided to speak")
        if len(text) > 20_000:
            raise CapabilityUnavailable(
                Capability.TTS,
                f"the text is {len(text)} characters; the limit is 20000. "
                "Split it into parts.",
            )

        engine = self._engine
        if engine is None:
            engine, reason = self._detect()
            self._engine = engine
        if engine is None:
            raise CapabilityUnavailable(Capability.TTS, reason or "no TTS engine")

        dest = self.output_dir / time.strftime("%Y-%m-%d")
        dest.mkdir(parents=True, exist_ok=True)
        out_path = dest / f"speech-{uuid.uuid4().hex[:10]}.wav"

        if job is not None:
            job.set_progress(0.3, f"synthesising speech ({engine})")

        # argv list, no shell; the text goes in on stdin so it can never be
        # parsed as a command argument
        if engine == "piper":
            argv = ["piper", "--model", str(self.voice_path),
                    "--output_file", str(out_path)]
        else:
            argv = ["espeak-ng" if shutil.which("espeak-ng") else "espeak",
                    "-w", str(out_path), "--stdin"]

        try:
            rc, _out, err = await _run_argv(argv, timeout_s=300.0, stdin_text=text)
        except CapabilityUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            return MediaResult(
                ok=False, capability=self.capability, runtime=engine,
                error=f"{type(e).__name__}: {e}",
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

        if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            return MediaResult(
                ok=False, capability=self.capability, runtime=engine,
                error=f"{engine} exited with code {rc}: {err.strip()[:400] or 'no output produced'}",
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

        elapsed = int((time.monotonic() - t0) * 1000)
        if job is not None:
            job.set_progress(1.0, "done")
            job.add_artifact(str(out_path), "audio", out_path.stat().st_size)
        return MediaResult(
            ok=True, capability=self.capability, runtime=engine,
            files=[str(out_path)], elapsed_ms=elapsed,
            meta={"engine": engine, "chars": len(text),
                  "bytes": out_path.stat().st_size},
        )
