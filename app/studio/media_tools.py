"""
ffmpeg helpers: last frame of a clip, one scene = clips + voice, one film =
scenes + Urdu subtitles. Commands are built by pure functions (tested) and
run by `run()`.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

FPS = 24


class MediaToolError(RuntimeError):
    pass


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


async def run(cmd: list[str], timeout: float = 1800) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise MediaToolError(f"{Path(cmd[0]).name} took longer than {timeout:.0f}s")
    text = out.decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-6:])
        raise MediaToolError(f"{Path(cmd[0]).name} failed: {tail}")
    return text


async def duration(path: Path) -> float:
    out = await run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=nw=1:nk=1", str(path)], timeout=60)
    try:
        return float(out.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        raise MediaToolError(f"could not read the length of {path.name}") from e


def last_frame_cmd(video: Path, out_png: Path) -> list[str]:
    return ["ffmpeg", "-y", "-v", "error", "-sseof", "-0.3", "-i", str(video),
            "-frames:v", "1", "-update", "1", str(out_png)]


FADE = 0.3   # seconds of cross-fade where one clip of a scene meets the next


def _fill(width: int, height: int) -> str:
    """Scale to cover the frame and crop the overflow: no black bars."""
    return (f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1")


def _encode(seconds: float, out: Path) -> list[str]:
    return ["-t", f"{max(1.0, seconds):.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart", str(out)]


def _audio_in(audio: Path | None) -> list[str]:
    if audio is not None:
        return ["-i", str(audio)]
    return ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]


def scene_cmd(clips: list[Path], audio: Path | None, seconds: float, out: Path,
              width: int, height: int, durations: list[float] | None = None) -> list[str]:
    """
    Join a scene's clips, hold the last frame if the voice is longer than the
    pictures, cut to the voice's length, and encode every scene identically so
    the final join can copy streams without re-encoding. With the clips'
    `durations` known, neighbouring clips cross-fade instead of cutting.
    """
    if not clips:
        raise MediaToolError("a scene needs at least one clip")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for c in clips:
        cmd += ["-i", str(c)]
    cmd += _audio_in(audio)
    n = len(clips)
    norm = "".join(f"[{i}:v]{_fill(width, height)},fps={FPS},format=yuv420p[v{i}];" for i in range(n))
    fade = durations is not None and len(durations) == n and n > 1 and min(durations) > FADE * 2
    if fade:
        chain, prev, offset = "", "[v0]", 0.0
        for i in range(1, n):
            offset += durations[i - 1] - FADE
            label = f"[x{i}]" if i < n - 1 else "[vc]"
            chain += f"{prev}[v{i}]xfade=transition=fade:duration={FADE}:offset={offset:.3f}{label};"
            prev = label
        joined = chain
    else:
        joined = "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vc];"
    fc = (f"{norm}{joined}"
          f"[vc]tpad=stop_mode=clone:stop_duration=120[v];"
          f"[{n}:a]aresample=44100,aformat=channel_layouts=stereo,apad[a]")
    return cmd + ["-filter_complex", fc, "-map", "[v]", "-map", "[a]"] + _encode(seconds, out)


def still_cmd(image: Path, audio: Path | None, seconds: float, out: Path,
              width: int, height: int, zoom_in: bool = True) -> list[str]:
    """
    A scene without animation: its picture with a slow, smooth camera zoom
    (in or out) for as long as the voice speaks. Seconds to make, not minutes.
    """
    frames = max(FPS, int(round(max(1.0, seconds) * FPS)))
    step = 0.12 / frames                       # 1.00 -> 1.12 over the scene
    z = f"1+{step:.6f}*on" if zoom_in else f"1.12-{step:.6f}*on"
    # work at 2x so the slow zoom does not wobble, then output the final size
    vf = (f"[0:v]{_fill(width * 2, height * 2)},"
          f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:"
          f"s={width}x{height}:fps={FPS},setsar=1,format=yuv420p[v];"
          f"[1:a]aresample=44100,aformat=channel_layouts=stereo,apad[a]")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(image)] + _audio_in(audio)
    return cmd + ["-filter_complex", vf, "-map", "[v]", "-map", "[a]"] + _encode(seconds, out)


def concat_list(files: list[Path]) -> str:
    def q(p: Path) -> str:
        return str(p.resolve()).replace("'", "'\\''")
    return "".join(f"file '{q(f)}'\n" for f in files)


def final_cmd(list_file: Path, srt: Path | None, out: Path) -> list[str]:
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file)]
    if srt is not None:
        cmd += ["-i", str(srt), "-map", "0:v", "-map", "0:a", "-map", "1:0",
                "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
                "-metadata:s:s:0", "language=urd"]
    else:
        cmd += ["-c", "copy"]
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def make_srt(entries: list[tuple[float, float, str]]) -> str:
    blocks = []
    for i, (a, b, text) in enumerate(entries, 1):
        text = " ".join((text or "").split())
        if text:
            blocks.append(f"{len(blocks) + 1}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n")
    return "\n".join(blocks)
