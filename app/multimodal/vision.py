"""
BOSS AI MODEL V8 — vision adapter
Build By Ali Raja

Understanding an image, via an Ollama vision model (Qwen2.5-VL, Llava,
MiniCPM-V, Gemma3...). This is the cheapest multimodal capability and the first
one to bring up: it runs on the existing runtime, takes a SHARED lease, and
needs no second service.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import time
from pathlib import Path
from typing import Any

from app.multimodal.base import (
    AdapterStatus,
    Capability,
    CapabilityUnavailable,
    MediaResult,
)
from app.schemas import LeaseType

log = logging.getLogger("boss.multimodal.vision")

_ALLOWED = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class VisionAdapter:
    capability = Capability.VISION
    runtime = "ollama"

    def __init__(self, client, registry, arbiter, *, keep_alive: str = "5m") -> None:
        self.client = client
        self.registry = registry
        self.arbiter = arbiter
        self.keep_alive = keep_alive

    # -- probe -------------------------------------------------------------

    async def probe(self) -> AdapterStatus:
        model = self.registry.model_for_role("vision")
        if not model:
            return AdapterStatus(
                available=False,
                runtime=self.runtime,
                reason=(
                    "no vision-capable model is installed. Nothing is downloaded "
                    "automatically — run one of these yourself: "
                    "`ollama pull qwen2.5vl:7b` or `ollama pull llava:13b`"
                ),
            )
        info = self.registry.get(model)
        return AdapterStatus(
            available=True,
            runtime=self.runtime,
            detail={
                "model": model,
                "vram_mb": info.vram_mb if info else None,
                "measured": bool(info and info.measured_vram_mb),
            },
        )

    def lease_type(self) -> LeaseType:
        return LeaseType.SHARED

    def est_vram_mb(self, request: dict[str, Any]) -> int:
        model = self.registry.model_for_role("vision")
        info = self.registry.get(model) if model else None
        return info.vram_mb if info else 0

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def encode_image(path: str | Path) -> str:
        """
        Read an image and base64 it for Ollama.

        Validates extension, size and magic bytes. Trusting the extension alone
        would let any file through, and the model runtime is not the place to
        discover that.
        """
        p = Path(path)
        if not p.is_file():
            raise CapabilityUnavailable(Capability.VISION, f"no such image: {p}")
        if p.suffix.lower() not in _ALLOWED:
            raise CapabilityUnavailable(
                Capability.VISION,
                f"{p.suffix or 'that file type'} is not an accepted image format "
                f"({', '.join(sorted(_ALLOWED))})",
            )
        size = p.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise CapabilityUnavailable(
                Capability.VISION,
                f"the image is {size / 2**20:.1f} MB; the limit is "
                f"{MAX_IMAGE_BYTES / 2**20:.0f} MB",
            )
        raw = p.read_bytes()
        if not _looks_like_image(raw):
            raise CapabilityUnavailable(
                Capability.VISION,
                f"{p.name} has an image extension but its contents are not an image",
            )
        return base64.b64encode(raw).decode("ascii")

    # -- run ---------------------------------------------------------------

    async def run(self, request: dict[str, Any], job=None) -> MediaResult:
        """
        request: {"prompt": str, "images": [path...] or "images_b64": [str...],
                  "max_tokens": int}
        """
        t0 = time.monotonic()
        model = self.registry.model_for_role("vision")
        if not model:
            st = await self.probe()
            raise CapabilityUnavailable(Capability.VISION, st.reason or "no vision model")

        images_b64: list[str] = list(request.get("images_b64") or [])
        for path in request.get("images") or []:
            images_b64.append(self.encode_image(path))

        if not images_b64:
            raise CapabilityUnavailable(
                Capability.VISION, "no image was provided to look at"
            )
        if len(images_b64) > 4:
            raise CapabilityUnavailable(
                Capability.VISION,
                f"{len(images_b64)} images at once is more than this path supports (max 4)",
            )

        prompt = (request.get("prompt") or "Describe this image.").strip()
        info = self.registry.get(model)

        if job is not None:
            job.set_progress(0.2, f"looking at the image with {model}")

        try:
            async with self.arbiter.lease(
                vram_mb=info.vram_mb if info else 0,
                lease_type=LeaseType.SHARED,
                owner="multimodal.vision",
                model=model,
            ):
                res = await self.client.chat(
                    model,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Describe what is actually in the image. Do not "
                                "speculate about what is outside the frame, and say "
                                "plainly when something is unclear rather than guessing."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    images=images_b64,
                    max_tokens=request.get("max_tokens") or 900,
                    keep_alive=self.keep_alive,
                )
        except Exception as e:  # noqa: BLE001
            elapsed = int((time.monotonic() - t0) * 1000)
            self.registry.record_result(model, ms=elapsed, ok=False)
            return MediaResult(
                ok=False, capability=self.capability, runtime=self.runtime,
                error=f"{type(e).__name__}: {e}", elapsed_ms=elapsed,
                meta={"model": model},
            )

        elapsed = int((time.monotonic() - t0) * 1000)
        text = (res.content or "").strip()
        self.registry.record_result(model, ms=elapsed, ok=bool(text))
        if job is not None:
            job.set_progress(1.0, "done")

        return MediaResult(
            ok=bool(text),
            capability=self.capability,
            runtime=self.runtime,
            text=text,
            error=None if text else "the vision model returned nothing",
            elapsed_ms=elapsed,
            meta={"model": model, "images": len(images_b64),
                  "tokens_out": res.completion_tokens},
        )


def _looks_like_image(raw: bytes) -> bool:
    """Magic-byte sniff. Cheap, and it catches a renamed file."""
    return (
        raw.startswith(b"\x89PNG\r\n\x1a\n")          # png
        or raw.startswith(b"\xff\xd8\xff")             # jpeg
        or raw.startswith(b"GIF87a") or raw.startswith(b"GIF89a")
        or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
        or raw.startswith(b"BM")                       # bmp
    )


def guess_mime(path: str | Path) -> str:
    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"
