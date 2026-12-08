"""
BOSS AI MODEL V8 — multimodal runtime adapters
Build By Ali Raja

Section 10. Ollama is a text/LLM runtime. Image, video and audio need separate
runtimes, so they sit behind a common adapter interface and go through the same
GPU arbiter.

The rule this module exists to enforce
--------------------------------------
Every adapter must be able to say "I am not available, and here is why". A
capability that is missing is reported as missing. It is never substituted with
a description of what the output would have looked like, and a video request is
never answered with prose about a video.

Lease types matter here more than anywhere else: image and video generation
take an EXCLUSIVE lease, because they consume nearly the whole card for
minutes. The user's existing video system has priority over both.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from app.schemas import LeaseType

log = logging.getLogger("boss.multimodal")


class Capability(str, Enum):
    VISION = "vision"              # understand an image
    IMAGE_GEN = "image_generation"
    VIDEO_GEN = "video_generation"
    STT = "speech_to_text"
    TTS = "text_to_speech"


@dataclass
class AdapterStatus:
    """Why an adapter is or is not usable. Goes straight into /v1/capabilities."""

    available: bool
    runtime: str
    reason: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {"available": self.available, "runtime": self.runtime}
        if self.reason:
            d["reason"] = self.reason
        if self.detail:
            d["detail"] = self.detail
        return d


@dataclass
class MediaResult:
    """One produced artifact, or an honest failure."""

    ok: bool
    capability: Capability
    runtime: str
    files: list[str] = field(default_factory=list)   # absolute paths
    text: str | None = None                          # for vision / STT
    error: str | None = None
    elapsed_ms: int = 0
    peak_vram_mb: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "capability": self.capability.value,
            "runtime": self.runtime,
            "files": self.files,
            "text": self.text,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "peak_vram_mb": self.peak_vram_mb,
            "meta": self.meta,
        }


class CapabilityUnavailable(RuntimeError):
    """
    Raised instead of producing something fake.

    The message is written for the user: it says what is missing and what would
    make it work, not just that it failed.
    """

    def __init__(self, capability: Capability, reason: str) -> None:
        super().__init__(f"{capability.value} is not available: {reason}")
        self.capability = capability
        self.reason = reason


@runtime_checkable
class RuntimeAdapter(Protocol):
    """What every multimodal runtime must provide."""

    capability: Capability
    runtime: str

    async def probe(self) -> AdapterStatus:
        """Check whether this runtime is actually usable right now."""
        ...

    def lease_type(self) -> LeaseType:
        """SHARED for cheap work, EXCLUSIVE for anything that owns the card."""
        ...

    def est_vram_mb(self, request: dict[str, Any]) -> int:
        ...

    async def run(self, request: dict[str, Any], job=None) -> MediaResult:
        ...


class MultimodalRegistry:
    """
    Holds the adapters and their last probe result.

    `capabilities()` is what the agent planner and `/v1/capabilities` read, so
    it must never claim something the server cannot do.
    """

    def __init__(self) -> None:
        self._adapters: dict[Capability, RuntimeAdapter] = {}
        self._status: dict[Capability, AdapterStatus] = {}

    def register(self, adapter: RuntimeAdapter) -> None:
        self._adapters[adapter.capability] = adapter

    async def probe_all(self) -> dict[Capability, AdapterStatus]:
        for cap, adapter in self._adapters.items():
            try:
                st = await adapter.probe()
            except Exception as e:  # noqa: BLE001 - a probe must never be fatal
                st = AdapterStatus(
                    available=False,
                    runtime=getattr(adapter, "runtime", "?"),
                    reason=f"probe failed: {type(e).__name__}: {e}",
                )
            self._status[cap] = st
            log.info(
                "capability %s: %s (%s)%s",
                cap.value,
                "available" if st.available else "NOT available",
                st.runtime,
                f" — {st.reason}" if st.reason else "",
            )
        return dict(self._status)

    def get(self, cap: Capability) -> RuntimeAdapter:
        adapter = self._adapters.get(cap)
        if adapter is None:
            raise CapabilityUnavailable(
                cap, "no adapter is registered for this capability on this server"
            )
        st = self._status.get(cap)
        if st is None:
            raise CapabilityUnavailable(
                cap, "the runtime has not been probed yet — try again in a moment"
            )
        if not st.available:
            raise CapabilityUnavailable(cap, st.reason or "the runtime is not available")
        return adapter

    def status(self, cap: Capability) -> AdapterStatus | None:
        return self._status.get(cap)

    def available(self, cap: Capability) -> bool:
        st = self._status.get(cap)
        return bool(st and st.available)

    def capabilities(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cap in Capability:
            st = self._status.get(cap)
            if st is None:
                out[cap.value] = {
                    "available": False,
                    "runtime": None,
                    "reason": "not configured on this server",
                }
            else:
                out[cap.value] = st.to_dict()
        return out
