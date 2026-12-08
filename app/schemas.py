"""
BOSS AI MODEL V2 — request/response schemas
Build By @Ali

Every value that crosses the API boundary is validated here. Nothing downstream
trusts raw user input.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------


class ChatMode(str, Enum):
    """The modes exposed in BOSS AI (Section 14)."""

    STANDARD = "standard"  # 1 model, streamed — current BOSS AI behaviour
    COLLECTIVE = "collective"  # N specialists + synthesis
    DEEP_REASONING = "deep_reasoning"  # reasoning specialist + verifier
    DEBATE = "debate"  # critique rounds then synthesis
    AUTOMATIC = "automatic"  # router decides
    AGENT = "agent"  # plan + tools + deliverables (Phase 4)


class RequestClass(str, Enum):
    GREETING = "greeting"
    SIMPLE_FACTUAL = "simple_factual"
    GENERAL_CHAT = "general_chat"
    TECHNICAL_EXPLAIN = "technical_explain"
    COMPLEX_REASONING = "complex_reasoning"
    MATH = "math"
    CODING = "coding"
    DEBUGGING = "debugging"
    CODE_REVIEW = "code_review"
    CREATIVE = "creative"
    BUSINESS = "business"
    RESEARCH = "research"
    LONG_FORM_ANALYSIS = "long_form_analysis"
    MULTI_DOMAIN = "multi_domain"
    VISION = "vision"
    IMAGE_GEN = "image_gen"
    VIDEO_GEN = "video_gen"
    AUDIO = "audio"


class Role(str, Enum):
    GENERAL = "general"
    REASONING = "reasoning"
    CODING = "coding"
    CODE_REVIEW = "code_review"
    CREATIVE = "creative"
    LONG_CONTEXT = "long_context"
    VISION = "vision"
    EMBEDDING = "embedding"
    CLASSIFIER = "classifier"
    SYNTHESIZER = "synthesizer"
    JUDGE = "judge"


class SpecialistStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    TIMEOUT = "timeout"
    ERROR = "error"
    OOM = "oom"
    CANCELLED = "cancelled"
    EMPTY = "empty"  # responded, but with nothing useful
    TRUNCATED = "truncated"  # hit the token cap mid-thought


class SynthesisStatus(str, Enum):
    OK = "ok"
    FALLBACK = "fallback"  # synthesizer failed; best specialist returned
    SKIPPED = "skipped"  # only one specialist, or fast path
    FAILED = "failed"


class LeaseType(str, Enum):
    SHARED = "SHARED"  # LLM inference — several can coexist
    EXCLUSIVE = "EXCLUSIVE"  # image/video/training — owns the GPU


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=0, max_length=200_000)

    @field_validator("content")
    @classmethod
    def _strip_nulls(cls, v: str) -> str:
        # NUL bytes break some HTTP clients and log pipelines
        return v.replace("\x00", "")


class CollectiveChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    mode: ChatMode = ChatMode.AUTOMATIC
    stream: bool = True

    # optional explicit control — validated against the live registry later
    models: list[str] | None = Field(default=None, max_length=8)
    roles: list[Role] | None = Field(default=None, max_length=8)

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32_000)

    debate_rounds: int | None = Field(default=None, ge=1, le=3)
    use_memory: bool = True
    use_cache: bool = True
    include_trace: bool = True

    user_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def _check_prompt(self) -> "CollectiveChatRequest":
        if not any(m.role == "user" for m in self.messages):
            raise ValueError("at least one message must have role='user'")
        if not self.messages[-1].content.strip():
            raise ValueError("the last message is empty")
        return self

    @property
    def prompt(self) -> str:
        """The latest user message — what the router classifies."""
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return ""


# ---------------------------------------------------------------------------
# OpenAI-compatible surface
# ---------------------------------------------------------------------------


class OpenAIChatRequest(BaseModel):
    """Accepts what OpenAI clients send, so existing integrations keep working."""

    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32_000)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: list[str] | str | None = None
    user: str | None = None

    model_config = {"extra": "ignore"}  # tolerate fields we do not implement


# ---------------------------------------------------------------------------
# internals surfaced in the trace
# ---------------------------------------------------------------------------


class SpecialistResult(BaseModel):
    model: str
    role: str
    status: SpecialistStatus
    answer: str = ""
    error: str | None = None

    queue_wait_ms: int = 0
    ttft_ms: int | None = None  # time to first token
    total_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    truncated: bool = False

    started_at: float | None = None
    finished_at: float | None = None

    @property
    def usable(self) -> bool:
        return self.status == SpecialistStatus.OK and bool(self.answer.strip())


class Classification(BaseModel):
    request_class: RequestClass
    confidence: float = Field(ge=0.0, le=1.0)
    stage: Literal["rules", "model", "forced", "default"]
    matched_rule: str | None = None
    elapsed_ms: int = 0


class Trace(BaseModel):
    job_id: str
    mode: ChatMode
    path: Literal["fast", "collective", "multimodal", "agent"]
    classification: Classification | None = None
    specialists: list[SpecialistResult] = Field(default_factory=list)
    synthesis: SynthesisStatus = SynthesisStatus.SKIPPED
    synthesis_model: str | None = None
    synthesis_ms: int = 0
    debate_rounds_run: int = 0

    cached: Literal["no", "exact", "semantic"] = "no"
    degraded: bool = False
    degraded_reason: str | None = None

    gpu_wait_ms: int = 0
    total_ms: int = 0

    memory_hits: int = 0
    fallbacks: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    per_model: dict[str, dict[str, int]] = Field(default_factory=dict)


class CollectiveChatResponse(BaseModel):
    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created: int = Field(default_factory=lambda: int(time.time()))
    answer: str
    mode: ChatMode
    models_used: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    trace: Trace | None = None
    degraded: bool = False


# ---------------------------------------------------------------------------
# registry / gpu / jobs — read models for the API and dashboard
# ---------------------------------------------------------------------------


class ModelInfo(BaseModel):
    name: str
    family: str | None = None
    parameter_size: str | None = None
    params_b: float | None = None
    quantization: str | None = None
    context_length: int | None = None
    size_bytes: int = 0
    capabilities: list[str] = Field(default_factory=list)

    roles: list[str] = Field(default_factory=list)
    est_vram_mb: int = 0
    measured_vram_mb: int | None = None
    sequential_only: bool = False
    enabled: bool = True
    loaded: bool = False

    # live quality/latency stats
    requests: int = 0
    errors: int = 0
    p50_ms: int | None = None
    p95_ms: int | None = None

    @property
    def vram_mb(self) -> int:
        """Measured wins over estimated — always."""
        return self.measured_vram_mb or self.est_vram_mb


class LeaseInfo(BaseModel):
    lease_id: str
    lease_type: LeaseType
    model: str | None = None
    owner: str
    vram_mb: int
    acquired_at: float
    held_for_s: float
    expires_in_s: float
    # servers with more than one GPU: the card(s) a video job holds, and
    # whether a chat answer runs on the CPU because every card is busy
    gpus: list[int] = []
    on_cpu: bool = False


class GpuSnapshot(BaseModel):
    available: bool
    name: str | None = None
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    reserve_mb: int = 0
    utilization_pct: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None
    compute_capability: str | None = None
    foreign_processes: list[dict[str, Any]] = Field(default_factory=list)
    leases: list[LeaseInfo] = Field(default_factory=list)
    admitted_vram_mb: int = 0
    queue_depth: int = 0
    concurrency_limit: int = 0
    in_oom_cooldown: bool = False
    error: str | None = None


class JobInfo(BaseModel):
    job_id: str
    kind: str
    status: JobStatus
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    current_step: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float = 0.0
    eta_s: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    version: str
    build_by: str = "@Ali"
    uptime_s: float
    # So a caller can tell WHOSE engine answered. start.sh needs this: without
    # it, a child that failed to bind the port looks successful because a
    # stranger already on that port returned 200.
    pid: int | None = None
    checks: dict[str, Any] = Field(default_factory=dict)
