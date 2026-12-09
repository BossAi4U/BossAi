"""
BOSS AI MODEL V2 — configuration
Build By @ Ali

Loads config/*.yaml, applies BOSS_* environment overrides, and VALIDATES.
An invalid config is a hard startup failure with a clear message — never a
silent fallback to defaults, because a silently wrong GPU reserve or a
silently public bind address is how production incidents happen.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

VERSION = "2.0.0"
BUILD_BY = "@Ali"

# BOSS_HOME is written by install.sh at install time (it may be on a
# persistent volume rather than /opt). Fall back to the package's parent.
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(os.environ.get("BOSS_HOME", APP_DIR.parent)).resolve()
CONFIG_DIR = Path(os.environ.get("BOSS_CONFIG_DIR", BASE_DIR / "config")).resolve()


class ConfigError(RuntimeError):
    """Raised on an invalid or unreadable configuration."""


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8713, ge=1, le=65535)
    workers: int = Field(default=1, ge=1, le=32)
    request_max_bytes: int = Field(default=1_048_576, ge=1024, le=100_000_000)
    cors_origins: list[str] = Field(default_factory=list)

    @field_validator("host")
    @classmethod
    def _warn_public_bind(cls, v: str) -> str:
        if v in ("0.0.0.0", "::", "*"):
            # Not fatal — some deployments genuinely need it — but it must be
            # a deliberate, visible choice, never an accident.
            print(
                "\n*** WARNING: server.host is "
                f"'{v}' — the orchestration API will be reachable from the "
                "network.\n*** Section 16 of the spec says bind to 127.0.0.1 and "
                "use your reverse proxy. Continuing because you asked for it.\n",
                file=sys.stderr,
            )
        return v


class OllamaCfg(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    connect_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(default=180.0, gt=0)
    total_timeout_s: float = Field(default=300.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=0.75, ge=0)
    keep_alive: str = "5m"
    keep_alive_large: str = "30s"
    # Models with a thinking mode (qwen3 family and the like) can spend the whole answer budget
    # thinking and return an EMPTY answer. "off": such a model is asked not to think (only models
    # Ollama itself reports as thinking-capable are sent the field). "model": leave it to the
    # model. Always-thinking reasoning models (deepseek-r1, qwq) are left alone either way.
    think: Literal["off", "model"] = "off"

    @field_validator("base_url")
    @classmethod
    def _normalise(cls, v: str) -> str:
        v = v.rstrip("/")
        if not v.startswith(("http://", "https://")):
            raise ValueError("ollama.base_url must start with http:// or https://")
        return v


class GpuCfg(BaseModel):
    enabled: bool = True
    reserve_mb: int = Field(default=3072, ge=0, le=100_000)
    max_concurrent_inference: int = Field(default=2, ge=1, le=32)
    lease_ttl_s: float = Field(default=600.0, gt=0)
    admission_timeout_s: float = Field(default=120.0, gt=0)
    poll_interval_s: float = Field(default=0.25, gt=0, le=5.0)
    oom_cooldown_s: float = Field(default=60.0, ge=0)
    oom_cooldown_concurrency: int = Field(default=1, ge=1)
    foreign_process_block_mb: int = Field(default=2048, ge=0)
    sequential_only_threshold_mb: int = Field(default=20480, ge=0)


class RouterCfg(BaseModel):
    stage1_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    stage2_enabled: bool = True
    stage2_timeout_s: float = Field(default=3.0, gt=0)
    stage2_max_prompt_chars: int = Field(default=1200, ge=100)
    default_class: str = "general_chat"


class OrchestratorCfg(BaseModel):
    per_model_max_tokens: int = Field(default=1400, ge=64, le=32_000)
    specialist_timeout_s: float = Field(default=150.0, gt=0)
    min_useful_answer_chars: int = Field(default=40, ge=0)
    fail_fast_on_all_errors: bool = False


class SynthesizerCfg(BaseModel):
    max_tokens: int = Field(default=2000, ge=64, le=32_000)
    timeout_s: float = Field(default=180.0, gt=0)
    min_length_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    include_trace_in_response: bool = True
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)


class DebateCfg(BaseModel):
    enabled: bool = False
    rounds: int = Field(default=2, ge=1, le=3)
    max_rounds: int = Field(default=3, ge=1, le=5)
    peer_answer_max_chars: int = Field(default=2000, ge=200)
    per_round_max_tokens: int = Field(default=900, ge=64)
    total_wall_clock_s: float = Field(default=420.0, gt=0)


class CacheCfg(BaseModel):
    enabled: bool = True
    exact_ttl_s: int = Field(default=3600, ge=0)
    semantic_enabled: bool = False
    semantic_threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    semantic_ttl_s: int = Field(default=1800, ge=0)
    semantic_exclude_classes: list[str] = Field(default_factory=list)


class MemoryCfg(BaseModel):
    enabled: bool = False
    backend: str = "sqlite"
    top_k: int = Field(default=4, ge=1, le=50)
    max_context_chars: int = Field(default=2400, ge=100)
    summary_after_turns: int = Field(default=6, ge=1)

    @field_validator("backend")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in ("sqlite", "qdrant", "pgvector"):
            raise ValueError("memory.backend must be sqlite, qdrant or pgvector")
        return v


class QueueCfg(BaseModel):
    backend: str = "auto"
    redis_url: str = "redis://127.0.0.1:6379/0"
    job_ttl_s: int = Field(default=86400, ge=60)
    max_queued: int = Field(default=200, ge=1)
    workers: int = Field(default=2, ge=1, le=32)

    @field_validator("backend")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in ("auto", "redis", "memory"):
            raise ValueError("queue.backend must be auto, redis or memory")
        return v


class SecurityCfg(BaseModel):
    auth_required: bool = True
    rate_limit_per_minute: int = Field(default=60, ge=1)
    rate_limit_burst: int = Field(default=15, ge=1)
    max_prompt_chars: int = Field(default=60_000, ge=100)
    max_messages_per_request: int = Field(default=60, ge=1)
    redact_patterns_in_logs: bool = True


class LoggingCfg(BaseModel):
    # the YAML key stays `json`; the field is renamed because `json` shadows a
    # BaseModel attribute in pydantic v2
    model_config = {"populate_by_name": True}

    level: str = "INFO"
    json_logs: bool = Field(default=True, alias="json")
    file: str = "logs/boss-ai.log"
    max_bytes: int = Field(default=10_485_760, ge=1024)
    backups: int = Field(default=5, ge=0)
    log_prompts: bool = False

    @field_validator("level")
    @classmethod
    def _level(cls, v: str) -> str:
        v = v.upper()
        if v not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"logging.level invalid: {v}")
        return v


class AutopilotCfg(BaseModel):
    enabled: bool = True
    startup_delay_s: float = Field(default=120.0, ge=0)
    tick_interval_s: float = Field(default=30.0, gt=0)

    measure_vram: bool = True
    idle_before_measure_s: float = Field(default=120.0, ge=0)
    measure_interval_s: float = Field(default=300.0, gt=0)

    reprobe_runtimes: bool = True
    reprobe_interval_s: float = Field(default=300.0, gt=0)

    rediscover_models: bool = True
    rediscover_interval_s: float = Field(default=600.0, gt=0)

    first_eval: bool = True
    idle_before_eval_s: float = Field(default=600.0, ge=0)
    first_eval_timeout_s: float = Field(default=3600.0, gt=0)

    dataset_report: bool = True
    dataset_interval_s: float = Field(default=86400.0, gt=0)


class TrainingCfg(BaseModel):
    enabled: bool = True
    dedupe_threshold: float = Field(default=0.8, ge=0.1, le=1.0)


class AgentCfg(BaseModel):
    enabled: bool = True
    sandbox_image: str = "python:3.12-slim"
    pull_sandbox_image: bool = False
    sandbox_cpus: float = Field(default=2.0, gt=0, le=64)
    sandbox_memory_mb: int = Field(default=2048, ge=256, le=131072)
    step_timeout_s: float = Field(default=120.0, gt=0)
    max_steps: int = Field(default=25, ge=1, le=200)
    max_wall_clock_s: float = Field(default=900.0, gt=0)
    max_exclusive_gpu_steps: int = Field(default=4, ge=0, le=50)
    workspace_ttl_s: float = Field(default=604800.0, gt=0)


class MultimodalCfg(BaseModel):
    enabled: bool = True
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_poll_interval_s: float = Field(default=2.0, gt=0)
    workflows_dir: str = "config/workflows"
    output_dir: str = "data/media"
    whisper_model_size: str = "base"
    whisper_compute_type: str = "auto"
    tts_voice_path: str | None = None
    video_timeout_s: float = Field(default=2400.0, gt=0)
    image_timeout_s: float = Field(default=600.0, gt=0)

    @field_validator("comfyui_url")
    @classmethod
    def _scheme(cls, v: str) -> str:
        v = v.rstrip("/")
        if not v.startswith(("http://", "https://")):
            raise ValueError("multimodal.comfyui_url must start with http:// or https://")
        return v

    @field_validator("whisper_model_size")
    @classmethod
    def _size(cls, v: str) -> str:
        ok = {"tiny", "base", "small", "medium", "large-v2", "large-v3", "distil-large-v3"}
        if v not in ok:
            raise ValueError(f"multimodal.whisper_model_size must be one of {sorted(ok)}")
        return v


class MonitoringCfg(BaseModel):
    metrics_enabled: bool = True
    sample_interval_s: float = Field(default=2.0, gt=0)
    history_points: int = Field(default=150, ge=10, le=10_000)


class Settings(BaseModel):
    server: ServerCfg = Field(default_factory=ServerCfg)
    ollama: OllamaCfg = Field(default_factory=OllamaCfg)
    gpu: GpuCfg = Field(default_factory=GpuCfg)
    router: RouterCfg = Field(default_factory=RouterCfg)
    orchestrator: OrchestratorCfg = Field(default_factory=OrchestratorCfg)
    synthesizer: SynthesizerCfg = Field(default_factory=SynthesizerCfg)
    debate: DebateCfg = Field(default_factory=DebateCfg)
    cache: CacheCfg = Field(default_factory=CacheCfg)
    memory: MemoryCfg = Field(default_factory=MemoryCfg)
    queue: QueueCfg = Field(default_factory=QueueCfg)
    security: SecurityCfg = Field(default_factory=SecurityCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    autopilot: AutopilotCfg = Field(default_factory=AutopilotCfg)
    training: TrainingCfg = Field(default_factory=TrainingCfg)
    agent: AgentCfg = Field(default_factory=AgentCfg)
    multimodal: MultimodalCfg = Field(default_factory=MultimodalCfg)
    monitoring: MonitoringCfg = Field(default_factory=MonitoringCfg)

    # ---- derived / env-only, not in settings.yaml ----
    base_dir: Path = Field(default=BASE_DIR)
    api_keys: list[str] = Field(default_factory=list)
    version: str = VERSION
    build_by: str = BUILD_BY

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def logs_dir(self) -> Path:
        return self.base_dir / "logs"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _read_yaml(path: Path, *, required: bool) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise ConfigError(
                f"config file missing: {path}\n"
                "Run install.sh, or copy the file from the repo's config/ dir."
            )
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name} is not valid YAML:\n{e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must contain a YAML mapping at the top level")
    return data


# env override map: BOSS_<SECTION>_<KEY>
def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """BOSS_GPU_RESERVE_MB=4096 overrides gpu.reserve_mb. Types are coerced by pydantic."""
    sections = {
        "SERVER": "server",
        "OLLAMA": "ollama",
        "GPU": "gpu",
        "ROUTER": "router",
        "ORCHESTRATOR": "orchestrator",
        "SYNTHESIZER": "synthesizer",
        "DEBATE": "debate",
        "CACHE": "cache",
        "MEMORY": "memory",
        "QUEUE": "queue",
        "SECURITY": "security",
        "LOGGING": "logging",
        "AUTOPILOT": "autopilot",
        "TRAINING": "training",
        "AGENT": "agent",
        "MULTIMODAL": "multimodal",
        "MONITORING": "monitoring",
    }
    for env_key, env_val in os.environ.items():
        if not env_key.startswith("BOSS_"):
            continue
        body = env_key[len("BOSS_") :]
        for prefix, section in sections.items():
            if body.startswith(prefix + "_"):
                field = body[len(prefix) + 1 :].lower()
                raw.setdefault(section, {})
                if not isinstance(raw[section], dict):
                    raise ConfigError(f"settings.yaml: '{section}' must be a mapping")
                # lists come in comma-separated
                if "," in env_val and field in (
                    "cors_origins",
                    "semantic_exclude_classes",
                ):
                    raw[section][field] = [
                        s.strip() for s in env_val.split(",") if s.strip()
                    ]
                else:
                    raw[section][field] = env_val
                break
    return raw


def load_settings(config_dir: Path | None = None) -> Settings:
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    raw = _read_yaml(cdir / "settings.yaml", required=False)
    raw = _apply_env_overrides(raw)

    try:
        settings = Settings(**raw)
    except Exception as e:  # pydantic ValidationError and friends
        raise ConfigError(
            "settings.yaml failed validation — refusing to start with a "
            f"half-understood configuration:\n\n{e}"
        ) from e

    # API keys never live in yaml
    keys_env = os.environ.get("BOSS_API_KEYS", "").strip()
    settings.api_keys = [k.strip() for k in keys_env.split(",") if k.strip()]
    if settings.security.auth_required and not settings.api_keys:
        print(
            "\n*** WARNING: security.auth_required is true but BOSS_API_KEYS is "
            "empty.\n*** Every authenticated endpoint will reject requests. Set "
            "BOSS_API_KEYS in .env (see .env.example).\n",
            file=sys.stderr,
        )

    if "BOSS_HOME" in os.environ:
        settings.base_dir = Path(os.environ["BOSS_HOME"]).resolve()

    # sanity relationships the individual validators cannot see
    if settings.ollama.read_timeout_s > settings.ollama.total_timeout_s:
        raise ConfigError(
            "ollama.read_timeout_s must not exceed ollama.total_timeout_s "
            f"({settings.ollama.read_timeout_s} > {settings.ollama.total_timeout_s})"
        )
    if settings.orchestrator.specialist_timeout_s > settings.ollama.total_timeout_s:
        raise ConfigError(
            "orchestrator.specialist_timeout_s exceeds ollama.total_timeout_s — "
            "the HTTP client would give up before the orchestrator does"
        )
    if settings.debate.rounds > settings.debate.max_rounds:
        raise ConfigError("debate.rounds exceeds debate.max_rounds")
    if settings.autopilot.enabled and settings.autopilot.tick_interval_s > settings.autopilot.idle_before_measure_s:
        raise ConfigError(
            "autopilot.tick_interval_s is longer than autopilot.idle_before_measure_s, "
            "so the idle window could never be observed before a chore runs"
        )
    if settings.agent.step_timeout_s > settings.agent.max_wall_clock_s:
        raise ConfigError(
            "agent.step_timeout_s exceeds agent.max_wall_clock_s — a single step "
            "could never finish inside the run's own budget"
        )
    if settings.server.workers > 1 and settings.queue.backend == "memory":
        raise ConfigError(
            "server.workers > 1 requires a shared queue and GPU-arbiter lock. "
            "Set queue.backend to 'redis' (or 'auto' with Redis running), or run a "
            "single worker. Multiple workers with an in-process arbiter would each "
            "admit requests independently and overcommit the GPU."
        )
    return settings


def load_routing(config_dir: Path | None = None) -> dict[str, Any]:
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    data = _read_yaml(cdir / "routing.yaml", required=True)
    if "classes" not in data or not isinstance(data["classes"], dict):
        raise ConfigError("routing.yaml must define a 'classes' mapping")
    if "stage1" not in data or not isinstance(data["stage1"], list):
        raise ConfigError("routing.yaml must define a 'stage1' list of rules")

    valid_paths = {"fast", "collective", "multimodal", "agent"}
    for name, spec in data["classes"].items():
        if not isinstance(spec, dict):
            raise ConfigError(f"routing.yaml: class '{name}' must be a mapping")
        path = spec.get("path")
        if path not in valid_paths:
            raise ConfigError(
                f"routing.yaml: class '{name}' has path '{path}'; "
                f"must be one of {sorted(valid_paths)}"
            )
        if path in ("fast", "collective"):
            roles = spec.get("roles")
            if not isinstance(roles, list) or not roles:
                raise ConfigError(
                    f"routing.yaml: class '{name}' (path={path}) needs a non-empty 'roles' list"
                )
            if path == "fast" and len(roles) != 1:
                raise ConfigError(
                    f"routing.yaml: class '{name}' uses the fast path, which streams from a "
                    f"single model, but lists {len(roles)} roles"
                )
        if path == "multimodal" and not spec.get("capability"):
            raise ConfigError(
                f"routing.yaml: class '{name}' (path=multimodal) needs a 'capability'"
            )

    # every stage1 rule must name a class that exists
    for i, rule in enumerate(data["stage1"]):
        if not isinstance(rule, dict) or "class" not in rule:
            raise ConfigError(f"routing.yaml: stage1[{i}] must be a mapping with 'class'")
        if rule["class"] not in data["classes"]:
            raise ConfigError(
                f"routing.yaml: stage1[{i}] points at unknown class '{rule['class']}'"
            )
    if not any(r.get("always") for r in data["stage1"]):
        raise ConfigError(
            "routing.yaml: stage1 has no catch-all rule (one with 'always: true'). "
            "Without it, an unmatched prompt has no class."
        )
    return data


def load_models_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    data = _read_yaml(cdir / "models.yaml", required=True)
    data.setdefault("roles", {})
    data.setdefault("auto_assign", {})
    data.setdefault("fallback_chains", {})
    data.setdefault("overrides", {})
    est = data.setdefault("vram_estimation", {})
    est.setdefault("weights_overhead", 1.05)
    est.setdefault("runtime_overhead_mb", 600)
    est.setdefault("kv_mb_per_1k_tokens_per_b", 0.14)
    est.setdefault("assumed_context_tokens", 8192)
    est.setdefault("max_context_for_estimate", 32768)

    if not isinstance(data["roles"], dict):
        raise ConfigError("models.yaml: 'roles' must be a mapping")
    if not isinstance(data["overrides"], dict):
        raise ConfigError("models.yaml: 'overrides' must be a mapping")
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_routing() -> dict[str, Any]:
    return load_routing()


@lru_cache(maxsize=1)
def get_models_cfg() -> dict[str, Any]:
    return load_models_cfg()


def reload_all() -> None:
    """Drop the caches so the next access re-reads from disk (used by /v1/config/reload)."""
    get_settings.cache_clear()
    get_routing.cache_clear()
    get_models_cfg.cache_clear()
