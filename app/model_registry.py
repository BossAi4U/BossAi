"""
BOSS AI MODEL V2 — model registry
Build By @Ali

Section 4. Discovers what is ACTUALLY installed, works out what each model is
good for, estimates its VRAM footprint, and replaces that estimate with a
measurement the first time the model is loaded alone.

Rules this module enforces
--------------------------
* Never assume a model exists. The registry is built from /api/tags only.
* Never auto-download. An unfilled role is reported as unavailable, with the
  `ollama pull` command the user may choose to run.
* Measured VRAM always beats estimated VRAM, and is persisted so the knowledge
  survives a restart.
* Role assignment is a suggestion the user can override in config/models.yaml.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import statistics
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.ollama_client import OllamaClient, OllamaError
from app.resource_manager import GpuArbiter
from app.schemas import LeaseType, ModelInfo

log = logging.getLogger("boss.registry")

ROLE_ORDER = (
    "general",
    "reasoning",
    "coding",
    "code_review",
    "creative",
    "long_context",
    "vision",
    "embedding",
    "classifier",
    "synthesizer",
    "judge",
)


def parse_params_b(parameter_size: str | None, *, size_bytes: int = 0) -> float | None:
    """
    '14.8B' -> 14.8 | '7b' -> 7.0 | '8x7B' -> 56.0 (MoE total)

    Falls back to inferring from the file size when Ollama does not report a
    parameter count: a Q4 quant is roughly 0.55 GB per billion parameters.
    """
    if parameter_size:
        s = str(parameter_size).strip().lower().replace(" ", "")
        m = re.fullmatch(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)b", s)  # MoE, e.g. 8x7b
        if m:
            return round(float(m.group(1)) * float(m.group(2)), 2)
        m = re.fullmatch(r"(\d+(?:\.\d+)?)b", s)
        if m:
            return float(m.group(1))
        m = re.fullmatch(r"(\d+(?:\.\d+)?)m", s)
        if m:
            return round(float(m.group(1)) / 1000.0, 3)
    if size_bytes > 0:
        gb = size_bytes / (1024**3)
        return round(gb / 0.55, 1)
    return None


def _extract_context_length(show: dict[str, Any]) -> int | None:
    """/api/show puts it under model_info with an architecture-specific key."""
    mi = show.get("model_info") or {}
    for k, v in mi.items():
        if "context_length" in str(k) and isinstance(v, (int, float)):
            return int(v)
    # some builds expose it in the parameters blob
    params = show.get("parameters") or ""
    m = re.search(r"num_ctx\s+(\d+)", str(params))
    if m:
        return int(m.group(1))
    return None


class ModelStats:
    """Rolling latency/error stats per model, for the dashboard and routing."""

    def __init__(self, window: int = 50) -> None:
        self.latencies: deque[int] = deque(maxlen=window)
        self.requests = 0
        self.errors = 0
        self.ooms = 0

    def record(self, *, ms: int, ok: bool, oom: bool = False) -> None:
        self.requests += 1
        if ok:
            self.latencies.append(ms)
        else:
            self.errors += 1
        if oom:
            self.ooms += 1

    def p(self, q: float) -> int | None:
        if not self.latencies:
            return None
        data = sorted(self.latencies)
        if len(data) == 1:
            return data[0]
        idx = min(len(data) - 1, max(0, int(round(q * (len(data) - 1)))))
        return data[idx]

    @property
    def error_rate(self) -> float:
        return round(self.errors / self.requests, 3) if self.requests else 0.0


class ModelRegistry:
    def __init__(
        self,
        client: OllamaClient,
        models_cfg: dict[str, Any],
        *,
        data_dir: Path,
        arbiter: GpuArbiter | None = None,
        sequential_only_threshold_mb: int = 20480,
    ) -> None:
        self.client = client
        self.cfg = models_cfg
        self.arbiter = arbiter
        self.data_dir = Path(data_dir)
        self.seq_threshold_mb = sequential_only_threshold_mb

        self.models: dict[str, ModelInfo] = {}
        self.roles: dict[str, str | None] = {r: None for r in ROLE_ORDER}
        self.stats: dict[str, ModelStats] = {}
        self.discovery_error: str | None = None
        self.last_discovery: float | None = None
        self.pull_suggestions: dict[str, list[str]] = {}

        self._measurements_path = self.data_dir / "vram_measurements.json"
        self._measured: dict[str, int] = {}
        self._load_measurements()

    # -- persistence of measured VRAM --------------------------------------

    def _load_measurements(self) -> None:
        try:
            if self._measurements_path.exists():
                raw = json.loads(self._measurements_path.read_text("utf-8"))
                self._measured = {
                    str(k): int(v) for k, v in raw.items() if isinstance(v, (int, float))
                }
                log.info("loaded %d cached VRAM measurement(s)", len(self._measured))
        except Exception as e:
            log.warning("could not read %s: %s", self._measurements_path, e)
            self._measured = {}

    def _save_measurements(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._measurements_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._measured, indent=2), "utf-8")
            tmp.replace(self._measurements_path)
        except Exception as e:
            log.warning("could not write %s: %s", self._measurements_path, e)

    # -- VRAM estimation ---------------------------------------------------

    def estimate_vram_mb(self, info: ModelInfo) -> int:
        est = self.cfg.get("vram_estimation", {})
        overhead = float(est.get("weights_overhead", 1.05))
        runtime_mb = int(est.get("runtime_overhead_mb", 600))
        kv_per_1k_per_b = float(est.get("kv_mb_per_1k_tokens_per_b", 12.0))
        assumed_ctx = int(est.get("assumed_context_tokens", 8192))
        max_ctx = int(est.get("max_context_for_estimate", 32768))

        weights_mb = (info.size_bytes / (1024**2)) * overhead if info.size_bytes else 0.0

        ctx = min(info.context_length or assumed_ctx, assumed_ctx, max_ctx)
        params_b = info.params_b or 0.0
        kv_mb = kv_per_1k_per_b * params_b * (ctx / 1000.0)

        total = weights_mb + kv_mb + runtime_mb
        # Embedding models never carry a meaningful KV cache
        if "embedding" in info.capabilities or "embed" in info.name.lower():
            total = weights_mb + 200
        return int(round(total))

    # -- discovery ---------------------------------------------------------

    async def discover(self) -> None:
        """Rebuild the registry from the live Ollama API. Safe to call repeatedly."""
        t0 = time.monotonic()
        try:
            raw_models = await self.client.list_models()
        except OllamaError as e:
            self.discovery_error = str(e)
            log.error("model discovery failed: %s", e)
            return

        self.discovery_error = None
        overrides = self.cfg.get("overrides") or {}
        found: dict[str, ModelInfo] = {}

        for m in raw_models:
            name = m.get("name") or m.get("model")
            if not name:
                continue
            details = m.get("details") or {}
            info = ModelInfo(
                name=name,
                family=details.get("family"),
                parameter_size=details.get("parameter_size"),
                quantization=details.get("quantization_level"),
                size_bytes=int(m.get("size") or 0),
            )
            # /api/show gives context length and capabilities; it is one call per
            # model, so failures are tolerated rather than fatal.
            try:
                show = await self.client.show_model(name)
                info.context_length = _extract_context_length(show)
                caps = show.get("capabilities")
                if isinstance(caps, list):
                    info.capabilities = [str(c) for c in caps]
                sd = show.get("details") or {}
                info.family = info.family or sd.get("family")
                info.parameter_size = info.parameter_size or sd.get("parameter_size")
                info.quantization = info.quantization or sd.get("quantization_level")
            except OllamaError as e:
                log.warning("/api/show failed for %s: %s", name, e)

            info.params_b = parse_params_b(info.parameter_size, size_bytes=info.size_bytes)
            info.est_vram_mb = self.estimate_vram_mb(info)
            info.measured_vram_mb = self._measured.get(name)
            info.sequential_only = info.vram_mb >= self.seq_threshold_mb

            ov = overrides.get(name) or {}
            if isinstance(ov, dict):
                if "est_vram_mb" in ov:
                    info.est_vram_mb = int(ov["est_vram_mb"])
                if "sequential_only" in ov:
                    info.sequential_only = bool(ov["sequential_only"])
                if "enabled" in ov:
                    info.enabled = bool(ov["enabled"])

            found[name] = info
            self.stats.setdefault(name, ModelStats())

        self.models = found
        await self._refresh_loaded()
        self._assign_roles()
        self.last_discovery = time.time()
        log.info(
            "discovered %d model(s) in %.2fs; roles filled: %s",
            len(found),
            time.monotonic() - t0,
            ", ".join(f"{r}={self.roles[r]}" for r in ROLE_ORDER if self.roles[r]) or "none",
        )
        unfilled = [r for r in ROLE_ORDER if not self.roles[r]]
        if unfilled:
            log.warning("roles with no candidate: %s", ", ".join(unfilled))

    async def _refresh_loaded(self) -> None:
        try:
            loaded = await self.client.loaded_models()
        except Exception:
            return
        names = {(m.get("name") or m.get("model")) for m in loaded}
        for info in self.models.values():
            info.loaded = info.name in names

    # -- role assignment ---------------------------------------------------

    def _candidates_for(self, role: str) -> list[ModelInfo]:
        spec = (self.cfg.get("auto_assign") or {}).get(role) or {}
        patterns = [str(p).lower() for p in (spec.get("patterns") or [])]
        excludes = [str(p).lower() for p in (spec.get("exclude_patterns") or [])]
        requires_cap = spec.get("requires_capability")
        max_params = spec.get("max_params_b")

        out: list[ModelInfo] = []
        for info in self.models.values():
            if not info.enabled:
                continue
            low = info.name.lower()
            fam = (info.family or "").lower()

            # An embedding-only model can never fill a text or vision role, no
            # matter what its name looks like. Capability beats name patterns.
            if role != "embedding" and self._is_embedding_only(info):
                continue

            if any(x in low or x in fam for x in excludes):
                continue

            if max_params and info.params_b and info.params_b > float(max_params):
                continue

            # A model that DECLARES the required capability qualifies outright.
            # This is the strong signal: Ollama reports `vision` / `embedding`
            # in /api/show, and model naming is wildly inconsistent
            # ("qwen2.5vl", "llava", "minicpm-v", "gemma3").
            declares_cap = bool(requires_cap) and requires_cap in info.capabilities
            if declares_cap:
                out.append(info)
                continue

            # Otherwise fall back to name/family matching.
            if patterns and patterns != ["*"]:
                if not any(p in low or p in fam for p in patterns):
                    continue

            if requires_cap:
                # Capability is required but not declared. Older Ollama builds
                # report no capabilities at all; in that case a name match is
                # the best evidence available. If the model DID report
                # capabilities and this one is absent, believe it.
                if info.capabilities:
                    continue

            out.append(info)
        return out

    @staticmethod
    def _is_embedding_only(info: ModelInfo) -> bool:
        caps = set(info.capabilities)
        if caps:
            return "embedding" in caps and not (caps - {"embedding"})
        # no declared capabilities: fall back to the name
        return "embed" in info.name.lower()

    def _rank(self, role: str, candidates: list[ModelInfo]) -> list[ModelInfo]:
        spec = (self.cfg.get("auto_assign") or {}).get(role) or {}
        by_size = spec.get("priority_by_size")
        by_ctx = spec.get("priority_by_context")
        pref_range = spec.get("prefer_params_b_range")

        def key(info: ModelInfo):
            in_range = 0
            if pref_range and info.params_b:
                lo, hi = float(pref_range[0]), float(pref_range[1])
                in_range = 0 if lo <= info.params_b <= hi else 1
            size = info.params_b or (info.size_bytes / (1024**3))
            ctx = info.context_length or 0
            if by_ctx == "desc":
                return (in_range, -ctx, -size)
            if by_size == "asc":
                return (in_range, size, -ctx)
            return (in_range, -size, -ctx)  # default: bigger first

        return sorted(candidates, key=key)

    def _assign_roles(self) -> None:
        manual = self.cfg.get("roles") or {}
        auto = self.cfg.get("auto_assign") or {}
        assigned: dict[str, str | None] = {}

        for role in ROLE_ORDER:
            # 1) manual override wins, but only if the model actually exists
            want = manual.get(role)
            if want:
                if want in self.models:
                    assigned[role] = want
                    continue
                log.error(
                    "config/models.yaml pins role '%s' to '%s', which is NOT installed. "
                    "Falling back to auto-assignment. Install it with: ollama pull %s",
                    role,
                    want,
                    want,
                )

            cands = self._candidates_for(role)
            if not cands:
                assigned[role] = None
                continue
            ranked = self._rank(role, cands)

            # 2) independence constraint (code_review must differ from coding)
            diff_from = (auto.get(role) or {}).get("prefer_different_family_from")
            if diff_from and assigned.get(diff_from):
                other = self.models.get(assigned[diff_from])
                if other is not None:
                    def same(a: ModelInfo, b: ModelInfo) -> bool:
                        return a.name == b.name or (
                            bool(a.family) and a.family == b.family
                        )

                    alt = [c for c in ranked if not same(c, other)]
                    if alt:
                        ranked = alt
                    else:
                        log.warning(
                            "role '%s' should use a different family from '%s' (%s), but no "
                            "other candidate is installed. Using %s — note that a model "
                            "reviewing its own family's output catches less.",
                            role,
                            diff_from,
                            other.name,
                            ranked[0].name,
                        )
            assigned[role] = ranked[0].name

        self.roles = assigned
        for info in self.models.values():
            info.roles = [r for r, n in assigned.items() if n == info.name]

        self.pull_suggestions = {
            role: self._suggestions_for(role)
            for role in ROLE_ORDER
            if not assigned.get(role)
        }

    def _suggestions_for(self, role: str) -> list[str]:
        """Commands the USER may choose to run. We never run them."""
        table = {
            "general": ["qwen3:8b", "llama3.1:8b"],
            "reasoning": ["deepseek-r1:8b", "deepseek-r1:14b"],
            "coding": ["qwen2.5-coder:7b", "qwen2.5-coder:14b"],
            "code_review": ["deepseek-coder-v2:16b", "codestral:22b"],
            "creative": ["dolphin3:8b", "wizardlm2:7b"],
            "long_context": ["qwen3:14b"],
            "vision": ["qwen2.5vl:7b", "llava:13b"],
            "embedding": ["nomic-embed-text", "bge-m3"],
            "classifier": ["qwen3:1.7b", "llama3.2:3b"],
            "synthesizer": ["qwen3:14b", "mistral-small:24b"],
            "judge": ["qwen3:14b"],
        }
        return [f"ollama pull {m}" for m in table.get(role, [])]

    # -- lookup ------------------------------------------------------------

    def get(self, name: str) -> ModelInfo | None:
        return self.models.get(name)

    def exists(self, name: str) -> bool:
        """Allow-list check. Model names from users go through here, always."""
        return name in self.models and self.models[name].enabled

    def model_for_role(self, role: str) -> str | None:
        return self.roles.get(role)

    def resolve_role(self, role: str) -> tuple[str | None, list[str]]:
        """
        Resolve a role to a live model via its fallback chain.
        Returns (model_name, fallbacks_taken).
        """
        chains = self.cfg.get("fallback_chains") or {}
        chain = chains.get(role) or [role]
        taken: list[str] = []
        for i, r in enumerate(chain):
            name = self.roles.get(r)
            if name and self.exists(name):
                if i > 0:
                    taken.append(f"{role}->{r}:{name}")
                return name, taken
        # last resort: any enabled general-purpose model
        for info in self.models.values():
            if info.enabled and "embed" not in info.name.lower():
                taken.append(f"{role}->any:{info.name}")
                return info.name, taken
        return None, taken

    def roles_report(self) -> dict[str, Any]:
        return {
            "assigned": dict(self.roles),
            "unfilled": [r for r in ROLE_ORDER if not self.roles.get(r)],
            "pull_suggestions": self.pull_suggestions,
            "note": (
                "Nothing is downloaded automatically. Run a suggested command "
                "yourself if you want that model."
            ),
        }

    def list_info(self) -> list[ModelInfo]:
        out = []
        for info in self.models.values():
            st = self.stats.get(info.name)
            if st:
                info.requests = st.requests
                info.errors = st.errors
                info.p50_ms = st.p(0.50)
                info.p95_ms = st.p(0.95)
            out.append(info)
        return sorted(out, key=lambda i: (-(i.params_b or 0), i.name))

    def record_result(self, model: str, *, ms: int, ok: bool, oom: bool = False) -> None:
        self.stats.setdefault(model, ModelStats()).record(ms=ms, ok=ok, oom=oom)

    def keep_alive_for(self, model: str, default: str, large: str) -> str:
        info = self.models.get(model)
        ov = (self.cfg.get("overrides") or {}).get(model) or {}
        if isinstance(ov, dict) and ov.get("keep_alive"):
            return str(ov["keep_alive"])
        if info and info.sequential_only:
            # Big models are evicted sooner so they do not squat on the card.
            return large
        return default

    # -- measurement -------------------------------------------------------

    async def measure_model(self, name: str, *, timeout_s: float = 240.0) -> int | None:
        """
        Measure a model's REAL VRAM footprint by loading it alone.

        Takes an EXCLUSIVE lease so nothing else is on the card, reads VRAM,
        loads the model with a trivial prompt, reads again, and stores the
        delta. Returns None (and says why) if it cannot be measured honestly.
        """
        info = self.models.get(name)
        if info is None:
            log.error("cannot measure unknown model %s", name)
            return None
        if self.arbiter is None:
            log.warning("cannot measure %s: no arbiter available", name)
            return None
        if not self.arbiter.probe.available:
            log.warning(
                "cannot measure %s: GPU is not readable, so any number would be invented",
                name,
            )
            return None

        # More than one GPU: Ollama may load the model onto any card, so every
        # card is held and the used VRAM of all of them is compared.
        multi = bool(getattr(self.arbiter, "multi", False))
        try:
            async with self.arbiter.lease(
                vram_mb=info.est_vram_mb,
                lease_type=LeaseType.EXCLUSIVE,
                owner="registry.measure",
                model=name,
                timeout_s=timeout_s,
                **({"whole": True} if multi else {}),
            ):
                # make sure nothing is resident before we start
                for other in await self.client.loaded_models():
                    other_name = other.get("name") or other.get("model")
                    if other_name and other_name != name:
                        await self.client.unload(other_name)
                await asyncio.sleep(1.5)

                if multi:
                    used_before = self.arbiter.used_mb()
                    if used_before is None:
                        return None
                    await self.client.chat(
                        name, [{"role": "user", "content": "ok"}],
                        max_tokens=1, keep_alive="2m", timeout_s=timeout_s,
                    )
                    await asyncio.sleep(1.5)
                    used_after = self.arbiter.used_mb()
                    if used_after is None:
                        return None
                    before = SimpleNamespace(vram_used_mb=used_before)
                    after = SimpleNamespace(vram_used_mb=used_after)
                    return self._record_measurement(name, info, before, after)

                self.arbiter.invalidate_reading()
                before = self.arbiter.probe.read(with_processes=False)
                if not before.available:
                    return None

                await self.client.chat(
                    name,
                    [{"role": "user", "content": "ok"}],
                    max_tokens=1,
                    keep_alive="2m",
                    timeout_s=timeout_s,
                )
                await asyncio.sleep(1.5)

                self.arbiter.invalidate_reading()
                after = self.arbiter.probe.read(with_processes=False)
                if not after.available:
                    return None

                return self._record_measurement(name, info, before, after)
        except Exception as e:
            log.error("measurement of %s failed: %s: %s", name, type(e).__name__, e)
            return None

    def _record_measurement(self, name: str, info, before, after) -> int | None:
        """Store the VRAM the model added (after - before), or None if that is not believable."""
        delta = after.vram_used_mb - before.vram_used_mb
        if delta <= 0:
            log.warning(
                "measurement for %s gave a non-positive delta (%d MB). The model "
                "was probably already resident. Keeping the estimate of %d MB.",
                name,
                delta,
                info.est_vram_mb,
            )
            return None

        self._measured[name] = delta
        info.measured_vram_mb = delta
        info.sequential_only = info.vram_mb >= self.seq_threshold_mb
        self._save_measurements()
        log.info(
            "MEASURED %s: %d MB (estimate was %d MB, off by %+d%%)",
            name,
            delta,
            info.est_vram_mb,
            int(100 * (info.est_vram_mb - delta) / max(1, delta)),
        )
        return delta

    async def measure_all(self, *, only_unmeasured: bool = True) -> dict[str, int | None]:
        """
        Measure every model, one at a time. Slow and GPU-exclusive by design —
        run it from a maintenance task, not on the request path.
        """
        results: dict[str, int | None] = {}
        for name, info in list(self.models.items()):
            if only_unmeasured and info.measured_vram_mb is not None:
                results[name] = info.measured_vram_mb
                continue
            if "embed" in name.lower():
                continue
            results[name] = await self.measure_model(name)
        return results
