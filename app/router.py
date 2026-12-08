"""
BOSS AI MODEL V8 — intelligent router
Build By Ali Raja

Section 5. Decides what kind of request this is and which models should answer.

Two stages, cheap first
-----------------------
Stage 1 is rules: regex, length, and domain-keyword hits from routing.yaml.
Free, instant, deterministic, and fully inspectable in the trace.

Stage 2 only runs when stage 1 is unsure. It asks the SMALLEST installed model
for a single label, with a 3 second timeout and a constrained output. If it is
slow or wrong, we fall back to the stage-1 guess.

The rule that matters most: "hello" must cost one model, not five. Routing
itself must never eat more than a few percent of request latency.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import RouterCfg
from app.model_registry import ModelRegistry
from app.ollama_client import OllamaClient, OllamaError
from app.schemas import Classification, RequestClass

log = logging.getLogger("boss.router")

# Domain keyword groups, used only by the `min_distinct_hits` rule that spots a
# genuinely multi-domain request ("design the schema, write the API and draft
# the launch email").
#
# Two lessons are baked in here, both found by the eval harness:
#
# 1. Matching is on WORD BOUNDARIES, not substrings. "data" inside "database"
#    used to count as a data-domain hit, so an ordinary coding request looked
#    multi-domain.
# 2. "write" and "script" are NOT writing words. "write a function" and "a
#    monitoring script" are coding. Leaving them in the writing group made
#    "write a Python function that reads a CSV" score three domains and get
#    routed to the expensive multi-domain path.
_DOMAIN_GROUPS: dict[str, tuple[str, ...]] = {
    "code": ("code", "function", "api", "endpoint", "database", "schema", "deploy",
             "script", "repo", "test", "library", "framework", "migration", "query"),
    "writing": ("draft", "email", "post", "blog", "copy", "article", "caption",
                "story", "newsletter", "announcing", "announcement", "letter"),
    "business": ("pricing", "price", "revenue", "market", "customer", "customers",
                 "strategy", "budget", "roi", "competitor", "launch", "sales",
                 "invoice", "billing", "policy", "users", "cost", "costs"),
    "data": ("chart", "graph", "csv", "spreadsheet", "metric", "metrics",
             "analytics", "dashboard", "statistics", "forecast"),
    "media": ("video", "image", "photo", "audio", "voice", "thumbnail", "logo",
              "animation", "render"),
    "ops": ("server", "docker", "nginx", "gpu", "vram", "install", "systemd",
            "kubernetes", "monitor", "monitoring", "backup", "linux", "disk",
            "log", "logs", "cron", "rotation"),
}

_DOMAIN_PATTERNS: dict[str, re.Pattern] = {
    name: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for name, words in _DOMAIN_GROUPS.items()
}


@dataclass
class CompiledRule:
    request_class: str
    confidence: float
    patterns: list[re.Pattern] = field(default_factory=list)
    min_chars: int | None = None
    max_chars: int | None = None
    requires_attachment: str | None = None
    min_distinct_hits: int | None = None
    always: bool = False
    index: int = 0

    def label(self) -> str:
        if self.always:
            return f"stage1[{self.index}]:catch-all"
        bits = []
        if self.patterns:
            bits.append("regex")
        if self.min_chars:
            bits.append(f"min_chars={self.min_chars}")
        if self.max_chars:
            bits.append(f"max_chars={self.max_chars}")
        if self.min_distinct_hits:
            bits.append(f"domains>={self.min_distinct_hits}")
        if self.requires_attachment:
            bits.append(f"attachment={self.requires_attachment}")
        return f"stage1[{self.index}]:{self.request_class}:{'+'.join(bits) or 'any'}"


@dataclass
class RoutingDecision:
    """What the orchestrator needs in order to act."""

    request_class: str
    path: str                      # fast | collective | multimodal | agent
    classification: Classification
    roles: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)   # resolved, live, allow-listed
    primary_role: str | None = None
    sequence: str | None = None    # e.g. "review_after"
    debate: bool = False
    capability: str | None = None  # for the multimodal path
    mark_uncertainty: bool = False
    fallbacks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Router:
    def __init__(
        self,
        cfg: RouterCfg,
        routing_cfg: dict[str, Any],
        registry: ModelRegistry,
        client: OllamaClient,
    ) -> None:
        self.cfg = cfg
        self.routing = routing_cfg
        self.registry = registry
        self.client = client
        self.rules = self._compile(routing_cfg.get("stage1") or [])
        self._valid_classes = set(routing_cfg.get("classes") or {})

    # -- stage 1: rules ----------------------------------------------------

    @staticmethod
    def _compile(raw_rules: list[dict[str, Any]]) -> list[CompiledRule]:
        out: list[CompiledRule] = []
        for i, r in enumerate(raw_rules):
            pats: list[re.Pattern] = []
            for p in r.get("any_regex") or []:
                try:
                    pats.append(re.compile(p, re.IGNORECASE | re.MULTILINE))
                except re.error as e:
                    # A bad regex in config must be loud, not silently skipped,
                    # or routing quietly degrades and nobody knows why.
                    raise ValueError(
                        f"routing.yaml stage1[{i}] has an invalid regex {p!r}: {e}"
                    ) from e
            out.append(
                CompiledRule(
                    request_class=str(r["class"]),
                    confidence=float(r.get("confidence", 0.5)),
                    patterns=pats,
                    min_chars=r.get("min_chars"),
                    max_chars=r.get("max_chars"),
                    requires_attachment=r.get("requires_attachment"),
                    min_distinct_hits=r.get("min_distinct_hits"),
                    always=bool(r.get("always")),
                    index=i,
                )
            )
        return out

    @staticmethod
    def _domain_hits(text: str) -> int:
        """How many distinct domains this prompt touches. Word boundaries, not substrings."""
        return sum(1 for pat in _DOMAIN_PATTERNS.values() if pat.search(text))

    def classify_rules(
        self, prompt: str, *, has_image: bool = False
    ) -> Classification:
        t0 = time.monotonic()
        text = prompt.strip()
        low = text.lower()
        n = len(text)
        domain_hits: int | None = None

        for rule in self.rules:
            if rule.always:
                continue
            if rule.max_chars is not None and n > rule.max_chars:
                continue
            if rule.min_chars is not None and n < rule.min_chars:
                continue
            if rule.requires_attachment == "image" and not has_image:
                continue
            if rule.min_distinct_hits is not None:
                if domain_hits is None:
                    domain_hits = self._domain_hits(text)
                if domain_hits < rule.min_distinct_hits:
                    continue
            if rule.patterns and not any(p.search(text) for p in rule.patterns):
                continue
            return Classification(
                request_class=RequestClass(rule.request_class),
                confidence=rule.confidence,
                stage="rules",
                matched_rule=rule.label(),
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

        catch_all = next((r for r in self.rules if r.always), None)
        cls = catch_all.request_class if catch_all else self.cfg.default_class
        return Classification(
            request_class=RequestClass(cls),
            confidence=0.4,  # low on purpose: the catch-all invites stage 2
            stage="default",
            matched_rule=catch_all.label() if catch_all else "default",
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )

    # -- stage 2: the smallest model ---------------------------------------

    async def classify_model(self, prompt: str) -> Classification | None:
        """
        Returns None on any failure — a classifier that is slow or broken must
        never block a request. The stage-1 guess stands.
        """
        model = self.registry.model_for_role("classifier")
        if not model:
            return None

        choices = sorted(c for c in self._valid_classes if c not in
                         ("vision", "image_gen", "video_gen", "audio"))
        snippet = prompt[: self.cfg.stage2_max_prompt_chars]
        system = (
            "You label user requests. Reply with EXACTLY ONE label from this list "
            "and nothing else — no punctuation, no explanation.\n"
            + "\n".join(choices)
        )
        t0 = time.monotonic()
        try:
            res = await self.client.chat(
                model,
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"<request>\n{snippet}\n</request>\n\nLabel:"},
                ],
                max_tokens=12,
                temperature=0.0,
                timeout_s=self.cfg.stage2_timeout_s,
            )
        except (OllamaError, Exception) as e:  # noqa: BLE001 - never fatal
            log.debug("stage-2 classification unavailable: %s", e)
            return None

        raw = (res.content or "").strip().lower()
        # Models sometimes wrap the label or add a sentence. Take the first
        # known label that appears.
        picked = None
        if raw in self._valid_classes:
            picked = raw
        else:
            for c in sorted(choices, key=len, reverse=True):
                if c in raw:
                    picked = c
                    break
        if not picked:
            log.debug("stage-2 returned an unusable label %r", raw[:80])
            return None

        return Classification(
            request_class=RequestClass(picked),
            confidence=0.75,
            stage="model",
            matched_rule=f"stage2:{model}",
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )

    # -- the public entry point -------------------------------------------

    async def route(
        self,
        prompt: str,
        *,
        mode: str = "automatic",
        has_image: bool = False,
        forced_class: str | None = None,
        requested_models: list[str] | None = None,
        requested_roles: list[str] | None = None,
    ) -> RoutingDecision:
        warnings: list[str] = []

        # 1) classify
        if forced_class:
            if forced_class not in self._valid_classes:
                raise ValueError(f"unknown class {forced_class!r}")
            cls = Classification(
                request_class=RequestClass(forced_class),
                confidence=1.0,
                stage="forced",
                matched_rule="caller-specified",
            )
        else:
            cls = self.classify_rules(prompt, has_image=has_image)
            if (
                self.cfg.stage2_enabled
                and cls.confidence < self.cfg.stage1_confidence_threshold
            ):
                better = await self.classify_model(prompt)
                if better is not None:
                    log.debug(
                        "stage 2 refined %s (%.2f) -> %s",
                        cls.request_class.value,
                        cls.confidence,
                        better.request_class.value,
                    )
                    better.elapsed_ms += cls.elapsed_ms
                    cls = better

        spec = dict((self.routing.get("classes") or {}).get(cls.request_class.value) or {})
        path = spec.get("path", "collective")

        decision = RoutingDecision(
            request_class=cls.request_class.value,
            path=path,
            classification=cls,
            primary_role=spec.get("primary_role"),
            sequence=spec.get("sequence"),
            capability=spec.get("capability"),
            mark_uncertainty=bool(spec.get("mark_uncertainty")),
            debate=bool(spec.get("debate")),
            warnings=warnings,
        )

        # 2) mode can override the path
        decision = self._apply_mode(decision, mode, spec)

        if decision.path == "multimodal":
            return decision

        # 3) explicit model list from the caller — allow-listed, never trusted
        if requested_models:
            good, bad = [], []
            for m in requested_models:
                (good if self.registry.exists(m) else bad).append(m)
            if bad:
                warnings.append(
                    "ignored unknown model(s): " + ", ".join(bad[:5])
                    + ". Only installed models can be used; nothing is downloaded."
                )
            if good:
                decision.models = good
                decision.roles = ["explicit"] * len(good)
                decision.path = "fast" if len(good) == 1 else "collective"
                return decision
            warnings.append("none of the requested models are installed; routing normally")

        roles = list(requested_roles or spec.get("roles") or ["general"])

        # 4) resolve roles -> live models
        resolved: list[str] = []
        used_roles: list[str] = []
        for role in roles:
            name, taken = self.registry.resolve_role(role)
            decision.fallbacks.extend(taken)
            if not name:
                warnings.append(f"no model available for role '{role}'")
                continue
            if name in resolved:
                # Two roles resolved to the same model. Running it twice gives
                # two near-identical answers and pays twice for nothing.
                log.debug("role '%s' resolved to %s, already in the set — skipping", role, name)
                continue
            resolved.append(name)
            used_roles.append(role)

        if not resolved:
            warnings.append(
                "no usable model for this request — check `status.sh` and the roles report"
            )
            decision.path = "fast"
            return decision

        decision.models = resolved
        decision.roles = used_roles

        # A collective path that collapsed to one model is a fast path. Saying
        # "collective" there would be a lie in the trace.
        if decision.path == "collective" and len(resolved) == 1:
            decision.path = "fast"
            if len(roles) > 1:
                warnings.append(
                    "collective mode fell back to a single model: the other roles "
                    "resolved to the same model or were unavailable"
                )
        return decision

    def _apply_mode(
        self, d: RoutingDecision, mode: str, spec: dict[str, Any]
    ) -> RoutingDecision:
        if d.path == "multimodal":
            return d  # modes do not apply to image/video/audio

        if mode in ("automatic", "agent"):
            return d

        if mode == "standard":
            d.path = "fast"
            d.roles = ["general"]
            d.debate = False
            return d

        if mode == "collective":
            if d.path == "fast":
                # The user explicitly asked for several opinions. Honour it, but
                # keep creative single — merging drafts flattens voice (D10).
                if d.request_class == "creative":
                    d.warnings.append(
                        "creative requests stay on a single model: synthesising "
                        "several drafts flattens the voice"
                    )
                else:
                    d.path = "collective"
                    d.roles = ["general", "reasoning"]
            return d

        if mode == "deep_reasoning":
            d.path = "collective"
            d.roles = ["reasoning", "general"]
            d.primary_role = "reasoning"
            return d

        if mode == "debate":
            d.path = "collective"
            if len(spec.get("roles") or []) < 2:
                d.roles = ["reasoning", "general", "creative"]
            d.debate = True
            return d

        d.warnings.append(f"unknown mode {mode!r}; routed automatically")
        return d
