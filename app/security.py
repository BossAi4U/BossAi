"""
BOSS AI MODEL V8 — security
Build By Ali Raja

Section 16. Auth, rate limiting, input validation, log redaction.

What this module refuses to do
------------------------------
* It never interpolates user input into a model name. Model identifiers are
  checked against the live registry as an ALLOW-LIST.
* It never executes anything. There is no shell path reachable from a request.
* It never logs a secret, and never returns one in an error.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field

from app.config import SecurityCfg

log = logging.getLogger("boss.security")

# Patterns redacted from logs. Deliberately broad: a false positive costs a
# masked log line, a false negative leaks a key.
_REDACT = [
    (re.compile(r"(sk-[A-Za-z0-9_\-]{12,})"), "sk-***"),
    (re.compile(r"(gh[pousr]_[A-Za-z0-9]{16,})"), "gh*_***"),
    (re.compile(r"\b(AKIA[0-9A-Z]{12,})\b"), "AKIA***"),
    (re.compile(r"(eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{6,})"), "jwt.***"),
    (re.compile(r"\b((?:AIza|ya29\.)[A-Za-z0-9_\-]{10,})\b"), "google-***"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|apikey|secret|password|passwd|token|bearer|authorization)"
            r"\s*[:=]\s*['\"]?([^\s'\",;}]{6,})"
        ),
        r"\1=***",
    ),
    (re.compile(r"(?i)\b(Bearer)\s+([A-Za-z0-9._\-]{10,})"), r"\1 ***"),
]


def redact(text: str) -> str:
    """Mask anything that looks like a credential."""
    if not text:
        return text
    out = text
    for pattern, repl in _REDACT:
        out = pattern.sub(repl, out)
    return out


class RedactingFilter(logging.Filter):
    """Attached to every handler so nothing secret reaches disk."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = redact(record.msg)
            if record.args:
                if isinstance(record.args, dict):
                    record.args = {
                        k: redact(v) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
                else:
                    record.args = tuple(
                        redact(a) if isinstance(a, str) else a for a in record.args
                    )
        except Exception:  # a logging filter must never raise
            pass
        return True


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ApiKeyStore:
    """
    Keys are hashed at rest and compared in constant time. The raw values exist
    only in the environment, and are never logged or echoed.
    """

    def __init__(self, raw_keys: list[str]) -> None:
        self._hashes = {hash_key(k) for k in raw_keys if k}
        self._labels = {hash_key(k): f"...{k[-4:]}" if len(k) >= 4 else "key" for k in raw_keys if k}

    @property
    def configured(self) -> bool:
        return bool(self._hashes)

    def verify(self, presented: str | None) -> str | None:
        """Returns a short label for logging, or None if the key is not valid."""
        if not presented:
            return None
        h = hash_key(presented)
        for known in self._hashes:
            if hmac.compare_digest(h, known):
                return self._labels.get(known, "key")
        return None


# ---------------------------------------------------------------------------
# rate limiting
# ---------------------------------------------------------------------------


@dataclass
class _Bucket:
    hits: deque[float] = field(default_factory=deque)


class RateLimiter:
    """
    Sliding window per identity, plus a short burst window.

    In-process: with several workers each gets its own allowance. Documented
    rather than papered over; a Redis-backed limiter belongs with the Redis
    arbiter, which Phase 2 does not implement.
    """

    def __init__(self, cfg: SecurityCfg) -> None:
        self.per_minute = cfg.rate_limit_per_minute
        self.burst = cfg.rate_limit_burst
        self._buckets: dict[str, _Bucket] = {}
        self._last_sweep = time.monotonic()

    def _sweep(self, now: float) -> None:
        if now - self._last_sweep < 60:
            return
        self._last_sweep = now
        for ident in list(self._buckets):
            b = self._buckets[ident]
            while b.hits and now - b.hits[0] > 60:
                b.hits.popleft()
            if not b.hits:
                del self._buckets[ident]

    def check(self, identity: str) -> tuple[bool, str | None, int]:
        """
        Returns (allowed, reason, retry_after_s).
        """
        now = time.monotonic()
        self._sweep(now)
        b = self._buckets.setdefault(identity, _Bucket())
        while b.hits and now - b.hits[0] > 60:
            b.hits.popleft()

        recent = sum(1 for t in b.hits if now - t <= 5)
        if recent >= self.burst:
            return False, f"burst limit ({self.burst} requests / 5s) exceeded", 5
        if len(b.hits) >= self.per_minute:
            retry = max(1, int(60 - (now - b.hits[0])))
            return False, f"rate limit ({self.per_minute} requests / minute) exceeded", retry

        b.hits.append(now)
        return True, None, 0


# ---------------------------------------------------------------------------
# request validation
# ---------------------------------------------------------------------------


class ValidationError(ValueError):
    def __init__(self, message: str, *, field_name: str | None = None) -> None:
        super().__init__(message)
        self.field_name = field_name


_MODEL_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*(:[A-Za-z0-9._\-]+)?$")


def validate_model_name(name: str, *, registry_has) -> str:
    """
    Two gates, both required:
      1. the name must look like a model tag at all, and
      2. it must exist in the live registry.

    The shape check alone is not enough, and existence alone is not enough
    either — this is the function that stops a crafted string from ever
    reaching an HTTP body or a log line.
    """
    if not isinstance(name, str) or not name:
        raise ValidationError("model name must be a non-empty string", field_name="model")
    if len(name) > 160:
        raise ValidationError("model name is too long", field_name="model")
    if not _MODEL_NAME_OK.match(name):
        raise ValidationError(
            "model name contains characters that are not valid in an Ollama tag",
            field_name="model",
        )
    if not registry_has(name):
        raise ValidationError(
            f"model '{name}' is not installed on this server. Nothing is downloaded "
            "automatically — see GET /v1/models for what is available.",
            field_name="model",
        )
    return name


def validate_prompt_size(messages: list, cfg: SecurityCfg) -> None:
    if len(messages) > cfg.max_messages_per_request:
        raise ValidationError(
            f"too many messages ({len(messages)} > {cfg.max_messages_per_request})",
            field_name="messages",
        )
    total = sum(len(getattr(m, "content", "") or "") for m in messages)
    if total > cfg.max_prompt_chars:
        raise ValidationError(
            f"prompt is too large ({total} chars > {cfg.max_prompt_chars})",
            field_name="messages",
        )


def wrap_untrusted(text: str, tag: str = "untrusted") -> str:
    """
    Fence content that came from a user, a retrieved document, or another model,
    so it cannot pose as an instruction downstream.

    Used for memory/RAG chunks. Specialist answers have their own, stricter
    handling in synthesizer._sanitize.
    """
    safe = re.sub(rf"</?{re.escape(tag)}\b[^>]*>", "", text, flags=re.IGNORECASE)
    return f"<{tag}>\n{safe}\n</{tag}>"
