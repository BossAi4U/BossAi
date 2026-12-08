"""
BOSS AI MODEL V8 — training data logger
Build By Ali Raja

Section 19.1. Logs every collective interaction so the collective can later
teach one model (Track B).

This runs from day one and collects quietly. Training happens much later, on
your explicit go-ahead.

What this module is careful about
--------------------------------
* **PII and secrets are stripped before anything is written.** A conversation
  log that later becomes a training set is the easiest way for a key to end up
  baked into model weights, where it cannot be removed.
* **Promotion is a separate, later decision.** Every interaction is logged;
  only some are promoted to the training set, and the rule is explicit and
  recorded with each sample.
* **A thumbs-up is a weak signal.** It is recorded as what it is — a user
  reaction — not as proof of correctness. The dataset builder weights it
  accordingly and prefers a judge score when there is one.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("boss.training")

# Redacted before writing. Deliberately aggressive — a false positive costs a
# masked token in a log; a false negative puts a credential in a training set.
_SCRUB: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{12,}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{6,}"), "[REDACTED_JWT]"),
    (re.compile(r"\b(?:AIza|ya29\.)[A-Za-z0-9_\-]{10,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?i)\b(BOSS_API_KEYS|api[_-]?key|apikey|secret|password|passwd|token)\s*[:=]\s*['\"]?([^\s'\",;}]{4,})"),
     r"\1=[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{10,}"), "Bearer [REDACTED]"),
    # personal data
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:\d[ \-]?){13,19}\b"), "[CARD_OR_LONG_NUMBER]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
     "[REDACTED_PRIVATE_KEY]"),
]


def scrub(text: str) -> tuple[str, list[str]]:
    """
    Returns the scrubbed text and which rules fired, so the dataset report can
    say how much was redacted rather than leaving it invisible.
    """
    if not text:
        return text, []
    out = text
    fired: list[str] = []
    for pattern, repl in _SCRUB:
        new = pattern.sub(repl, out)
        if new != out:
            fired.append(repl.strip("[]").replace("REDACTED_", "").lower()
                         if repl.startswith("[") else "key_value")
            out = new
    return out, sorted(set(fired))


@dataclass
class SpecialistRecord:
    model: str
    role: str
    status: str
    answer: str
    ms: int = 0
    tokens_out: int = 0


@dataclass
class InteractionRecord:
    """One logged interaction. Written as a single JSONL line."""

    ts: float
    job_id: str
    request_class: str
    mode: str
    path: str
    prompt: str
    final: str
    specialists: list[SpecialistRecord] = field(default_factory=list)
    synthesis: str = "skipped"
    synthesis_model: str | None = None
    degraded: bool = False
    latency_ms: int = 0
    tokens_total: int = 0
    models_used: list[str] = field(default_factory=list)
    user_id_hash: str | None = None
    session_id_hash: str | None = None

    # signals that decide promotion, filled in later
    feedback: int | None = None          # +1 / -1 from the user
    feedback_note: str | None = None
    edited_by_user: str | None = None    # the user's corrected version
    judge_score: float | None = None
    kept_unedited: bool = False

    redactions: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


def _hash_id(value: str | None) -> str | None:
    """
    User ids are hashed, not stored. The dataset needs to group by user; it
    does not need to know who they are.
    """
    if not value:
        return None
    import hashlib

    return "u" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class TrainingLogger:
    """
    Append-only JSONL, one file per day.

    Writes are best-effort and must never delay or fail a user's request: a
    logging problem is logged and swallowed.
    """

    def __init__(self, data_dir: Path, *, enabled: bool = True,
                 max_answer_chars: int = 24_000) -> None:
        self.dir = Path(data_dir) / "training"
        self.enabled = enabled
        self.max_answer_chars = max_answer_chars
        self.written = 0
        self.failed = 0
        self.redacted = 0
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, ts: float | None = None) -> Path:
        day = time.strftime("%Y-%m-%d", time.gmtime(ts or time.time()))
        return self.dir / f"interactions-{day}.jsonl"

    def log_interaction(self, req, response, trace) -> str | None:
        """
        Called after every answered request. Returns the job id written, or None.
        """
        if not self.enabled:
            return None
        try:
            prompt, r1 = scrub(req.prompt or "")
            final, r2 = scrub((response.answer or "")[: self.max_answer_chars])
            redactions = sorted(set(r1 + r2))

            specialists: list[SpecialistRecord] = []
            for s in (trace.specialists if trace else []):
                ans, r3 = scrub((s.answer or "")[: self.max_answer_chars])
                redactions = sorted(set(redactions + r3))
                specialists.append(SpecialistRecord(
                    model=s.model, role=s.role,
                    status=s.status.value if hasattr(s.status, "value") else str(s.status),
                    answer=ans, ms=s.total_ms, tokens_out=s.tokens_out,
                ))

            rec = InteractionRecord(
                ts=time.time(),
                job_id=response.job_id,
                request_class=(
                    trace.classification.request_class.value
                    if trace and trace.classification else "unknown"
                ),
                mode=response.mode.value if hasattr(response.mode, "value") else str(response.mode),
                path=trace.path if trace else "unknown",
                prompt=prompt,
                final=final,
                specialists=specialists,
                synthesis=(
                    trace.synthesis.value if trace and hasattr(trace.synthesis, "value")
                    else str(trace.synthesis if trace else "skipped")
                ),
                synthesis_model=trace.synthesis_model if trace else None,
                degraded=bool(response.degraded),
                latency_ms=trace.total_ms if trace else 0,
                tokens_total=response.usage.total_tokens,
                models_used=list(response.models_used),
                user_id_hash=_hash_id(getattr(req, "user_id", None)),
                session_id_hash=_hash_id(getattr(req, "session_id", None)),
                redactions=redactions,
            )
            with self.path_for(rec.ts).open("a", encoding="utf-8") as fh:
                fh.write(rec.to_json() + "\n")
            self.written += 1
            if redactions:
                self.redacted += 1
            return rec.job_id
        except Exception as e:  # noqa: BLE001 - logging must never break a request
            self.failed += 1
            log.warning("could not log interaction for training: %s", e)
            return None

    def record_feedback(self, job_id: str, *, vote: int | None = None,
                        note: str | None = None, edited: str | None = None) -> bool:
        """
        Attach a signal to an interaction already on disk.

        Written as a separate `feedback-*.jsonl` line rather than rewriting the
        original: an append-only log cannot be corrupted by a partial rewrite,
        and the dataset builder merges them.
        """
        if not self.enabled:
            return False
        try:
            scrubbed_edit, _ = scrub(edited) if edited else (None, [])
            scrubbed_note, _ = scrub(note) if note else (None, [])
            payload = {
                "ts": time.time(), "job_id": job_id, "vote": vote,
                "note": scrubbed_note, "edited": scrubbed_edit,
            }
            day = time.strftime("%Y-%m-%d", time.gmtime())
            with (self.dir / f"feedback-{day}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("could not record feedback: %s", e)
            return False

    def stats(self) -> dict[str, Any]:
        files = sorted(self.dir.glob("interactions-*.jsonl")) if self.dir.is_dir() else []
        lines = 0
        bytes_total = 0
        for f in files:
            try:
                bytes_total += f.stat().st_size
                with f.open("r", encoding="utf-8") as fh:
                    lines += sum(1 for _ in fh)
            except OSError:
                continue
        fb_files = sorted(self.dir.glob("feedback-*.jsonl")) if self.dir.is_dir() else []
        fb = 0
        for f in fb_files:
            try:
                with f.open("r", encoding="utf-8") as fh:
                    fb += sum(1 for _ in fh)
            except OSError:
                continue
        return {
            "enabled": self.enabled,
            "dir": str(self.dir),
            "days": len(files),
            "interactions": lines,
            "feedback_events": fb,
            "bytes": bytes_total,
            "written_this_session": self.written,
            "redacted_this_session": self.redacted,
            "write_failures": self.failed,
            "note": (
                "Logging only. Nothing is trained. See TRAINING.md for how a "
                "dataset is built from this and what the hardware can actually do."
            ),
        }
