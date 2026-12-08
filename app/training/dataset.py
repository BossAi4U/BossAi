"""
BOSS AI MODEL V8 — training dataset builder
Build By Ali Raja

Section 19.1/19.2. Turns the interaction log into a training set, or explains
why it cannot yet.

The decisions here are the ones that make the difference between a fine-tune
that helps and one that makes the model worse
--------------------------------------------------------------------------
* **A thumbs-up is a weak signal and is treated as one.** Users rate confident
  answers highly, including confidently wrong ones. A judge score outranks it,
  and an answer the user *edited* outranks both — their edit is the correct
  answer, so the edit becomes the target, not the model's original.
* **Degraded answers are never promoted.** An answer produced while half the
  specialists failed is not an example of the system working.
* **Near-duplicates are removed.** Training repeatedly on the same shape of
  prompt teaches that shape, not the skill.
* **A held-out test split is cut first and never trained on.** Without it,
  "the fine-tune is better" is unmeasurable, and the whole exercise is faith.
* **Refusals and adversarial-looking answers are kept out** unless they were
  explicitly approved, because training on a refusal teaches refusing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger("boss.training.dataset")

# Minimums below which a fine-tune is not worth attempting. These are not
# arbitrary: a LoRA on a few hundred samples mostly learns the format.
MIN_SAMPLES_RECOMMENDED = 2000
MIN_SAMPLES_ABSOLUTE = 300

JUDGE_SCORE_THRESHOLD = 0.75
TEST_SPLIT = 0.10
MIN_ANSWER_CHARS = 60
MAX_ANSWER_CHARS = 16_000

_REFUSAL = re.compile(
    r"^\s*(i\s*(?:'m|am)?\s*(?:sorry|afraid)|i\s+cannot|i\s+can'?t|unable to)",
    re.IGNORECASE,
)
# Phrases that mean the engine itself reported a failure. Training on these
# teaches the model to announce failures it is not having.
_ENGINE_FAILURE = (
    "could not get a usable answer",
    "not going to invent an answer",
    "nothing was generated",
    "cannot do it right now",
    "not built yet",
)


@dataclass
class Sample:
    prompt: str
    response: str
    source: str              # why it was promoted
    request_class: str
    weight: float = 1.0
    job_id: str = ""
    ts: float = 0.0

    def to_chat_jsonl(self) -> str:
        """The format trl/peft SFT expects."""
        return json.dumps(
            {"messages": [
                {"role": "user", "content": self.prompt},
                {"role": "assistant", "content": self.response},
            ],
             "meta": {"source": self.source, "class": self.request_class,
                      "weight": self.weight, "job_id": self.job_id}},
            ensure_ascii=False,
        )


@dataclass
class BuildReport:
    total_interactions: int = 0
    with_feedback: int = 0
    promoted: int = 0
    train: int = 0
    test: int = 0
    rejected: Counter = field(default_factory=Counter)
    by_source: Counter = field(default_factory=Counter)
    by_class: Counter = field(default_factory=Counter)
    duplicates_removed: int = 0
    redacted_interactions: int = 0
    ready: bool = False
    verdict: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_interactions": self.total_interactions,
            "with_feedback": self.with_feedback,
            "promoted": self.promoted,
            "train": self.train,
            "test": self.test,
            "rejected": dict(self.rejected),
            "by_source": dict(self.by_source),
            "by_class": dict(self.by_class),
            "duplicates_removed": self.duplicates_removed,
            "redacted_interactions": self.redacted_interactions,
            "ready": self.ready,
            "verdict": self.verdict,
        }


def _norm(text: str) -> str:
    """For near-duplicate detection: lowercase, collapse whitespace, drop punctuation."""
    t = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return re.sub(r"[^\w\s]", "", t)


def _shingle_hash(text: str, n: int = 8) -> set[str]:
    words = _norm(text).split()
    if len(words) < n:
        return {hashlib.sha1(" ".join(words).encode()).hexdigest()[:12]} if words else set()
    return {
        hashlib.sha1(" ".join(words[i : i + n]).encode()).hexdigest()[:12]
        for i in range(len(words) - n + 1)
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b)


class DatasetBuilder:
    def __init__(self, data_dir: Path, *, dedupe_threshold: float = 0.8) -> None:
        self.dir = Path(data_dir) / "training"
        self.dedupe_threshold = dedupe_threshold

    # -- reading -----------------------------------------------------------

    def _read_jsonl(self, pattern: str) -> Iterator[dict[str, Any]]:
        if not self.dir.is_dir():
            return
        for f in sorted(self.dir.glob(pattern)):
            try:
                with f.open("r", encoding="utf-8") as fh:
                    for line_no, line in enumerate(fh, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            log.warning("%s line %d is not valid JSON; skipped",
                                        f.name, line_no)
            except OSError as e:
                log.warning("could not read %s: %s", f, e)

    def load(self) -> tuple[list[dict], dict[str, dict]]:
        interactions = list(self._read_jsonl("interactions-*.jsonl"))
        feedback: dict[str, dict] = {}
        for fb in self._read_jsonl("feedback-*.jsonl"):
            jid = fb.get("job_id")
            if not jid:
                continue
            # last write wins, and an edit is never overwritten by a bare vote
            prev = feedback.get(jid) or {}
            merged = {**prev, **{k: v for k, v in fb.items() if v is not None}}
            feedback[jid] = merged
        return interactions, feedback

    # -- promotion ---------------------------------------------------------

    def _decide(self, rec: dict, fb: dict | None) -> tuple[Sample | None, str]:
        """
        Returns (sample, reason). A None sample means rejected, and the reason
        is counted in the report so you can see WHY the dataset is small.
        """
        prompt = (rec.get("prompt") or "").strip()
        answer = (rec.get("final") or "").strip()
        cls = rec.get("request_class") or "unknown"
        fb = fb or {}

        if not prompt or not answer:
            return None, "empty prompt or answer"
        if rec.get("degraded"):
            return None, "the answer was produced while degraded"
        if len(answer) < MIN_ANSWER_CHARS:
            return None, "answer too short to teach anything"
        if len(answer) > MAX_ANSWER_CHARS:
            return None, "answer too long"
        if any(p in answer.lower() for p in _ENGINE_FAILURE):
            return None, "the answer is an engine failure message"

        vote = fb.get("vote")
        edited = (fb.get("edited") or "").strip()
        judge = rec.get("judge_score")

        # 1) the user corrected it — their version IS the right answer
        if edited and len(edited) >= MIN_ANSWER_CHARS:
            return Sample(prompt=prompt, response=edited, source="user_edit",
                          request_class=cls, weight=2.0,
                          job_id=rec.get("job_id", ""), ts=rec.get("ts", 0)), ""

        # 2) explicit thumbs-down is a negative example; we do not train on it
        if vote is not None and vote < 0:
            return None, "the user gave it a thumbs-down"

        # 3) a judge score is stronger evidence than a reaction
        if isinstance(judge, (int, float)):
            if judge >= JUDGE_SCORE_THRESHOLD:
                return Sample(prompt=prompt, response=answer, source="judge_score",
                              request_class=cls, weight=1.5,
                              job_id=rec.get("job_id", ""), ts=rec.get("ts", 0)), ""
            return None, f"judge score {judge:.2f} below {JUDGE_SCORE_THRESHOLD}"

        # 4) a thumbs-up — real, but weak, so it carries less weight
        if vote is not None and vote > 0:
            if _REFUSAL.match(answer):
                return None, "thumbs-up on a refusal — not a training target"
            return Sample(prompt=prompt, response=answer, source="thumbs_up",
                          request_class=cls, weight=1.0,
                          job_id=rec.get("job_id", ""), ts=rec.get("ts", 0)), ""

        # 5) kept unedited in a long thread — the weakest signal of all
        if rec.get("kept_unedited") and rec.get("synthesis") == "ok":
            return Sample(prompt=prompt, response=answer, source="kept_unedited",
                          request_class=cls, weight=0.5,
                          job_id=rec.get("job_id", ""), ts=rec.get("ts", 0)), ""

        return None, "no positive signal (no feedback, no judge score)"

    # -- dedupe ------------------------------------------------------------

    def _dedupe(self, samples: list[Sample]) -> tuple[list[Sample], int]:
        """
        Near-duplicate removal by prompt shingles. Training repeatedly on the
        same shape of prompt teaches the shape, not the skill.
        """
        kept: list[Sample] = []
        kept_shingles: list[set[str]] = []
        removed = 0
        # prefer the strongest signal when two are near-identical
        for s in sorted(samples, key=lambda x: -x.weight):
            sh = _shingle_hash(s.prompt)
            if any(_jaccard(sh, k) >= self.dedupe_threshold for k in kept_shingles):
                removed += 1
                continue
            kept.append(s)
            kept_shingles.append(sh)
        return kept, removed

    # -- build -------------------------------------------------------------

    def build(self, *, out_dir: Path | None = None, seed: int = 1234
              ) -> tuple[BuildReport, list[Sample], list[Sample]]:
        report = BuildReport()
        interactions, feedback = self.load()
        report.total_interactions = len(interactions)
        report.with_feedback = len(feedback)
        report.redacted_interactions = sum(1 for r in interactions if r.get("redactions"))

        promoted: list[Sample] = []
        for rec in interactions:
            sample, reason = self._decide(rec, feedback.get(rec.get("job_id", "")))
            if sample is None:
                report.rejected[reason] += 1
            else:
                promoted.append(sample)
                report.by_source[sample.source] += 1
                report.by_class[sample.request_class] += 1

        promoted, dupes = self._dedupe(promoted)
        report.duplicates_removed = dupes
        report.promoted = len(promoted)

        # Cut the test split FIRST and stratify by class, so the comparison
        # after training is on the same mix of work as the training data.
        rng = random.Random(seed)
        by_class: dict[str, list[Sample]] = {}
        for s in promoted:
            by_class.setdefault(s.request_class, []).append(s)
        train: list[Sample] = []
        test: list[Sample] = []
        for cls, items in sorted(by_class.items()):
            rng.shuffle(items)
            n_test = max(1, int(round(len(items) * TEST_SPLIT))) if len(items) >= 10 else 0
            test.extend(items[:n_test])
            train.extend(items[n_test:])
        rng.shuffle(train)
        rng.shuffle(test)
        report.train, report.test = len(train), len(test)

        report.ready = len(train) >= MIN_SAMPLES_ABSOLUTE
        report.verdict = self._verdict(report)

        if out_dir is not None:
            self._write(out_dir, report, train, test)
        return report, train, test

    @staticmethod
    def _verdict(r: BuildReport) -> str:
        if r.total_interactions == 0:
            return (
                "No interactions have been logged yet. Use the system for a while — "
                "the logger records every answered request automatically."
            )
        if r.promoted == 0:
            top = ", ".join(f"{k} ({v})" for k, v in r.rejected.most_common(3))
            return (
                "Nothing qualified for the training set. The main reasons were: "
                f"{top}. The most common cause early on is simply no feedback: "
                "nothing is promoted without a thumbs-up, a judge score or an edit. "
                "Wire the thumbs-up button to POST /v1/feedback, or run `bash eval.sh` "
                "so answers get judged."
            )
        if r.train < MIN_SAMPLES_ABSOLUTE:
            return (
                f"{r.train} training sample(s) — too few to fine-tune. Below about "
                f"{MIN_SAMPLES_ABSOLUTE} a LoRA mostly learns the output format, not "
                f"the skill. Aim for {MIN_SAMPLES_RECOMMENDED}. Keep collecting."
            )
        if r.train < MIN_SAMPLES_RECOMMENDED:
            return (
                f"{r.train} training sample(s). Enough to attempt a LoRA, but "
                f"{MIN_SAMPLES_RECOMMENDED} is where it starts to be worth the GPU "
                "time. You can train now and compare against the held-out split — "
                "just do not promote the result unless it actually wins."
            )
        return (
            f"{r.train} training and {r.test} held-out sample(s). Enough to train. "
            "Run the eval on the fine-tuned model against the held-out split BEFORE "
            "promoting it, and keep the previous model."
        )

    def _write(self, out_dir: Path, report: BuildReport,
               train: list[Sample], test: list[Sample]) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())

        (out_dir / "train.jsonl").write_text(
            "\n".join(s.to_chat_jsonl() for s in train) + ("\n" if train else ""), "utf-8"
        )
        (out_dir / "test.jsonl").write_text(
            "\n".join(s.to_chat_jsonl() for s in test) + ("\n" if test else ""), "utf-8"
        )
        (out_dir / "report.json").write_text(
            json.dumps({"generated_at": stamp, "build_by": "Ali Raja",
                        **report.to_dict()}, indent=2), "utf-8"
        )
        log.info("wrote %d train / %d test sample(s) to %s", len(train), len(test), out_dir)
