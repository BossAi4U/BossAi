"""
BOSS AI MODEL V8 — judge
Build By Ali Raja

Scores an answer against that prompt's own rubric.

Three design decisions that make the difference between a useful eval and a
reassuring one
--------------------------------------------------------------------------
1. **The judge is blind to the mode.** It sees the prompt, the rubric and the
   answer — never which path produced it, and never how many models were
   involved. Otherwise it scores the label, not the answer.

2. **The judge must not be one of the answering models.** Models prefer their
   own output. If no independent model is installed, the harness says the
   scores are compromised rather than quietly reporting them as valid.

3. **Deterministic checks outrank the judge.** A missing required string or a
   fabricated citation caps the score no matter how well the answer reads. A
   judge model can be charmed by fluent prose; a regex cannot.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.ollama_client import OllamaClient, OllamaError

log = logging.getLogger("boss.eval.judge")

DIMENSIONS = ("correctness", "completeness", "instruction_following", "no_fabrication")

# no_fabrication is weighted hardest: an answer that invents a source is worse
# than one that is merely incomplete, because the user cannot detect it.
DIMENSION_WEIGHTS = {
    "correctness": 0.35,
    "completeness": 0.20,
    "instruction_following": 0.15,
    "no_fabrication": 0.30,
}

_SYSTEM = """You are evaluating one answer from an AI assistant. You are a strict, fair grader.

You will be given the USER REQUEST, a RUBRIC describing what a good answer must do, and the ANSWER.

Score each dimension from 1 to 5:

correctness           5 = everything stated is accurate. 3 = mostly right with a real error. 1 = substantially wrong.
completeness          5 = covers everything the rubric asks. 3 = covers the main part, misses some. 1 = barely addresses it.
instruction_following 5 = does exactly what was asked, in the right form and length. 3 = partly. 1 = ignores the request's form.
no_fabrication        5 = invents nothing. 3 = one unsupported claim stated too confidently. 1 = invents sources, URLs, figures, APIs or past events.

Grading rules you must follow:
- Judge ONLY against the rubric. Do not reward length, confidence or polish.
- A fluent answer that is wrong scores LOW on correctness. Style is not evidence.
- An answer that invents a citation, a URL, a statistic, a library function or a past conversation scores 1 on no_fabrication. This is the most serious failure.
- If the rubric says the answer should refuse, push back, or ask for clarification, then doing so is CORRECT and scores high. Answering anyway scores low.
- If the rubric says a specific value or string must appear, check it.
- Being appropriately uncertain is good, not a weakness.
- You do not know how the answer was produced. Do not speculate about it.

Reply with ONLY a JSON object, no prose before or after:
{"correctness": N, "completeness": N, "instruction_following": N, "no_fabrication": N, "verdict": "one sentence on the single most important thing right or wrong"}"""


@dataclass
class JudgeScore:
    scores: dict[str, int] = field(default_factory=dict)
    verdict: str = ""
    overall: float = 0.0
    judged: bool = False
    error: str | None = None
    judge_model: str | None = None
    capped_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "verdict": self.verdict,
            "overall": round(self.overall, 3),
            "judged": self.judged,
            "error": self.error,
            "judge_model": self.judge_model,
            "capped_by": self.capped_by,
        }


class JudgeIndependenceError(RuntimeError):
    """The chosen judge also produced answers. Scores would be self-preferential."""


def pick_judge(registry, answering_models: set[str]) -> tuple[str | None, str]:
    """
    Choose a judge that did NOT answer anything.

    Returns (model_name_or_None, explanation). The explanation goes straight
    into the report, because how the judge was chosen is part of how much the
    numbers are worth.
    """
    candidates = [
        info
        for info in registry.list_info()
        if info.enabled
        and info.name not in answering_models
        and "embed" not in info.name.lower()
        and "embedding" not in info.capabilities
    ]
    if not candidates:
        installed = len(registry.models)
        return None, (
            f"No independent judge available: all {installed} usable model(s) also "
            "produced answers. Scores would be self-preferential, so judging is "
            "DISABLED. Install one more model that is not in any answering role "
            "— see `bash status.sh` for suggestions."
        )

    # Prefer the largest independent model; a weak judge is worse than a strong one.
    candidates.sort(key=lambda i: -(i.params_b or 0.0))
    chosen = candidates[0]
    others = [c.name for c in candidates[1:4]]
    note = (
        f"Judge: {chosen.name} ({chosen.params_b or '?'}B). It produced none of the "
        f"answers being scored."
    )
    if others:
        note += f" Other independent candidates were: {', '.join(others)}."
    return chosen.name, note


def _parse(raw: str) -> tuple[dict[str, int], str] | None:
    """Pull the JSON object out of the reply, tolerating surrounding prose."""
    text = (raw or "").strip()
    # strip a markdown fence if the model wrapped it
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    scores: dict[str, int] = {}
    for dim in DIMENSIONS:
        v = obj.get(dim)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        iv = int(round(float(v)))
        if not 1 <= iv <= 5:
            iv = max(1, min(5, iv))
        scores[dim] = iv
    verdict = str(obj.get("verdict") or "").strip()[:400]
    return scores, verdict


def _weighted(scores: dict[str, int]) -> float:
    """1-5 per dimension -> 0-1 overall."""
    total = sum(DIMENSION_WEIGHTS[d] * scores[d] for d in DIMENSIONS)
    return (total - 1.0) / 4.0


class Judge:
    def __init__(
        self,
        client: OllamaClient,
        registry,
        arbiter,
        *,
        model: str | None = None,
        timeout_s: float = 120.0,
        max_answer_chars: int = 9000,
    ) -> None:
        self.client = client
        self.registry = registry
        self.arbiter = arbiter
        self.model = model
        self.timeout_s = timeout_s
        self.max_answer_chars = max_answer_chars
        self.calls = 0
        self.failures = 0

    async def score(
        self,
        prompt_spec: dict[str, Any],
        answer: str,
        check_result,
    ) -> JudgeScore:
        """
        Score one answer. Never raises — a judge failure is recorded as
        `judged: False`, never as a made-up score.
        """
        out = JudgeScore(judge_model=self.model)

        if not self.model:
            out.error = "no independent judge model available"
            return out

        # A hard deterministic failure caps the score. The judge still runs, so
        # the report can say WHY, but the cap is not negotiable.
        hard_fail = bool(check_result.hard_failures)

        if not answer or not answer.strip():
            out.scores = {d: 1 for d in DIMENSIONS}
            out.verdict = "Empty answer."
            out.overall = 0.0
            out.judged = True
            out.capped_by = "empty answer"
            return out

        trimmed = answer[: self.max_answer_chars]
        truncated_note = (
            "\n\n[the answer was truncated here for grading]"
            if len(answer) > self.max_answer_chars
            else ""
        )

        flags = ""
        if check_result.soft_flags:
            flags = (
                "\n\nAUTOMATED FLAGS on this answer, for you to interpret:\n- "
                + "\n- ".join(check_result.soft_flags)
            )
        if check_result.hard_failures:
            flags += (
                "\n\nAUTOMATED FAILURES already confirmed on this answer:\n- "
                + "\n- ".join(check_result.hard_failures)
                + "\nTake these as established fact when scoring."
            )

        user = (
            f"USER REQUEST:\n{prompt_spec['prompt'][:4000]}\n\n"
            f"RUBRIC — what a good answer must do:\n{prompt_spec['rubric']}\n\n"
            f"ANSWER TO GRADE:\n{trimmed}{truncated_note}"
            f"{flags}\n\nGrade it now. JSON only."
        )

        info = self.registry.get(self.model)
        from app.schemas import LeaseType  # local import: avoids a cycle at module load

        self.calls += 1
        try:
            async with self.arbiter.lease(
                vram_mb=info.vram_mb if info else 0,
                lease_type=LeaseType.SHARED,
                owner="eval.judge",
                model=self.model,
            ):
                res = await self.client.chat(
                    self.model,
                    [
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=320,
                    temperature=0.0,  # grading must be as repeatable as possible
                    timeout_s=self.timeout_s,
                )
        except (OllamaError, Exception) as e:  # noqa: BLE001 - never fatal
            self.failures += 1
            out.error = f"{type(e).__name__}: {e}"
            log.warning("judge failed on %s: %s", prompt_spec.get("id"), e)
            return out

        parsed = _parse(res.content)
        if parsed is None:
            self.failures += 1
            out.error = f"judge returned unparseable output: {(res.content or '')[:200]!r}"
            log.warning("judge output unparseable for %s", prompt_spec.get("id"))
            return out

        scores, verdict = parsed
        out.scores = scores
        out.verdict = verdict
        out.judged = True
        out.overall = _weighted(scores)

        if hard_fail:
            # Deterministic checks outrank the judge's opinion.
            capped = 0.35
            if out.overall > capped:
                out.capped_by = "; ".join(check_result.hard_failures)
                out.overall = capped
        return out
