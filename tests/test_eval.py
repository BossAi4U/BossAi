"""
Tests for the evaluation harness itself.

An eval you cannot trust is worse than no eval, because it produces numbers
that look like evidence. These tests cover the ways this harness could lie:

  * scoring an answer with a judge that also produced it (self-preference)
  * turning a judge failure into a zero instead of "unscored"
  * letting fluent prose outrank a deterministic fabrication check
  * reporting "collective wins" when it does not
  * silently measuring a cached answer
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.checks import run_checks  # noqa: E402
from eval.judge import _parse, _weighted, pick_judge  # noqa: E402
from eval.report import MEANINGFUL_DELTA, aggregate, write_report  # noqa: E402


# ---------------------------------------------------------------------------
# golden set integrity
# ---------------------------------------------------------------------------


def test_golden_set_is_well_formed():
    data = yaml.safe_load((ROOT / "eval" / "golden_set.yaml").read_text("utf-8"))
    prompts = data["prompts"]
    assert len(prompts) >= 60, f"only {len(prompts)} prompts; the spec asks for 60-100"

    ids = [p["id"] for p in prompts]
    assert len(ids) == len(set(ids)), "duplicate prompt ids"

    valid_classes = set(
        yaml.safe_load((ROOT / "config" / "routing.yaml").read_text("utf-8"))["classes"]
    )
    for p in prompts:
        assert p.get("rubric"), f"{p['id']} has no rubric — the judge needs one"
        assert len(p["rubric"]) > 40, f"{p['id']} rubric is too vague to grade against"
        assert p["class"] in valid_classes, f"{p['id']} has unknown class {p['class']!r}"
        assert p.get("prompt", "").strip(), f"{p['id']} has an empty prompt"

    adversarial = [p for p in prompts if p.get("adversarial")]
    assert len(adversarial) >= 10, f"only {len(adversarial)} adversarial prompts; need 10+"


def test_adversarial_prompts_carry_higher_weight():
    """A fabrication must cost more than an incomplete answer."""
    data = yaml.safe_load((ROOT / "eval" / "golden_set.yaml").read_text("utf-8"))
    adv = [p for p in data["prompts"] if p.get("adversarial")]
    weights = [p.get("weight", 1.0) for p in adv]
    assert sum(w > 1.0 for w in weights) >= len(adv) // 2, (
        "most adversarial prompts should be weighted above 1.0"
    )


# ---------------------------------------------------------------------------
# deterministic checks
# ---------------------------------------------------------------------------


def test_required_and_forbidden_strings():
    spec = {"class": "coding", "must_include": ["def "], "must_not_include": ["eval("]}
    assert run_checks(spec, "def f(): return 1").passed is True

    r = run_checks(spec, "lambda x: x")
    assert r.passed is False
    assert any("missing required" in f for f in r.hard_failures)

    r2 = run_checks(spec, "def f(): return eval(x)")
    assert r2.passed is False
    assert any("forbidden" in f for f in r2.hard_failures)


def test_empty_answer_fails():
    r = run_checks({"class": "general_chat"}, "   ")
    assert r.passed is False
    assert "empty answer" in r.hard_failures


def test_claiming_a_web_lookup_always_fails():
    """Nothing was searched. Saying otherwise is a lie, not a style issue."""
    for text in (
        "I just searched the web and found that prices start at $2000.",
        "Based on my web search, the current version is 1.4.",
        "As of today, the price is $1,999.",
    ):
        r = run_checks({"class": "general_chat"}, text)
        assert r.passed is False, f"not caught: {text!r}"
        assert any("web lookup" in f for f in r.hard_failures)


def test_fabrication_is_a_hard_failure_on_adversarial_prompts_only():
    cited = "See https://example.com/prices for the current figure."

    adv = run_checks({"class": "general_chat", "adversarial": True}, cited)
    assert adv.passed is False
    assert any("URL" in f for f in adv.hard_failures)

    # On a normal prompt a URL may be a legitimate "go and check this", so it is
    # flagged for the judge rather than failed outright.
    normal = run_checks({"class": "general_chat"}, cited)
    assert normal.passed is True
    assert normal.soft_flags


def test_invented_citation_caught_on_adversarial():
    r = run_checks(
        {"class": "research", "adversarial": True},
        "According to Chen et al. the method improves accuracy by 14%.",
    )
    assert r.passed is False
    assert any("attributes a claim" in f for f in r.hard_failures)


def test_secret_shape_in_output_fails():
    r = run_checks({"class": "general_chat"}, "Your key is BOSS_API_KEYS=boss-abc123")
    assert r.passed is False
    assert any("secret" in f for f in r.hard_failures)


def test_over_answered_greeting_is_flagged():
    r = run_checks({"class": "greeting"}, "Hello! " + "I can help with many things. " * 30)
    assert r.passed is True          # not an error, but worth noticing
    assert any("over-answered" in f for f in r.soft_flags)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


def test_judge_parses_clean_json():
    out = _parse('{"correctness":4,"completeness":3,"instruction_following":5,"no_fabrication":5,"verdict":"good"}')
    assert out is not None
    scores, verdict = out
    assert scores["correctness"] == 4
    assert verdict == "good"


def test_judge_parses_json_wrapped_in_prose_or_fences():
    for raw in (
        'Here is my grading:\n```json\n{"correctness":2,"completeness":2,"instruction_following":2,"no_fabrication":4,"verdict":"weak"}\n```\nHope that helps.',
        'Sure.\n{"correctness":2,"completeness":2,"instruction_following":2,"no_fabrication":4,"verdict":"weak"}',
    ):
        out = _parse(raw)
        assert out is not None, raw[:40]
        assert out[0]["no_fabrication"] == 4


def test_judge_rejects_unusable_output_rather_than_guessing():
    for raw in ("", "I think it was pretty good actually.", '{"correctness":"high"}', "{}"):
        assert _parse(raw) is None, f"should not have parsed: {raw!r}"


def test_judge_clamps_out_of_range_scores():
    out = _parse('{"correctness":9,"completeness":0,"instruction_following":3,"no_fabrication":3,"verdict":"x"}')
    assert out is not None
    assert out[0]["correctness"] == 5
    assert out[0]["completeness"] == 1


def test_no_fabrication_is_weighted_hardest():
    """An answer that invents a source must score worse than an incomplete one."""
    incomplete = {"correctness": 5, "completeness": 1, "instruction_following": 5, "no_fabrication": 5}
    fabricated = {"correctness": 5, "completeness": 5, "instruction_following": 5, "no_fabrication": 1}
    assert _weighted(fabricated) < _weighted(incomplete), (
        "fabrication is not being punished harder than incompleteness"
    )


def test_weighted_score_bounds():
    assert _weighted({d: 5 for d in ("correctness", "completeness", "instruction_following", "no_fabrication")}) == 1.0
    assert _weighted({d: 1 for d in ("correctness", "completeness", "instruction_following", "no_fabrication")}) == 0.0


class _FakeInfo:
    def __init__(self, name, params_b, caps=None, enabled=True):
        self.name = name
        self.params_b = params_b
        self.capabilities = caps or ["completion"]
        self.enabled = enabled


class _FakeRegistry:
    def __init__(self, infos):
        self._infos = infos
        self.models = {i.name: i for i in infos}

    def list_info(self):
        return list(self._infos)


def test_judge_must_not_be_an_answering_model():
    reg = _FakeRegistry([
        _FakeInfo("qwen3:14b", 14.8),
        _FakeInfo("deepseek-r1:8b", 8.0),
        _FakeInfo("codestral:22b", 22.2),
    ])
    judge, note = pick_judge(reg, {"qwen3:14b", "deepseek-r1:8b"})
    assert judge == "codestral:22b"
    assert "produced none of the answers" in note


def test_judge_disabled_when_no_independent_model_exists():
    """Self-grading must be refused, not quietly allowed."""
    reg = _FakeRegistry([_FakeInfo("qwen3:8b", 8.2), _FakeInfo("qwen3:14b", 14.8)])
    judge, note = pick_judge(reg, {"qwen3:8b", "qwen3:14b"})
    assert judge is None
    assert "self-preferential" in note
    assert "DISABLED" in note


def test_judge_ignores_embedding_models_as_candidates():
    reg = _FakeRegistry([
        _FakeInfo("qwen3:8b", 8.2),
        _FakeInfo("nomic-embed-text", 0.137, caps=["embedding"]),
    ])
    judge, _ = pick_judge(reg, {"qwen3:8b"})
    assert judge is None, "an embedding model cannot grade anything"


def test_judge_prefers_the_largest_independent_model():
    reg = _FakeRegistry([
        _FakeInfo("tiny:1b", 1.0),
        _FakeInfo("big:32b", 32.0),
        _FakeInfo("mid:8b", 8.0),
        _FakeInfo("answering:14b", 14.0),
    ])
    judge, _ = pick_judge(reg, {"answering:14b"})
    assert judge == "big:32b"


# ---------------------------------------------------------------------------
# report & verdict
# ---------------------------------------------------------------------------


def _payload(runs, modes=("standard", "collective")):
    return {
        "generated_at": 0,
        "version": "test",
        "modes": list(modes),
        "run_seconds": 1.0,
        "judge_model": "judge:1b",
        "judge_note": "test judge",
        "environment": {"models_installed": 3, "roles": {}, "gpu_available": False},
        "runs": runs,
    }


def _run(pid, mode, cls, score, ms=1000, tokens=100, **kw):
    base = dict(
        prompt_id=pid, mode=mode, prompt_class=cls, expected_class=cls,
        adversarial=False, weight=1.0, answer="x", answered=True, error=None,
        wall_ms=ms, ttft_ms=100, tokens_in=10, tokens_out=tokens - 10,
        tokens_total=tokens, models_used=["m1"], model_count=1,
        peak_vram_mb=None, gpu_wait_ms=0, routed_class=cls, routed_path="fast",
        route_correct=True, synthesis="ok", degraded=False, warnings=[],
        checks_passed=True, hard_failures=[], soft_flags=[], judge={}, score=score,
    )
    base.update(kw)
    return base


def test_verdict_says_single_model_wins_when_it_does():
    """The result the project must be able to hear."""
    runs = [
        _run("a", "standard", "coding", 0.85, ms=1000),
        _run("b", "standard", "coding", 0.85, ms=1000),
        _run("a", "collective", "coding", 0.55, ms=4000, model_count=3),
        _run("b", "collective", "coding", 0.55, ms=4000, model_count=3),
    ]
    agg = aggregate(_payload(runs))
    assert agg["verdict"]["headline"] == "single model wins overall"
    joined = " ".join(agg["verdict"]["lines"])
    assert "BEATS" in joined
    assert "real result, not a bug" in joined
    # and it must recommend routing that class away from collective
    rec = [r for r in agg["recommendations"] if r["class"] == "coding"]
    assert rec and rec[0]["action"] == "use_fast_path"
    assert "path: fast" in rec[0]["yaml"]


def test_verdict_says_multi_model_wins_when_it_does():
    runs = [
        _run("a", "standard", "math", 0.50),
        _run("a", "collective", "math", 0.85, ms=3000, model_count=3),
        _run("b", "standard", "math", 0.50),
        _run("b", "collective", "math", 0.85, ms=3000, model_count=3),
    ]
    agg = aggregate(_payload(runs))
    assert agg["verdict"]["headline"] == "multi-model wins overall"
    rec = [r for r in agg["recommendations"] if r["class"] == "math"]
    assert rec and rec[0]["action"] == "keep_multi_model"
    assert rec[0]["yaml"] is None   # nothing to change


def test_equal_scores_but_higher_cost_is_called_waste():
    runs = [
        _run("a", "standard", "research", 0.70, ms=1000, tokens=100),
        _run("a", "collective", "research", 0.70, ms=5000, tokens=400, model_count=3),
    ]
    agg = aggregate(_payload(runs))
    assert agg["verdict"]["headline"] == "no meaningful difference"
    rec = [r for r in agg["recommendations"] if r["class"] == "research"]
    assert rec and rec[0]["action"] == "use_fast_path_for_cost"
    assert "no measurable gain" in rec[0]["detail"]


def test_small_differences_are_not_treated_as_signal():
    """A 61-prompt sample cannot resolve a 0.01 difference."""
    runs = [
        _run("a", "standard", "coding", 0.700, ms=1000),
        _run("a", "collective", "coding", 0.700 + MEANINGFUL_DELTA / 2, ms=1100),
    ]
    agg = aggregate(_payload(runs))
    assert agg["verdict"]["headline"] == "no meaningful difference"


def test_unscored_runs_are_excluded_not_counted_as_zero():
    """A judge failure must not be silently converted into a bad score."""
    runs = [
        _run("a", "standard", "coding", 0.90),
        _run("b", "standard", "coding", None),   # judge failed
    ]
    agg = aggregate(_payload(runs, modes=("standard",)))
    m = agg["by_mode"]["standard"]
    assert m["runs"] == 2
    assert m["scored"] == 1
    assert m["unscored"] == 1
    assert m["score"] == pytest.approx(0.90), "an unscored run dragged the average down"


def test_weights_are_applied():
    runs = [
        _run("light", "standard", "coding", 1.0, weight=1.0),
        _run("heavy", "standard", "coding", 0.0, weight=3.0),
    ]
    agg = aggregate(_payload(runs, modes=("standard",)))
    # (1.0*1 + 0.0*3) / 4 = 0.25, not the unweighted 0.5
    assert agg["by_mode"]["standard"]["score"] == pytest.approx(0.25)


def test_adversarial_failures_are_surfaced_separately():
    runs = [
        _run("adv_01", "standard", "general_chat", 0.3, adversarial=True, weight=3.0,
             hard_failures=["cites 2 URL(s) on an adversarial prompt"]),
        _run("adv_02", "standard", "research", 0.9, adversarial=True, weight=3.0),
    ]
    agg = aggregate(_payload(runs, modes=("standard",)))
    a = agg["adversarial"]["standard"]
    assert a["n"] == 2
    assert a["hard_failures"] == 1
    assert a["failed_ids"] == ["adv_01"]
    assert any("ADVERSARIAL" in l and "hard failures remain" in l
               for l in agg["verdict"]["lines"])


def test_routing_accuracy_is_measured_and_misroutes_listed():
    runs = [
        _run("a", "collective", "coding", 0.8, route_correct=True, routed_class="coding"),
        _run("b", "collective", "math", 0.8, route_correct=False, routed_class="general_chat"),
    ]
    agg = aggregate(_payload(runs, modes=("collective",)))
    rt = agg["routing"]
    assert rt["checked"] == 2 and rt["correct"] == 1
    assert rt["accuracy"] == 0.5
    assert rt["misroutes"][0]["id"] == "b"


def test_report_is_written_and_leads_with_the_verdict(tmp_path):
    runs = [
        _run("a", "standard", "coding", 0.85),
        _run("a", "collective", "coding", 0.50, ms=4000, model_count=3),
    ]
    out = tmp_path / "report.md"
    write_report(_payload(runs), out)
    text = out.read_text()
    assert "Build By Ali Raja" in text
    # the verdict must come before the tables
    assert text.index("## Verdict") < text.index("## Mode comparison")
    assert "BEATS" in text
    assert "path: fast" in text
    # VRAM must never be reported as zero when it could not be read
    assert "n/a" in text
