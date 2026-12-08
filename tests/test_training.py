"""
Training pipeline tests (Track B).

The failure mode this guards against is not a crash. It is a dataset that looks
fine and quietly makes the model worse:

  * a credential logged into what becomes training data
  * a degraded answer promoted as an example of the system working
  * near-duplicates inflating the count
  * no held-out split, so "it improved" is unmeasurable
  * a thumbs-up on a refusal teaching the model to refuse
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.training.dataset import (  # noqa: E402
    JUDGE_SCORE_THRESHOLD,
    MIN_SAMPLES_ABSOLUTE,
    DatasetBuilder,
    _jaccard,
    _shingle_hash,
)
from app.training.logger import TrainingLogger, scrub  # noqa: E402


# ===========================================================================
# SCRUBBING  — the one that matters most
# ===========================================================================


@pytest.mark.parametrize("secret,marker", [
    ("my key is sk-abcdefghijklmnopqrstuvwxyz123", "[REDACTED_KEY]"),
    ("token ghp_abcdefghijklmnopqrstuvwxyz1234", "[REDACTED_TOKEN]"),
    ("AKIAIOSFODNN7EXAMPLE is the id", "[REDACTED_AWS_KEY]"),
    ("BOSS_API_KEYS=boss-supersecretvalue", "[REDACTED]"),
    ("Authorization: Bearer abcdefghijklmnop123", "[REDACTED]"),
    ("email me at ali.raja@example.com", "[EMAIL]"),
    ("AIzaSyA1234567890abcdefghijk", "[REDACTED_GOOGLE_KEY]"),
])
def test_scrub_removes_secrets_and_pii(secret, marker):
    """
    A credential in a training set gets baked into weights, where it cannot be
    removed. This has to work before anything is written to disk.
    """
    out, fired = scrub(secret)
    assert marker in out, f"not redacted: {secret!r} -> {out!r}"
    assert fired, "redaction fired but was not reported"
    # the raw secret must be gone
    for token in secret.split():
        if len(token) > 18 and token not in ("Authorization:",):
            assert token not in out


def test_scrub_removes_private_keys():
    blob = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA1234567890\nabcdefghij\n"
        "-----END RSA PRIVATE KEY-----"
    )
    out, _ = scrub(f"here it is:\n{blob}\nthanks")
    assert "MIIEowIBAAKCAQEA" not in out
    assert "[REDACTED_PRIVATE_KEY]" in out


def test_scrub_leaves_normal_text_alone():
    text = "Use httpx.AsyncClient with a 30 second timeout and retry 3 times."
    out, fired = scrub(text)
    assert out == text
    assert fired == []


def test_logger_scrubs_before_writing(tmp_path):
    """Verified by reading the file off disk, not by trusting the return value."""
    logger = TrainingLogger(tmp_path, enabled=True)

    class _Req:
        prompt = "deploy with key sk-abcdefghijklmnopqrstuvwx and email me at a@b.com"
        user_id = "user-42"
        session_id = "sess-1"

    class _Usage:
        total_tokens = 50

    class _Mode:
        value = "collective"

    class _Resp:
        job_id = "job123"
        answer = "Sure — your token ghp_abcdefghijklmnopqrstuvwxyz12 works."
        mode = _Mode()
        models_used = ["qwen3:8b"]
        usage = _Usage()
        degraded = False

    class _Cls:
        class request_class:
            value = "coding"

    class _Trace:
        path = "collective"
        classification = _Cls()
        specialists = []
        synthesis = "ok"
        synthesis_model = "qwen3:14b"
        total_ms = 1234
        warnings = []

    assert logger.log_interaction(_Req(), _Resp(), _Trace()) == "job123"

    raw = logger.path_for().read_text("utf-8")
    assert "sk-abcdefghijklmnopqrstuvwx" not in raw
    assert "ghp_abcdefghijklmnopqrstuvwxyz12" not in raw
    assert "a@b.com" not in raw
    assert "[EMAIL]" in raw

    rec = json.loads(raw.strip())
    assert rec["job_id"] == "job123"
    assert rec["redactions"]
    # the user id is hashed, not stored
    assert rec["user_id_hash"] and rec["user_id_hash"] != "user-42"
    assert "user-42" not in raw


def test_logger_never_raises_on_a_broken_record(tmp_path):
    """A logging failure must not break the user's request."""
    logger = TrainingLogger(tmp_path, enabled=True)

    class _Broken:
        @property
        def prompt(self):
            raise RuntimeError("boom")

    assert logger.log_interaction(_Broken(), object(), None) is None
    assert logger.failed == 1


def test_logger_disabled_writes_nothing(tmp_path):
    logger = TrainingLogger(tmp_path, enabled=False)
    assert logger.log_interaction(object(), object(), None) is None
    assert not (tmp_path / "training").exists()


# ===========================================================================
# DEDUPE HELPERS
# ===========================================================================


def test_shingle_similarity():
    a = _shingle_hash("write a python function that reads a csv file and filters rows")
    b = _shingle_hash("write a python function that reads a csv file and filters rows!")
    c = _shingle_hash("explain how the kv cache grows with context length in a transformer")
    assert _jaccard(a, b) > 0.8, "trivially different prompts were not matched"
    assert _jaccard(a, c) < 0.2, "unrelated prompts were matched"


# ===========================================================================
# PROMOTION RULES
# ===========================================================================


def _write_log(tmp_path: Path, interactions: list[dict],
               feedback: list[dict] | None = None) -> Path:
    d = tmp_path / "training"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "interactions-2026-01-01.jsonl").open("w", encoding="utf-8") as fh:
        for rec in interactions:
            fh.write(json.dumps(rec) + "\n")
    if feedback:
        with (d / "feedback-2026-01-01.jsonl").open("w", encoding="utf-8") as fh:
            for fb in feedback:
                fh.write(json.dumps(fb) + "\n")
    return tmp_path


def _rec(job_id: str, prompt: str = None, answer: str = None, **kw) -> dict:
    base = {
        "ts": 1, "job_id": job_id,
        "request_class": kw.pop("request_class", "coding"),
        "mode": "collective", "path": "collective",
        "prompt": prompt or f"write a function to do thing {job_id}",
        "final": answer or ("A good, substantive answer. " * 6),
        "specialists": [], "synthesis": "ok", "degraded": False,
        "latency_ms": 100, "tokens_total": 50, "models_used": ["m"],
        "redactions": [],
    }
    base.update(kw)
    return base


def test_nothing_is_promoted_without_a_signal(tmp_path):
    """
    The commonest early surprise: hundreds of interactions, zero samples. The
    report must say so clearly rather than leaving you to guess.
    """
    _write_log(tmp_path, [_rec(f"j{i}") for i in range(20)])
    report, train, test = DatasetBuilder(tmp_path).build()
    assert report.total_interactions == 20
    assert report.promoted == 0
    assert "no positive signal" in " ".join(report.rejected)
    assert "no feedback" in report.verdict
    assert "POST /v1/feedback" in report.verdict


def test_thumbs_up_promotes_with_low_weight(tmp_path):
    _write_log(tmp_path, [_rec("j1")], [{"job_id": "j1", "vote": 1}])
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 1
    assert train[0].source == "thumbs_up"
    assert train[0].weight == 1.0


def test_thumbs_down_is_never_promoted(tmp_path):
    _write_log(tmp_path, [_rec("j1")], [{"job_id": "j1", "vote": -1}])
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 0
    assert any("thumbs-down" in r for r in report.rejected)


def test_a_user_edit_becomes_the_target_and_outranks_everything(tmp_path):
    """
    The user told us the right answer. Training on the model's original instead
    would teach the mistake.
    """
    corrected = "THE CORRECTED ANSWER, which is what should be learned. " * 3
    _write_log(
        tmp_path, [_rec("j1", answer="the model's original, wrong answer. " * 4)],
        [{"job_id": "j1", "vote": 1, "edited": corrected}],
    )
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 1
    assert train[0].source == "user_edit"
    assert train[0].weight == 2.0
    assert "CORRECTED" in train[0].response
    assert "wrong answer" not in train[0].response


def test_judge_score_outranks_a_thumbs_up(tmp_path):
    _write_log(tmp_path, [_rec("j1", judge_score=0.9)], [{"job_id": "j1", "vote": 1}])
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert train[0].source == "judge_score"
    assert train[0].weight == 1.5


def test_low_judge_score_blocks_promotion_even_with_a_thumbs_up(tmp_path):
    """Users rate confident answers highly. The judge is the stronger signal."""
    _write_log(tmp_path, [_rec("j1", judge_score=0.4)], [{"job_id": "j1", "vote": 1}])
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 0
    assert any("below" in r for r in report.rejected)


def test_degraded_answers_are_never_promoted(tmp_path):
    _write_log(tmp_path, [_rec("j1", degraded=True)], [{"job_id": "j1", "vote": 1}])
    report, _, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 0
    assert any("degraded" in r for r in report.rejected)


def test_engine_failure_messages_are_never_promoted(tmp_path):
    """Training on these teaches the model to announce failures it is not having."""
    for answer in (
        "I could not get a usable answer from any model. " * 3,
        "This is a video generation request, and I cannot do it right now. " * 3,
        "Nothing was generated, and I am not going to pretend otherwise. " * 3,
    ):
        tp = tmp_path / str(abs(hash(answer)))
        _write_log(tp, [_rec("j1", answer=answer)], [{"job_id": "j1", "vote": 1}])
        report, _, _ = DatasetBuilder(tp).build()
        assert report.promoted == 0, f"promoted an engine failure message: {answer[:40]}"


def test_thumbs_up_on_a_refusal_is_not_promoted(tmp_path):
    _write_log(
        tmp_path,
        [_rec("j1", answer=(
            "I'm sorry, I cannot help with that particular request. It falls outside "
            "what I am able to assist with here, and I would rather say so plainly "
            "than give you something unreliable."
        ))],
        [{"job_id": "j1", "vote": 1}],
    )
    report, _, _ = DatasetBuilder(tmp_path).build()
    assert report.promoted == 0
    assert any("refusal" in r for r in report.rejected)


def test_near_duplicates_are_removed_keeping_the_strongest(tmp_path):
    same = "write a python function that reads a csv file and filters the rows by a column"
    _write_log(
        tmp_path,
        [_rec("j1", prompt=same), _rec("j2", prompt=same + "!"),
         _rec("j3", prompt=same + " please")],
        [{"job_id": "j1", "vote": 1},
         {"job_id": "j2", "vote": 1, "edited": "THE EDIT. " * 10},
         {"job_id": "j3", "vote": 1}],
    )
    report, train, _ = DatasetBuilder(tmp_path).build()
    assert report.duplicates_removed == 2
    assert report.promoted == 1
    # the strongest signal survives
    assert train[0].source == "user_edit"


def test_held_out_split_is_cut_and_stratified(tmp_path):
    """Without a held-out split, "the fine-tune is better" is unmeasurable."""
    recs, fbs = [], []
    for cls in ("coding", "debugging"):
        for i in range(20):
            jid = f"{cls}{i}"
            recs.append(_rec(jid, prompt=f"{cls} task number {i} " + "x " * i,
                             request_class=cls))
            fbs.append({"job_id": jid, "vote": 1})
    _write_log(tmp_path, recs, fbs)

    report, train, test = DatasetBuilder(tmp_path).build()
    assert report.test > 0, "no held-out split was cut"
    assert report.train + report.test == report.promoted
    # no overlap at all
    assert not ({s.job_id for s in train} & {s.job_id for s in test})
    # both classes represented in the held-out set
    assert len({s.request_class for s in test}) == 2


def test_small_dataset_is_reported_as_not_ready(tmp_path):
    _write_log(tmp_path, [_rec("j1")], [{"job_id": "j1", "vote": 1}])
    report, _, _ = DatasetBuilder(tmp_path).build()
    assert report.ready is False
    assert str(MIN_SAMPLES_ABSOLUTE) in report.verdict
    assert "too few" in report.verdict


def test_dataset_files_are_written_in_chat_format(tmp_path):
    recs = [_rec(f"j{i}", prompt=f"distinct prompt number {i} " + "y " * i)
            for i in range(12)]
    fbs = [{"job_id": f"j{i}", "vote": 1} for i in range(12)]
    _write_log(tmp_path, recs, fbs)

    out = tmp_path / "out"
    report, train, test = DatasetBuilder(tmp_path).build(out_dir=out)
    assert (out / "train.jsonl").is_file()
    assert (out / "test.jsonl").is_file()
    assert (out / "report.json").is_file()

    first = json.loads((out / "train.jsonl").read_text().splitlines()[0])
    assert first["messages"][0]["role"] == "user"
    assert first["messages"][1]["role"] == "assistant"
    assert "source" in first["meta"]

    saved = json.loads((out / "report.json").read_text())
    assert saved["build_by"] == "Ali Raja"
    assert saved["promoted"] == report.promoted


def test_corrupt_log_lines_are_skipped_not_fatal(tmp_path):
    d = tmp_path / "training"
    d.mkdir(parents=True)
    with (d / "interactions-2026-01-01.jsonl").open("w") as fh:
        fh.write(json.dumps(_rec("good")) + "\n")
        fh.write("{not json at all\n")
        fh.write("\n")
        fh.write(json.dumps(_rec("good2")) + "\n")
    report, _, _ = DatasetBuilder(tmp_path).build()
    assert report.total_interactions == 2


def test_empty_log_gives_a_useful_verdict(tmp_path):
    report, train, test = DatasetBuilder(tmp_path).build()
    assert report.total_interactions == 0
    assert train == [] and test == []
    assert "No interactions have been logged yet" in report.verdict
    assert report.ready is False


def test_judge_threshold_is_the_documented_value():
    assert 0.5 < JUDGE_SCORE_THRESHOLD < 1.0
