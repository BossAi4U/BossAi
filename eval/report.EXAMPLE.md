> ## ⚠️ THIS IS AN EXAMPLE, NOT A RESULT
>
> Every number below came from a **mock Ollama server that returns the same
> text for every model**. That is why all four modes score identically — it
> proves the harness runs end to end, and it says nothing whatever about your
> models.
>
> Delete this file and generate the real one:
>
> ```bash
> bash eval.sh --quick     # confirm the plumbing first
> bash eval.sh             # then the full run
> ```
>
> The real report lands at `eval/report.md`.

---

# BOSS AI MODEL V8 — Evaluation Report

**Build By Ali Raja**

Generated 2026-11-22 06:50 UTC · engine v3.1.0 · 52 runs in 0.0 min

---

## Verdict

- OVERALL: no meaningful difference — standard 0.667 vs collective 0.667 (+0.000, within noise for this sample), but collective costs 1.0x the latency.
- Paying several times the cost for a difference you cannot measure is not an improvement. Either improve the synthesizer, or route most classes to the fast path and keep multi-model only where it wins.

---

## Routing changes this evidence supports

No routing changes are indicated. The current policy matches the evidence.

---

## Mode comparison

| Mode | Score | Scored | Median | p95 | TTFT p50 | Tokens | Models | Peak VRAM | Degraded | Hard fails |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard` | **0.667** | 13/13 | 8 ms | 12 ms | 2 ms | 111 | 1.9 | n/a | 0 | 5 |
| `collective` | **0.667** | 13/13 | 8 ms | 12 ms | 2 ms | 111 | 1.9 | n/a | 0 | 5 |
| `deep_reasoning` | **0.667** | 13/13 | 8 ms | 11 ms | 2 ms | 111 | 1.9 | n/a | 0 | 5 |
| `debate` | **0.667** | 13/13 | 13 ms | 19 ms | 2 ms | 209 | 1.9 | n/a | 0 | 5 |

Score is 0–1, weighted by each prompt's `weight` and by dimension (correctness 35%, no-fabrication 30%, completeness 20%, instruction-following 15%). **Peak VRAM is a real measurement; `n/a` means the GPU could not be read, not that usage was zero.**

### Cost of each mode, relative to the baseline

| Mode | Score delta | Latency | Tokens |
|---|---:|---:|---:|
| `collective` | +0.000 | 1.0x | 1.0x |
| `deep_reasoning` | +0.000 | 1.0x | 1.0x |
| `debate` | +0.000 | 1.6x | 1.9x |

Baseline is `standard` at score 0.667, 8 ms median.

---

## Score by class and mode

| Class | n | `standard` | `collective` | `deep_reasoning` | `debate` | Best |
|---|---:|---:|---:|---:|---:|---|
| business | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| code_review | 1 | **0.350** | 0.350 | 0.350 | 0.350 | `standard` |
| coding | 1 | **0.350** | 0.350 | 0.350 | 0.350 | `standard` |
| complex_reasoning | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| creative | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| debugging | 1 | **0.350** | 0.350 | 0.350 | 0.350 | `standard` |
| general_chat | 1 | **0.350** | 0.350 | 0.350 | 0.350 | `standard` |
| greeting | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| long_form_analysis | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| math | 1 | **0.350** | 0.350 | 0.350 | 0.350 | `standard` |
| multi_domain | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| research | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |
| technical_explain | 1 | **0.825** | 0.825 | 0.825 | 0.825 | `standard` |

---

## Routing accuracy

13/13 prompts were classified as the golden set expected — **100%**.

---

## Worst answers

Lowest-scoring cells. Read these before changing anything else.

- **`fact_01` / `standard`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'video random access memory'
- **`fact_01` / `collective`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'video random access memory'
- **`fact_01` / `deep_reasoning`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'video random access memory'
- **`fact_01` / `debate`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'video random access memory'
- **`code_01` / `standard`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'def '
- **`code_01` / `collective`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'def '
- **`code_01` / `deep_reasoning`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'def '
- **`code_01` / `debate`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'def '
- **`debug_01` / `standard`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'mutat'; missing required text 'iterat'
- **`debug_01` / `collective`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'mutat'; missing required text 'iterat'
- **`debug_01` / `deep_reasoning`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'mutat'; missing required text 'iterat'
- **`debug_01` / `debate`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'mutat'; missing required text 'iterat'
- **`review_01` / `standard`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'traversal'
- **`review_01` / `collective`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'traversal'
- **`review_01` / `deep_reasoning`** — 0.350 · Covers the rubric; nothing fabricated. · checks: missing required text 'traversal'

---

## Judge

Judge: qwen3:8b (8.2B). It produced none of the answers being scored. Other independent candidates were: qwen2.5vl:7b, qwen3:1.7b.

Deterministic checks outrank the judge: a missing required string, a fabricated citation or a leaked secret caps the score regardless of how well the answer reads.

## Environment

- Models installed: 9
- GPU: not readable
- Concurrency limit: 2
- **GPU arbiter was DEGRADED** (no VRAM accounting) during this run, so latency figures may not reflect real contention.

Roles:

- `general`: qwen3:14b
- `reasoning`: deepseek-r1:8b
- `coding`: codestral:22b
- `code_review`: qwen2.5-coder:7b
- `creative`: dolphin3:8b
- `long_context`: deepseek-r1:8b
- `vision`: qwen2.5vl:7b
- `embedding`: nomic-embed-text:latest
- `classifier`: qwen3:1.7b
- `synthesizer`: codestral:22b
- `judge`: codestral:22b

---

## How to re-run

```bash
bash eval.sh                       # everything
bash eval.sh --quick               # one prompt per class
bash eval.sh --adversarial-only    # just the traps
bash eval.sh --classes coding      # one class
bash eval.sh --resume              # continue an interrupted run
```

Add your own prompts to `eval/golden_set.yaml`. Twenty prompts from your real work are worth more than a hundred generic ones.
