# TRAINING — turning the collective into one strong model

**BOSS AI MODEL V8 · Build By Ali Raja**

This is Track B: the collective becomes a *teacher*, and one model learns from
it. The result runs at 1x cost instead of 3–5x.

Read this before running `train.sh`. It is honest about what your hardware can
and cannot do, and about the ways this goes wrong.

---

## The short version

```bash
bash dataset_build.sh            # preview — writes nothing
bash dataset_build.sh --write    # produce train.jsonl / test.jsonl
bash train.sh --check --base Qwen/Qwen3-8B    # prerequisites only
bash train.sh --base Qwen/Qwen3-8B            # the real thing, hours
```

`train.sh` refuses to start unless the service is stopped, the GPU is free, the
dataset is ready, and PyTorch has `sm_120` kernels. Each refusal names the fix.

---

## What your hardware can actually do

One RTX 5090, 32 GB.

| Approach | Fits in 32 GB? |
|---|---|
| Full fine-tune of an 8B model | **No.** Weights + gradients + optimiser state is roughly 100–150 GB. |
| QLoRA on an 8B model | **Yes**, comfortably, with 2048-token sequences. |
| QLoRA on a 14B model | **Yes**, tighter. May need `--max-seq 1024`. |
| QLoRA on a 32B model | Marginal. Expect to fight it. |
| QLoRA on a 70B model | **No**, not with usable context. |

So: **QLoRA, on an 8B–14B instruct base.** That is not a compromise, it is the
only thing that works on this card, and it is enough — you are teaching habits
and a voice, not new knowledge.

### Model merging — be clear about this

`mergekit` (SLERP, TIES, DARE) merges models **only within the same
architecture and tokenizer family**. Merging DeepSeek + Llama + Qwen is not
possible, and forcing it produces garbage.

If two installed models share a base, a merge is worth an experiment — evaluate
it on the golden set and keep it only if it wins. But **merging is not the path
to one strong model here. Distillation is.** Anyone who tells you otherwise has
not tried it across families.

---

## How a sample gets into the training set

The logger records every answered request (`data/training/interactions-*.jsonl`).
Logging is not promotion. A sample is promoted only on a positive signal, and
the signals are ranked:

| Signal | Weight | Why that rank |
|---|---|---|
| **The user edited the answer** | 2.0 | They told us what the right answer was. Their edit becomes the target, not the model's original. |
| **Judge score ≥ 0.75** | 1.5 | An independent model graded it against a rubric. Stronger than a reaction. |
| **Thumbs-up** | 1.0 | Real, but weak — users rate *confident* answers highly, including confidently wrong ones. |
| **Kept unedited in a thread** | 0.5 | The weakest signal there is. Included, barely. |

Rejected outright, whatever the user clicked:

- anything produced while **degraded** — half the specialists failing is not an example of the system working
- an answer that is an **engine failure message** ("I could not get a usable answer…") — training on these teaches the model to announce failures it is not having
- a **thumbs-up on a refusal** — teaches refusing
- a **judge score below the threshold**, even with a thumbs-up
- answers under 60 or over 16,000 characters

### Deduplication

Near-identical prompts are merged by shingle similarity, keeping the strongest
signal. Training repeatedly on the same shape of prompt teaches the shape, not
the skill.

### The held-out split

10% is cut out **first**, stratified by request class, and never trained on.

Without it, "the fine-tune is better" is unmeasurable and the whole exercise is
faith. This is the single most important line in this document.

---

## Wire up feedback, or the dataset stays empty

The commonest surprise is hundreds of interactions and zero samples. Nothing is
promoted without a signal, and by default nothing supplies one.

Two ways to fix it:

1. **Your thumbs-up button** → `POST /v1/feedback`
   ```json
   {"job_id": "…", "vote": 1}
   {"job_id": "…", "vote": -1, "note": "wrong about the KV cache"}
   {"job_id": "…", "edited": "the corrected answer"}
   ```
   The dashboard's Chat panel already does this.

2. **Run the eval** (`bash eval.sh`) so answers get judged. A judge score is a
   stronger signal than a click.

Check where you stand: `bash dataset_build.sh`, or the dashboard's Memory panel.

---

## How much data

| Samples | Reality |
|---|---|
| < 300 | A LoRA mostly learns the output format. `train.sh` refuses. |
| 300–2,000 | Worth attempting. Compare against the held-out split before believing it. |
| 2,000+ | Where it starts to be worth the GPU hours. |

At a few dozen answered requests a day with feedback wired up, 2,000 takes a
couple of months. That is the honest timeline.

---

## After training

The adapter lands in `data/training_runs/<timestamp>/adapter`, with
`boss_training_meta.json` carrying `"NOT_EVALUATED": true`.

```bash
# 1. merge the adapter into the base, convert to GGUF, quantize
#    (llama.cpp's convert_hf_to_gguf.py + llama-quantize)
# 2. register it with Ollama
ollama create boss-ai:v1 -f Modelfile
# 3. EVALUATE IT
bash eval.sh --modes standard        # with boss-ai:v1 pinned as `general`
```

Pin it in `config/models.yaml`:

```yaml
roles:
  general: boss-ai:v1
```

**Promote it only if it beats the current model** on the golden set *and* the
held-out split. Keep the previous model either way.

---

## The four ways this goes wrong

Worth reading twice. All four are easy to walk into.

### 1. Model collapse

Training on your own outputs narrows the model. Each generation looks more like
the last and loses the variety it started with. Keep the dataset mostly
**user-edited** and **judge-approved** samples rather than whatever the model
already said, and do not fine-tune a fine-tune repeatedly.

### 2. Reinforcing existing errors

If the collective is confidently wrong about something, every thumbs-up on that
topic teaches the error. The judge mitigates it; a thumbs-up alone does not.

### 3. Promoting an unevaluated model

The most likely way this project quietly gets worse. A fine-tune *feels* better
because it sounds like you. Measure it. `boss_training_meta.json` is marked
`NOT_EVALUATED` precisely so it cannot be swapped in by accident.

### 4. PII in the weights

The logger scrubs API keys, tokens, JWTs, emails, phone numbers, card-shaped
numbers and private keys before anything is written, and hashes user ids. It is
aggressive on purpose, because a credential in a training set cannot be removed
from the weights afterwards.

**It is not perfect.** Before a training run on data from real users, read a
sample of `train.jsonl` yourself. Ten minutes now beats a secret baked into a
model forever.

---

## Install the training libraries yourself

They are deliberately not in `requirements.txt` — several GB, and most installs
never train.

```bash
# PyTorch with sm_120 (Blackwell). The cu128 index is NOT optional on a 5090.
./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128

./venv/bin/pip install 'transformers>=4.44' peft trl datasets accelerate bitsandbytes
```

Verify:

```bash
./venv/bin/python -c "import torch; print(torch.cuda.get_arch_list())"
# sm_120 must be in that list
```

If it is not, diffusers and training will either crash with *no kernel image is
available* or silently fall back to CPU. `bash train.sh --check` checks this for
you and refuses rather than wasting hours.

---

## Files

| | |
|---|---|
| `app/training/logger.py` | scrubs and appends every interaction |
| `app/training/dataset.py` | promotion rules, dedupe, held-out split |
| `app/training/qlora.py` | the training run itself |
| `dataset_build.sh` | preview or write the dataset |
| `train.sh` | prerequisite checks, confirmation, training |
| `data/training/` | the raw log, one file per day |
| `data/dataset/` | train.jsonl, test.jsonl, report.json |
| `data/training_runs/` | adapters, one directory per run |

---

**Build By Ali Raja**
