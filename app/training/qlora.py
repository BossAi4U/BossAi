"""
BOSS AI MODEL V8 — QLoRA fine-tune
Build By Ali Raja

Section 19.2. The actual training step for Track B.

Called by `train.sh`, which does all the prerequisite checking first. Running
this module directly skips those checks, so don't.

Why QLoRA and not a full fine-tune
----------------------------------
A full fine-tune of an 8B model needs roughly 100-150 GB for weights,
gradients and optimiser state. One 32 GB card cannot do it. QLoRA loads the
base in 4-bit and trains small adapter matrices, which fits with room for a
real sequence length — and that is the only approach that works on this
hardware.

What this script will NOT do
----------------------------
It does not promote anything, does not touch Ollama, and does not delete the
previous adapter. Those are decisions for a human after an evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger("boss.training.qlora")

DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_MAX_SEQ = 2048


def _die(msg: str, code: int = 2) -> None:
    print(f"\nERROR: {msg}\n", file=sys.stderr)
    raise SystemExit(code)


def _check_imports():
    missing = []
    mods = {}
    for name in ("torch", "transformers", "datasets", "peft", "trl"):
        try:
            mods[name] = __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        _die(
            "missing training libraries: " + ", ".join(missing) + "\n"
            "Install them yourself (they are not in requirements.txt because they\n"
            "pull several GB):\n"
            "  ./venv/bin/pip install 'transformers>=4.44' peft trl datasets accelerate bitsandbytes"
        )
    torch = mods["torch"]
    if not torch.cuda.is_available():
        _die("CUDA is not available to PyTorch — training needs the GPU")
    archs = torch.cuda.get_arch_list()
    cap = torch.cuda.get_device_capability(0)
    if cap == (12, 0) and "sm_120" not in archs:
        _die(
            "this is a Blackwell GPU (sm_120) but PyTorch has no sm_120 kernels.\n"
            f"Installed arch list: {archs}\n"
            "Reinstall with a CUDA 12.8 build:\n"
            "  ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128"
        )
    return mods


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="qlora", description="QLoRA fine-tune for BOSS AI MODEL V8 Track B"
    )
    ap.add_argument("--base", required=True, help="base model, e.g. Qwen/Qwen3-8B")
    ap.add_argument("--data", required=True, help="train.jsonl from dataset_build.sh")
    ap.add_argument("--out", required=True, help="where to write the adapter")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    ap.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    ap.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print("\n  BOSS AI MODEL V8 — QLoRA fine-tune")
    print("  Build By Ali Raja\n")

    data_path = Path(args.data)
    if not data_path.is_file():
        _die(f"no training data at {data_path}. Run: bash dataset_build.sh --write")
    n_lines = sum(1 for line in data_path.open("r", encoding="utf-8") if line.strip())
    if n_lines == 0:
        _die(f"{data_path} is empty")
    print(f"  dataset        : {data_path} ({n_lines} samples)")

    mods = _check_imports()
    torch = mods["torch"]
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    total_vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"  gpu            : {torch.cuda.get_device_name(0)} ({total_vram:.0f} GB)")
    print(f"  base model     : {args.base}")
    print(f"  epochs         : {args.epochs}")
    print(f"  effective batch: {args.batch_size * args.grad_accum}")
    print(f"  max seq length : {args.max_seq}")
    print()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4-bit base: the only way an 8B+ model and its activations fit in 32 GB
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("  loading the base model in 4-bit (this takes a while the first time)…")
    t0 = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            args.base,
            quantization_config=bnb,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
            trust_remote_code=False,
        )
    except Exception as e:
        _die(
            f"could not load {args.base}: {type(e).__name__}: {e}\n"
            "Check the model id, and that you have access to it on Hugging Face."
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  loaded in {time.monotonic() - t0:.0f}s")

    model.config.use_cache = False       # incompatible with gradient checkpointing
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=DEFAULT_LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        # the attention and MLP projections — the standard set, and the one
        # that matters most for teaching a style and a set of habits
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable params: {trainable:,} of {total:,} ({100*trainable/total:.3f}%)")
    print()

    dataset = load_dataset("json", data_files=str(data_path), split="train")

    cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",      # paged: survives a VRAM spike
        max_seq_length=args.max_seq,
        packing=False,
        report_to=[],
        seed=1234,
    )

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=dataset,
                         processing_class=tokenizer)

    print("  training — Ctrl-C saves nothing, so let it finish\n")
    t_train = time.monotonic()
    try:
        result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        _die(
            "CUDA out of memory.\n"
            "Try, in order: --max-seq 1024, then --grad-accum 16 --batch-size 1,\n"
            "then a smaller base model. A 32 GB card cannot QLoRA a 70B with real context."
        )
    except KeyboardInterrupt:
        _die("interrupted — no adapter was written", code=130)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "build_by": "Ali Raja",
        "base": args.base,
        "samples": n_lines,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq": args.max_seq,
        "train_seconds": round(time.monotonic() - t_train, 1),
        "train_loss": getattr(result, "training_loss", None),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "NOT_EVALUATED": True,
        "warning": (
            "This adapter has NOT been evaluated. Do not promote it to production "
            "until it beats the current model on the held-out split and the golden "
            "set. Keep the previous model."
        ),
    }
    (out_dir / "boss_training_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")

    print(f"\n  adapter written to {out_dir}")
    print(f"  training loss: {meta['train_loss']}")
    print(f"  took {meta['train_seconds'] / 60:.1f} min\n")
    print("  NOT EVALUATED. Next: merge, convert to GGUF, `ollama create boss-ai:v1`,")
    print("  then evaluate against the held-out split BEFORE promoting it.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
