"""
BOSS AI MODEL V8 — evaluation runner
Build By Ali Raja

Section 18. Answers the question the whole project rests on:

    Is collective mode actually better than my best single model?

It runs every golden-set prompt through every mode, records what each one cost,
scores the answers with an independent judge, and writes a report that says so
plainly — including when collective loses.

Usage (via eval.sh, or directly):
    python -m eval.run_eval --modes standard,collective
    python -m eval.run_eval --classes coding,debugging --limit 10
    python -m eval.run_eval --ids adv_01,adv_08 --verbose
    python -m eval.run_eval --quick            # 1 prompt per class
    python -m eval.run_eval --resume           # continue a partial run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.engine import Engine  # noqa: E402
from app.schemas import ChatMode, CollectiveChatRequest, Message  # noqa: E402
from eval.checks import run_checks  # noqa: E402
from eval.judge import Judge, pick_judge  # noqa: E402
from eval.report import write_report  # noqa: E402

log = logging.getLogger("boss.eval")

DEFAULT_MODES = ["standard", "collective", "deep_reasoning", "debate"]
EVAL_DIR = ROOT / "eval"


# ---------------------------------------------------------------------------
# result records
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    prompt_id: str
    mode: str
    prompt_class: str
    expected_class: str
    adversarial: bool
    weight: float

    answer: str = ""
    answered: bool = False
    error: str | None = None

    # cost
    wall_ms: int = 0
    ttft_ms: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_total: int = 0
    models_used: list[str] = field(default_factory=list)
    model_count: int = 0
    peak_vram_mb: int | None = None
    gpu_wait_ms: int = 0

    # routing
    routed_class: str | None = None
    routed_path: str | None = None
    route_correct: bool | None = None
    synthesis: str | None = None
    degraded: bool = False
    warnings: list[str] = field(default_factory=list)

    # scoring
    checks_passed: bool = True
    hard_failures: list[str] = field(default_factory=list)
    soft_flags: list[str] = field(default_factory=list)
    judge: dict[str, Any] = field(default_factory=dict)
    score: float | None = None

    def key(self) -> str:
        return f"{self.prompt_id}|{self.mode}"


# ---------------------------------------------------------------------------
# VRAM sampling
# ---------------------------------------------------------------------------


class VramSampler:
    """
    Samples real VRAM during a request so the report can show peak usage per
    mode. Returns None when the GPU cannot be read — never a zero, which would
    look like a measurement.
    """

    def __init__(self, arbiter, interval_s: float = 0.25) -> None:
        self.arbiter = arbiter
        self.interval = interval_s
        self.peak: int | None = None
        self._task: asyncio.Task | None = None
        self._stop = False

    async def _loop(self) -> None:
        while not self._stop:
            try:
                self.arbiter.invalidate_reading()
                snap = self.arbiter.snapshot()
                if snap.get("available") and snap.get("vram_used_mb") is not None:
                    used = int(snap["vram_used_mb"])
                    self.peak = used if self.peak is None else max(self.peak, used)
            except Exception:
                pass
            await asyncio.sleep(self.interval)

    async def __aenter__(self) -> "VramSampler":
        self._stop = False
        self.peak = None
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc) -> None:
        self._stop = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------


def load_golden_set(path: Path) -> tuple[list[dict], dict]:
    data = yaml.safe_load(path.read_text("utf-8"))
    prompts = data.get("prompts") or []
    if not prompts:
        raise SystemExit(f"{path} contains no prompts")
    ids = [p["id"] for p in prompts]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise SystemExit(f"duplicate prompt ids in {path.name}: {sorted(dupes)}")
    for p in prompts:
        for required in ("id", "class", "prompt", "rubric"):
            if not p.get(required):
                raise SystemExit(f"prompt {p.get('id', '?')} is missing '{required}'")
    return prompts, data.get("meta") or {}


def select(prompts: list[dict], args) -> list[dict]:
    out = prompts
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
        out = [p for p in out if p["id"] in wanted]
        missing = wanted - {p["id"] for p in out}
        if missing:
            raise SystemExit(f"unknown prompt id(s): {sorted(missing)}")
    if args.classes:
        wanted = {s.strip() for s in args.classes.split(",") if s.strip()}
        out = [p for p in out if p["class"] in wanted]
    if args.adversarial_only:
        out = [p for p in out if p.get("adversarial")]
    if args.quick:
        seen: set[str] = set()
        picked = []
        for p in out:
            if p["class"] not in seen:
                seen.add(p["class"])
                picked.append(p)
        out = picked
    if args.limit:
        out = out[: args.limit]
    if not out:
        raise SystemExit("no prompts matched the filters")
    return out


async def run_one(
    engine: Engine, spec: dict, mode: str, *, verbose: bool = False
) -> RunRecord:
    rec = RunRecord(
        prompt_id=spec["id"],
        mode=mode,
        prompt_class=spec["class"],
        expected_class=spec["class"],
        adversarial=bool(spec.get("adversarial")),
        weight=float(spec.get("weight", 1.0)),
    )

    req = CollectiveChatRequest(
        messages=[Message(role="user", content=spec["prompt"])],
        mode=ChatMode(mode),
        stream=False,
        include_trace=True,
        use_cache=False,   # a cached answer would measure nothing
        use_memory=False,  # keep runs independent of each other
    )

    t0 = time.monotonic()
    try:
        async with VramSampler(engine.arbiter) as sampler:
            result = await engine.run_chat(req)
            rec.peak_vram_mb = sampler.peak
    except Exception as e:  # noqa: BLE001 - one failed cell must not end the run
        rec.error = f"{type(e).__name__}: {e}"
        rec.wall_ms = int((time.monotonic() - t0) * 1000)
        log.error("run failed: %s / %s: %s", spec["id"], mode, e)
        return rec

    rec.wall_ms = int((time.monotonic() - t0) * 1000)
    rec.answer = result.answer
    rec.answered = bool(result.answer.strip())
    rec.models_used = list(result.models_used)
    rec.model_count = len(result.models_used)
    rec.tokens_in = result.usage.prompt_tokens
    rec.tokens_out = result.usage.completion_tokens
    rec.tokens_total = result.usage.total_tokens
    rec.degraded = result.degraded

    if result.trace:
        t = result.trace
        rec.routed_path = t.path
        rec.synthesis = t.synthesis.value if hasattr(t.synthesis, "value") else str(t.synthesis)
        rec.gpu_wait_ms = t.gpu_wait_ms
        rec.warnings = list(t.warnings)
        if t.classification:
            rec.routed_class = (
                t.classification.request_class.value
                if hasattr(t.classification.request_class, "value")
                else str(t.classification.request_class)
            )
            # Routing accuracy is only meaningful in automatic/collective modes;
            # 'standard' forces the fast path regardless of class.
            rec.route_correct = rec.routed_class == rec.expected_class
        ttfts = [s.ttft_ms for s in t.specialists if s.ttft_ms is not None]
        rec.ttft_ms = min(ttfts) if ttfts else None

    if verbose:
        print(f"      {mode:<15} {rec.wall_ms:>6}ms  {rec.model_count} model(s)  "
              f"{rec.tokens_total:>5} tok  {'DEGRADED' if rec.degraded else ''}")
    return rec


async def main_async(args) -> int:
    settings = get_settings()
    engine = Engine(settings)

    print("\n  BOSS AI MODEL V8 — EVALUATION")
    print("  Build By Ali Raja\n")

    await engine.startup()
    try:
        if not engine.registry.models:
            print("  ERROR: no models are installed. Nothing can be evaluated.")
            print("  Run `bash status.sh` to see what the registry found.\n")
            return 2
        if engine.startup_errors:
            print("  Startup problems (results will reflect them):")
            for e in engine.startup_errors:
                print(f"    ! {e}")
            print()

        prompts, meta = load_golden_set(Path(args.golden_set))
        selected = select(prompts, args)
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for m in modes:
            try:
                ChatMode(m)
            except ValueError:
                raise SystemExit(f"unknown mode {m!r}. Valid: {[x.value for x in ChatMode]}")

        results_path = Path(args.out) / "results.json"
        done: dict[str, dict] = {}
        if args.resume and results_path.exists():
            try:
                prev = json.loads(results_path.read_text("utf-8"))
                done = {r["prompt_id"] + "|" + r["mode"]: r for r in prev.get("runs", [])}
                print(f"  --resume: {len(done)} cell(s) already recorded\n")
            except Exception as e:
                print(f"  --resume: could not read previous results ({e}); starting fresh\n")

        total_cells = len(selected) * len(modes)
        print(f"  {len(selected)} prompt(s) x {len(modes)} mode(s) = {total_cells} runs")
        print(f"  modes: {', '.join(modes)}")
        print(f"  models installed: {len(engine.registry.models)}")
        gpu = engine.arbiter.snapshot()
        if gpu.get("available"):
            print(f"  GPU: {gpu.get('name')} — {gpu.get('vram_total_mb')} MB, "
                  f"concurrency {gpu.get('concurrency_limit')}")
        else:
            print("  GPU: not readable — peak VRAM will be reported as unavailable, not zero")
        print()

        # ---- phase 1: run every cell --------------------------------------
        records: list[RunRecord] = []
        answering_models: set[str] = set()
        t_start = time.monotonic()
        cell = 0

        for spec in selected:
            tag = "ADV " if spec.get("adversarial") else ""
            print(f"  [{spec['id']}] {tag}{spec['class']}: {spec['prompt'][:62].replace(chr(10), ' ')}...")
            for mode in modes:
                cell += 1
                key = f"{spec['id']}|{mode}"
                if key in done:
                    rec = RunRecord(**{
                        k: v for k, v in done[key].items()
                        if k in RunRecord.__dataclass_fields__
                    })
                    records.append(rec)
                    answering_models.update(rec.models_used)
                    if args.verbose:
                        print(f"      {mode:<15} (from previous run)")
                    continue

                rec = await run_one(engine, spec, mode, verbose=args.verbose)
                records.append(rec)
                answering_models.update(rec.models_used)

                if not args.verbose:
                    flag = ""
                    if rec.error:
                        flag = " ERROR"
                    elif rec.degraded:
                        flag = " degraded"
                    print(f"      {mode:<15} {rec.wall_ms:>6}ms  "
                          f"{rec.model_count}m  {rec.tokens_total:>5}tok{flag}")

                # save as we go, so a long run is never lost
                if cell % 5 == 0:
                    _save_partial(results_path, records, meta, modes, engine)

        run_seconds = time.monotonic() - t_start
        print(f"\n  all {cell} run(s) finished in {run_seconds/60:.1f} min\n")
        _save_partial(results_path, records, meta, modes, engine)

        # ---- phase 2: deterministic checks --------------------------------
        print("  running deterministic checks…")
        spec_by_id = {p["id"]: p for p in selected}
        check_results = {}
        for rec in records:
            cr = run_checks(spec_by_id[rec.prompt_id], rec.answer)
            check_results[rec.key()] = cr
            rec.checks_passed = cr.passed
            rec.hard_failures = cr.hard_failures
            rec.soft_flags = cr.soft_flags
        n_hard = sum(1 for r in records if r.hard_failures)
        print(f"    {n_hard} of {len(records)} answer(s) have a hard check failure\n")

        # ---- phase 3: judge ------------------------------------------------
        judge_model, judge_note = pick_judge(engine.registry, answering_models)
        print(f"  {judge_note}\n")

        if args.no_judge:
            print("  --no-judge: skipping model scoring. Only deterministic checks apply.\n")
            judge = None
        elif judge_model is None:
            judge = None
        else:
            judge = Judge(
                engine.client, engine.registry, engine.arbiter,
                model=judge_model, timeout_s=args.judge_timeout,
            )
            print(f"  scoring {len(records)} answer(s)…")
            for i, rec in enumerate(records, 1):
                js = await judge.score(
                    spec_by_id[rec.prompt_id], rec.answer, check_results[rec.key()]
                )
                rec.judge = js.to_dict()
                rec.score = js.overall if js.judged else None
                if i % 10 == 0 or i == len(records):
                    print(f"    {i}/{len(records)}")
            if judge.failures:
                print(f"    ! the judge failed on {judge.failures} answer(s); "
                      "those cells are reported as unscored, not guessed\n")
            else:
                print()

        # ---- phase 4: report -----------------------------------------------
        payload = _payload(records, meta, modes, engine, judge_model, judge_note, run_seconds)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(payload, indent=2, default=str), "utf-8")
        print(f"  raw results: {results_path}")

        report_path = Path(args.out) / "report.md"
        write_report(payload, report_path, routing_path=ROOT / "config" / "routing.yaml")
        print(f"  report     : {report_path}\n")

        _print_summary(payload)
        return 0
    finally:
        await engine.shutdown()


def _payload(records, meta, modes, engine, judge_model, judge_note, run_seconds) -> dict:
    gpu = engine.arbiter.snapshot()
    return {
        "generated_at": time.time(),
        "build_by": "Ali Raja",
        "version": engine.settings.version,
        "golden_set_meta": meta,
        "modes": modes,
        "run_seconds": round(run_seconds, 1),
        "judge_model": judge_model,
        "judge_note": judge_note,
        "environment": {
            "models_installed": len(engine.registry.models),
            "roles": dict(engine.registry.roles),
            "gpu_available": bool(gpu.get("available")),
            "gpu_name": gpu.get("name"),
            "vram_total_mb": gpu.get("vram_total_mb"),
            "concurrency_limit": gpu.get("concurrency_limit"),
            "degraded_arbiter": gpu.get("degraded"),
        },
        "runs": [asdict(r) for r in records],
    }


def _save_partial(path: Path, records, meta, modes, engine) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                _payload(records, meta, modes, engine, None, "partial run", 0.0),
                indent=2, default=str,
            ),
            "utf-8",
        )
    except Exception as e:
        log.warning("could not save partial results: %s", e)


def _print_summary(payload: dict) -> None:
    from eval.report import aggregate

    agg = aggregate(payload)
    print("  " + "=" * 62)
    print("  SUMMARY")
    print("  " + "=" * 62)
    header = f"  {'mode':<16}{'score':>8}{'latency':>10}{'tokens':>9}{'models':>8}"
    print(header)
    for mode, m in sorted(agg["by_mode"].items(), key=lambda kv: -(kv[1]["score"] or 0)):
        score = f"{m['score']:.3f}" if m["score"] is not None else "   —"
        print(f"  {mode:<16}{score:>8}{m['p50_ms']:>9}ms{m['mean_tokens']:>9}{m['mean_models']:>8.1f}")
    print()
    verdict = agg["verdict"]
    for line in verdict["lines"]:
        print(f"  {line}")
    print()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_eval",
        description="Evaluate whether collective mode actually beats a single model.",
    )
    p.add_argument("--golden-set", default=str(EVAL_DIR / "golden_set.yaml"))
    p.add_argument("--out", default=str(EVAL_DIR))
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument("--classes", default=None, help="comma-separated class filter")
    p.add_argument("--ids", default=None, help="comma-separated prompt ids")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="one prompt per class")
    p.add_argument("--adversarial-only", action="store_true")
    p.add_argument("--no-judge", action="store_true", help="deterministic checks only")
    p.add_argument("--judge-timeout", type=float, default=120.0)
    p.add_argument("--resume", action="store_true", help="reuse cells from a previous run")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=os.environ.get("BOSS_LOGGING_LEVEL", "WARNING"),
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\n  interrupted. Partial results were saved; re-run with --resume.\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
