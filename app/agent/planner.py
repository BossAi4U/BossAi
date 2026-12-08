"""
BOSS AI MODEL V8 — agent planner and executor
Build By Ali Raja

Sections 25.2 and 25.4. Turns a request into a DAG of tool steps, then runs it
with hard budgets.

The parts that matter
--------------------
* **The plan is validated against the LIVE tool registry** before anything
  runs. A step naming a tool that does not exist, or one whose runtime is
  unavailable, is rejected and the model is asked to re-plan — at most twice.
  It is never improvised around.
* **The complexity gate.** A question, a chat message, or a single-step task
  skips the planner entirely. Agent mode must not add latency to "hello".
* **Self-correction is bounded at 3 attempts per step**, and the real stderr
  goes back to the model. A failing test is never reported as passing.
* **Budgets are hard**: max steps, wall clock, and GPU-exclusive steps. When
  one is hit, the run stops and returns partial results, honestly labelled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.agent.tools import ToolRegistry, ToolResult
from app.agent.workspace import Workspace

log = logging.getLogger("boss.agent.planner")

MAX_REPLAN_ATTEMPTS = 2
MAX_STEP_ATTEMPTS = 3


@dataclass
class Step:
    id: str
    tool: str
    inputs: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    why: str = ""

    status: str = "pending"      # pending | running | done | failed | skipped
    attempts: int = 0
    result: ToolResult | None = None
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "tool": self.tool, "inputs": _redact_inputs(self.inputs),
            "depends_on": self.depends_on, "why": self.why, "status": self.status,
            "attempts": self.attempts,
            "duration_ms": int(((self.finished_at or 0) - (self.started_at or 0)) * 1000)
            if self.started_at and self.finished_at else 0,
            "result": self.result.to_dict() if self.result else None,
        }


def _redact_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Long content fields make the plan view unreadable; summarise them."""
    out: dict[str, Any] = {}
    for k, v in (inputs or {}).items():
        if isinstance(v, str) and len(v) > 400:
            out[k] = v[:400] + f" … [{len(v)} chars total]"
        else:
            out[k] = v
    return out


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    goal: str = ""
    deliverable: str = ""
    notes: list[str] = field(default_factory=list)

    def by_id(self, sid: str) -> Step | None:
        return next((s for s in self.steps if s.id == sid), None)

    def exclusive_gpu_steps(self, registry: ToolRegistry) -> int:
        n = 0
        for s in self.steps:
            tool = registry.tools.get(s.tool)
            if tool and tool.exclusive_gpu:
                n += 1
        return n

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal, "deliverable": self.deliverable,
            "notes": self.notes, "steps": [s.to_dict() for s in self.steps],
        }


class PlanError(RuntimeError):
    pass


_PLANNER_SYSTEM = """You plan work for an agent that has a fixed set of tools. You do not do the work; you decide the steps.

Reply with ONLY a JSON object, no prose:
{
  "goal": "one line: what the user wants",
  "deliverable": "one line: the concrete thing they end up with",
  "steps": [
    {"id": "s1", "tool": "tool.name", "inputs": {...}, "depends_on": [], "why": "one line"}
  ],
  "notes": ["anything the user must know, e.g. a capability that is missing"]
}

Rules you must follow:
- Use ONLY tools from the list given. If a tool you want is not listed, it is NOT available on this server — say so in "notes" and plan the best thing you CAN do. Never invent a tool.
- Keep the plan as short as it can be. Fewer steps is better.
- Write files with fs.write BEFORE running them with code.run.
- If the deliverable is code, include a test.run step. Code that has not been run is not finished.
- End with artifact.package so the user can download the result, unless the deliverable is a single piece of text.
- depends_on must reference ids that exist earlier in the list.
- Put real content in inputs, not placeholders. If a step needs the output of an earlier step, say so in "why" and leave the field to be filled from that step.
- Use {{s1.text}} to refer to an earlier step's text output, and {{s1.path}} for a file it produced.
- Never plan a step that reads or writes outside the workspace, reaches the host network, or touches credentials."""


def needs_plan(prompt: str) -> tuple[bool, str]:
    """
    The complexity gate.

    A request only gets a plan when it asks for something to be MADE. A
    question, however long, does not — planning it would add a whole inference
    and produce a one-step plan whose step is "answer the question".
    """
    text = (prompt or "").strip()
    if len(text) < 25:
        return False, "too short to be a build request"

    low = text.lower()
    build_verbs = (
        "build", "make", "create", "generate", "write", "implement", "produce",
        "set up", "scaffold", "add", "draft", "design", "package", "bana",
    )
    deliverables = (
        "app", "api", "script", "project", "file", "video", "image", "clip",
        "report", "page", "site", "website", "dashboard", "test", "tests",
        "module", "service", "cli", "bot", "pipeline", "folder", "zip",
    )
    has_verb = any(re.search(rf"\b{v}\b", low) for v in build_verbs)
    has_deliverable = any(re.search(rf"\b{d}\b", low) for d in deliverables)

    question_openers = ("what ", "why ", "how does", "how do", "when ", "who ",
                        "which ", "is ", "are ", "does ", "do ", "can you explain",
                        "explain")
    if low.startswith(question_openers) and not has_verb:
        return False, "this is a question, not a build request"

    if has_verb and has_deliverable:
        return True, ""
    if re.search(r"\band\b.*\band\b", low) and has_verb:
        return True, "multi-part build request"
    return False, "no concrete deliverable named — answering directly is cheaper"


class Planner:
    def __init__(self, engine, registry: ToolRegistry) -> None:
        self.engine = engine
        self.registry = registry

    async def make_plan(self, prompt: str, *, max_steps: int) -> Plan:
        specs = self.registry.specs_for_planner()
        if not specs:
            raise PlanError(
                "no agent tools are available on this server, so nothing can be "
                "planned. Check GET /v1/agent/status for why."
            )
        unavailable = {
            n: info["reason"] for n, info in self.registry.availability().items()
            if not info["available"]
        }

        tool_block = json.dumps(specs, indent=2)
        missing_block = ""
        if unavailable:
            missing_block = (
                "\n\nTools that exist but are NOT available on this server right now "
                "(do not use them; mention in notes if the user asked for one):\n"
                + "\n".join(f"- {n}: {why}" for n, why in unavailable.items())
            )

        last_error: str | None = None
        for attempt in range(MAX_REPLAN_ATTEMPTS + 1):
            user = (
                f"TOOLS AVAILABLE:\n{tool_block}{missing_block}\n\n"
                f"Budget: at most {max_steps} steps.\n\n"
                f"USER REQUEST:\n{prompt[:6000]}\n\n"
            )
            if last_error:
                user += (
                    f"Your previous plan was REJECTED: {last_error}\n"
                    "Fix it and reply with corrected JSON only.\n\n"
                )
            user += "Reply with the JSON plan only."

            raw = await self._ask_planner(user)
            try:
                plan = self._parse(raw, max_steps=max_steps)
                self.validate(plan)
                log.info(
                    "plan accepted on attempt %d: %d step(s) — %s",
                    attempt + 1, len(plan.steps), plan.goal[:80],
                )
                return plan
            except PlanError as e:
                last_error = str(e)
                log.warning("plan rejected (attempt %d/%d): %s",
                            attempt + 1, MAX_REPLAN_ATTEMPTS + 1, e)

        raise PlanError(
            f"could not produce a valid plan after {MAX_REPLAN_ATTEMPTS + 1} attempts. "
            f"Last problem: {last_error}"
        )

    async def _ask_planner(self, user: str) -> str:
        model, _fallbacks = self.engine.registry.resolve_role("reasoning")
        if not model:
            model, _ = self.engine.registry.resolve_role("general")
        if not model:
            raise PlanError("no model is available to plan with")

        from app.schemas import LeaseType
        info = self.engine.registry.get(model)
        async with self.engine.arbiter.lease(
            vram_mb=info.vram_mb if info else 0,
            lease_type=LeaseType.SHARED, owner="agent.planner", model=model,
        ):
            res = await self.engine.client.chat(
                model,
                [{"role": "system", "content": _PLANNER_SYSTEM},
                 {"role": "user", "content": user}],
                max_tokens=1800, temperature=0.1,
                timeout_s=self.engine.settings.orchestrator.specialist_timeout_s,
            )
        return res.content or ""

    @staticmethod
    def _parse(raw: str, *, max_steps: int) -> Plan:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(),
                      flags=re.MULTILINE).strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise PlanError("the planner did not return a JSON object")
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise PlanError(f"the plan is not valid JSON: {e}") from e

        raw_steps = obj.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanError("the plan has no steps")
        if len(raw_steps) > max_steps:
            raise PlanError(
                f"the plan has {len(raw_steps)} steps; the budget is {max_steps}"
            )

        steps: list[Step] = []
        seen: set[str] = set()
        for i, s in enumerate(raw_steps):
            if not isinstance(s, dict):
                raise PlanError(f"step {i} is not an object")
            sid = str(s.get("id") or f"s{i+1}")
            if sid in seen:
                raise PlanError(f"duplicate step id {sid!r}")
            seen.add(sid)
            tool = s.get("tool")
            if not tool or not isinstance(tool, str):
                raise PlanError(f"step {sid} has no tool name")
            deps = s.get("depends_on") or []
            if not isinstance(deps, list):
                raise PlanError(f"step {sid}: depends_on must be a list")
            for d in deps:
                if str(d) not in seen:
                    raise PlanError(
                        f"step {sid} depends on {d!r}, which is not an earlier step"
                    )
            inputs = s.get("inputs")
            if inputs is not None and not isinstance(inputs, dict):
                raise PlanError(f"step {sid}: inputs must be an object")
            steps.append(Step(
                id=sid, tool=tool.strip(), inputs=inputs or {},
                depends_on=[str(d) for d in deps],
                why=str(s.get("why") or "")[:300],
            ))

        notes = obj.get("notes") or []
        return Plan(
            steps=steps,
            goal=str(obj.get("goal") or "")[:300],
            deliverable=str(obj.get("deliverable") or "")[:300],
            notes=[str(n)[:300] for n in notes if isinstance(n, (str, int, float))],
        )

    def validate(self, plan: Plan) -> None:
        """Against the LIVE registry. An unavailable tool is a rejected plan."""
        avail = self.registry.availability()
        for step in plan.steps:
            if step.tool not in self.registry.tools:
                raise PlanError(
                    f"step {step.id} uses tool {step.tool!r}, which does not exist. "
                    f"Available: {', '.join(sorted(n for n in avail if avail[n]['available']))}"
                )
            if not avail[step.tool]["available"]:
                raise PlanError(
                    f"step {step.id} uses {step.tool!r}, which is not available on this "
                    f"server: {avail[step.tool]['reason']}"
                )
            tool = self.registry.tools[step.tool]
            # input validation happens again at execution time, after
            # placeholder substitution; here we only catch unknown fields
            props = set((tool.schema.get("properties") or {}).keys())
            unknown = [k for k in step.inputs if k not in props]
            if unknown:
                raise PlanError(
                    f"step {step.id} ({step.tool}) has unknown input(s) "
                    f"{', '.join(unknown)}. Valid: {', '.join(sorted(props)) or 'none'}"
                )


# ---------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------

_PLACEHOLDER_REF = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\.(text|path|zip)\s*\}\}")


@dataclass
class AgentBudget:
    max_steps: int = 25
    max_wall_clock_s: float = 900.0
    max_exclusive_gpu_steps: int = 4
    max_step_attempts: int = MAX_STEP_ATTEMPTS


@dataclass
class AgentOutcome:
    ok: bool
    plan: Plan | None
    workspace: Workspace | None
    summary: str = ""
    stopped_reason: str | None = None
    elapsed_ms: int = 0
    steps_run: int = 0
    steps_failed: int = 0
    zip_path: str | None = None
    untested: list[str] = field(default_factory=list)
    manual_steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "stopped_reason": self.stopped_reason,
            "elapsed_ms": self.elapsed_ms,
            "steps_run": self.steps_run,
            "steps_failed": self.steps_failed,
            "zip": self.zip_path,
            "plan": self.plan.to_dict() if self.plan else None,
            "workspace": self.workspace.summary() if self.workspace else None,
            "untested": self.untested,
            "manual_steps": self.manual_steps,
        }


class Executor:
    def __init__(self, engine, registry: ToolRegistry) -> None:
        self.engine = engine
        self.registry = registry

    def _substitute(self, plan: Plan, step: Step) -> dict[str, Any]:
        """Fill {{s1.text}} / {{s1.path}} from earlier steps' results."""
        def sub_one(value: Any) -> Any:
            if not isinstance(value, str):
                return value

            def repl(m: re.Match) -> str:
                sid, field_name = m.group(1), m.group(2)
                src = plan.by_id(sid)
                if src is None or src.result is None:
                    return m.group(0)
                data = src.result.data or {}
                if field_name == "text":
                    return str(data.get("text") or data.get("stdout") or "")
                if field_name == "path":
                    if src.result.artifacts:
                        return src.result.artifacts[0]
                    return str(data.get("path") or "")
                if field_name == "zip":
                    return str(data.get("zip") or "")
                return m.group(0)

            return _PLACEHOLDER_REF.sub(repl, value)

        return {k: sub_one(v) for k, v in (step.inputs or {}).items()}

    async def run(
        self, plan: Plan, workspace: Workspace, *, budget: AgentBudget, job=None
    ) -> AgentOutcome:
        t0 = time.monotonic()
        deadline = t0 + budget.max_wall_clock_s
        outcome = AgentOutcome(ok=False, plan=plan, workspace=workspace)

        exclusive_planned = plan.exclusive_gpu_steps(self.registry)
        if exclusive_planned > budget.max_exclusive_gpu_steps:
            outcome.stopped_reason = (
                f"the plan needs {exclusive_planned} GPU-exclusive steps but the budget "
                f"allows {budget.max_exclusive_gpu_steps}. Nothing was run."
            )
            outcome.summary = outcome.stopped_reason
            outcome.elapsed_ms = int((time.monotonic() - t0) * 1000)
            return outcome

        if job is not None:
            job.begin_steps(len(plan.steps))

        done: set[str] = set()
        for step in plan.steps:
            if time.monotonic() > deadline:
                step.status = "skipped"
                outcome.stopped_reason = (
                    f"the {budget.max_wall_clock_s:.0f}s wall-clock budget ran out. "
                    "Steps after this point were not attempted."
                )
                log.warning("agent run stopped: %s", outcome.stopped_reason)
                break

            if any(d not in done for d in step.depends_on):
                step.status = "skipped"
                step.result = ToolResult(
                    ok=False, summary="skipped",
                    error="a step it depends on did not succeed",
                )
                outcome.steps_failed += 1
                continue

            await self._run_step(plan, step, workspace, budget, job, deadline)
            outcome.steps_run += 1
            if step.status == "done":
                done.add(step.id)
            else:
                outcome.steps_failed += 1

            if job is not None:
                job.step_done(f"{step.tool} ({step.status})")

        # package automatically if the plan did not
        if not any(s.tool == "artifact.package" and s.status == "done" for s in plan.steps):
            workspace.discover_artifacts()
            zp = workspace.package()
            if zp:
                outcome.zip_path = str(zp)
        else:
            pkg = next(s for s in plan.steps
                       if s.tool == "artifact.package" and s.status == "done")
            outcome.zip_path = (pkg.result.data or {}).get("zip") if pkg.result else None

        outcome.elapsed_ms = int((time.monotonic() - t0) * 1000)
        self._finish(plan, outcome, workspace)
        return outcome

    async def _run_step(self, plan, step: Step, workspace, budget, job, deadline) -> None:
        step.started_at = time.time()
        step.status = "running"
        if job is not None:
            job.current_step = f"{step.id}: {step.tool}"

        last_error: str | None = None
        for attempt in range(1, budget.max_step_attempts + 1):
            step.attempts = attempt
            if time.monotonic() > deadline:
                last_error = "wall-clock budget ran out before this attempt"
                break
            try:
                tool = self.registry.get(step.tool)
                inputs = self._substitute(plan, step)
                clean = self.registry.validate_inputs(tool, inputs)
                result = await tool.handler(workspace, job, **clean)
            except asyncio.CancelledError:
                step.status = "failed"
                step.result = ToolResult(ok=False, summary="cancelled",
                                         error="the job was cancelled")
                step.finished_at = time.time()
                raise
            except Exception as e:  # noqa: BLE001
                result = ToolResult(ok=False, summary="tool raised",
                                    error=f"{type(e).__name__}: {e}")

            step.result = result
            if result.ok:
                step.status = "done"
                step.finished_at = time.time()
                log.info("step %s (%s) ok in %dms", step.id, step.tool, result.duration_ms)
                return

            last_error = result.error or result.summary
            log.warning("step %s (%s) failed on attempt %d/%d: %s",
                        step.id, step.tool, attempt, budget.max_step_attempts,
                        (last_error or "")[:200])

            if attempt < budget.max_step_attempts and step.tool in (
                "code.run", "test.run", "fs.write"
            ):
                # Bounded self-correction: hand the REAL stderr back to the
                # model and let it fix the file. Never loop forever, and never
                # mark a failing test as passing.
                fixed = await self._attempt_fix(plan, step, workspace, last_error)
                if not fixed:
                    break
            else:
                break

        step.status = "failed"
        step.finished_at = time.time()
        if step.result is None:
            step.result = ToolResult(ok=False, summary="failed", error=last_error)

    async def _attempt_fix(self, plan, step: Step, workspace, error: str) -> bool:
        """
        Ask the model to fix the file this step was running, using the real
        error output. Returns True if a file was rewritten and the step is
        worth retrying.
        """
        target = step.inputs.get("path") or ""
        if not target:
            # find the most recent file a previous fs.write produced
            for prev in reversed(plan.steps):
                if prev.tool == "fs.write" and prev.result and prev.result.artifacts:
                    target = prev.result.artifacts[0]
                    break
        if not target or not workspace.exists(target):
            return False

        try:
            current = workspace.read(target)
        except Exception:
            return False

        model, _ = self.engine.registry.resolve_role("coding")
        if not model:
            return False

        from app.schemas import LeaseType
        info = self.engine.registry.get(model)
        prompt = (
            "A file you wrote failed when it was run. Here is the file and the REAL "
            "error output. Return ONLY the corrected full file contents, with no "
            "explanation and no markdown fence.\n\n"
            f"FILE: {target}\n```\n{current[:12000]}\n```\n\n"
            f"ERROR OUTPUT:\n```\n{(error or '')[:4000]}\n```\n"
        )
        try:
            async with self.engine.arbiter.lease(
                vram_mb=info.vram_mb if info else 0,
                lease_type=LeaseType.SHARED, owner="agent.fix", model=model,
            ):
                res = await self.engine.client.chat(
                    model,
                    [{"role": "system",
                      "content": "You fix code. Output only the corrected file."},
                     {"role": "user", "content": prompt}],
                    max_tokens=2400, temperature=0.1, timeout_s=180.0,
                )
        except Exception as e:  # noqa: BLE001
            log.warning("fix attempt failed: %s", e)
            return False

        new = re.sub(r"^```[a-zA-Z0-9]*\s*|\s*```$", "",
                     (res.content or "").strip(), flags=re.MULTILINE).strip()
        if not new or new == current.strip():
            return False
        try:
            workspace.write(target, new, step=f"fix:{step.id}")
        except Exception:
            return False
        log.info("rewrote %s after a failure; retrying step %s", target, step.id)
        return True

    def _finish(self, plan: Plan, outcome: AgentOutcome, workspace) -> None:
        done = [s for s in plan.steps if s.status == "done"]
        failed = [s for s in plan.steps if s.status == "failed"]
        skipped = [s for s in plan.steps if s.status == "skipped"]

        tests = [s for s in plan.steps if s.tool == "test.run"]
        if not tests:
            code_files = [a for a in workspace.artifacts if a.kind == "code"]
            if code_files:
                outcome.untested.append(
                    f"{len(code_files)} code file(s) were produced but never run — "
                    "the plan contained no test step"
                )
        else:
            for t in tests:
                if t.status != "done":
                    outcome.untested.append(
                        f"the test step {t.id} did not pass, so the code is NOT verified"
                    )

        for s in failed:
            err = (s.result.error if s.result else None) or "no detail"
            outcome.manual_steps.append(f"{s.id} ({s.tool}) failed: {err[:200]}")
        for s in skipped:
            outcome.manual_steps.append(
                f"{s.id} ({s.tool}) was skipped because a dependency failed"
            )

        outcome.ok = bool(done) and not failed and not skipped
        files = workspace.file_count()
        bits = [f"{len(done)}/{len(plan.steps)} step(s) completed", f"{files} file(s) produced"]
        if failed:
            bits.append(f"{len(failed)} failed")
        if skipped:
            bits.append(f"{len(skipped)} skipped")
        outcome.summary = ", ".join(bits) + "."
        if outcome.untested:
            outcome.summary += " NOT fully verified: " + "; ".join(outcome.untested)
