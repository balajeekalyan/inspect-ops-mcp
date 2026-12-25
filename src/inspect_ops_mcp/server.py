"""MCP server exposing Inspect AI eval operations as typed tools.

Tools
    list_tasks         discover tasks in INSPECT_OPS_TASK_PATHS (and registered packages)
    describe_task      load one task: sample count, solver, scorer, sandbox, limits
    start_eval         launch `inspect eval` in the background; returns a task-shaped handle
    get_status         poll a launched run (MCP Task fields + progress)
    list_runs          recent runs launched through this server
    cancel_eval        stop a run, letting Inspect write a 'cancelled' log
    get_results        per-sample scores, tokens and cost for a run or any .eval log
    compare_runs       paired per-sample deltas with bootstrap CI and permutation p-value
    get_sample_transcript  one sample's messages, scores and error

Expensive launches are gated: start_eval estimates cost from earlier runs of the
same task and asks the user (MCP elicitation) before spending above a threshold.
"""


import os
from functools import partial
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

import anyio
from inspect_ai import list_tasks as inspect_list_tasks
from inspect_ai.log import read_eval_log_sample
from mcp.server.apps import Apps
from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context, Elicit, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .costs import estimate_cost, load_costs
from .logs import (
    default_score_key,
    mean_tokens_per_sample,
    metrics,
    per_sample_means,
    read_header,
    retry_locked,
    sample_rows,
)
from .probe import probe_task
from .stats import paired_compare
from .store import LaunchSpec, RunStore

DASHBOARD_URI = "ui://inspect-ops/dashboard.html"

INSTRUCTIONS = """\
Operate Inspect AI evaluations. Typical flow: list_tasks -> describe_task -> start_eval
(returns a run id) -> poll get_status every pollInterval ms until status is completed, failed
or cancelled -> get_results -> compare_runs against a baseline -> get_sample_transcript
to debug individual samples. Runs execute in the background and survive restarts of this
server. get_results/compare_runs also accept paths to existing Inspect .eval logs.
Prefer a small `limit` for smoke tests before launching full runs."""


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


class LaunchConfirmation(BaseModel):
    proceed: bool = Field(description="Launch this eval now?")


def build_server(settings: Settings | None = None) -> MCPServer:
    settings = settings or Settings.from_env()
    store = RunStore(settings.home, log_roots=[*settings.task_paths, *settings.log_paths])
    costs = load_costs(settings.model_cost_config)
    launch_cwd = settings.task_paths[0]

    apps = Apps()
    apps.add_html_resource(
        DASHBOARD_URI,
        resources.files("inspect_ops_mcp").joinpath("dashboard.html").read_text(),
        title="Inspect eval dashboard",
        prefers_border=True,
    )

    # Set all four hints on every tool: clients fall back to pessimistic defaults for missing ones,
    # and some directories reject the tool.
    reads_local = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    # Log refs may be s3://, gs:// or az:// URIs, so these can reach remote storage.
    reads_logs = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)
    # Loading a task runs its Python code and may download (and cache) its dataset.
    loads_task = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True)

    def check_code_spec(spec: str, kind: str) -> None:
        """Task and solver specs load Python code: only allow files inside INSPECT_OPS_TASK_PATHS,
        or registry names (e.g. 'inspect_evals/gsm8k') that resolve to installed packages."""
        if not spec.strip() or spec.lstrip().startswith("-"):
            raise ToolError(f"invalid {kind}: {spec!r}")
        file_part = spec.split("@", 1)[0]
        p = Path(file_part).expanduser()
        candidate = p if p.is_absolute() else launch_cwd / p
        looks_like_path = (p.is_absolute() or ".." in p.parts or "\\" in file_part
                           or p.suffix in (".py", ".ipynb", ".yaml", ".yml") or candidate.exists())
        if looks_like_path:
            resolved = candidate.resolve()
            if not any(resolved.is_relative_to(root) for root in settings.task_paths):
                raise ToolError(
                    f"{kind} {spec!r} is outside INSPECT_OPS_TASK_PATHS ({', '.join(map(str, settings.task_paths))})")

    def check_model(model: str) -> None:
        if not model.strip() or model.lstrip().startswith("-"):
            raise ToolError(f"invalid model: {model!r}")

    async def thread(fn, *args, **kwargs):
        return await anyio.to_thread.run_sync(partial(fn, *args, **kwargs))

    # ------------------------------------------------------------------ discovery
    def list_tasks(
        filter: Annotated[str | None, Field(description="Case-insensitive substring to match task names/files")] = None,
    ) -> dict[str, Any]:
        """List Inspect tasks available to start_eval. Each `spec` can be passed as start_eval's `task`."""
        found: list[dict[str, Any]] = []
        for root in settings.task_paths:
            for info in inspect_list_tasks(root_dir=root):
                rel = os.path.relpath(root / info.file, launch_cwd)  # launches run in launch_cwd
                spec = f"{rel}@{info.name}"
                found.append({"spec": spec, "name": info.name, "file": info.file, "root": str(root),
                              "attribs": _jsonable(info.attribs)})
        for pkg in settings.task_packages:
            found.extend(_package_tasks(pkg))
        if filter:
            f = filter.lower()
            found = [t for t in found if f in t["spec"].lower()]
        return {"tasks": found, "count": len(found)}

    async def describe_task(
        task: Annotated[str, Field(description="Task spec from list_tasks, e.g. 'evals/gsm8k.py@gsm8k' or 'inspect_evals/gsm8k'")],
        task_args: Annotated[dict[str, Any] | None, Field(description="Task parameters (-T)")] = None,
    ) -> dict[str, Any]:
        """Load a task and report its sample count, solver, scorer, sandbox and limits."""
        check_code_spec(task, "task")
        infos = await thread(probe_task, task, task_args, launch_cwd)
        return {"task": task, "variants": infos}

    # ------------------------------------------------------------------ launch
    def _history_tokens(task_name: str, model: str) -> tuple[tuple[float, float] | None, str | None]:
        """Mean (input, output) tokens per sample-epoch from the newest finished run of this task."""
        fallback: tuple[tuple[float, float], str] | None = None
        for run_id in store.list_run_ids()[:200]:
            try:
                log = store.log_file(run_id)
                if not log:
                    continue
                h = read_header(log)
                if h.eval.task.split("/")[-1] != task_name.split("/")[-1] or h.status != "success":
                    continue
                tps = mean_tokens_per_sample(sample_rows(log, costs))
                if tps is None:
                    continue
                if h.eval.model == model:
                    return tps, run_id
                fallback = fallback or (tps, run_id)
            except Exception:
                continue
        return (fallback[0], fallback[1]) if fallback else (None, None)

    # Launch gating runs as two Resolve(...) dependencies so the SDK picks the right transport for the
    # confirmation question: a mid-call `elicitation/create` on <=2025-11-25 connections, and an
    # InputRequiredResult round-trip on >=2026-07-28 ones. Resolvers re-run on every round; the
    # user's answer is carried in request_state, so each launch is asked about once.
    async def launch_plan(
        task: str, model: str, epochs: int | None, limit: int | None, task_args: dict[str, Any] | None
    ) -> dict[str, Any]:
        check_code_spec(task, "task")  # before probe_task runs the task's code
        check_model(model)
        infos = await thread(probe_task, task, task_args, launch_cwd)
        if not infos:
            raise ValueError(f"no tasks found for {task!r}")
        task_epochs = epochs or max(int(i.get("epochs") or 1) for i in infos)
        n_samples = sum(min(i["samples"], limit) if limit else i["samples"] for i in infos)
        sample_epochs = n_samples * task_epochs
        tps, basis_run = await thread(_history_tokens, infos[0]["name"], model)
        est = estimate_cost(model, sample_epochs, tps, costs)
        return {
            "samples": n_samples, "epochs": task_epochs, "sample_epochs": sample_epochs,
            "estimated_cost_usd": None if est is None else round(est, 2),
            "tokens_per_sample": None if tps is None else {"input": round(tps[0]), "output": round(tps[1])},
            "basis": f"token usage of {basis_run}" if basis_run else "no earlier finished run of this task",
            "priced": model in costs,
        }

    def _confirm_prompt(task: str, model: str, plan: dict[str, Any]) -> str:
        est = plan["estimated_cost_usd"]
        cost_text = f"about ${est:,.2f}" if est is not None else "an unknown amount (no price or token history)"
        cap_text = ""
        if est is None and settings.max_usd is not None:
            cap_text = (f" The ${settings.max_usd:,.2f} spending cap (INSPECT_OPS_MAX_USD) can't be checked "
                        "without an estimate.")
        return (f"Launch {task} on {model}? This will cost {cost_text} across {plan['samples']} samples "
                f"x {plan['epochs']} epochs = {plan['sample_epochs']} sample-epochs.{cap_text} Proceed?")

    def _blocked_hint(plan: dict[str, Any]) -> str:
        """What to do about a gated launch when the client can't show a confirmation form."""
        if not settings.require_elicitation:
            return "Show this estimate to the user; if they approve, call start_eval again with confirm=true."
        smaller = "use a smaller `limit`, or "
        if plan["estimated_cost_usd"] is not None:
            threshold = f"raise INSPECT_OPS_CONFIRM_ABOVE_USD (now {settings.confirm_above_usd:g})"
        elif settings.max_usd is not None:
            smaller = ""  # with a cap and no estimate, launches of any size are gated
            threshold = ("make the cost estimable (a price for this model in INSPECT_OPS_MODEL_COSTS and one "
                         "finished run of the task), or unset INSPECT_OPS_MAX_USD")
        else:
            threshold = f"raise INSPECT_OPS_CONFIRM_ABOVE_SAMPLES (now {settings.confirm_above_samples})"
        return ("Not launched. This launch needs approval through a confirmation form (MCP elicitation), which this "
                "client does not support. Approval given in chat can't be used, and calling again with confirm=true "
                "will be blocked too, so don't offer to retry. Tell the user their options: "
                f"{smaller}change this server's environment settings themselves and restart it: {threshold}, or set "
                "INSPECT_OPS_REQUIRE_ELICITATION=0 to accept approval given in chat. These settings are the user's "
                "spending controls: do not change them yourself.")

    confirm_description = (
        "Has no effect on this server: gated launches can only be approved by the user in a confirmation form."
        if settings.require_elicitation else
        "Pre-approve the cost gate for clients without elicitation support. Only set after a human approved the estimate."
    )

    def launch_approval(
        ctx: Context, task: str, model: str, confirm: bool,
        plan: Annotated[dict[str, Any], Resolve(launch_plan)],
    ) -> str | Elicit[LaunchConfirmation]:
        est = plan["estimated_cost_usd"]
        if est is not None and settings.max_usd is not None and est > settings.max_usd:
            return "refused"
        # With a hard cap set, a launch whose cost can't be estimated could exceed it unseen, so a
        # human has to approve it whatever its size.
        needs = (est is not None and est > settings.confirm_above_usd) or (
            est is None and (plan["sample_epochs"] > settings.confirm_above_samples or settings.max_usd is not None))
        if not needs:
            return "not_required"
        caps = ctx.client_capabilities
        if caps is not None and caps.elicitation is not None:
            return Elicit(_confirm_prompt(task, model, plan), LaunchConfirmation)
        if confirm and not settings.require_elicitation:
            return "confirm_flag"
        return "confirmation_required"

    async def start_eval(
        task: Annotated[str, Field(description="Task spec from list_tasks")],
        model: Annotated[str, Field(description="Inspect model, e.g. 'anthropic/claude-sonnet-4-5'")],
        plan: Annotated[dict[str, Any], Resolve(launch_plan)],
        approval: Annotated[ElicitationResult[LaunchConfirmation], Resolve(launch_approval)],
        scaffold: Annotated[str | None, Field(description="Solver/agent scaffold spec to override the task's solver (--solver)")] = None,
        epochs: Annotated[int | None, Field(ge=1, description="Epochs per sample (default: task's)")] = None,
        limit: Annotated[int | None, Field(ge=1, description="Evaluate only the first N samples")] = None,
        sandbox: Annotated[str | None, Field(description="Sandbox override, e.g. 'docker' or 'docker:compose.yaml'")] = None,
        task_args: Annotated[dict[str, Any] | None, Field(description="Task parameters (-T)")] = None,
        model_args: Annotated[dict[str, Any] | None, Field(description="Model parameters (-M)")] = None,
        max_samples: Annotated[int | None, Field(ge=1, description="Max samples in parallel")] = None,
        confirm: Annotated[bool, Field(description=confirm_description)] = False,
    ) -> dict[str, Any]:
        """Launch an Inspect eval in the background and return a task handle (taskId = run id).

        Poll get_status(run_id) every `pollInterval` ms. Before launching, the cost is estimated from
        earlier runs of the task; expensive launches require the user's confirmation.
        """
        if not isinstance(approval, AcceptedElicitation):
            store.audit("declined", task=task, model=model, estimate=plan, action=approval.action)
            return {"status": "declined", "statusMessage": f"user did not approve the launch ({approval.action})",
                    "estimate": plan}
        decision = approval.data
        if isinstance(decision, LaunchConfirmation):
            if not decision.proceed:
                store.audit("declined", task=task, model=model, estimate=plan, action="proceed=false")
                return {"status": "declined", "statusMessage": "user did not approve the launch", "estimate": plan}
            decision = "elicitation"
        if decision == "refused":
            store.audit("refused", task=task, model=model, estimate=plan, reason="max_usd")
            return {"status": "refused", "estimate": plan, "statusMessage":
                    f"estimated ${plan['estimated_cost_usd']:,.2f} exceeds INSPECT_OPS_MAX_USD=${settings.max_usd:,.2f}"}
        if decision == "confirmation_required":
            store.audit("confirmation_required", task=task, model=model, estimate=plan, confirm=confirm)
            return {"status": "confirmation_required", "statusMessage": _confirm_prompt(task, model, plan),
                    "estimate": plan, "hint": _blocked_hint(plan)}

        if scaffold:
            check_code_spec(scaffold, "scaffold")
        spec = LaunchSpec(task=task, model=model, solver=scaffold, epochs=epochs, limit=limit, sandbox=sandbox,
                          task_args=task_args, model_args=model_args, max_samples=max_samples)
        price = costs.get(model)
        run_id = await thread(store.launch, spec, launch_cwd, {"estimate": plan, "approval": decision},
                              price.model_dump() if price else None)
        await anyio.sleep(0.5)
        status = await thread(store.status, run_id)
        return {**status, "estimate": plan, "approval": decision}

    # ------------------------------------------------------------------ monitor
    async def get_status(run_id: Annotated[str, Field(description="Run id returned by start_eval")]) -> dict[str, Any]:
        """Status of a launched eval: working | completed | failed | cancelled, with sample progress."""
        return await thread(store.status, run_id)

    async def list_runs(limit: Annotated[int, Field(ge=1, le=200)] = 20) -> dict[str, Any]:
        """Most recent runs launched through this server, newest first."""
        out = []
        for run_id in store.list_run_ids()[:limit]:
            try:
                s = await thread(store.status, run_id)
                out.append({k: s[k] for k in ("taskId", "status", "statusMessage", "createdAt", "task", "model")})
            except Exception as e:  # a corrupt run dir shouldn't hide the others
                out.append({"taskId": run_id, "status": "unknown", "statusMessage": str(e)})
        return {"runs": out}

    async def cancel_eval(run_id: Annotated[str, Field(description="Run id to cancel")]) -> dict[str, Any]:
        """Cancel a running eval. Completed samples are kept in a log with status 'cancelled'."""
        return await thread(store.cancel, run_id)

    # ------------------------------------------------------------------ results
    def _results(ref: str, offset: int, limit: int, only_errors: bool, sort_by: str | None) -> dict[str, Any]:
        log = store.resolve_log(ref)
        h = read_header(log)
        rows = sample_rows(log, costs)
        costs_known = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        totals = {
            "samples": len(rows),
            "errors": sum(1 for r in rows if r["error"]),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "cost_usd": round(sum(costs_known), 6) if len(costs_known) == len(rows) else None,
        }
        view = [r for r in rows if r["error"]] if only_errors else rows
        if sort_by:
            key, _, direction = sort_by.partition(":")
            def k(r: dict[str, Any]) -> Any:
                v = r["scores"].get(key) if key not in r else r[key]
                return (v is None, v if v is not None else 0)
            view = sorted(view, key=k, reverse=direction == "desc")
        return {
            "kind": "results",
            "ref": ref,
            "log_file": log,
            "status": h.status,
            "task": h.eval.task,
            "model": h.eval.model,
            "solver": h.plan.steps[0].solver if h.plan and h.plan.steps else None,
            "created": h.eval.created,
            "metrics": metrics(h),
            "totals": totals,
            "score_keys": sorted({k for r in rows for k in r["scores"]}),
            "samples": view[offset: offset + limit],
            "page": {"offset": offset, "limit": limit, "total": len(view)},
            "error": h.error.message if h.error else None,
        }

    async def get_results(
        run: Annotated[str, Field(description="Run id from start_eval, or path/URI of an Inspect .eval log")],
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=1000)] = 100,
        only_errors: bool = False,
        sort_by: Annotated[str | None, Field(description="Score key or column, optionally ':desc', e.g. 'includes:desc' or 'cost_usd:desc'")] = None,
    ) -> dict[str, Any]:
        """Aggregate metrics plus per-sample scores, tokens and cost (paged). Works on in-progress runs."""
        return await thread(_results, run, offset, limit, only_errors, sort_by)

    def _compare(a: str, b: str, score: str | None, confidence: float, n_resamples: int, top_k: int, seed: int) -> dict[str, Any]:
        la, lb = store.resolve_log(a), store.resolve_log(b)
        ha, hb = read_header(la), read_header(lb)
        ra, rb = sample_rows(la, costs), sample_rows(lb, costs)
        key = score or default_score_key(ra)
        if key is None:
            raise ValueError("run a has no scored samples")
        ma, mb = per_sample_means(ra, key), per_sample_means(rb, key)
        if not mb and score is None:
            raise ValueError(f"run b has no '{key}' scores; pass `score` explicitly (b has {default_score_key(rb)})")
        common = sorted(set(ma) & set(mb))
        if not common:
            raise ValueError("the runs share no scored sample ids; were they run on the same dataset?")
        import numpy as np
        va, vb = np.array([ma[i] for i in common]), np.array([mb[i] for i in common])
        res = paired_compare(va, vb, n_resamples=n_resamples, confidence=confidence, seed=seed)
        diffs = sorted(((float(vb[j] - va[j]), sid) for j, sid in enumerate(common)), key=lambda t: t[0])
        warnings = []
        if ha.eval.task.split("/")[-1] != hb.eval.task.split("/")[-1]:
            warnings.append(f"different tasks: {ha.eval.task} vs {hb.eval.task}")
        if ha.status != "success" or hb.status != "success":
            warnings.append(f"not both complete (a: {ha.status}, b: {hb.status})")
        only_a, only_b = len(set(ma) - set(mb)), len(set(mb) - set(ma))
        if only_a or only_b:
            warnings.append(f"{only_a} samples only in a, {only_b} only in b were excluded")
        if res.n < 30:
            warnings.append(f"only {res.n} paired samples; intervals are rough")
        significant = res.ci_low > 0 or res.ci_high < 0
        return {
            "kind": "comparison",
            "a": {"ref": a, "task": ha.eval.task, "model": ha.eval.model, "mean": res.mean_a, "epochs": ha.eval.config.epochs},
            "b": {"ref": b, "task": hb.eval.task, "model": hb.eval.model, "mean": res.mean_b, "epochs": hb.eval.config.epochs},
            "score": key,
            "n_paired": res.n,
            "delta": res.delta,
            "ci": [res.ci_low, res.ci_high],
            "confidence": res.confidence,
            "se": res.se,
            "p_value": res.p_value,
            "significant": significant,
            "b_better": res.b_better, "a_better": res.a_better, "ties": res.ties,
            "summary": (f"b - a = {res.delta:+.4f} on '{key}' ({res.confidence:.0%} CI [{res.ci_low:+.4f}, {res.ci_high:+.4f}], "
                        f"p={res.p_value:.4f}, n={res.n}); " + ("significant" if significant else "not significant")),
            "biggest_regressions": [{"id": s, "delta": d} for d, s in diffs[:top_k] if d < 0],
            "biggest_improvements": [{"id": s, "delta": d} for d, s in reversed(diffs[-top_k:]) if d > 0],
            "method": "per-sample scores averaged over epochs, paired by sample id; percentile bootstrap CI over "
                      "samples; two-sided paired sign-flip permutation p-value",
            "warnings": warnings,
        }

    async def compare_runs(
        a: Annotated[str, Field(description="Baseline: run id or .eval log path")],
        b: Annotated[str, Field(description="Candidate: run id or .eval log path")],
        score: Annotated[str | None, Field(description="Score key (see get_results.score_keys); default: first scorer")] = None,
        confidence: Annotated[float, Field(gt=0.5, lt=1)] = 0.95,
        n_resamples: Annotated[int, Field(ge=1000, le=200_000)] = 10_000,
        top_k: Annotated[int, Field(ge=0, le=100)] = 10,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Paired per-sample comparison of two runs (b - a): mean delta, bootstrap CI, p-value, and the
        samples that changed most. Use it to decide whether a model/scaffold change really helped."""
        return await thread(_compare, a, b, score, confidence, n_resamples, top_k, seed)

    def _transcript(run: str, sample_id: str, epoch: int, max_chars: int) -> dict[str, Any]:
        log = store.resolve_log(run)
        sid: str | int = int(sample_id) if sample_id.isdigit() else sample_id
        try:
            s = retry_locked(read_eval_log_sample, log, id=sid, epoch=epoch)
        except Exception:
            s = retry_locked(read_eval_log_sample, log, id=sample_id, epoch=epoch)
        budget = max_chars
        messages = []
        for m in s.messages:
            text = m.text or ""
            if len(text) > budget:
                text = text[: max(budget, 0)] + f"... [truncated {len(text) - budget} chars]"
            budget -= len(text)
            msg: dict[str, Any] = {"role": m.role, "text": text}
            calls = getattr(m, "tool_calls", None)
            if calls:
                msg["tool_calls"] = [{"function": c.function, "arguments": c.arguments} for c in calls]
            if m.role == "tool":
                msg["function"] = getattr(m, "function", None)
                if getattr(m, "error", None):
                    msg["error"] = m.error.message
            messages.append(msg)
        return {
            "id": s.id, "epoch": s.epoch,
            "input": s.input if isinstance(s.input, str) else f"[{len(s.input)} messages]",
            "target": s.target,
            "output": s.output.completion[:4000] if s.output else None,
            "scores": {k: {"value": v.value, "answer": v.answer, "explanation": v.explanation}
                       for k, v in (s.scores or {}).items()},
            "error": None if s.error is None else {"message": s.error.message, "traceback": s.error.traceback[-3000:]},
            "limit": None if s.limit is None else s.limit.model_dump(mode="json"),
            "model_usage": _jsonable(s.model_usage),
            "messages": messages,
            "metadata": _jsonable(s.metadata),
        }

    async def get_sample_transcript(
        run: Annotated[str, Field(description="Run id or .eval log path")],
        sample_id: Annotated[str, Field(description="Sample id (as in get_results)")],
        epoch: Annotated[int, Field(ge=1)] = 1,
        max_chars: Annotated[int, Field(ge=1000, le=500_000, description="Total message text budget")] = 40_000,
    ) -> dict[str, Any]:
        """One sample's conversation, tool calls, scores (with explanations) and any error, for debugging."""
        return await thread(_transcript, run, sample_id, epoch, max_chars)

    # ------------------------------------------------------------------ wire up
    apps.tool(resource_uri=DASHBOARD_URI, annotations=reads_logs)(get_results)
    apps.tool(resource_uri=DASHBOARD_URI, annotations=reads_logs)(compare_runs)

    server = MCPServer(name="inspect-ops", title="Inspect Eval Ops", version=__version__,
                       instructions=INSTRUCTIONS, extensions=[apps])
    server.add_tool(list_tasks, annotations=reads_local)
    server.add_tool(describe_task, annotations=loads_task)
    server.add_tool(start_eval, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                                            idempotentHint=False, openWorldHint=True))
    server.add_tool(get_status, annotations=reads_local)
    server.add_tool(list_runs, annotations=reads_local)
    server.add_tool(cancel_eval, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True,
                                                             idempotentHint=True, openWorldHint=False))
    server.add_tool(get_sample_transcript, annotations=reads_logs)
    server.store = store  # type: ignore[attr-defined]  # for tests
    return server


def _package_tasks(package: str) -> list[dict[str, Any]]:
    """Tasks registered by an installed package (e.g. inspect_evals) via Inspect's registry."""
    import importlib

    from ._compat import registry_find, registry_info

    try:
        importlib.import_module(f"{package}._registry")
    except ImportError:
        try:
            importlib.import_module(package)
        except ImportError:
            return []
    out = []
    for obj in registry_find(lambda i: i.type == "task" and i.name.startswith(f"{package}/")):
        info = registry_info(obj)
        out.append({"spec": info.name, "name": info.name, "file": None, "root": package, "attribs": {}})
    return out


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Inspect Eval Ops MCP server")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
