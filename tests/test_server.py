"""End-to-end: a real MCP client talks to the server, which launches real `inspect eval` runs
of examples/toy_tasks.py against the offline toy/ model."""

import json
import time

import anyio
import pytest
from mcp import Client
from mcp_types import ElicitResult

from inspect_ops_mcp.server import build_server

pytestmark = pytest.mark.anyio

TASK = "toy_tasks.py@toy_qa"


def data(result) -> dict:
    assert not result.is_error, result.content[0].text
    sc = result.structured_content
    if sc is not None:
        return sc.get("result", sc) if "result" in sc and len(sc) == 1 else sc
    return json.loads(result.content[0].text)


async def wait_done(client: Client, run_id: str, timeout: float = 120) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = data(await client.call_tool("get_status", {"run_id": run_id}))
        if st["status"] != "working":
            return st
        await anyio.sleep(0.5)
    raise TimeoutError(f"{run_id} still running: {st}")


async def run_eval(client: Client, **args) -> dict:
    st = data(await client.call_tool("start_eval", {"task": TASK, "model": "toy/a", **args}))
    assert st["status"] == "working", st
    return await wait_done(client, st["taskId"])


async def test_tools_and_dashboard_are_advertised(settings):
    async with Client(build_server(settings)) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"list_tasks", "start_eval", "get_status", "get_results", "compare_runs",
                "cancel_eval", "get_sample_transcript"} <= names
        ui = {t.name: t.meta["ui"]["resourceUri"] for t in (await c.list_tools()).tools if t.meta}
        assert ui == dict.fromkeys(["get_results", "compare_runs", "compare_many"], "ui://inspect-ops/dashboard.html")
        html = await c.read_resource("ui://inspect-ops/dashboard.html")
        assert "ui/initialize" in html.contents[0].text
        assert "Waiting for eval results\u2026" in html.contents[0].text  # decoded as UTF-8 on Windows too


async def test_every_tool_sets_all_four_hints(settings):
    async with Client(build_server(settings)) as c:
        hints = {}
        for t in (await c.list_tools()).tools:
            a = t.annotations.model_dump(by_alias=True)
            hints[t.name] = tuple(a[k] for k in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"))
    assert hints == {
        "list_tasks": (True, False, True, False),
        "describe_task": (False, False, True, True),
        "plan_eval": (False, False, True, True),
        "start_eval": (False, False, False, True),
        "get_status": (True, False, True, False),
        "list_runs": (True, False, True, False),
        "cancel_eval": (False, True, True, False),
        "get_results": (True, False, True, True),
        "compare_runs": (True, False, True, True),
        "compare_many": (True, False, True, True),
        "get_sample_transcript": (True, False, True, True),
    }


async def test_start_eval_schema_hides_injected_params(settings):
    async with Client(build_server(settings)) as c:
        tool = next(t for t in (await c.list_tools()).tools if t.name == "start_eval")
        props = set(tool.input_schema["properties"])
        assert {"task", "model", "scaffold", "epochs", "limit", "sandbox", "confirm"} <= props
        assert not props & {"plan", "approval", "ctx"}
        assert set(tool.input_schema["required"]) == {"task", "model"}


async def test_stdio_entrypoint(settings, tmp_path):
    import os
    import shutil

    from mcp import StdioServerParameters

    import sysconfig

    # The scripts dir isn't always on PATH (e.g. --user installs, Microsoft Store Python).
    scripts = [sysconfig.get_path("scripts"), sysconfig.get_path("scripts", f"{os.name}_user")]
    command = shutil.which("inspect-ops-mcp") or shutil.which("inspect-ops-mcp", path=os.pathsep.join(scripts))
    assert command, f"inspect-ops-mcp is not installed (looked on PATH and in {scripts})"
    params = StdioServerParameters(
        command=command,
        env={**os.environ, "INSPECT_OPS_HOME": str(tmp_path / "h"), "INSPECT_OPS_TASK_PATHS": str(settings.task_paths[0])},
    )
    async with Client(params) as c:
        tasks = data(await c.call_tool("list_tasks", {}))
        assert tasks["count"] == 1


async def test_list_and_describe(settings):
    async with Client(build_server(settings)) as c:
        tasks = data(await c.call_tool("list_tasks", {"filter": "toy"}))
        assert [t["spec"] for t in tasks["tasks"]] == [TASK]
        d = data(await c.call_tool("describe_task", {"task": TASK, "task_args": {"n": 12}}))
        assert d["variants"][0]["samples"] == 12
        assert d["variants"][0]["scorer"] == ["inspect_ai/includes"]


async def test_full_loop_launch_results_compare_transcript(settings):
    async with Client(build_server(settings)) as c:
        a = await run_eval(c, task_args={"variant": 0}, epochs=2)
        b = await run_eval(c, task_args={"variant": 1}, epochs=2)
        assert a["status"] == b["status"] == "completed"
        assert a["progress"] == {"completed": 60, "total": 60, "errors": 0}

        res = data(await c.call_tool("get_results", {"run": a["taskId"], "limit": 5, "sort_by": "includes:desc"}))
        assert res["metrics"]["includes"]["accuracy"] == pytest.approx(0.5)
        assert res["totals"]["samples"] == 60 and res["page"]["total"] == 60 and len(res["samples"]) == 5
        assert all(s["scores"]["includes"] == 1.0 for s in res["samples"])
        assert res["totals"]["cost_usd"] is None  # no price table configured

        # also accepts a raw log path
        assert data(await c.call_tool("get_results", {"run": res["log_file"]}))["task"] == "toy_qa"

        cmp = data(await c.call_tool("compare_runs", {"a": a["taskId"], "b": b["taskId"]}))
        # variant 0 hits 15/30 samples, variant 1 hits 10/30
        assert cmp["n_paired"] == 30 and cmp["delta"] == pytest.approx(10 / 30 - 15 / 30)
        assert cmp["ci"][0] <= cmp["delta"] <= cmp["ci"][1]
        assert cmp["b_better"] + cmp["a_better"] + cmp["ties"] == 30
        assert cmp["biggest_regressions"] and all(r["delta"] < 0 for r in cmp["biggest_regressions"])

        t = data(await c.call_tool("get_sample_transcript", {"run": a["taskId"], "sample_id": "q000"}))
        assert t["scores"]["includes"]["value"] == "C"
        assert [m["role"] for m in t["messages"]] == ["user", "assistant"]

        runs = data(await c.call_tool("list_runs", {}))["runs"]
        assert {r["taskId"] for r in runs} == {a["taskId"], b["taskId"]}


async def test_failed_task_reports_failure(settings):
    async with Client(build_server(settings)) as c:
        r = await c.call_tool("start_eval", {"task": "nope.py@missing", "model": "toy/a"})
        assert r.is_error  # rejected before launch: the task can't be loaded


async def test_cost_gate_without_elicitation(priced_settings):
    from dataclasses import replace

    priced_settings = replace(priced_settings, require_elicitation=False)  # opt in to the confirm=true fallback
    async with Client(build_server(priced_settings)) as c:
        # cheap model: no history yet -> estimate unknown; 5 samples is under the sample threshold
        cheap = await run_eval(c, model="toy/cheap", limit=5)
        assert cheap["status"] == "completed", cheap
        res = data(await c.call_tool("get_results", {"run": cheap["taskId"]}))
        assert res["totals"]["cost_usd"] == pytest.approx(5 * 152 * 0.1 / 1e6)

        # pricey model: history gives ~152 tokens/sample -> 30 samples ~ $4.56 > $1 threshold
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/pricey"}))
        assert r["status"] == "confirmation_required"
        assert r["estimate"]["estimated_cost_usd"] == pytest.approx(30 * 152 * 1000 / 1e6, rel=0.01)
        assert "Proceed?" in r["statusMessage"]

        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/pricey", "confirm": True}))
        assert r["status"] == "working" and r["approval"] == "confirm_flag"
        await wait_done(c, r["taskId"])

    audit = [json.loads(l) for l in (priced_settings.home / "audit.jsonl").read_text().splitlines()]
    assert [e["event"] for e in audit] == ["launch", "confirmation_required", "launch"]
    assert audit[2]["approval"] == "confirm_flag"


@pytest.mark.parametrize("mode", ["auto", "legacy"])  # 2026-07-28 InputRequiredResult vs mid-call elicitation/create
@pytest.mark.parametrize("accept", [True, False])
async def test_cost_gate_with_elicitation(priced_settings, accept, mode):
    asked: list[str] = []

    async def on_elicit(context, params):
        asked.append(params.message)
        return ElicitResult(action="accept", content={"proceed": accept})

    async with Client(build_server(priced_settings), elicitation_callback=on_elicit, mode=mode) as c:
        await run_eval(c, model="toy/cheap", limit=3)  # seeds token history
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/pricey"}))
        assert len(asked) == 1 and "$4.56" in asked[0] and "30 samples" in asked[0]
        if accept:
            assert r["status"] == "working" and r["approval"] == "elicitation"
            await wait_done(c, r["taskId"])
        else:
            assert r["status"] == "declined"
            assert len(data(await c.call_tool("list_runs", {}))["runs"]) == 1


async def test_max_usd_refuses(priced_settings):
    from dataclasses import replace

    s = replace(priced_settings, max_usd=2.0, require_elicitation=False)
    async with Client(build_server(s)) as c:
        await run_eval(c, model="toy/cheap", limit=3, confirm=True)  # no estimate yet, so the cap needs approval
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/pricey", "confirm": True}))
        assert r["status"] == "refused"


async def test_cancel_keeps_partial_log(settings):
    async with Client(build_server(settings)) as c:
        st = data(await c.call_tool("start_eval", {
            "task": TASK, "model": "toy/slow", "model_args": {"delay": 0.3}, "max_samples": 1}))
        run_id = st["taskId"]
        # wait for a few samples to finish
        for _ in range(100):
            st = data(await c.call_tool("get_status", {"run_id": run_id}))
            if st["progress"]["completed"] >= 2:
                break
            await anyio.sleep(0.3)
        assert st["status"] == "working" and st["progress"]["total"] == 30
        done = data(await c.call_tool("cancel_eval", {"run_id": run_id}))
        assert done["status"] == "cancelled", done
        assert done["log_status"] == "cancelled"
        res = data(await c.call_tool("get_results", {"run": run_id}))
        assert 2 <= res["totals"]["samples"] < 30


async def test_status_survives_server_restart(settings):
    async with Client(build_server(settings)) as c:
        st = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/a", "limit": 4}))
    # a fresh server instance (no in-memory process handles) still tracks the run
    async with Client(build_server(settings)) as c:
        done = await wait_done(c, st["taskId"])
        assert done["status"] == "completed" and done["exit_code"] == 0


async def test_confirm_flag_cannot_self_approve_by_default(priced_settings):
    assert priced_settings.require_elicitation  # the default
    async with Client(build_server(priced_settings)) as c:
        await run_eval(c, model="toy/cheap", limit=3)
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/pricey", "confirm": True}))
        assert r["status"] == "confirmation_required" and "elicitation" in r["hint"]
        # the hint names the settings that apply, and says that retrying won't help
        assert "INSPECT_OPS_CONFIRM_ABOVE_USD (now 1)" in r["hint"] and "smaller `limit`" in r["hint"]
        assert "INSPECT_OPS_REQUIRE_ELICITATION=0" in r["hint"] and "don't offer to retry" in r["hint"]
        assert len(data(await c.call_tool("list_runs", {}))["runs"]) == 1

    # the blocked attempt is audited, including that the agent tried to approve it
    last = json.loads((priced_settings.home / "audit.jsonl").read_text().splitlines()[-1])
    assert last["event"] == "confirmation_required" and last["confirm"] is True
    assert last["model"] == "toy/pricey" and last["estimate"]["estimated_cost_usd"] > 1


@pytest.mark.parametrize("strict", [True, False])
async def test_confirm_description_matches_the_setting(settings, strict):
    from dataclasses import replace

    async with Client(build_server(replace(settings, require_elicitation=strict))) as c:
        tool = next(t for t in (await c.list_tools()).tools if t.name == "start_eval")
        desc = tool.input_schema["properties"]["confirm"]["description"]
        assert ("no effect" in desc) is strict and ("Pre-approve" in desc) is not strict


async def test_blocked_hint_for_unknown_cost_names_the_sample_threshold(settings):
    from dataclasses import replace

    async with Client(build_server(replace(settings, confirm_above_samples=10))) as c:
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/a"}))
        assert r["status"] == "confirmation_required"
        assert "INSPECT_OPS_CONFIRM_ABOVE_SAMPLES (now 10)" in r["hint"]
        assert "INSPECT_OPS_CONFIRM_ABOVE_USD" not in r["hint"]


async def test_max_usd_with_unknown_cost_needs_a_human(settings):
    from dataclasses import replace

    s = replace(settings, max_usd=5.0)  # no price table: the estimate is unknown
    async with Client(build_server(s)) as c:
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/a", "limit": 2}))
        assert r["status"] == "confirmation_required"
        assert "spending cap" in r["statusMessage"]
        assert "INSPECT_OPS_MAX_USD" in r["hint"] and "INSPECT_OPS_CONFIRM_ABOVE" not in r["hint"]
        assert "smaller" not in r["hint"]  # any size is blocked here

    asked: list[str] = []

    async def on_elicit(context, params):
        asked.append(params.message)
        return ElicitResult(action="accept", content={"proceed": True})

    async with Client(build_server(s), elicitation_callback=on_elicit) as c:
        r = data(await c.call_tool("start_eval", {"task": TASK, "model": "toy/a", "limit": 2}))
        assert r["approval"] == "elicitation" and "spending cap" in asked[0]
        await wait_done(c, r["taskId"])


async def test_code_and_logs_outside_allowed_dirs_are_refused(settings, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "evil.py").write_text("raise SystemExit('should never run')\n")
    (outside / "old.eval").write_text("not really a log")
    async with Client(build_server(settings)) as c:
        for args in ({"task": str(outside / "evil.py")}, {"task": "../tests/conftest.py"}):
            r = await c.call_tool("describe_task", args)
            assert r.is_error and "INSPECT_OPS_TASK_PATHS" in r.content[0].text
        r = await c.call_tool("start_eval", {"task": f"{outside / 'evil.py'}@x", "model": "toy/a"})
        assert r.is_error and "INSPECT_OPS_TASK_PATHS" in r.content[0].text
        r = await c.call_tool("start_eval", {"task": TASK, "model": "--help"})
        assert r.is_error and "invalid model" in r.content[0].text
        r = await c.call_tool("start_eval", {"task": TASK, "model": "toy/a", "scaffold": str(outside / "evil.py")})
        assert r.is_error and "INSPECT_OPS_TASK_PATHS" in r.content[0].text
        r = await c.call_tool("get_results", {"run": str(outside / "old.eval")})
        assert r.is_error and "INSPECT_OPS_LOG_PATHS" in r.content[0].text
        r = await c.call_tool("get_results", {"run": str(tmp_path / "home" / "audit.jsonl")})
        assert r.is_error
