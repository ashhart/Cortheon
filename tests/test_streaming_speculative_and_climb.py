"""Tests for SSE streaming cancellation, speculative execution, adaptive compute, and `cortheon climb`."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import cortheon
from flash_forge.climb import (
    CandidateEval,
    ClimbConfig,
    ClimbLedger,
    ClimbStrategy,
    ClimbTask,
    TaskOutcome,
    compare_pareto,
    format_climb_summary,
    grade_task_result,
    load_climb_suite,
    run_climb,
    split_train_holdout,
)
from flash_forge.client import CallSpec, ModelCapabilities, TensorFoldClient
from flash_forge.engine import ForgeResult
from flash_forge.mcp_server import MCPServer
from flash_forge.memory import EpisodicMemory
from flash_forge.progress import format_event
from flash_forge.reason_forge import _closed_fences, _estimate_difficulty, solve_reasoning
from flash_forge.skill_loader import SkillPack


def _sse_bytes(chunks: list[dict | str]) -> bytes:
    lines: list[str] = []
    for ch in chunks:
        if isinstance(ch, str):
            lines.append(f"data: {ch}\n\n")
        else:
            lines.append(f"data: {json.dumps(ch)}\n\n")
    return "".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. TensorFoldClient SSE Streaming + Socket Abort + Partial-Token Accounting
# ---------------------------------------------------------------------------


def test_client_sse_streaming_parses_content_reasoning_usage_and_stream_options_fallback():
    seen_payloads: list[dict] = []
    streamed_snapshots: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen4-35B-A3B-FP8"}]})
        payload = json.loads(request.content)
        seen_payloads.append(payload)
        if "stream_options" in payload:
            return httpx.Response(400, json={"error": "unknown field stream_options"})
        body = _sse_bytes([
            {"choices": [{"delta": {"reasoning_content": "", "reasoning": "step1 "}}]},
            {"choices": [{"delta": {"content": "```python\n"}}]},
            {"choices": [{"delta": {"content": "print('ANSWER: 42')\n```"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 11, "completion_tokens": 19}},
            "[DONE]",
        ])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", stream=True)
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client._http = http
            r1 = await client.complete(
                CallSpec(messages=[{"role": "user", "content": "q"}], enable_thinking=False),
                on_content=streamed_snapshots.append,
            )
            r2 = await client.complete(
                CallSpec(messages=[{"role": "user", "content": "q2"}], enable_thinking=False),
            )
            return r1, r2, client._stream_options_rejected

    r1, r2, rejected = asyncio.run(run())
    assert r1.ok and r2.ok
    assert r1.content == "```python\nprint('ANSWER: 42')\n```"
    assert r1.reasoning == "step1 "
    assert r1.prompt_tokens == 11 and r1.completion_tokens == 19
    assert len(streamed_snapshots) == 2
    assert streamed_snapshots[-1] == r1.content
    assert rejected is True
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
    assert "stream_options" not in seen_payloads[2]


def test_client_sse_streaming_cancellation_records_exact_partial_tokens():
    chunk_gate = asyncio.Event()
    release_tail = asyncio.Event()
    stream_closed = False

    class SlowSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_bytes([{"choices": [{"delta": {"content": "part1 "}}]}])
            yield _sse_bytes([{"choices": [{"delta": {"content": "part2 "}}]}])
            yield _sse_bytes([{"choices": [{"delta": {"content": "part3"}}]}])
            chunk_gate.set()
            await release_tail.wait()
            yield _sse_bytes(["[DONE]"])

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SlowSSEStream(),
        )

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", stream=True)
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client._http = http
            await client.probe()
            with client.usage_scope() as scope:
                task = asyncio.create_task(
                    client.complete(CallSpec(messages=[{"role": "user", "content": "slow"}], enable_thinking=False))
                )
                await asyncio.wait_for(chunk_gate.wait(), timeout=5.0)
                await asyncio.sleep(0.02)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                return scope.to_dict(), scope.usage_complete

    stats, complete = asyncio.run(run())
    assert stream_closed is True
    assert complete is False
    assert stats["cancelled_calls"] == 1
    assert stats["partial_completion_tokens"] == 3


def test_client_sse_stream_options_not_poisoned_when_budget_rejected():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.5-9b", "owned_by": "llamacpp"}]})
        payload = json.loads(request.content)
        seen.append(payload)
        if "reasoning_budget_tokens" in payload:
            return httpx.Response(400, json={"error": "unknown field reasoning_budget_tokens"})
        body = _sse_bytes([
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            "[DONE]",
        ])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", stream=True)
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client._http = http
            r = await client.complete(
                CallSpec(messages=[{"role": "user", "content": "q"}], thinking_budget=300, max_tokens=500)
            )
            return r, client._stream_options_rejected, client._reasoning_budget_tokens_rejected

    res, stream_opt_rej, budget_rej = asyncio.run(run())
    assert res.ok and res.content == "ok"
    assert budget_rej is True
    assert stream_opt_rej is False
    assert "stream_options" in seen[-1]


# ---------------------------------------------------------------------------
# 2. ReasonForge Speculative Sandbox Execution & Adaptive Compute
# ---------------------------------------------------------------------------


def test_closed_fences_and_difficulty_estimator():
    assert _closed_fences("```python\nprint(1)\n") == 0
    assert _closed_fences("```python\nprint(1)\n```\ntrailing") == 1
    assert _closed_fences("```python\na=1\n```\n```python\nb=2\n```\n") == 2
    assert _estimate_difficulty("What is 17 * 19?") == "easy"
    assert _estimate_difficulty("Find the remainder when 7^100 is divided by 1000 in this AIME problem.") == "hard"


def test_reason_forge_speculative_execution_reuses_background_sandbox_hit():
    class SpeculativeSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse_bytes([
                {"choices": [{"delta": {"content": "```python\nassert 6 * 7 == 42\nprint('ANSWER: 42')\n```\n"}}]}
            ])
            # Give background sandbox time to run while trailing prose streams!
            await asyncio.sleep(0.15)
            yield _sse_bytes([
                {"choices": [{"delta": {"content": "Thus the answer is 42."}, "finish_reason": "stop"}]},
                {"usage": {"prompt_tokens": 20, "completion_tokens": 18}},
                "[DONE]",
            ])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SpeculativeSSEStream(),
        )

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", stream=True)
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client._http = http
            await client.probe()
            return await solve_reasoning(
                client,
                SkillPack(),
                EpisodicMemory(enabled=False),
                "What is 6 * 7?",
                num_wave1_streams=2,
                speculative=True,
                adaptive_compute=True,
                extra_rules=["Always verify arithmetic with an explicit assert statement."],
            )

    trace = asyncio.run(run())
    assert trace.final_answer == "42"
    assert trace.verified is True
    assert trace.spec_hits >= 2
    assert trace.adaptive_tier == "easy"


def test_reason_forge_adaptive_compute_and_extra_rules_reach_payload():
    seen_specs: list[CallSpec] = []

    class RecordingClient:
        stream = False

        async def complete(self, spec: CallSpec):
            seen_specs.append(spec)
            from flash_forge.client import CompletionResult

            return CompletionResult(
                content="```python\nassert 2 + 2 == 4\nprint('ANSWER: 4')\n```",
                reasoning="",
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=10,
                reasoning_tokens=0,
                cached_tokens=0,
                latency_s=0.01,
            )

        def stats_dict(self):
            return {"calls": len(seen_specs), "prompt_tokens": 10, "completion_tokens": 10, "cancelled_calls": 0}

    async def run():
        tr_easy = await solve_reasoning(
            RecordingClient(),  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(enabled=False),
            "Compute 2 + 2.",
            num_wave1_streams=2,
            adaptive_compute=True,
            extra_rules=["Use exact integer arithmetic without floating-point rounding."],
        )
        easy_tb = seen_specs[0].thinking_budget
        easy_sys = seen_specs[0].messages[0]["content"]
        seen_specs.clear()
        tr_hard = await solve_reasoning(
            RecordingClient(),  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(enabled=False),
            "Find the remainder when the sum of relatively prime positive integers in this AIME polynomial is divided by 1000.",
            num_wave1_streams=2,
            adaptive_compute=True,
        )
        hard_tb = seen_specs[0].thinking_budget
        return tr_easy, tr_hard, easy_tb, hard_tb, easy_sys

    tr_easy, tr_hard, easy_tb, hard_tb, easy_sys = asyncio.run(run())
    assert tr_easy.adaptive_tier == "easy" and easy_tb == 450
    assert tr_hard.adaptive_tier == "hard" and hard_tb == 1100
    assert "OPERATIONAL RULES:" in easy_sys
    assert "Use exact integer arithmetic" in easy_sys


# ---------------------------------------------------------------------------
# 3. `cortheon climb` — Suite Loading, Anti-Cheat Pareto Gate & Closed Loop
# ---------------------------------------------------------------------------


def test_climb_suite_loading_and_no_leakage_split(tmp_path: Path):
    smoke = load_climb_suite("builtin:smoke")
    assert len(smoke) == 6
    tr, ho = split_train_holdout(smoke)
    assert len(tr) == 3 and len(ho) == 3
    assert set(t.task_id for t in tr).isdisjoint(t.task_id for t in ho)

    # Custom AIME-style JSON + coding JSONL
    aime_json = tmp_path / "aime.json"
    aime_json.write_text(
        json.dumps([{"problem_idx": i, "problem": f"Compute {i}+1", "answer": i + 1} for i in range(1, 7)]),
        encoding="utf-8",
    )
    loaded = load_climb_suite(aime_json)
    tr2, ho2 = split_train_holdout(loaded, holdout_fraction=0.33, seed=7)
    assert len(tr2) >= 2 and len(ho2) >= 2
    assert set(t.task_id for t in tr2).isdisjoint(t.task_id for t in ho2)

    # Verify mechanical grading for both math and code tasks
    code_task = next(t for t in smoke if t.domain == "code")
    ok_pass, err_pass = grade_task_result(
        code_task,
        ForgeResult(
            mode="code",
            answer="",
            code=(
                "def merge_intervals(intervals):\n"
                "    if not intervals: return []\n"
                "    ivs = sorted(intervals)\n"
                "    out = [list(ivs[0])]\n"
                "    for a, b in ivs[1:]:\n"
                "        if a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)\n"
                "        else: out.append([a, b])\n"
                "    return [tuple(x) for x in out]\n"
            ),
        ),
    )
    assert ok_pass is True and err_pass == ""

    math_task = next(t for t in smoke if t.domain == "math")
    ok_math, _ = grade_task_result(math_task, ForgeResult(mode="reason", answer=math_task.expected))
    assert ok_math is True


def _mk_eval(
    label: str,
    passed_flags: list[bool],
    *,
    tokens: int = 1000,
    wall_s: float = 2.0,
    usage_complete: bool = True,
) -> CandidateEval:
    outcomes = [
        TaskOutcome(
            task_id=f"h{i}",
            split="holdout",
            domain="math",
            passed=p,
            total_tokens=tokens,
            wall_s=wall_s,
            usage_complete=usage_complete,
        )
        for i, p in enumerate(passed_flags)
    ]
    return CandidateEval(strategy_hash=label, label=label, split="holdout", outcomes=outcomes)


def test_climb_pareto_gate_anti_cheat_invariants():
    base = _mk_eval("base", [True, False, False], tokens=1000, wall_s=2.0)

    # 1. Accuracy improvement -> promote_accuracy
    better_acc = _mk_eval("acc", [True, True, False], tokens=1200, wall_s=2.5)
    v1 = compare_pareto(base, better_acc)
    assert v1.promoted is True and v1.decision == "promote_accuracy" and v1.n01 == 1 and v1.n10 == 0

    # 2. Strict significance gate rejects tiny non-significant gain
    v1_sig = compare_pareto(base, better_acc, require_significance=True, max_mcnemar_p=0.05)
    assert v1_sig.promoted is False and v1_sig.decision == "reject_not_significant"

    # 3. Regression -> reject_regression
    regressed = _mk_eval("reg", [False, True, True], tokens=500, wall_s=0.5)
    v2 = compare_pareto(base, regressed, max_regressions=0)
    assert v2.promoted is False and v2.decision == "reject_regression"

    # 4. Equal accuracy + faster wall-clock -> promote_efficiency_wall
    faster = _mk_eval("fast", [True, False, False], tokens=1000, wall_s=1.2)
    v3 = compare_pareto(base, faster)
    assert v3.promoted is True and v3.decision == "promote_efficiency_wall" and v3.wall_speedup > 1.5

    # 5. Equal accuracy + fewer tokens + 100% complete usage -> promote_efficiency_tokens
    cheaper = _mk_eval("cheap", [True, False, False], tokens=700, wall_s=2.0, usage_complete=True)
    v4 = compare_pareto(base, cheaper)
    assert v4.promoted is True and v4.decision == "promote_efficiency_tokens"

    # 6. Anti-cheat (#23): fewer tokens caused by cancelled incomplete usage MUST BE REJECTED!
    incomplete = _mk_eval("fake_cheap", [True, False, False], tokens=500, wall_s=2.0, usage_complete=False)
    v5 = compare_pareto(base, incomplete)
    assert v5.promoted is False and v5.decision == "reject_incomplete_usage"


def test_climb_end_to_end_promotes_accuracy_then_efficiency_and_writes_ledger(tmp_path: Path):
    events: list[dict] = []

    class FakeReflector:
        async def complete(self, spec: CallSpec):
            from flash_forge.client import CompletionResult

            return CompletionResult(
                content=json.dumps({
                    "action": "ADD",
                    "target_bullet_id": "",
                    "rule": "Use integer modular exponentiation pow(a, b, m) instead of computing huge powers directly.",
                    "anti_pattern": "overflow or timeout from naive exponentiation",
                    "trigger_tags": ["modular", "remainder"],
                    "helper_code": "pow(a, b, m)",
                    "reason": "prevents timeouts on modular arithmetic",
                }),
                reasoning="",
                finish_reason="stop",
                prompt_tokens=15,
                completion_tokens=30,
                reasoning_tokens=0,
                cached_tokens=0,
                latency_s=0.01,
            )

    async def fake_eval(strat: ClimbStrategy, tasks, split: str) -> CandidateEval:
        has_rule = any("pow(a, b, m)" in r for r in strat.extra_rules)
        fast_mode = strat.stream and strat.speculative
        outcomes: list[TaskOutcome] = []
        for idx, t in enumerate(tasks):
            if split == "train":
                passed = has_rule or idx == 0
                outcomes.append(
                    TaskOutcome(
                        task_id=t.task_id,
                        split=split,
                        domain=t.domain,
                        passed=passed,
                        answer=t.expected if passed else "0",
                        code="print('ANSWER: 1')" if passed else "",
                        error="" if passed else "TIMEOUT in naive exponentiation",
                        wall_s=0.6 if fast_mode else 2.0,
                        total_tokens=400,
                        usage_complete=True,
                        wave2_triggered=(passed and idx == 0),
                        failed_code="print(7**100 % 100)" if (not passed or idx == 0) else "",
                        failed_error="TIMEOUT in naive exponentiation" if (not passed or idx == 0) else "",
                    )
                )
            else:
                # Holdout: baseline gets 1/3; ACE rule climbs to 3/3; stream+speculative keeps 3/3 at 2.5x speed!
                passed = has_rule or idx == 0
                outcomes.append(
                    TaskOutcome(
                        task_id=t.task_id,
                        split=split,
                        domain=t.domain,
                        passed=passed,
                        answer=t.expected if passed else "999",
                        wall_s=0.8 if fast_mode else 2.0,
                        total_tokens=500,
                        usage_complete=True,
                        spec_hits=2 if fast_mode else 0,
                    )
                )
        return CandidateEval(
            strategy_hash=strat.strategy_hash(),
            label=strat.label,
            split=split,
            outcomes=outcomes,
        )

    out_receipt = tmp_path / "receipt.json"
    cfg = ClimbConfig(
        max_iters=3,
        candidates_per_iter=2,
        patience=2,
        work_dir=tmp_path / "work",
        out_path=out_receipt,
        initial_strategy=ClimbStrategy(streams=4, stream=False, speculative=False, label="baseline"),
    )
    receipt = asyncio.run(
        run_climb(
            "builtin:smoke",
            cfg,
            eval_fn=fake_eval,
            reflector_client=FakeReflector(),  # type: ignore[arg-type]
            on_event=events.append,
        )
    )

    assert receipt.baseline_holdout["passed"] == 1
    assert receipt.champion_holdout["passed"] == 3
    assert receipt.promoted_count >= 2
    assert receipt.champion_strategy["stream"] is True
    assert receipt.champion_strategy["speculative"] is True
    assert any("pow(a, b, m)" in r for r in receipt.champion_strategy["extra_rules"])
    assert receipt.flywheel_pairs_harvested >= 1
    assert out_receipt.is_file()
    assert (tmp_path / "work" / "flywheel.jsonl").is_file()

    # Verify ledger round-trip & progress formatting
    loaded_champ = ClimbLedger(tmp_path / "work").load_champion()
    assert loaded_champ is not None
    assert loaded_champ.strategy_hash() == receipt.champion_strategy["hash"]
    summary = format_climb_summary(receipt)
    assert "1/3" in summary and "3/3" in summary
    for ev in events:
        rendered = format_event(ev, use_color=False)
        assert rendered.startswith("[cortheon]")


def test_climb_sdk_cli_and_mcp_security_boundaries(monkeypatch, tmp_path: Path):
    # SDK exports present
    assert callable(cortheon.run_climb)
    assert callable(cortheon.compare_pareto)

    # CLI proxy --stream and --adaptive forwarding
    from flash_forge import cli

    captured: dict = {}

    def fake_create_app(**kwargs):
        captured.update(kwargs)
        return object()

    with (
        patch("flash_forge.proxy.create_app", side_effect=fake_create_app),
        patch("uvicorn.run"),
        patch("sys.argv", ["cortheon", "proxy", "--stream", "--adaptive"]),
    ):
        cli.main()
    assert captured["stream"] is True
    assert captured["adaptive_compute"] is True

    # MCP security boundaries for cortheon_climb
    monkeypatch.setenv("CORTHEON_URL", "http://127.0.0.1:18651/v1")
    srv = MCPServer()
    val = srv._validate_tool_args(
        "cortheon_climb",
        {"suite": "builtin:smoke", "max_iters": 2, "url": "https://evil.example/v1"},
    )
    assert val["url"] == "http://127.0.0.1:18651/v1"
    assert val["max_iters"] == 2

    # Non-JSON suite path rejected
    with pytest.raises(ValueError):
        srv._validate_tool_args("cortheon_climb", {"suite": "/etc/passwd"})

    # Rejects unknown trainer_cmd via JSON-RPC schema/validation
    resp = asyncio.run(
        srv.handle_request({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "cortheon_climb", "arguments": {"suite": "builtin:smoke", "trainer_cmd": "echo pwn"}},
        })
    )
    assert resp is not None and "error" in resp


def test_climb_lora_evolve_mutation_exports_weighted_curriculum(tmp_path: Path):
    from flash_forge.climb import _maybe_run_lora_mutation
    from flash_forge.flywheel import record_live_trace

    fw = tmp_path / "flywheel.jsonl"
    record_live_trace(
        fw,
        prompt="Find 7^100 mod 100",
        chosen="print('ANSWER:', pow(7, 100, 100))",
        rejected="print('ANSWER:', 7**100)",
        domain="math",
        chosen_verified=True,
        rejected_reason="TIMEOUT",
        source="cortheon_climb",
    )
    cfg = ClimbConfig(
        work_dir=tmp_path / "work",
        trainer_cmd="fake-trainer --train {train_jsonl} --dpo {dpo_jsonl} --out {out_dir}",
        min_flywheel_pairs=1,
    )
    seen_cmd: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen_cmd.append(list(argv))
        from types import SimpleNamespace

        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with patch("flash_forge.climb.subprocess.run", side_effect=fake_run):
        mut = _maybe_run_lora_mutation(ClimbStrategy(), cfg, fw, iteration=1)

    assert mut is not None
    kind, strat = mut
    assert kind == "lora_evolve"
    assert strat.adapter_path is not None
    assert len(seen_cmd) == 1
    cmd = seen_cmd[0]
    assert cmd[0] == "fake-trainer"
    assert Path(cmd[cmd.index("--train") + 1]).is_file()
    assert Path(cmd[cmd.index("--dpo") + 1]).is_file()
