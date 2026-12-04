"""Regression tests for GitHub issues #21, #22, and #23 (reported by @DonnieFi).

- #21: Concurrent proxy completions must isolate per-request token usage across overlapping solves.
- #22: Explicit model overrides match exact ID -> advertised aliases -> raise RuntimeError on unknown model.
- #23: Flag incomplete token costs (`cancelled_calls`, `usage_complete`) when ReasonForge cancels in-flight calls.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx
import pytest

from flash_forge.client import CallSpec, ModelCapabilities, TensorFoldClient
from flash_forge.engine import FlashForge, ForgeConfig
from flash_forge.proxy import create_app


# ---------------------------------------------------------------------------
# Issue #21: Concurrent proxy completions report isolated per-request usage
# ---------------------------------------------------------------------------


def test_issue21_overlapping_proxy_requests_report_separate_usage():
    """Exact reproducer from #21: overlapping alpha (3 tok) and beta (7 tok) must report (3, 7)."""

    async def exercise():
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        first_finished = asyncio.Event()

        async def probe(self):
            self._caps = ModelCapabilities(model_id="fixture")
            return self._caps

        async def complete(self, payload):
            first = "alpha" in payload["messages"][-1]["content"]
            if first:
                first_started.set()
                await asyncio.wait_for(second_started.wait(), 5)
            else:
                second_started.set()
                await asyncio.wait_for(first_finished.wait(), 5)
            return (
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 10 if first else 20,
                            "completion_tokens": 3 if first else 7,
                        },
                    },
                ),
                None,
                payload,
            )

        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def post(label):
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "cortheon:fast",
                        "messages": [{"role": "user", "content": label}],
                    },
                )
                response.raise_for_status()
                return response.json()

            with patch.object(TensorFoldClient, "probe", probe), patch.object(
                TensorFoldClient, "_post_with_fallback", complete
            ):
                alpha = asyncio.create_task(post("alpha"))
                await asyncio.wait_for(first_started.wait(), 5)
                beta = asyncio.create_task(post("beta"))
                first_body = await alpha
                first_finished.set()
                second_body = await beta
                return first_body, second_body

    first_body, second_body = asyncio.run(exercise())
    assert (first_body["usage"]["completion_tokens"], second_body["usage"]["completion_tokens"]) == (3, 7)
    assert (first_body["usage"]["prompt_tokens"], second_body["usage"]["prompt_tokens"]) == (10, 20)
    assert first_body["x_flash_forge"]["cancelled_calls"] == 0
    assert first_body["x_flash_forge"]["usage_complete"] is True
    assert second_body["x_flash_forge"]["cancelled_calls"] == 0
    assert second_body["x_flash_forge"]["usage_complete"] is True


def test_issue21_usage_scope_propagates_to_child_tasks_without_crosstalk():
    """Parallel child tasks inside overlapping solves credit only their parent UsageScope."""

    async def exercise():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1")
        client._caps = ModelCapabilities(model_id="fixture")
        gate = asyncio.Event()
        started = 0

        async def fake_post(self, payload):
            nonlocal started
            msg = payload["messages"][-1]["content"]
            started += 1
            if started == 4:
                gate.set()
            await asyncio.wait_for(gate.wait(), 5)
            toks = 11 if msg.startswith("A") else 23
            return (
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": toks},
                    },
                ),
                None,
                payload,
            )

        async def run_solve(prefix: str):
            with client.usage_scope():
                await asyncio.gather(
                    client.complete(CallSpec(messages=[{"role": "user", "content": f"{prefix}1"}], enable_thinking=False)),
                    client.complete(CallSpec(messages=[{"role": "user", "content": f"{prefix}2"}], enable_thinking=False)),
                )
                return client.stats_dict()

        try:
            with patch.object(TensorFoldClient, "_post_with_fallback", fake_post):
                sa, sb = await asyncio.gather(run_solve("A"), run_solve("B"))
                return sa, sb, client.total_completion_tokens
        finally:
            await client.close()

    sa, sb, total_comp = asyncio.run(exercise())
    assert sa["calls"] == 2 and sa["completion_tokens"] == 22
    assert sb["calls"] == 2 and sb["completion_tokens"] == 46
    assert total_comp == 68


# ---------------------------------------------------------------------------
# Issue #22: Explicit model overrides select exact ID / alias or fail explicitly
# ---------------------------------------------------------------------------


def test_issue22_explicit_model_selection_exact_alias_and_error():
    """Exact reproducer from #22: default -> model-a, exact/alias -> model-b, typo -> RuntimeError."""

    async def exercise():
        models = [
            {"id": "model-a", "owned_by": "llamacpp"},
            {"id": "model-b", "owned_by": "llamacpp", "aliases": ["model-b-alias"]},
            {"id": "model-c", "owned_by": "llamacpp", "alias": "model-c-single-alias"},
        ]
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": models}))
        observed = []
        for requested in (None, "model-b", "model-b-alias", "model-c-single-alias", "typo"):
            client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", model=requested)
            await client.close()
            async with httpx.AsyncClient(transport=transport) as http:
                client._http = http
                try:
                    observed.append((await client.probe()).model_id)
                except RuntimeError as exc:
                    observed.append(str(exc))
        return observed

    default, exact, alias, single_alias, unknown = asyncio.run(exercise())
    assert (default, exact, alias, single_alias) == ("model-a", "model-b", "model-b", "model-c")
    assert "typo" in unknown
    assert "model-a" in unknown
    assert "model-b" in unknown
    assert "model-b-alias" in unknown


# ---------------------------------------------------------------------------
# Issue #23: Flag incomplete token costs when ReasonForge cancels in-flight calls
# ---------------------------------------------------------------------------


def test_issue23_reason_forge_early_abort_flags_cancelled_in_flight_usage():
    """When Stage 1B cancels an in-flight backend inference call, cancelled_calls>=1 and usage_complete=False."""

    async def exercise():
        laggard_in_flight = asyncio.Event()
        laggard_never = asyncio.Event()

        async def probe(self):
            self._caps = ModelCapabilities(model_id="fixture", reasoning=False)
            return self._caps

        async def fake_post(self, payload):
            user_txt = payload["messages"][-1]["content"]
            # Stage 1A: pal_exact succeeds with 21, pal_skeptic returns broken code -> forces Stage 1B!
            if "PROTOCOL (pal_exact)" in user_txt:
                content = "```python\nprint('ANSWER: 21')\n```"
                comp_tok = 40
            elif "PROTOCOL (pal_skeptic)" in user_txt:
                content = "```python\nraise ValueError('bad')\n```"
                comp_tok = 30
            elif "SANDBOX FEEDBACK" in user_txt:
                # Keep TIR repair failing so pal_skeptic stays invalid and Stage 1B runs
                content = "```python\nraise ValueError('still bad')\n```"
                comp_tok = 25
            elif "PROTOCOL (pal_alt_z3)" in user_txt:
                # Wait until the analytical laggard is actually IN FLIGHT in _post_with_fallback!
                await asyncio.wait_for(laggard_in_flight.wait(), 5)
                content = "```python\nprint('ANSWER: 21')\n```"
                comp_tok = 50
            elif "PROTOCOL (analytical)" in user_txt:
                laggard_in_flight.set()
                # Stall mid-generation until ReasonForge cancels this in-flight task upon 2/4 PAL consensus!
                await laggard_never.wait()
                content = "ANSWER: 21"
                comp_tok = 512
            else:
                content = "ANSWER: 21"
                comp_tok = 10
            return (
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": comp_tok},
                    },
                ),
                None,
                payload,
            )

        app = create_app(num_streams=4)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            with patch.object(TensorFoldClient, "probe", probe), patch.object(
                TensorFoldClient, "_post_with_fallback", fake_post
            ):
                resp = await http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "cortheon:reason",
                        "messages": [
                            {
                                "role": "user",
                                "content": "How many unordered pairs from 1..15 have a sum divisible by 5?",
                            }
                        ],
                    },
                )
                resp.raise_for_status()
                return resp.json()

    body = asyncio.run(exercise())
    assert body["x_flash_forge"]["final_answer"] == "21"
    assert body["x_flash_forge"]["cancelled_calls"] == 1
    assert body["x_flash_forge"]["usage_complete"] is False


def test_issue23_stage1a_unlaunched_branches_keep_usage_complete():
    """When Stage 1A hits 2/4 consensus and never launches Stage 1B, usage_complete remains True."""

    async def exercise():
        async def probe(self):
            self._caps = ModelCapabilities(model_id="fixture", reasoning=False)
            return self._caps

        async def fake_post(self, payload):
            return (
                httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": "```python\nprint('ANSWER: 21')\n```"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    },
                ),
                None,
                payload,
            )

        cfg = ForgeConfig(num_streams=4, enable_memory=False, enable_skill_forge=False)
        with patch.object(TensorFoldClient, "probe", probe), patch.object(
            TensorFoldClient, "_post_with_fallback", fake_post
        ):
            async with FlashForge(cfg) as ff:
                return await ff.solve("How many pairs?", force_mode="reason")

    res = asyncio.run(exercise())
    assert res.answer == "21"
    assert res.cancelled_calls == 0
    assert res.usage_complete is True
    assert res.token_stats["cancelled_calls"] == 0
    assert res.token_stats["completion_tokens"] == 40


def test_issue23_queued_cancellation_before_semaphore_does_not_flag_incomplete():
    """Cancelling a task still waiting on client._sem (never sent to backend) keeps cancelled_calls == 0."""

    async def exercise():
        client = TensorFoldClient(base_url="http://127.0.0.1:8080/v1", max_parallel=1)
        client._caps = ModelCapabilities(model_id="fixture")
        first_in = asyncio.Event()
        release_first = asyncio.Event()

        async def fake_post(self, payload):
            first_in.set()
            await release_first.wait()
            return (
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                ),
                None,
                payload,
            )

        try:
            with patch.object(TensorFoldClient, "_post_with_fallback", fake_post):
                with client.usage_scope() as scope:
                    t1 = asyncio.create_task(
                        client.complete(CallSpec(messages=[{"role": "user", "content": "one"}], enable_thinking=False))
                    )
                    await asyncio.wait_for(first_in.wait(), 5)
                    t2 = asyncio.create_task(
                        client.complete(CallSpec(messages=[{"role": "user", "content": "two"}], enable_thinking=False))
                    )
                    await asyncio.sleep(0.02)
                    t2.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t2
                    release_first.set()
                    await t1
                    return scope.cancelled_calls, scope.usage_complete, scope.completion_tokens
        finally:
            await client.close()

    cancelled, complete, comp_tok = asyncio.run(exercise())
    assert cancelled == 0
    assert complete is True
    assert comp_tok == 5


def test_issue22_proxy_cli_passes_model_override():
    """cortheon proxy --model forwards upstream_model into create_app."""
    from flash_forge import cli

    captured = {}

    def fake_create_app(**kwargs):
        captured.update(kwargs)
        return object()

    def fake_uvicorn_run(app, host, port, **kwargs):
        captured["uvicorn"] = (host, port)

    with patch("flash_forge.proxy.create_app", side_effect=fake_create_app), patch(
        "uvicorn.run", side_effect=fake_uvicorn_run
    ), patch("sys.argv", ["cortheon", "proxy", "--upstream", "http://127.0.0.1:8080/v1", "--model", "qwen-small"]):
        cli.main()

    assert captured["upstream_url"] == "http://127.0.0.1:8080/v1"
    assert captured["upstream_model"] == "qwen-small"


def test_issue23_proxy_meta_exposes_partial_completion_tokens_when_present():
    """x_flash_forge exposes cancelled_calls, usage_complete, and optional partial_completion_tokens."""
    from flash_forge.engine import ForgeResult
    from flash_forge.proxy import _format_reply_and_meta

    res_partial = ForgeResult(
        mode="reason",
        answer="21",
        verified=True,
        wall_s=1.2,
        token_stats={"calls": 2, "prompt_tokens": 100, "completion_tokens": 40, "cancelled_calls": 1},
        cancelled_calls=1,
        usage_complete=False,
        partial_completion_tokens=17,
    )
    _, meta_partial = _format_reply_and_meta(res_partial)
    assert meta_partial["cancelled_calls"] == 1
    assert meta_partial["usage_complete"] is False
    assert meta_partial["partial_completion_tokens"] == 17

    res_complete = ForgeResult(
        mode="fast",
        answer="ok",
        verified=False,
        wall_s=0.1,
        token_stats={"calls": 1, "prompt_tokens": 10, "completion_tokens": 5, "cancelled_calls": 0},
        cancelled_calls=0,
        usage_complete=True,
        partial_completion_tokens=0,
    )
    _, meta_complete = _format_reply_and_meta(res_complete)
    assert meta_complete["cancelled_calls"] == 0
    assert meta_complete["usage_complete"] is True
    assert "partial_completion_tokens" not in meta_complete
