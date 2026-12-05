"""Unit tests for Qwen4 reasoning-model detection and effort mapping."""

import asyncio
import json

import httpx
import pytest

from flash_forge.client import CallSpec, TensorFoldClient, _is_qwen4_model, _looks_like_reasoning_model


@pytest.mark.parametrize(
    ("model_id", "is_reasoner", "is_qwen4"),
    [
        ("Qwen/Qwen4-35B-A3B", True, True),
        ("Qwen/Qwen4-35B-A3B-FP8", True, True),
        ("qwen4-35b-a3b", True, True),
        ("qwen_4_35b", True, True),
        ("qwen4:latest", True, True),
        ("Qwen/Qwen3-32B", True, False),
        ("qwen3.5-9b", True, False),
        ("qwen40-base", False, False),
    ],
)
def test_qwen4_model_id_detection(model_id, is_reasoner, is_qwen4):
    assert _looks_like_reasoning_model(model_id) is is_reasoner
    assert _is_qwen4_model(model_id) is is_qwen4


def test_qwen4_generic_vllm_avoids_medium_and_gets_headroom():
    sent = []

    def handle(request):
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen/Qwen4-35B-A3B-FP8",
                            "owned_by": "vllm-frontend-rs",
                            "max_model_len": 32768,
                        }
                    ]
                },
            )
        payload = json.loads(request.content)
        sent.append(payload)
        if payload.get("reasoning_effort") in ("medium", "minimal"):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": 'unsupported Qwen4 reasoning_effort "medium"; expected xhigh, high, low, or off',
                        "type": "BadRequestError",
                        "param": "chat_template_kwargs",
                        "code": 400,
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "ANSWER: 42", "reasoning": "6*7=42"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 12,
                    "completion_tokens_details": {"reasoning_tokens": 6},
                },
            },
        )

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8000/v1")
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client._http = http
            specs = [
                CallSpec(messages=[{"role": "user", "content": "q"}], max_tokens=2500, thinking_budget=700),
                CallSpec(messages=[{"role": "user", "content": "q"}], max_tokens=8192, thinking_budget=1500),
                CallSpec(
                    messages=[{"role": "user", "content": "q"}],
                    max_tokens=2500,
                    reasoning_effort="medium",
                ),
                CallSpec(
                    messages=[{"role": "user", "content": "q"}],
                    max_tokens=2500,
                    reasoning_effort="xhigh",
                ),
                CallSpec(
                    messages=[{"role": "user", "content": "q"}],
                    max_tokens=256,
                    enable_thinking=False,
                ),
            ]
            return [await client.complete(s) for s in specs]

    results = asyncio.run(run())
    assert all(r.ok for r in results)
    assert len(sent) == 5  # Zero HTTP 400 fallback retries!
    assert sent[0]["reasoning_effort"] == "low"
    assert sent[0]["max_tokens"] == 6144
    assert sent[1]["reasoning_effort"] == "high"
    assert sent[1]["max_tokens"] == 8192
    assert sent[2]["reasoning_effort"] == "high"
    assert sent[3]["reasoning_effort"] == "xhigh"
    assert sent[4]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in sent[4]


def test_effort_value_rejection_does_not_poison_future_valid_efforts():
    sent = []

    def handle(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "custom-reasoner"}]})
        payload = json.loads(request.content)
        sent.append(payload)
        if payload.get("reasoning_effort") == "medium":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": 'unsupported Qwen4 reasoning_effort "medium"; expected xhigh, high, low, or off',
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "42", "reasoning": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:8000/v1")
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client._http = http
            r1 = await client.complete(
                CallSpec(messages=[{"role": "user", "content": "q"}], reasoning_effort="medium")
            )
            r2 = await client.complete(
                CallSpec(messages=[{"role": "user", "content": "q"}], reasoning_effort="low")
            )
            return r1, r2

    r1, r2 = asyncio.run(run())
    assert r1.ok and r2.ok
    assert sent[0]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in sent[1]
    assert sent[2]["reasoning_effort"] == "low"

