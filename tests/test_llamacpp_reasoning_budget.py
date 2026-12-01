"""Reasoning budget detection, payloads, and compatibility with older llama-server builds."""

import asyncio
import json

import httpx
import pytest

from flash_forge.client import CallSpec, TensorFoldClient, _looks_like_reasoning_model


@pytest.mark.parametrize(("model_id", "expected"), [
    ("gemma-4-12b-qat", True),
    ("Gemma4-E4B-it", True),
    ("gemma_4_12b", True),
    ("local/bonsai-2-27b-pq2", True),
    ("qwen3.5-9b", True),
    ("gemma-3-12b", False),
    ("llama3.2:latest", False),
])
def test_reasoning_model_ids(model_id, expected):
    assert _looks_like_reasoning_model(model_id) is expected


def _run_client(model, specs, reply, *, owned_by="llamacpp", capabilities=None):
    sent = []

    def handle(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "other", "owned_by": "ollama"},
                {"id": model, "owned_by": owned_by, "capabilities": capabilities,
                 "meta": {"n_ctx": 32768}},
            ]})
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        sent.append(payload)
        return reply(payload)

    async def run():
        client = TensorFoldClient(base_url="http://127.0.0.1:11234/v1", model=model)
        await client._http.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client._http = http
            return [await client.complete(spec) for spec in specs]

    return asyncio.run(run()), sent


def _completion(content="34", *, finish_reason="stop", reasoning="17*2"):
    return httpx.Response(200, json={"choices": [
        {"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish_reason},
    ]})


def _spec(budget=32, max_tokens=300, thinking=True, schema=None):
    return CallSpec(messages=[{"role": "user", "content": "17*2"}], max_tokens=max_tokens,
                    enable_thinking=thinking, thinking_budget=budget, json_schema=schema)


@pytest.mark.parametrize("capabilities", [["completion", "tools"], {"completion_chat": True}])
def test_llamacpp_budget_payload(capabilities):
    results, sent = _run_client("qwen3.5-9b", [
        _spec(), _spec(budget=None), _spec(thinking=False), _spec(budget=0, max_tokens=1),
    ], lambda _: _completion(), capabilities=capabilities)
    assert all(result.ok for result in results)
    assert sent[0]["reasoning_budget_tokens"] == 32
    assert sent[0]["reasoning_effort"] == "low"
    assert sent[0]["max_tokens"] == 300
    assert "thinking_budget" not in sent[0]
    assert "cortheon" not in sent[0]
    assert "reasoning_budget_tokens" not in sent[1]
    assert sent[1]["max_tokens"] == 6144
    assert "reasoning_budget_tokens" not in sent[2]
    assert sent[2]["max_tokens"] == 300
    assert sent[3]["reasoning_budget_tokens"] == 0
    assert sent[3]["max_tokens"] == 1


def test_budget_payload_is_backend_specific():
    for owned_by, capabilities, budget_field, expected_max in [
        ("ollama", {}, None, 6144),
        ("TensorFold", {"thinking_budget": True}, "thinking_budget", 300),
    ]:
        results, [payload] = _run_client("gemma-4-12b", [_spec()], lambda _: _completion(),
                                         owned_by=owned_by, capabilities=capabilities)
        assert results[0].ok
        assert "reasoning_budget_tokens" not in payload
        assert payload.get("thinking_budget") == (32 if budget_field else None)
        assert payload["max_tokens"] == expected_max


@pytest.mark.parametrize("status", [400, 422])
def test_rejected_budget_immediately_restores_headroom_and_preserves_schema(status):
    def reply(payload):
        if "reasoning_budget_tokens" in payload:
            return httpx.Response(status, json={"error": "unknown reasoning_budget_tokens"})
        return _completion()

    results, [initial, fallback, next_call] = _run_client(
        "qwen3.5-9b", [_spec(schema={"type": "integer"})] * 2, reply,
    )
    assert all(result.ok for result in results)
    assert initial["max_tokens"] == 300
    assert initial["reasoning_budget_tokens"] == 32
    assert fallback == next_call
    assert fallback["reasoning_effort"] == "low"
    assert fallback["response_format"] == initial["response_format"]
    assert fallback["max_tokens"] == 6144
    assert "reasoning_budget_tokens" not in fallback


def test_rejected_effort_does_not_disable_supported_budget():
    def reply(payload):
        if "reasoning_effort" in payload:
            return httpx.Response(400, json={"error": "unknown reasoning_effort"})
        return _completion()

    results, [initial, without_budget, without_effort, next_call] = _run_client(
        "qwen3.5-9b", [_spec()] * 2, reply,
    )
    assert all(result.ok for result in results)
    assert "reasoning_budget_tokens" not in without_budget
    assert without_effort == next_call
    assert without_effort["reasoning_budget_tokens"] == initial["reasoning_budget_tokens"]
    assert without_effort["max_tokens"] == 300
    assert "reasoning_effort" not in without_effort


def test_rejected_budget_and_effort_fall_back_together():
    def reply(payload):
        if {"reasoning_budget_tokens", "reasoning_effort"} & payload.keys():
            return httpx.Response(422, json={"error": "unknown field"})
        return _completion()

    results, sent = _run_client("qwen3.5-9b", [_spec()] * 2, reply)
    assert all(result.ok for result in results)
    assert len(sent) == 5
    assert sent[-2] == sent[-1]
    assert sent[-1]["max_tokens"] == 6144


def test_accepted_budget_does_not_trigger_uncapped_recovery():
    results, [payload] = _run_client(
        "qwen3.5-9b", [_spec(budget=500)], lambda _: _completion("", finish_reason="length"),
    )
    assert results[0].finish_reason == "length"
    assert payload["reasoning_budget_tokens"] == 500
    assert payload["max_tokens"] == 300
