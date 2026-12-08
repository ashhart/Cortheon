"""Offline tests for Sandboxed Lean 4 Proof Verifier, router integration, and MCP mode='lean'."""

from __future__ import annotations

import asyncio
import json
import shutil
from typing import Any

import pytest

import cortheon
from flash_forge.client import CompletionResult
from flash_forge.engine import FlashForge, ForgeConfig
from flash_forge.lean_verify import (
    LeanCheckResult,
    check_lean_cheat_tokens,
    extract_lean_code,
    extract_target_signatures,
    is_lean_prompt,
    solve_lean,
    strip_lean_comments,
    verify_lean_proof,
    verify_lean_signature_preserved,
)
from flash_forge.mcp_server import MCPServer
from flash_forge.router import classify_task


def test_is_lean_prompt_and_deterministic_router() -> None:
    lean_q = "Prove the following theorem in Lean 4:\n```lean\ntheorem add_zero_right (n : Nat) : n + 0 = n := by\n  sorry\n```"
    assert is_lean_prompt(lean_q) is True
    assert is_lean_prompt("theorem foo (a b : Nat) : a + b = b + a := by") is True
    assert is_lean_prompt("Write a Python function to reverse a linked list.") is False
    assert is_lean_prompt("What is a lean startup methodology?") is False

    class _NeverCalledClient:
        async def decide_choice(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Router should deterministically route Lean prompts without calling LLM")

    mode = asyncio.run(classify_task(_NeverCalledClient(), lean_q))  # type: ignore[arg-type]
    assert mode == "lean"


def test_strip_lean_comments_and_cheat_tokens() -> None:
    clean_with_comments = (
        "-- sorry in a line comment is allowed\n"
        "/- outer /- nested sorry admit axiom -/ still comment -/\n"
        "theorem ok (n : Nat) : n + 0 = n := by\n"
        "  simp\n"
    )
    stripped = strip_lean_comments(clean_with_comments)
    assert "sorry" not in stripped
    assert check_lean_cheat_tokens(clean_with_comments) == []

    # Cheat tokens outside comments MUST be caught
    assert "sorry" in check_lean_cheat_tokens("theorem bad : True := by sorry")
    assert "admit" in check_lean_cheat_tokens("theorem bad : True := by admit")
    assert "axiom" in check_lean_cheat_tokens("axiom cheat : False\ntheorem bad : False := cheat")
    assert "unsafe" in check_lean_cheat_tokens("unsafe def bad : Nat := 0")
    assert "implemented_by" in check_lean_cheat_tokens("@[implemented_by foo] opaque bar : Nat")
    assert "extern" in check_lean_cheat_tokens('@[extern "c_foo"] opaque bar : Nat')

    # Verifier fails closed before ever invoking sandbox when cheat token exists
    chk = verify_lean_proof("theorem bad (n : Nat) : n + 0 = n := by sorry")
    assert chk.ok is False
    assert chk.clean is False
    assert "sorry" in chk.cheat_tokens


def test_lean_signature_lock_blocks_weakened_theorems() -> None:
    prompt = (
        "Complete this Lean 4 proof:\n"
        "```lean\n"
        "theorem add_comm_nat (a b : Nat) : a + b = b + a := by\n"
        "  sorry\n"
        "```\n"
    )
    sigs = extract_target_signatures(prompt)
    assert len(sigs) == 1
    assert sigs[0][0] == "add_comm_nat"

    # Matching signature passes lock
    good = "theorem add_comm_nat (a b : Nat) : a + b = b + a := by\n  omega\n"
    ok, err = verify_lean_signature_preserved(good, sigs)
    assert ok is True and err == ""

    # Weakened signature is rejected
    tampered = "theorem add_comm_nat (a b : Nat) : a + b = a + b := by\n  rfl\n"
    ok2, err2 = verify_lean_signature_preserved(tampered, sigs)
    assert ok2 is False
    assert "mismatch" in err2.lower()

    # Missing declaration is rejected
    missing = "theorem other (a : Nat) : a = a := by rfl"
    ok3, err3 = verify_lean_signature_preserved(missing, sigs)
    assert ok3 is False
    assert "missing" in err3.lower()

    # verify_lean_proof fails closed on signature tampering
    chk = verify_lean_proof(tampered, target_signatures=sigs)
    assert chk.ok is False
    assert chk.signature_ok is False


def test_verify_lean_proof_reports_missing_compiler_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("lean") is not None:
        pytest.skip("Real `lean` binary is installed on this host")
    code = "theorem id_eq (n : Nat) : n = n := by\n  rfl\n"
    chk = verify_lean_proof(code)
    assert chk.ok is False
    assert chk.compiler_missing is True
    assert any("lean" in e.lower() for e in chk.errors)


def test_solve_lean_parallel_tir_repair_early_abort_and_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests parallel tactic racing, compiler-feedback TIR repair, early-abort, trajectory capture, and MCP wiring."""
    prompt = (
        "Prove in Lean 4:\n"
        "```lean\n"
        "theorem add_comm_nat (a b : Nat) : a + b = b + a := by\n"
        "  sorry\n"
        "```\n"
    )

    # Mock verify_lean_proof:
    # - `exact Nat.add_comm a b` -> kernel clean verified!
    # - `simp [wrong_lemma]` -> unsolved goals error (triggers compiler TIR repair!)
    # - `omega` -> verified with warning
    def _fake_verify(
        code: str,
        *,
        target_signatures: Any = None,
        lake_dir: Any = None,
        timeout_s: float = 30.0,
    ) -> LeanCheckResult:
        cheats = check_lean_cheat_tokens(code)
        if cheats:
            return LeanCheckResult(ok=False, clean=False, cheat_tokens=cheats, errors=["cheat"])
        sig_ok, sig_err = verify_lean_signature_preserved(code, target_signatures or [])
        if not sig_ok:
            return LeanCheckResult(ok=False, clean=False, signature_ok=False, errors=[sig_err])
        if "Nat.add_comm" in code:
            return LeanCheckResult(ok=True, clean=True, compiler="mock-lean-4.12", elapsed_s=0.02)
        return LeanCheckResult(
            ok=False,
            clean=False,
            errors=["TargetProof.lean:2:2: error: unknown identifier 'wrong_lemma'"],
            compiler="mock-lean-4.12",
            elapsed_s=0.02,
        )

    monkeypatch.setattr("flash_forge.lean_verify.verify_lean_proof", _fake_verify)

    class _FakeClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def probe(self) -> Any:
            return None

        def reset_stats(self) -> None:
            pass

        def stats_dict(self) -> dict[str, int]:
            return {"calls": len(self.calls), "prompt_tokens": 100, "completion_tokens": 50}

        async def close(self) -> None:
            pass

        async def complete(self, spec: Any) -> CompletionResult:
            self.calls.append(spec.tag)
            def _mk(content: str, lat: float = 0.01) -> CompletionResult:
                return CompletionResult(
                    content=content,
                    reasoning="",
                    finish_reason="stop",
                    prompt_tokens=64,
                    completion_tokens=48,
                    reasoning_tokens=0,
                    cached_tokens=0,
                    latency_s=lat,
                    tag=spec.tag,
                )

            if spec.tag == "lean_tactic_minimal":
                # First attempt fails kernel check -> triggers inline TIR repair
                return _mk(
                    "```lean\ntheorem add_comm_nat (a b : Nat) : a + b = b + a := by\n  simp [wrong_lemma]\n```"
                )
            if spec.tag == "lean_tactic_minimal_fix1":
                # Repair sees exact Lean diagnostic and fixes cleanly!
                assert "unknown identifier 'wrong_lemma'" in spec.messages[-1]["content"]
                return _mk(
                    "```lean\ntheorem add_comm_nat (a b : Nat) : a + b = b + a := by\n  exact Nat.add_comm a b\n```"
                )
            # Slow lagging slots get early-aborted once slot 0 verifies cleanly
            await asyncio.sleep(5.0)
            return _mk("", lat=5.0)

    events: list[dict[str, Any]] = []
    client = _FakeClient()
    trace = asyncio.run(
        solve_lean(
            client,  # type: ignore[arg-type]
            prompt,
            num_streams=3,
            max_repairs=1,
            on_event=events.append,
        )
    )
    assert trace.verified is True
    assert trace.winner_clean is True
    assert trace.winner_name == "tactic_minimal"
    assert "Nat.add_comm" in trace.winner_code
    assert trace.repairs_used >= 1
    assert trace.early_aborted_slots == 2
    assert len(trace.repair_trajectories) == 1
    assert trace.repair_trajectories[0]["language"] == "lean"
    assert trace.repair_trajectories[0]["repaired_passed"] is True
    assert any(ev.get("event") == "early_abort" for ev in events)
    assert any(ev.get("event") == "done" and ev.get("verified") is True for ev in events)

    # Also test FlashForge.solve(force_mode="lean") + MCPServer cortheon_verify(mode="lean")
    ff = FlashForge(ForgeConfig(num_streams=2, enable_memory=False))
    ff.client = _FakeClient()  # type: ignore[assignment]
    res = asyncio.run(ff.solve(prompt, force_mode="lean"))
    assert res.mode == "lean"
    assert res.verified is True
    assert "```lean" in res.answer

    # Test MCPServer exposes mode="lean" in tools/list and propagates verified honestly
    srv = MCPServer(default_url="http://127.0.0.1:8080/v1")
    tools_resp = asyncio.run(srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
    assert tools_resp is not None
    verify_tool = next(t for t in tools_resp["result"]["tools"] if t["name"] == "cortheon_verify")
    assert "lean" in verify_tool["inputSchema"]["properties"]["mode"]["enum"]

    # Check fail-closed MCP propagation when Lean proof fails
    async def _fail_lean(*args: Any, **kwargs: Any) -> Any:
        from flash_forge.lean_verify import LeanVerifyTrace
        return LeanVerifyTrace(verified=False, winner_clean=False, winner_name="tactic_minimal", winner_code="")

    monkeypatch.setattr("flash_forge.engine.solve_lean", _fail_lean)
    ff_fail = FlashForge(ForgeConfig(num_streams=1, enable_memory=False))
    ff_fail.client = _FakeClient()  # type: ignore[assignment]
    res_fail = asyncio.run(ff_fail.solve(prompt, force_mode="lean"))
    assert res_fail.mode == "lean"
    assert res_fail.verified is False
    assert cortheon.__version__ == "2.11.0"
    assert hasattr(cortheon, "solve_lean")
    assert hasattr(cortheon, "run_repo_forge")
