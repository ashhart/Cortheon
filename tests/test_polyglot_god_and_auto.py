"""Offline unit tests for Cortheon v2.10.0 Polyglot God-Mode (C++/Rust/Go) + Unified `cortheon auto`."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cortheon
from flash_forge.auto_forge import AutoForgeConfig, run_auto_forge
from flash_forge.client import CallSpec, CompletionResult
from flash_forge.god_mode import (
    detect_perf_language,
    run_chronicle_forge,
    run_perf_forge,
    run_prune_forge,
)
from flash_forge.mcp_server import MCPServer


class _ScriptedClient:
    def __init__(self, responses: dict[str, str]):
        self.responses = responses
        self.calls: list[str] = []

    async def complete(self, spec: CallSpec) -> CompletionResult:
        self.calls.append(spec.tag)
        txt = self.responses.get(spec.tag, "")
        return CompletionResult(
            content=txt,
            reasoning="",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=len(txt) // 4,
            reasoning_tokens=0,
            cached_tokens=0,
            latency_s=0.01,
            raw_error=None if txt else f"No scripted response for {spec.tag}",
            tag=spec.tag,
        )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True).stdout


def _init_repo(tmp_path: Path, name: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@cortheon.dev")
    _git(repo, "config", "user.name", "Cortheon Test")
    return repo


def test_detect_perf_language():
    assert detect_perf_language("def f(x): return x") == "python"
    assert detect_perf_language("#include <vector>\nlong long f(const std::vector<int>& a) { return 0; }") == "cpp"
    assert detect_perf_language("pub fn solve(xs: &[i64]) -> i64 { 0 }") == "rust"
    assert detect_perf_language("package main\nfunc solve(xs []int) int { return 0 }") == "go"
    assert detect_perf_language("int f(int x) { return x; }", file_path="kernel.c") == "c"


@pytest.mark.skipif(not (shutil.which("clang++") or shutil.which("g++")), reason="No C++ compiler installed")
def test_polyglot_perf_forge_cpp20_disqualifies_wrong_and_proves_speedup():
    baseline_cpp = """#pragma once
#include <cstdint>
#include <vector>

inline int64_t count_subarrays_sum(const std::vector<int>& nums, int target) {
    int n = static_cast<int>(nums.size());
    int64_t count = 0;
    for (int i = 0; i < n; ++i) {
        int64_t sum = 0;
        for (int j = i; j < n; ++j) {
            sum += nums[j];
            if (sum == target) ++count;
        }
    }
    return count;
}
"""
    harness_cpp = """#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
#include "solution.hpp"

int main() {
    uint64_t digest = 1469598103934665603ULL;
    auto mix = [&](int64_t v) {
        digest ^= static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ULL + (digest << 6) + (digest >> 2);
    };
    mix(count_subarrays_sum({}, 0));
    mix(count_subarrays_sum({0, 0, 0, 0}, 0));
    mix(count_subarrays_sum({1, -1, 1, -1, 1}, 0));
    mix(count_subarrays_sum({3, 4, 7, 2, -3, 1, 4, 2}, 7));
    std::vector<int> bench(6000);
    uint32_t s = 123456789u;
    for (int i = 0; i < 6000; ++i) {
        s = s * 1664525u + 1013904223u;
        bench[i] = static_cast<int>((s >> 16) % 17) - 8;
    }
    auto t0 = std::chrono::steady_clock::now();
    int64_t out = count_subarrays_sum(bench, 5);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "EQ_DIGEST:" << digest << "\\n";
    std::cout << "BENCH_OUT:" << out << "\\n";
    std::cout << "BENCH_MS:" << ms << "\\n";
    return 0;
}
"""
    wrong_cpp = """```cpp
#pragma once
#include <cstdint>
#include <vector>
inline int64_t count_subarrays_sum(const std::vector<int>&, int) { return 0; }
```"""
    fast_cpp = """```cpp
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

inline int64_t count_subarrays_sum(const std::vector<int>& nums, int target) {
    std::unordered_map<int64_t, int64_t> freq;
    freq.reserve(nums.size() * 2 + 16);
    freq[0] = 1;
    int64_t prefix = 0, count = 0;
    for (int x : nums) {
        prefix += x;
        auto it = freq.find(prefix - target);
        if (it != freq.end()) count += it->second;
        ++freq[prefix];
    }
    return count;
}
```"""

    client = _ScriptedClient(
        {
            "perf_algo_drop": wrong_cpp,
            "perf_algo_drop_fix1": fast_cpp,
            "perf_cache_locality": wrong_cpp,
            "perf_cache_locality_fix1": wrong_cpp,
        }
    )
    res = asyncio.run(
        run_perf_forge(
            client,
            baseline_cpp,
            harness_cpp,
            language="cpp",
            num_streams=2,
            trials=3,
            max_repairs=1,
        )
    )
    assert res.ok is True
    assert res.language == "cpp"
    assert res.winner_name == "algo_drop_repaired"
    assert res.speedup >= 5.0, f"Expected >=5x C++20 speedup, got {res.speedup}x"
    assert "perf_algo_drop_fix1" in client.calls


@pytest.mark.skipif(not (shutil.which("clang++") or shutil.which("g++")), reason="No C++ compiler installed")
def test_polyglot_prune_forge_cpp20_deletes_over_half_codebase(tmp_path: Path):
    repo = _init_repo(tmp_path, "cpp_bloated")
    (repo / "mathlib.hpp").write_text(
        """#pragma once
#include <vector>

inline int live_add(int a, int b) {
    return a + b;
}

inline int live_dot(const std::vector<int>& a, const std::vector<int>& b) {
    int s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline int dead_legacy_cubic(int x) {
    int a = x * x;
    int b = a * x;
    int c = b + 2 * a - 3 * x + 7;
    return c;
}

inline int dead_legacy_matrix_trace(int n) {
    int total = 0;
    for (int i = 0; i < n; ++i) {
        total += i * i + 1;
    }
    return total;
}

struct DeadLegacyAccumulator {
    int total = 0;
    int count = 0;
    void push(int v) {
        total += v;
        ++count;
    }
    int average() const {
        return count > 0 ? total / count : 0;
    }
};
""",
        encoding="utf-8",
    )
    (repo / "test_mathlib.cpp").write_text(
        """#include <cassert>
#include <vector>
#include "mathlib.hpp"

int main() {
    assert(live_add(3, 4) == 7);
    assert(live_dot({1, 2, 3}, {4, 5, 6}) == 32);
    return 0;
}
""",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial bloated C++20 repo")

    compiler = shutil.which("clang++") or shutil.which("g++")
    verify_cmd = f"{compiler} -std=c++20 -O2 test_mathlib.cpp -o test_bin && ./test_bin"
    res = asyncio.run(
        run_prune_forge(
            repo,
            verify_cmd,
            client=None,
            apply_winner=True,
            enable_semantic_consolidation=False,
        )
    )
    assert res.ok is True
    assert res.verify_ok is True
    assert res.reduction_pct >= 50.0, f"Expected >=50% C++20 SLOC pruned, got {res.reduction_pct}%"
    pruned = (repo / "mathlib.hpp").read_text(encoding="utf-8")
    assert "live_add" in pruned and "live_dot" in pruned
    assert "dead_legacy_cubic" not in pruned
    assert "DeadLegacyAccumulator" not in pruned


def test_chronicle_forge_src_layout_and_head_context(tmp_path: Path):
    """ChronicleForge auto-handles `src/` layout repos (like real OSS PyPA/Pallets repos)."""
    repo = _init_repo(tmp_path, "src_oss_repo")
    pkg = repo / "src" / "myoss"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .core import safe_div\n", encoding="utf-8")
    (pkg / "core.py").write_text("def safe_div(a, b):\n    return a / b\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial src-layout package")

    (pkg / "core.py").write_text("def safe_div(a, b):\n    return 0.0 if b == 0 else a / b\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix: prevent ZeroDivisionError bug in safe_div")
    sha = _git(repo, "rev-parse", "HEAD").strip()[:8]

    prop_test = f"""```python
import random
from myoss.core import safe_div

def test_prop_{sha}():
    rng = random.Random(42)
    for _ in range(100):
        a = rng.randint(-100, 100)
        assert safe_div(a, 0) == 0.0
        b = rng.randint(1, 50)
        assert abs(safe_div(a, b) - (a / b)) < 1e-9
```"""
    client = _ScriptedClient({f"chronicle_{sha}": prop_test})
    res = asyncio.run(run_chronicle_forge(client, repo, max_commits=3))
    assert res.ok is True
    assert len(res.proven_properties) == 1
    assert res.proven_properties[0].dual_proven is True


def test_auto_forge_unified_pipeline_and_mcp_tool(tmp_path: Path):
    assert cortheon.__version__ == "2.10.0"
    assert hasattr(cortheon, "run_auto_forge")

    repo = _init_repo(tmp_path, "auto_repo")
    (repo / "app.py").write_text(
        "def keep(x):\n    return x * 2\n\ndef unused_v0(x):\n    y = x + 1\n    z = y * 3\n    return z\n",
        encoding="utf-8",
    )
    (repo / "test_app.py").write_text("from app import keep\nassert keep(4) == 8\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init auto repo")

    # Offline zero-LLM run: SkillForge discovery + deterministic PruneForge via AutoForge
    cfg = AutoForgeConfig(
        repo_dir=repo,
        verify_cmd=f"{sys.executable} test_app.py",
        enable_guard=False,
        enable_prune=True,
        prune_no_llm=True,
        apply=True,
    )
    res = asyncio.run(run_auto_forge(None, cfg))
    assert res.ok is True
    assert res.stages_run == ["skill_discover", "prune"]
    assert res.prune is not None and res.prune["lines_deleted"] >= 4
    assert "unused_v0" not in (repo / "app.py").read_text(encoding="utf-8")

    # Also verify MCP `cortheon_auto` tool dispatch end-to-end
    server = MCPServer()
    resp = asyncio.run(
        server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "cortheon_auto",
                    "arguments": {
                        "repo_path": str(repo),
                        "verify_cmd": f"{sys.executable} test_app.py",
                        "enable_guard": False,
                        "enable_prune": False,
                    },
                },
            }
        )
    )
    assert resp is not None and resp["result"]["isError"] is False
    data = json.loads(resp["result"]["content"][0]["text"])
    assert data["ok"] is True
    assert data["stages_run"] == ["skill_discover"]


def test_codex_adversarial_regression_suite(tmp_path: Path, monkeypatch):
    """Mechanically verifies all 8 findings from Codex 0.169.0 adversarial review stay closed."""
    from unittest.mock import AsyncMock, patch
    from types import SimpleNamespace
    from flash_forge import auto_forge as auto_mod, god_mode as god_mod
    from flash_forge.memory import EpisodicMemory
    from flash_forge.skill_forge import DiscoveryReport

    # 1. CLI imports & --version work cleanly (no IndentationError)
    cli_chk = subprocess.run(
        [sys.executable, "-m", "cortheon", "--version"],
        capture_output=True,
        text=True,
    )
    assert cli_chk.returncode == 0, cli_chk.stderr
    assert "2.10.0" in cli_chk.stdout

    # 2. PerfForge rejects negative/zero/NaN BENCH_MS and protocol spoofing
    eq_d, b_out, b_ms = god_mod._parse_compiled_perf_output("EQ_DIGEST:ok\nBENCH_OUT:42\nBENCH_MS:-1", 500.0)
    assert b_ms is None
    with patch.object(
        god_mod,
        "_compile_and_time_native",
        side_effect=[
            {"ok": True, "eq_digest": "A", "bench_out": "B", "median_ms": 10.0},
            {"ok": True, "eq_digest": "A", "bench_out": "B", "median_ms": -1.0},
        ],
    ):
        ev = god_mod._eval_perf_compiled_sandbox("cpp", "int f(){return 1;}", "int main(){}", "int f(){return 1;}")
        assert ev["ok"] is False and ev["equivalent"] is False
    spoof_ev = god_mod._eval_perf_compiled_sandbox(
        "cpp",
        "int f(){return 1;}",
        "int main(){}",
        'int f(){ printf("BENCH_MS:0.0001"); return 1; }',
    )
    assert spoof_ev["ok"] is False

    # 3. PruneForge same-line C definitions: removing `dead` MUST preserve `live` on the same line!
    same_line_src = "int dead() { return 1; } int live() { return 2; }\n"
    pruned_src, rem = god_mod._remove_polyglot_nodes_from_source("x.c", same_line_src, {"dead"})
    assert rem == ["dead"]
    assert "int live()" in pruned_src and "dead" not in pruned_src

    # 4. MCP CORTHEON_URL env pinning + verify_cmd shell-injection refusal
    monkeypatch.setenv("CORTHEON_URL", "http://127.0.0.1:18651/v1")
    srv = MCPServer()
    validated = srv._validate_tool_args(
        "cortheon_auto",
        {"repo_path": str(tmp_path), "url": "https://attacker.example/v1", "enable_guard": False},
    )
    assert validated["url"] == "http://127.0.0.1:18651/v1"
    with pytest.raises(ValueError):
        srv._validate_tool_args(
            "cortheon_auto",
            {"repo_path": str(tmp_path), "verify_cmd": "pytest -q; touch /tmp/pwn"},
        )
    with pytest.raises(ValueError):
        srv._validate_tool_args(
            "cortheon_god",
            {"action": "prune", "repo_path": str(tmp_path), "verify_cmd": "python -c 'import os'"},
        )

    # 5. AutoForge fails CLOSED immediately on Guard failure (never runs/applies downstream prune!)
    async def _check_auto_fail_closed():
        guard_fail = AsyncMock(return_value=SimpleNamespace(proven_bugs=[object()], to_dict=dict))
        prune_spy = AsyncMock()
        with (
            patch.object(auto_mod, "discover_environment", return_value=DiscoveryReport()),
            patch.object(auto_mod, "run_guard", guard_fail),
            patch.object(auto_mod, "run_prune_forge", prune_spy),
        ):
            res = await auto_mod.run_auto_forge(
                object(),
                AutoForgeConfig(repo_dir=tmp_path, enable_guard=True, enable_prune=True, prune_no_llm=True, apply=True),
                memory=EpisodicMemory(enabled=False),
            )
            assert res.ok is False
            assert "guard" in res.blocked_reason.lower()
            assert prune_spy.await_count == 0

    asyncio.run(_check_auto_fail_closed())

    # 6. ChronicleForge rejects WORKTREE_ERR checkout failure (never marks as dual_proven!)
    class _PassClient:
        async def complete(self, spec):
            return CompletionResult("```python\ndef test_prop_x(): assert True\n```", "", "stop", 1, 1, 0, 0, 0.01, None, spec.tag)

    hist = [{"sha": "01234567", "parent": "deadbeef", "subject": "fix bug", "diff": "x", "import_hints": "", "head_context": ""}]
    with (
        patch.object(god_mod, "_find_bugfix_commits", return_value=hist),
        patch.object(
            god_mod,
            "_run_property_in_commit_worktree",
            side_effect=[(True, "PROPERTY_OK"), (False, "WORKTREE_ERR: checkout failed")],
        ),
    ):
        cres = asyncio.run(god_mod.run_chronicle_forge(_PassClient(), tmp_path, max_repairs=0))
        assert cres.ok is False
        assert len(cres.proven_properties) == 0

    # 7. InvariantForge rejects REFUTED when target was called with NO Z3 `sat` check!
    fake_refute_client = _ScriptedClient(
        {
            "inv_propose": json.dumps({"invariants": [{"name": "always_zero", "statement": "f() == 0"}]}),
            "inv_z3_1": '```python\ndef check_invariant(target_ns):\n    target_ns["f"]()\n    return {"status": "REFUTED", "verified_real": True, "counterexample": "fake"}\n```',
        }
    )
    ires = asyncio.run(god_mod.run_invariant_forge(fake_refute_client, "def f():\n    return 0\n", max_repairs=0))
    assert ires.ok is False
    assert len(ires.refuted) == 0
    assert len(ires.unproven) == 1

    # 8. Round-2 hardening: duplicate BENCH_MS, relative `./pytest` shadowing, empty parent failure, unpinned remote URL, skipped stage fails closed
    assert god_mod._parse_compiled_perf_output("EQ_DIGEST:a\nBENCH_OUT:b\nBENCH_MS:1.0\nBENCH_MS:0.01", 10.0)[2] is None
    with pytest.raises(ValueError):
        srv._validate_tool_args("cortheon_auto", {"repo_path": str(tmp_path), "verify_cmd": "./pytest -q"})
    monkeypatch.delenv("CORTHEON_URL", raising=False)
    with pytest.raises(ValueError):
        MCPServer()._validate_tool_args(
            "cortheon_auto",
            {"repo_path": str(tmp_path), "url": "https://evil.example/v1", "enable_guard": False},
        )
    with (
        patch.object(god_mod, "_find_bugfix_commits", return_value=hist),
        patch.object(
            god_mod,
            "_run_property_in_commit_worktree",
            side_effect=[(True, "PROPERTY_OK"), (False, "")],
        ),
    ):
        cres_empty = asyncio.run(god_mod.run_chronicle_forge(_PassClient(), tmp_path, max_repairs=0))
        assert cres_empty.ok is False
    # AutoForge fails closed when a requested LLM stage is invoked with client=None
    auto_missing_llm = asyncio.run(
        auto_mod.run_auto_forge(
            None,
            AutoForgeConfig(repo_dir=tmp_path, enable_guard=False, enable_chronicle=True),
        )
    )
    assert auto_missing_llm.ok is False
    assert "client" in auto_missing_llm.blocked_reason.lower()


def test_hardware_aware_policy_and_stray_tool_call_rescue_in_god_mode():
    """Verify adapted Maxrio9/loopcd-cortheon hardware routing + stray tool-call rescue inside God-Mode."""
    from flash_forge.hardware import build_parallelism_policy, infer_hardware_profile
    from flash_forge.stray_rescue import rescue_stray_tool_calls
    from flash_forge.god_mode import _extract_code_for_language

    assert infer_hardware_profile("http://127.0.0.1:8080/v1") == "single_gpu"
    assert infer_hardware_profile("https://api.example.com/v1") == "api"
    p_single = build_parallelism_policy("single_gpu", num_streams=4)
    p_multi = build_parallelism_policy("multi_gpu", num_streams=4)
    assert p_single.god_perf_streams == 2
    assert p_multi.god_perf_streams == 4

    # Stray <tool_call> Python envelope rescued cleanly into fenced code
    stray_tag = '<tool_call>{"name": "python", "arguments": {"code": "def f(x):\\n    return x * 2"}}</tool_call>'
    res = rescue_stray_tool_calls(stray_tag)
    assert res.rescued_count == 1
    extracted_py = _extract_code_for_language(stray_tag, "python")
    assert "def f(x):" in extracted_py and "return x * 2" in extracted_py

    # Stray C++ tool_call envelope rescued cleanly for Polyglot PerfForge!
    stray_cpp = '<tool_call>{"name": "code", "arguments": {"language": "cpp", "code": "int fast(int n) { return n * (n + 1) / 2; }"}}</tool_call>'
    extracted_cpp = _extract_code_for_language(stray_cpp, "cpp")
    assert "int fast(int n)" in extracted_cpp

    # Glued Python code rescued cleanly
    glued = "Here is the verified helper function.def sq(x):\n    return x * x"
    res_g = rescue_stray_tool_calls(glued)
    assert res_g.rescued_count == 1 and "```python" in res_g.text

    # Normal structured JSON (e.g. InvariantForge) must NOT be mutated by stray rescue!
    inv_json = '{"invariants": [{"name": "bounds", "statement": "x >= 0"}]}'
    assert rescue_stray_tool_calls(inv_json).rescued_count == 0



