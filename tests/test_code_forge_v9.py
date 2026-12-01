"""Offline unit tests for CodeForge v9:
- Polyglot target-language detection (C, C++, Fortran/OpenMP, Rust, Go vs Python default)
- C++20 compiler-feedback + warning-clean ("Tests + Clean") TIR self-repair inside the OS sandbox
- Rust warning-clean ("Tests + Clean") TIR self-repair inside the OS sandbox
- Zero-dependency Python static hygiene gate + strictly non-regressive clean-code repair
- Smart-triggered brute-fuzzer skipping wasted calls on unanimous >=3-sample Wave 1
- Budgeted Wave-1 inline TIR repair cap & structured multi-turn `repair_trajectories` logging
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

from flash_forge.client import CallSpec, CompletionResult
from flash_forge.code_forge import (
    check_python_hygiene,
    detect_target_language,
    solve_code,
)
from flash_forge.memory import EpisodicMemory
from flash_forge.skill_loader import SkillPack


def _mk_res(content: str, *, tag: str = "", tokens: int = 120, latency_s: float = 0.02) -> CompletionResult:
    return CompletionResult(
        content=content,
        reasoning="",
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=tokens,
        reasoning_tokens=10,
        cached_tokens=0,
        latency_s=latency_s,
        tag=tag,
    )


class _ScriptedCodeClient:
    def __init__(self, handler: Callable[[CallSpec], Any]) -> None:
        self._handler = handler
        self.seen_tags: list[str] = []
        self.seen_prompts: dict[str, str] = {}

    async def complete(self, spec: CallSpec) -> CompletionResult:
        self.seen_tags.append(spec.tag)
        self.seen_prompts[spec.tag] = spec.messages[-1]["content"]
        out = self._handler(spec)
        if asyncio.iscoroutine(out):
            return await out
        return out


def test_detect_target_language_conservative_python_default_and_compiled_detection():
    assert detect_target_language("Write a Python 3 program that runs in O(N log N) like C++.") == "python"
    assert detect_target_language("Read N integers from stdin and print their sum.") == "python"
    assert detect_target_language("Write a C++20 program that reads N and prints 2*N.") == "cpp"
    assert detect_target_language("Implement a parallel Fortran 90 kernel with !$omp parallel do.") == "fortran"
    assert detect_target_language("Write a C11 program using <stdio.h> to compute factorials.") == "c"
    assert detect_target_language("Write a Rust program to solve the knapsack problem.") == "rust"
    assert detect_target_language("Write a Go program reading stdin and printing stdout.") == "go"
    assert detect_target_language("Anything", explicit="c++") == "cpp"
    assert detect_target_language("Anything", explicit="f90") == "fortran"


def test_check_python_hygiene_zero_fp_on_clean_and_catches_real_warnings():
    clean_code = (
        "import sys\n"
        "def solve(nums: list[int]) -> int:\n"
        "    return sum(x * x for x in nums)\n"
    )
    assert check_python_hygiene(clean_code) == []

    sloppy_code = (
        "from math import *\n"
        "def f(acc=[]):\n"
        "    try:\n"
        "        assert (len(acc) >= 0, 'always true tuple')\n"
        "    except:\n"
        "        pass\n"
        "    d = {'a': 1, 'a': 2}\n"
        "    return d\n"
    )
    warns = check_python_hygiene(sloppy_code)
    joined = "\n".join(warns)
    assert "wildcard import" in joined
    assert "mutable default" in joined
    assert "bare 'except:'" in joined
    assert "always True" in joined
    assert "duplicate dict" in joined


_CPP_SUM_PROBLEM = (
    "Write a C++20 program that reads an integer N from standard input and prints N * (N + 1) / 2.\n\n"
    "### Sample Input 1\n```\n4\n```\n"
    "### Sample Output 1\n```\n10\n```\n\n"
    "### Sample Input 2\n```\n10\n```\n"
    "### Sample Output 2\n```\n55\n```\n"
)


@pytest.mark.skipif(not (shutil.which("clang++") or shutil.which("g++")), reason="Requires C++ compiler")
def test_v9_cpp_compiler_feedback_and_warning_clean_tir_repair(tmp_path: Path):
    """Slot 1 hits a hard compile error -> fixed cleanly by compiler-feedback TIR;
    Slot 2 compiles with -Wall unused-variable warning -> cleaned by Tests+Clean TIR;
    both emit verified multi-turn repair_trajectories."""

    def _handle(spec: CallSpec) -> CompletionResult:
        if spec.tag == "w1_cpp_radically_simple":
            # Hard compile error: missing semicolon + undeclared identifier
            return _mk_res(
                "```cpp\n#include <iostream>\nint main() { long long n; std::cin >> n; std::cout << n*(n+1)/2 << '\\n' }\n```",
                tag=spec.tag,
            )
        if spec.tag == "w1_cpp_radically_simple_fix1":
            prompt = spec.messages[-1]["content"]
            assert "COMPILER ERROR" in prompt
            return _mk_res(
                "```cpp\n#include <iostream>\nint main() { long long n = 0; if (std::cin >> n) std::cout << (n * (n + 1) / 2) << '\\n'; return 0; }\n```",
                tag=spec.tag,
            )
        if spec.tag == "w1_cpp_first_principles":
            # Passes tests, but triggers -Wunused-variable warning!
            return _mk_res(
                "```cpp\n#include <iostream>\nint main() { int dead_var = 99; long long n = 0; std::cin >> n; std::cout << (n * (n + 1) / 2) << '\\n'; return 0; }\n```",
                tag=spec.tag,
            )
        if spec.tag == "w1_cpp_first_principles_fix1":
            prompt = spec.messages[-1]["content"]
            assert "COMPILER WARNINGS" in prompt
            assert "dead_var" in prompt
            return _mk_res(
                "```cpp\n#include <iostream>\nint main() { long long n = 0; if (std::cin >> n) std::cout << (n * (n + 1) / 2) << '\\n'; return 0; }\n```",
                tag=spec.tag,
            )
        raise AssertionError(f"Unexpected call: {spec.tag}")

    client = _ScriptedCodeClient(_handle)
    trace = asyncio.run(
        solve_code(
            client,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem.db", enabled=False),
            _CPP_SUM_PROBLEM,
            num_wave1_streams=2,
            max_code_repairs=2,
            enable_clean_gate=True,
        )
    )
    assert trace.target_language == "cpp"
    assert trace.verified is True
    assert trace.winner_clean is True
    assert trace.clean_repairs_used >= 1
    assert "dead_var" not in trace.winner_code
    stages = {t["stage"] for t in trace.repair_trajectories}
    assert "compiler_tir_repair" in stages
    assert "compiler_clean_repair" in stages


@pytest.mark.skipif(not shutil.which("rustc"), reason="Requires rustc")
def test_v9_rust_warning_clean_tir_repair(tmp_path: Path):
    """Rust candidate compiles and passes samples with an unused variable warning;
    CodeForge v9 feeds exact rustc warning back and promotes the clean zero-warning binary."""
    rust_prob = (
        "Write a Rust program that reads a single integer N from stdin and prints N + 1.\n\n"
        "### Sample Input 1\n```\n41\n```\n"
        "### Sample Output 1\n```\n42\n```\n"
    )

    def _handle(spec: CallSpec) -> CompletionResult:
        if spec.tag == "w1_rust_radically_simple":
            return _mk_res(
                "```rust\nuse std::io::Read;\nfn main() {\n    let unused_flag = 123;\n    let mut s = String::new();\n    std::io::stdin().read_to_string(&mut s).unwrap();\n    let n: i64 = s.trim().parse().unwrap();\n    println!(\"{}\", n + 1);\n}\n```",
                tag=spec.tag,
            )
        if spec.tag == "w1_rust_radically_simple_fix1":
            assert "unused_flag" in spec.messages[-1]["content"]
            return _mk_res(
                "```rust\nuse std::io::Read;\nfn main() {\n    let mut s = String::new();\n    std::io::stdin().read_to_string(&mut s).unwrap();\n    let n: i64 = s.trim().parse().unwrap();\n    println!(\"{}\", n + 1);\n}\n```",
                tag=spec.tag,
            )
        raise AssertionError(f"Unexpected call: {spec.tag}")

    client = _ScriptedCodeClient(_handle)
    trace = asyncio.run(
        solve_code(
            client,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem.db", enabled=False),
            rust_prob,
            num_wave1_streams=1,
            max_code_repairs=1,
            enable_clean_gate=True,
        )
    )
    assert trace.target_language == "rust"
    assert trace.verified is True
    assert trace.winner_clean is True
    assert trace.clean_repairs_used == 1
    assert "unused_flag" not in trace.winner_code


def test_v9_python_clean_gate_repairs_slop_and_never_regresses(tmp_path: Path):
    """When the passing Python leader has static warnings (bare except / mutable default),
    v9 repairs it cleanly and records the trajectory; if repair breaks tests, original winner is kept."""
    prob = (
        "Read an integer N from standard input and print N * 3.\n\n"
        "### Sample Input 1\n```\n2\n```\n### Sample Output 1\n```\n6\n```\n\n"
        "### Sample Input 2\n```\n4\n```\n### Sample Output 2\n```\n12\n```\n\n"
        "### Sample Input 3\n```\n7\n```\n### Sample Output 3\n```\n21\n```\n"
    )

    # 1. Clean repair succeeds -> promoted + trajectory captured; smart brute-fuzz skipped (>=3 samples, 2 agreeing!)
    def _handle_ok(spec: CallSpec) -> CompletionResult:
        if spec.tag.startswith("w1_"):
            return _mk_res(
                "```python\nimport sys\ndef mul(x, cache=[]):\n    try:\n        return x * 3\n    except:\n        return 0\nprint(mul(int(sys.stdin.read().strip())))\n```",
                tag=spec.tag,
            )
        if spec.tag == "v9_clean_repair":
            assert "mutable default" in spec.messages[-1]["content"]
            assert "bare 'except:'" in spec.messages[-1]["content"]
            return _mk_res(
                "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 3)\n```",
                tag=spec.tag,
            )
        raise AssertionError(f"Smart brute-fuzzer should NOT fire on 3-sample unanimous Wave 1! Got: {spec.tag}")

    c_ok = _ScriptedCodeClient(_handle_ok)
    tr_ok = asyncio.run(
        solve_code(
            c_ok,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem1.db", enabled=False),
            prob,
            num_wave1_streams=2,
            max_code_repairs=0,
            enable_brute_fuzz=True,
            brute_fuzz_mode="smart",
            enable_clean_gate=True,
            max_clean_repairs=1,
        )
    )
    assert tr_ok.verified is True
    assert tr_ok.winner_clean is True
    assert tr_ok.clean_repairs_used == 1
    assert "v8_brute_fuzzer" not in c_ok.seen_tags
    assert any(t["stage"] == "compiler_clean_repair" for t in tr_ok.repair_trajectories)

    # 2. Clean repair breaks tests -> strictly rejected, original passing winner preserved (0% regression!)
    def _handle_broken_clean(spec: CallSpec) -> CompletionResult:
        if spec.tag.startswith("w1_"):
            return _mk_res(
                "```python\nimport sys\ndef mul(x, cache=[]):\n    return x * 3\nprint(mul(int(sys.stdin.read().strip())))\n```",
                tag=spec.tag,
            )
        if spec.tag == "v9_clean_repair":
            return _mk_res("```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 999)\n```", tag=spec.tag)
        raise AssertionError(f"Unexpected call: {spec.tag}")

    c_brk = _ScriptedCodeClient(_handle_broken_clean)
    tr_brk = asyncio.run(
        solve_code(
            c_brk,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem2.db", enabled=False),
            prob,
            num_wave1_streams=2,
            max_code_repairs=0,
            enable_brute_fuzz=True,
            brute_fuzz_mode="smart",
            enable_clean_gate=True,
            max_clean_repairs=1,
        )
    )
    assert tr_brk.verified is True
    assert tr_brk.winner_clean is False
    assert "x * 3" in tr_brk.winner_code
    assert tr_brk.clean_repairs_used == 0
