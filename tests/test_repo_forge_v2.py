"""Offline unit tests for RepoForge v2 (flash_forge/dev_agent.py):
- Parallel streaming multi-file worktree racing with early-abort on >=2 clean passing patches
- Inline Wave-1 Executable TIR Self-Repair on patch-apply errors & failing multi-file assertions
- Multi-turn `repair_trajectories` capture + live `on_event` streaming
- Clean diff hygiene gate (warning-clean patch beats sloppy passing patch, 0% regression risk)
- Polyglot non-Python repo slicing & verification (C/C++ Makefile repo with clang/gcc)
- OS-sandboxed worktree verification isolating host filesystem writes
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from flash_forge.client import CallSpec, CompletionResult
from flash_forge.dev_agent import run_repo_forge
from flash_forge.memory import EpisodicMemory
from flash_forge.skill_loader import SkillPack


def _mk_res(content: str, *, tag: str = "") -> CompletionResult:
    return CompletionResult(
        content=content,
        reasoning="",
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=120,
        reasoning_tokens=10,
        cached_tokens=0,
        latency_s=0.02,
        tag=tag,
    )


class _ScriptedRepoClient:
    def __init__(self, handler: Callable[[CallSpec], Any]) -> None:
        self._handler = handler
        self.seen_tags: list[str] = []

    def reset_stats(self) -> None:
        pass

    async def probe(self) -> None:
        pass

    async def warm_prefix(self, *args: Any, **kwargs: Any) -> None:
        pass

    def stats_dict(self) -> dict[str, int]:
        return {"calls": len(self.seen_tags)}

    async def complete(self, spec: CallSpec) -> CompletionResult:
        self.seen_tags.append(spec.tag)
        out = self._handler(spec)
        if asyncio.iscoroutine(out):
            return await out
        return out


def _init_git_repo(repo: Path, files: dict[str, str]) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


_MULTI_FILE_PY_REPO = {
    "pricing.py": "def discount(price: int, pct: int) -> int:\n    return price - (price * pct // 1000)\n",
    "checkout.py": (
        "from pricing import discount\n\n"
        "def total_cents(items: list[int], pct: int) -> int:\n"
        "    return sum(discount(x, pct) for x in items)\n"
    ),
    "test_checkout.py": (
        "from checkout import total_cents\n"
        "from pricing import discount\n\n"
        "def test_discount_and_checkout():\n"
        "    assert discount(1000, 10) == 900\n"
        "    assert total_cents([1000, 2000], 25) == 2250\n"
    ),
}

_GOOD_PY_PATCH = (
    "<<<EDIT: pricing.py>>>\n"
    "<<<SEARCH>>>\n"
    "    return price - (price * pct // 1000)\n"
    "<<<REPLACE>>>\n"
    "    return price - (price * pct // 100)\n"
    "<<<END_EDIT>>>"
)


def test_repo_forge_v2_inline_tir_repair_and_early_abort_and_trajectories(tmp_path: Path):
    """Slot 1 fails on try 1 (wrong search block / failing test) -> rescued in-place by TIR repair;
    Slot 2 passes cleanly on try 1; Slot 3 lags and is cancelled by early-abort once 2 clean worktrees pass."""
    repo = _init_git_repo(tmp_path / "shop", _MULTI_FILE_PY_REPO)
    events: list[dict[str, Any]] = []

    async def _handle(spec: CallSpec) -> CompletionResult:
        if spec.tag == "dev_recon":
            return _mk_res('{"files_to_read":["pricing.py","checkout.py","test_checkout.py"],"search_queries":[],"hypotheses":["div by 1000"],"invariants":[],"edge_cases":[]}', tag=spec.tag)
        if spec.tag == "dev_w1_minimal_surgical":
            # Wrong formula (off by one: // 101) -> fails pytest!
            return _mk_res(
                "<<<EDIT: pricing.py>>>\n<<<SEARCH>>>\n    return price - (price * pct // 1000)\n<<<REPLACE>>>\n    return price - (price * pct // 101)\n<<<END_EDIT>>>",
                tag=spec.tag,
            )
        if spec.tag == "dev_w1_minimal_surgical_fix1":
            assert "VERIFY COMMAND" in spec.messages[-1]["content"]
            return _mk_res(_GOOD_PY_PATCH, tag=spec.tag)
        if spec.tag == "dev_w1_first_principles":
            return _mk_res(_GOOD_PY_PATCH, tag=spec.tag)
        if spec.tag == "dev_w1_edge_skeptic":
            await asyncio.sleep(5.0)  # Lagging slot — MUST be early-aborted!
            return _mk_res(_GOOD_PY_PATCH, tag=spec.tag)
        raise AssertionError(f"Unexpected tag: {spec.tag}")

    client = _ScriptedRepoClient(_handle)
    res = asyncio.run(
        run_repo_forge(
            client,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem.db", enabled=False),
            repo,
            "Fix percentage discount math in pricing.py so checkout totals are exact.",
            f"{sys.executable} -m pytest -q test_checkout.py",
            num_streams=3,
            max_repairs=1,
            early_abort_on_consensus=True,
            on_event=events.append,
        )
    )
    assert res.ok is True
    assert res.winner_clean is True
    assert res.wave2_triggered is False
    assert res.early_aborted_slots == 1
    assert res.repairs_used == 1
    assert "pricing.py" in res.touched_files
    assert "// 100" in res.diff_text
    assert any(t["stage"] == "compiler_tir_repair" and t["repaired_passed"] for t in res.repair_trajectories)
    ev_names = [e["event"] for e in events]
    assert "start" in ev_names and "early_abort" in ev_names and "done" in ev_names


def test_repo_forge_v2_hygiene_prefers_clean_diff_over_sloppy_passing_diff(tmp_path: Path):
    """Two patches both pass pytest, but Slot 1 has a bare `except:` warning while Slot 2 is clean;
    RepoForge v2 MUST select the clean patch."""
    repo = _init_git_repo(tmp_path / "shop_clean", _MULTI_FILE_PY_REPO)

    def _handle(spec: CallSpec) -> CompletionResult:
        if spec.tag == "dev_recon":
            return _mk_res('{"files_to_read":["pricing.py"],"search_queries":[],"hypotheses":[],"invariants":[],"edge_cases":[]}', tag=spec.tag)
        if spec.tag == "dev_w1_minimal_surgical":
            return _mk_res(
                "<<<FILE: pricing.py>>>\ndef discount(price: int, pct: int) -> int:\n    try:\n        return price - (price * pct // 100)\n    except:\n        return 0\n<<<END_FILE>>>",
                tag=spec.tag,
            )
        if spec.tag == "dev_w1_first_principles":
            return _mk_res(_GOOD_PY_PATCH, tag=spec.tag)
        if spec.tag == "dev_redteam":
            return _mk_res("", tag=spec.tag)
        raise AssertionError(f"Unexpected tag: {spec.tag}")

    client = _ScriptedRepoClient(_handle)
    res = asyncio.run(
        run_repo_forge(
            client,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem.db", enabled=False),
            repo,
            "Fix percentage discount in pricing.py cleanly.",
            f"{sys.executable} -m pytest -q test_checkout.py",
            num_streams=2,
            max_repairs=0,
            enable_clean_gate=True,
            enable_redteam=False,
        )
    )
    assert res.ok is True
    assert res.winner_clean is True
    assert res.winner_name == "first_principles"
    assert "except:" not in res.diff_text


@pytest.mark.skipif(not (shutil.which("clang++") or shutil.which("g++")), reason="Requires C++ compiler")
def test_repo_forge_v2_polyglot_cpp_multi_file_worktree(tmp_path: Path):
    """Polyglot C++ multi-file repo (header + source + test) compiles & passes inside sandboxed worktree
    without triggering Python-only pytest red-team hooks."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    repo = _init_git_repo(
        tmp_path / "cpp_repo",
        {
            "math_ops.hpp": "#pragma once\nlong long square(long long x);\n",
            "math_ops.cpp": '#include "math_ops.hpp"\nlong long square(long long x) { return x + x; }\n',
            "test_main.cpp": '#include "math_ops.hpp"\n#include <cassert>\nint main() { assert(square(7) == 49); assert(square(-5) == 25); return 0; }\n',
        },
    )

    def _handle(spec: CallSpec) -> CompletionResult:
        if spec.tag == "dev_recon":
            return _mk_res('{"files_to_read":["math_ops.hpp","math_ops.cpp","test_main.cpp"],"search_queries":[],"hypotheses":["x+x"],"invariants":[],"edge_cases":[]}', tag=spec.tag)
        if spec.tag.startswith("dev_w1_"):
            return _mk_res(
                "<<<EDIT: math_ops.cpp>>>\n<<<SEARCH>>>\nlong long square(long long x) { return x + x; }\n<<<REPLACE>>>\nlong long square(long long x) { return x * x; }\n<<<END_EDIT>>>",
                tag=spec.tag,
            )
        raise AssertionError(f"Non-Python repo must not run Python red-team; unexpected tag: {spec.tag}")

    client = _ScriptedRepoClient(_handle)
    res = asyncio.run(
        run_repo_forge(
            client,  # type: ignore[arg-type]
            SkillPack(),
            EpisodicMemory(db_path=tmp_path / "mem.db", enabled=False),
            repo,
            "Fix square(x) in math_ops.cpp so it returns x*x.",
            f"{cxx} -std=c++20 -O2 -Wall -Wextra -Werror math_ops.cpp test_main.cpp -o test_bin && ./test_bin",
            num_streams=2,
            max_repairs=1,
            apply_winner=True,
        )
    )
    assert res.ok is True
    assert res.winner_clean is True
    assert "x * x" in (repo / "math_ops.cpp").read_text(encoding="utf-8")


def test_parse_patch_ops_whitespace_and_fenced_fallback() -> None:
    from flash_forge.repo_index import parse_patch_ops

    # Trailing whitespace after markers
    ws_edit = "<<<EDIT: src/a.py>>>  \n<<<SEARCH>>>  \nx = 1\n<<<REPLACE>>> \nx = 2\n<<<END_EDIT>>>"
    ops = parse_patch_ops(ws_edit)
    assert len(ops) == 1 and ops[0].rel_path == "src/a.py" and ops[0].kind == "replace"

    # Markdown header + fenced fallback when custom markers are omitted
    fenced = "### src/wal.cpp\n```cpp\nint ok() { return 1; }\n```\n\n**include/wal.hpp**\n```hpp\nint ok();\n```\n"
    ops2 = parse_patch_ops(fenced)
    assert [o.rel_path for o in ops2] == ["src/wal.cpp", "include/wal.hpp"]
    assert all(o.kind == "write" for o in ops2)

    # Path traversal refused in fallback
    bad = "### ../escape.py\n```python\nprint(1)\n```\n"
    assert parse_patch_ops(bad) == []


def test_apply_patch_ops_dedented_search_preserves_indentation(tmp_path: Path) -> None:
    from flash_forge.repo_index import apply_patch_ops, parse_patch_ops

    src = tmp_path / "graph.py"
    src.write_text(
        "class G:\n"
        "    def topo_order(self) -> list[str]:\n"
        "        return list(self.nodes.keys())\n",
        encoding="utf-8",
    )
    # Model omitted the 4-space class indentation in SEARCH/REPLACE
    patch = (
        "<<<EDIT: graph.py>>>\n"
        "<<<SEARCH>>>\n"
        "def topo_order(self) -> list[str]:\n"
        "    return list(self.nodes.keys())\n"
        "<<<REPLACE>>>\n"
        "def topo_order(self) -> list[str]:\n"
        "    return sorted(self.nodes.keys())\n"
        "<<<END_EDIT>>>\n"
    )
    ops = parse_patch_ops(patch)
    ok, err, touched = apply_patch_ops(tmp_path, ops)
    assert ok is True, err
    assert touched == ["graph.py"]
    updated = src.read_text(encoding="utf-8")
    assert "    def topo_order(self) -> list[str]:\n        return sorted(self.nodes.keys())\n" in updated
