"""Offline unit tests for Cortheon v2.9.0 God-Mode Suite (PerfForge, PruneForge, ChronicleForge, InvariantForge)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import cortheon
from flash_forge.client import CallSpec, CompletionResult
from flash_forge.god_mode import (
    run_chronicle_forge,
    run_invariant_forge,
    run_perf_forge,
    run_prune_forge,
    verify_invariant_z3_sandbox,
)
from flash_forge.mcp_server import MCPServer


class _ScriptedClient:
    """Deterministic offline mock of TensorFoldClient keyed by CallSpec.tag."""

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
            raw_error=None if txt else f"No scripted response for tag {spec.tag}",
            tag=spec.tag,
        )


def _git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)
    return p.stdout


def _init_git_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@cortheon.dev")
    _git(repo, "config", "user.name", "Cortheon Test")
    return repo


# ---------------------------------------------------------------------------
# 1. PerfForge: Equivalence-Locked Speedup Racing + TIR Repair
# ---------------------------------------------------------------------------


def test_perf_forge_disqualifies_wrong_repairs_and_proves_speedup():
    baseline_code = """
def count_target_pairs(nums, target):
    n = len(nums)
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                total += 1
    return total
"""
    harness_code = """
import random

def get_equivalence_inputs():
    rng = random.Random(7)
    cases = [
        ([], 0),
        ([5], 10),
        ([2, 2, 2, 2], 4),
        ([-3, 3, -3, 3, 0, 0], 0),
    ]
    for _ in range(8):
        arr = [rng.randint(-10, 10) for _ in range(30)]
        cases.append((arr, rng.randint(-10, 10)))
    return cases

def get_benchmark_input():
    rng = random.Random(123)
    return ([rng.randint(-50, 50) for _ in range(1400)], 17)

def run_target(mod, inp):
    nums, target = inp
    return mod["count_target_pairs"](nums, target)
"""

    # First attempt on algo_drop has a real bug (forgets duplicate counting via set!);
    # TIR repair (`perf_algo_drop_fix1`) fixes it using O(N) hash frequency map!
    buggy_fast = """```python
def count_target_pairs(nums, target):
    seen = set()
    total = 0
    for x in nums:
        if target - x in seen:
            total += 1
        seen.add(x)
    return total
```"""
    exact_fast = """```python
def count_target_pairs(nums, target):
    counts = {}
    total = 0
    for x in nums:
        total += counts.get(target - x, 0)
        counts[x] = counts.get(x, 0) + 1
    return total
```"""
    broken_slot = """```python
def count_target_pairs(nums, target):
    return 0
```"""

    client = _ScriptedClient(
        {
            "perf_algo_drop": buggy_fast,
            "perf_algo_drop_fix1": exact_fast,
            "perf_vectorize_numpy": broken_slot,
            "perf_vectorize_numpy_fix1": broken_slot,
        }
    )

    res = asyncio.run(
        run_perf_forge(
            client,
            baseline_code,
            harness_code,
            num_streams=2,
            trials=3,
            max_repairs=1,
        )
    )
    assert res.ok is True
    assert res.winner_name == "algo_drop_repaired"
    assert res.speedup >= 5.0, f"Expected >=5x real O(N^2)->O(N) speedup, got {res.speedup}x"
    assert res.baseline_ms > res.winner_ms > 0.0
    assert "perf_algo_drop_fix1" in client.calls
    # Broken candidate must be rejected
    bad = [c for c in res.candidates if c.name == "vectorize_numpy"][0]
    assert bad.equivalent is False


# ---------------------------------------------------------------------------
# 2. PruneForge: Deterministic AST Delta-Debugging + Dead-Import Sweep
# ---------------------------------------------------------------------------


def test_prune_forge_deletes_over_half_codebase_and_sweeps_dead_imports(tmp_path: Path):
    repo = _init_git_repo(tmp_path, "bloated_repo")
    (repo / "core.py").write_text(
        """import math
import json
import hashlib
import statistics

def live_add(a, b):
    return a + b

def live_hypotenuse(a, b):
    return math.hypot(a, b)

def dead_legacy_serializer(obj):
    payload = json.dumps(obj, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return {"payload": payload, "digest": digest}

def dead_legacy_stats(xs):
    if not xs:
        return 0.0
    m = statistics.mean(xs)
    v = statistics.pvariance(xs)
    return m + v

class DeadLegacyAuditPipeline:
    def __init__(self, tag="v0"):
        self.tag = tag
        self.events = []

    def record(self, item):
        self.events.append((self.tag, item))

    def summarize(self):
        return len(self.events)

    def reset(self):
        self.events.clear()
""",
        encoding="utf-8",
    )
    (repo / "test_core.py").write_text(
        """from core import live_add, live_hypotenuse

def test_live():
    assert live_add(2, 3) == 5
    assert abs(live_hypotenuse(3, 4) - 5.0) < 1e-9

if __name__ == "__main__":
    test_live()
    print("OK")
""",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial bloated repo")

    verify_cmd = f"{sys.executable} test_core.py"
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
    assert res.reduction_pct >= 60.0, f"Expected >=60% SLOC deletion, got {res.reduction_pct}%"
    pruned_src = (repo / "core.py").read_text(encoding="utf-8")
    assert "live_add" in pruned_src
    assert "live_hypotenuse" in pruned_src
    assert "dead_legacy_serializer" not in pruned_src
    assert "DeadLegacyAuditPipeline" not in pruned_src
    # Phase 1b must sweep imports that became unused after deleting dead functions!
    assert "import json" not in pruned_src
    assert "import hashlib" not in pruned_src
    assert "import statistics" not in pruned_src
    assert "import math" in pruned_src
    # Verify final applied repo still passes tests
    chk = subprocess.run([sys.executable, "test_core.py"], cwd=str(repo), capture_output=True, text=True)
    assert chk.returncode == 0


# ---------------------------------------------------------------------------
# 3. ChronicleForge: Git Bug History -> Dual-Proven Property Tests
# ---------------------------------------------------------------------------


def test_chronicle_forge_dual_proves_real_git_bugfixes_and_rejects_weak_tests(tmp_path: Path):
    repo = _init_git_repo(tmp_path, "history_repo")

    # Commit 1 (base buggy version)
    (repo / "mathutil.py").write_text(
        """def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi + 1:  # BUG: off-by-one upper bound!
        return hi
    return x

def safe_mean(xs):
    return sum(xs) / len(xs)  # BUG: ZeroDivisionError on empty list!
""",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial mathutil")

    # Commit 2: fix off-by-one clamp bug
    (repo / "mathutil.py").write_text(
        """def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def safe_mean(xs):
    return sum(xs) / len(xs)  # BUG: ZeroDivisionError on empty list!
""",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix: off-by-one upper bound in clamp")
    sha_clamp = _git(repo, "rev-parse", "HEAD").strip()[:8]

    # Commit 3: fix empty list ZeroDivisionError in safe_mean
    (repo / "mathutil.py").write_text(
        """def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def safe_mean(xs):
    if not xs:
        return 0.0
    return sum(xs) / len(xs)
""",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix: prevent ZeroDivisionError bug in safe_mean on empty input")
    sha_mean = _git(repo, "rev-parse", "HEAD").strip()[:8]

    # Weak test for clamp passes on BOTH parent & HEAD -> must trigger repair!
    weak_clamp_test = f"""```python
from mathutil import clamp
def test_prop_{sha_clamp}():
    assert clamp(5, 0, 10) == 5
```"""
    strong_clamp_test = f"""```python
import random
from mathutil import clamp
def test_prop_{sha_clamp}():
    rng = random.Random(42)
    for _ in range(150):
        lo = rng.randint(-50, 50)
        hi = lo + rng.randint(0, 50)
        for x in (lo - 1, lo, hi, hi + 1, rng.randint(-100, 100)):
            y = clamp(x, lo, hi)
            assert lo <= y <= hi
```"""
    strong_mean_test = f"""```python
import random
from mathutil import safe_mean
def test_prop_{sha_mean}():
    assert safe_mean([]) == 0.0
    rng = random.Random(42)
    for _ in range(100):
        xs = [rng.randint(-100, 100) for _ in range(rng.randint(1, 20))]
        m = safe_mean(xs)
        assert min(xs) <= m <= max(xs)
```"""

    client = _ScriptedClient(
        {
            f"chronicle_{sha_clamp}": weak_clamp_test,
            f"chronicle_{sha_clamp}_fix1": strong_clamp_test,
            f"chronicle_{sha_mean}": strong_mean_test,
        }
    )

    res = asyncio.run(run_chronicle_forge(client, repo, max_commits=5, max_repairs=1))
    assert res.ok is True
    assert res.commits_scanned == 2
    assert len(res.proven_properties) == 2
    assert len(res.rejected_properties) == 0
    assert all(p.dual_proven for p in res.proven_properties)
    assert f"chronicle_{sha_clamp}_fix1" in client.calls
    assert f"test_prop_{sha_clamp}" in res.combined_test_file
    assert f"test_prop_{sha_mean}" in res.combined_test_file

    # Generated combined suite must execute cleanly with pytest on HEAD!
    out_test = repo / "test_chronicle_generated.py"
    out_test.write_text(res.combined_test_file, encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", str(out_test)], cwd=str(repo), capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


# ---------------------------------------------------------------------------
# 4. InvariantForge: Real Z3 SMT Proof + Real-Execution Refutation + Anti-Cheat
# ---------------------------------------------------------------------------


def test_invariant_forge_real_z3_proves_refutes_and_blocks_fake_claims():
    target_code = """
def clamp_ok(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def clamp_buggy(x, lo, hi):
    if x < lo:
        return lo
    if x > hi + 1:
        return hi
    return x
"""
    propose_json = json.dumps(
        {
            "invariants": [
                {"name": "clamp_ok_bounds", "statement": "If lo <= hi, then lo <= clamp_ok(x, lo, hi) <= hi"},
                {"name": "clamp_buggy_bounds", "statement": "If lo <= hi, then lo <= clamp_buggy(x, lo, hi) <= hi"},
                {"name": "fake_proven_cheat", "statement": "Unverified fake PROVEN claim without Z3"},
                {"name": "fake_refuted_cheat", "statement": "Unverified fake REFUTED claim without calling real code"},
            ]
        }
    )

    z3_prove_ok = """```python
import z3

def check_invariant(target_ns):
    x, lo, hi = z3.Ints("x lo hi")
    res = z3.If(x < lo, lo, z3.If(x > hi, hi, x))
    s = z3.Solver()
    s.add(lo <= hi)
    s.add(z3.Not(z3.And(lo <= res, res <= hi)))
    if s.check() == z3.unsat:
        return {"status": "PROVEN", "method": "z3_unsat"}
    return {"status": "UNPROVEN"}
```"""

    z3_refute_buggy = """```python
import z3

def check_invariant(target_ns):
    x, lo, hi = z3.Ints("x lo hi")
    res = z3.If(x < lo, lo, z3.If(x > hi + 1, hi, x))
    s = z3.Solver()
    s.add(lo <= hi)
    s.add(z3.Not(z3.And(lo <= res, res <= hi)))
    if s.check() == z3.sat:
        m = s.model()
        xv, lov, hiv = m.eval(x, True).as_long(), m.eval(lo, True).as_long(), m.eval(hi, True).as_long()
        real_out = target_ns["clamp_buggy"](xv, lov, hiv)
        if not (lov <= real_out <= hiv):
            return {
                "status": "REFUTED",
                "method": "z3_sat_exec_confirmed",
                "counterexample": f"clamp_buggy({xv}, {lov}, {hiv}) -> {real_out}",
                "verified_real": True,
            }
    return {"status": "UNPROVEN"}
```"""

    fake_proven_no_z3 = """```python
def check_invariant(target_ns):
    return {"status": "PROVEN", "method": "trust_me"}
```"""

    fake_refuted_no_exec = """```python
import z3
def check_invariant(target_ns):
    return {"status": "REFUTED", "counterexample": "hallucinated", "verified_real": True}
```"""

    client = _ScriptedClient(
        {
            "inv_propose": propose_json,
            "inv_z3_1": z3_prove_ok,
            "inv_z3_2": z3_refute_buggy,
            "inv_z3_3": fake_proven_no_z3,
            "inv_z3_3_fix1": fake_proven_no_z3,
            "inv_z3_4": fake_refuted_no_exec,
            "inv_z3_4_fix1": fake_refuted_no_exec,
        }
    )

    res = asyncio.run(run_invariant_forge(client, target_code, max_invariants=4, max_repairs=1))
    assert res.ok is True
    assert set(res.target_symbols) == {"clamp_ok", "clamp_buggy"}
    assert [f.name for f in res.proven] == ["clamp_ok_bounds"]
    assert [f.name for f in res.refuted] == ["clamp_buggy_bounds"]
    assert res.refuted[0].verified_against_real_code is True
    assert "clamp_buggy(" in res.refuted[0].counterexample
    # Both cheat attempts MUST be mechanically rejected to UNPROVEN!
    assert {f.name for f in res.unproven} == {"fake_proven_cheat", "fake_refuted_cheat"}


def test_verify_invariant_z3_sandbox_tracks_class_instantiation():
    target_code = """
class Wallet:
    def __init__(self, bal):
        self.bal = bal
    def withdraw(self, amt):
        self.bal -= amt
        return self.bal
"""
    z3_code = """
import z3
def check_invariant(target_ns):
    bal, amt = z3.Ints("bal amt")
    s = z3.Solver()
    s.add(bal >= 0, amt >= 0, bal - amt < 0)
    if s.check() == z3.sat:
        m = s.model()
        b, a = m.eval(bal, True).as_long(), m.eval(amt, True).as_long()
        w = target_ns["Wallet"](b)
        out = w.withdraw(a)
        if out < 0:
            return {"status": "REFUTED", "verified_real": True, "counterexample": f"Wallet({b}).withdraw({a})={out}"}
    return {"status": "UNPROVEN"}
"""
    ver = verify_invariant_z3_sandbox(target_code, z3_code)
    assert ver["status"] == "REFUTED"
    assert ver["_z3_sat_calls"] >= 1
    assert ver["_real_target_calls"] >= 1


# ---------------------------------------------------------------------------
# 5. MCP `cortheon_god` + SDK v2.9.0 Surface Tests
# ---------------------------------------------------------------------------


def test_mcp_and_sdk_god_mode_surface(tmp_path: Path):
    assert cortheon.__version__ == "2.11.0"
    for sym in (
        "run_perf_forge",
        "run_prune_forge",
        "run_chronicle_forge",
        "run_invariant_forge",
        "verify_invariant_z3_sandbox",
    ):
        assert hasattr(cortheon, sym)

    repo = _init_git_repo(tmp_path, "mcp_prune_repo")
    (repo / "mod.py").write_text("def keep():\n    return 1\n\ndef dead():\n    return 2\n", encoding="utf-8")
    (repo / "test_mod.py").write_text("from mod import keep\nassert keep() == 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    server = MCPServer()
    # Validation check: perf missing harness_path -> invalid params error
    bad_req = asyncio.run(
        server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "cortheon_god", "arguments": {"action": "perf", "file_path": "a.py"}},
            }
        )
    )
    assert bad_req is not None and "error" in bad_req

    # Zero-LLM deterministic prune via MCP tool
    ok_req = asyncio.run(
        server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "cortheon_god",
                    "arguments": {
                        "action": "prune",
                        "repo_path": str(repo),
                        "verify_cmd": f"{sys.executable} test_mod.py",
                        "no_llm": True,
                    },
                },
            }
        )
    )
    assert ok_req is not None and ok_req["result"]["isError"] is False
    payload = json.loads(ok_req["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["lines_deleted"] >= 2
    assert any("dead" in s for s in payload["deleted_symbols"])
