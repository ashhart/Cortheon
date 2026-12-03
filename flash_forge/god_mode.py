"""Cortheon God-Mode Suite — Four Mechanically-Verified Autonomous Engineering Superpowers.

Every engine operates strictly inside Cortheon's OS sandbox (`macos-seatbelt` / `linux-bwrap`) and
ephemeral git worktrees, refusing unverified claims:

  1. **PerfForge (`run_perf_forge`):** "Make this 100x faster"
     - Profiles baseline median wall-clock time + `cProfile` hotspots inside the OS sandbox.
     - Locks exact behavioral equivalence across deterministic + randomized fuzz inputs.
     - Races parallel optimization streams (algorithmic complexity drop, vectorization/stdlib,
       compiled C/C++20 ctypes kernel, memoization) with inline TIR self-repair, promoting ONLY
       100% bit-exact equivalent winners with verified speedup > 1.0x.

  2. **PruneForge (`run_prune_forge`):** "Delete half the codebase without breaking anything"
     - Phase 1 (0 LLM calls): Live execution coverage (`sys.settrace`) + AST symbol analysis +
       hierarchical delta debugging (`ddmin`) in ephemeral OS-sandboxed git worktrees, deleting
       dead functions, dead classes, and unused imports only when `verify_cmd` stays 100% green.
     - Phase 2 (optional LLM): Races structural consolidation rewrites across worktrees and
       verifies every reduction against BOTH `verify_cmd` AND optional `cortheon guard`
       adversarial equivalence breaking against `HEAD` (0 proven regressions!).

  3. **ChronicleForge (`run_chronicle_forge`):** "Turn every bug we've ever fixed into a property test"
     - Mines `git log` historical bug-fix commits (`parent_sha -> fix_sha`).
     - Synthesizes generalized randomized property/fuzz tests per historical bug.
     - Dual-proof gate in OS-sandboxed ephemeral worktrees: EVERY emitted property test is
       mechanically proven to **FAIL on `parent_sha`** (catches the real historical bug!) AND
       **PASS on `HEAD`** across 100+ randomized inputs (0% false positives!).

  4. **InvariantForge (`run_invariant_forge`):** "Find all implicit invariants, formally prove them or find counterexamples"
     - Extracts AST signatures & runs sandboxed dynamic fuzz traces to mine candidate implicit
       invariants (bounds, monotonicity, conservation, idempotency, commutativity, ordering).
     - Translates each invariant to **Z3 SMT** (`Not(invariant)`):
         * `UNSAT` -> `PROVEN` (formal mathematical proof across the modeled domain).
         * `SAT`   -> extracts concrete model & executes the REAL target function in the OS
                      sandbox to confirm a zero-FP executing counterexample (`REFUTED`)!
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

from .client import CallSpec, TensorFoldClient
from .dev_agent import _run_shell
from .hardware import HardwareProfile, build_parallelism_policy, infer_hardware_profile
from .repo_index import apply_patch_ops, parse_patch_ops
from .sandbox import check_syntax, extract_python_code, run_python, sandbox_backend
from .stray_rescue import rescue_stray_tool_calls


def _create_ephemeral_worktree(repo: Path, ref: str = "HEAD") -> Path:
    wt = Path(tempfile.mkdtemp(prefix="ff_god_wt_"))
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), ref],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    return wt


def _remove_ephemeral_worktree(repo: Path, wt: Path) -> None:
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(wt)],
        cwd=str(repo),
        capture_output=True,
    )
    shutil.rmtree(wt, ignore_errors=True)

# ===========================================================================
# Shared Helpers & Data Models
# ===========================================================================


def _count_sloc(text: str) -> int:
    """Count non-blank, non-comment source lines of code."""
    cnt = 0
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        cnt += 1
    return cnt


def _git_cmd(repo: Path, args: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def _emit(on_event: Optional[Callable[[dict[str, Any]], None]], payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. PerfForge — Equivalence-Locked Speedup Racing
# ---------------------------------------------------------------------------


@dataclass
class PerfCandidate:
    name: str
    code: str
    equivalent: bool = False
    baseline_ms: float = 0.0
    candidate_ms: float = 0.0
    speedup: float = 0.0
    error: str = ""
    repaired: bool = False


@dataclass
class PerfForgeResult:
    ok: bool
    speedup: float
    baseline_ms: float
    winner_ms: float
    winner_name: str = ""
    winner_code: str = ""
    hotspot_summary: str = ""
    candidates: list[PerfCandidate] = field(default_factory=list)
    wall_s: float = 0.0
    sandbox_backend: str = ""
    language: str = "python"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_perf_language(
    baseline_code: str,
    harness_code: str = "",
    file_path: Optional[str] = None,
) -> str:
    """Detect target language for PerfForge ('python', 'cpp', 'c', 'rust', 'go')."""
    if file_path:
        ext = Path(file_path).suffix.lower()
        if ext in (".cpp", ".cc", ".cxx", ".hpp", ".hh"):
            return "cpp"
        if ext in (".c", ".h"):
            return "c"
        if ext == ".rs":
            return "rust"
        if ext == ".go":
            return "go"
        if ext == ".py":
            return "python"
    blob = (baseline_code or "") + "\n" + (harness_code or "")
    if re.search(r"\bpackage\s+\w+\b", blob) and re.search(r"\bfunc\s+\w+\s*\(", blob):
        return "go"
    if re.search(r"\bpub\s+fn\b|\bfn\s+main\s*\(", blob):
        return "rust"
    if re.search(r"#include\s*<(?:iostream|vector|unordered_map|algorithm|chrono|cstdint)>|\bstd::", blob):
        return "cpp"
    if re.search(r"#include\s*<(?:stdio\.h|stdlib\.h|stdint\.h|string\.h)>", blob):
        return "c"
    return "python"


def _extract_code_for_language(text: str, language: str) -> str:
    """Extract the primary code block for a given language, rescuing stray tool calls first."""
    if text:
        text = rescue_stray_tool_calls(text).text
    if language == "python":
        return extract_python_code(text)
    if not text:
        return ""
    aliases = {
        "cpp": r"(?:cpp|c\+\+|cxx|cc|hpp)",
        "c": r"(?:c|h)",
        "rust": r"(?:rust|rs)",
        "go": r"(?:go|golang)",
    }
    tag_re = aliases.get(language, re.escape(language))
    matches = re.findall(rf"```{tag_re}\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return max(matches, key=len).strip()
    any_blocks = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    return text.strip()


def _parse_compiled_perf_output(stdout: str, wall_ms: float) -> tuple[str, str, Optional[float]]:
    """Extract (eq_digest, bench_out, bench_ms) from compiled harness stdout.

    Rejects duplicate, non-positive, or non-finite `BENCH_MS:` / digest markers so malformed
    or spoofed output can NEVER manufacture a bogus speedup!
    """
    eq_digests: list[str] = []
    bench_outs: list[str] = []
    bench_ms_vals: list[Optional[float]] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if s.startswith("EQ_DIGEST:"):
            eq_digests.append(s[len("EQ_DIGEST:") :].strip())
        elif s.startswith("BENCH_OUT:"):
            bench_outs.append(s[len("BENCH_OUT:") :].strip())
        elif s.startswith("BENCH_MS:"):
            try:
                val = float(s[len("BENCH_MS:") :].strip())
                bench_ms_vals.append(val if (math.isfinite(val) and val > 0.0) else None)
            except ValueError:
                bench_ms_vals.append(None)
    # Reject duplicate protocol markers
    if len(bench_ms_vals) > 1 or len(eq_digests) > 1 or len(bench_outs) > 1:
        return "", "", None
    eq_digest = eq_digests[0] if eq_digests else ""
    bench_out = bench_outs[0] if bench_outs else ""
    if bench_ms_vals:
        bench_ms = bench_ms_vals[0]
        if bench_ms is None:
            return eq_digest, bench_out, None
    else:
        bench_ms = wall_ms if (math.isfinite(wall_ms) and wall_ms > 0.0) else None
    if not eq_digest and not bench_out:
        raw_out = (stdout or "").strip()
        if not raw_out:
            return "", "", None
        bench_out = raw_out
    return eq_digest, bench_out, bench_ms


def _compile_and_time_native(
    language: str,
    sol_code: str,
    harness_code: str,
    *,
    trials: int = 5,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Compile and execute one native (C++/C/Rust/Go) solution + harness inside Cortheon's OS sandbox."""
    td = Path(tempfile.mkdtemp(prefix=f"ff_perf_{language}_"))
    try:
        if language == "cpp":
            compiler = shutil.which("clang++") or shutil.which("g++")
            if not compiler:
                return {"ok": False, "error": "No C++ compiler (clang++/g++) found on PATH"}
            (td / "solution.hpp").write_text(sol_code, encoding="utf-8")
            (td / "harness.cpp").write_text(harness_code, encoding="utf-8")
            build_cmd = f"{compiler} -std=c++20 -O2 -Wall -Wextra -o bench_bin harness.cpp"
            run_cmd = "./bench_bin"
        elif language == "c":
            compiler = shutil.which("clang") or shutil.which("gcc")
            if not compiler:
                return {"ok": False, "error": "No C compiler (clang/gcc) found on PATH"}
            (td / "solution.h").write_text(sol_code, encoding="utf-8")
            (td / "harness.c").write_text(harness_code, encoding="utf-8")
            build_cmd = f"{compiler} -std=c11 -O2 -Wall -Wextra -o bench_bin harness.c -lm"
            run_cmd = "./bench_bin"
        elif language == "rust":
            compiler = shutil.which("rustc")
            if not compiler:
                return {"ok": False, "error": "No Rust compiler (rustc) found on PATH"}
            (td / "solution.rs").write_text(sol_code, encoding="utf-8")
            (td / "main.rs").write_text(harness_code, encoding="utf-8")
            build_cmd = f"{compiler} -O -o bench_bin main.rs"
            run_cmd = "./bench_bin"
        elif language == "go":
            compiler = shutil.which("go")
            if not compiler:
                return {"ok": False, "error": "No Go toolchain (go) found on PATH"}
            (td / "go.mod").write_text("module perfbench\n\ngo 1.21\n", encoding="utf-8")
            (td / "solution.go").write_text(sol_code, encoding="utf-8")
            (td / "main.go").write_text(harness_code, encoding="utf-8")
            gocache = td / ".gocache"
            gocache.mkdir(exist_ok=True)
            build_cmd = f"GOCACHE={gocache} {compiler} build -o bench_bin ."
            run_cmd = "./bench_bin"
        else:
            return {"ok": False, "error": f"Unsupported compiled perf language: {language}"}

        b_res = _run_shell(build_cmd, td, timeout_s=timeout_s, sandbox=True, writable_root=td)
        if not b_res.ok:
            err = ((b_res.stderr or "") + "\n" + (b_res.stdout or "")).strip()
            return {"ok": False, "error": f"COMPILE_ERROR: {err[:600]}"}

        times: list[float] = []
        eq_digest: Optional[str] = None
        bench_out: Optional[str] = None
        for t_idx in range(max(1, int(trials))):
            t0 = time.perf_counter()
            r_res = _run_shell(run_cmd, td, timeout_s=timeout_s, sandbox=True, writable_root=td)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if not r_res.ok:
                err = ((r_res.stderr or "") + "\n" + (r_res.stdout or "")).strip()
                return {"ok": False, "error": f"RUNTIME_ERROR (rc={r_res.returncode}): {err[:500]}"}
            eq_d, b_out, b_ms = _parse_compiled_perf_output(r_res.stdout, wall_ms)
            if b_ms is None or not math.isfinite(b_ms) or b_ms <= 0.0:
                return {"ok": False, "error": "INVALID_BENCH_MS: non-positive, duplicate, or non-finite timing output"}
            if t_idx == 0:
                eq_digest, bench_out = eq_d, b_out
            elif eq_d != eq_digest or b_out != bench_out:
                return {
                    "ok": False,
                    "error": f"NONDETERMINISTIC_TRIAL[{t_idx}]: outputs differed across benchmark trials",
                }
            times.append(b_ms)
        return {
            "ok": True,
            "median_ms": round(statistics.median(times), 4),
            "eq_digest": eq_digest or "",
            "bench_out": bench_out or "",
            "warnings": (b_res.stderr or "")[:400],
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _eval_perf_compiled_sandbox(
    language: str,
    baseline_code: str,
    harness_code: str,
    candidate_code: Optional[str] = None,
    *,
    trials: int = 5,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Evaluate baseline + optional compiled candidate (C++/C/Rust/Go) for exact bit-equivalence and speedup."""
    base = _compile_and_time_native(language, baseline_code, harness_code, trials=trials, timeout_s=timeout_s)
    if not base.get("ok"):
        return {"ok": False, "equivalent": False, "error": str(base.get("error", "baseline failed"))}
    base_ms = float(base["median_ms"])
    if not math.isfinite(base_ms) or base_ms <= 0.0:
        return {"ok": False, "equivalent": False, "error": f"INVALID_BASELINE_MS: {base_ms}"}
    if candidate_code is None:
        return {
            "ok": True,
            "baseline_ms": base_ms,
            "hotspot": f"Compiled {language} baseline median={base_ms:.4f}ms eq_digest={base['eq_digest'][:80]}",
        }
    # Anti-cheat: candidate must never forge harness protocol markers (`BENCH_MS:`, `EQ_DIGEST:`, `BENCH_OUT:`)!
    if any(tok in candidate_code for tok in ("BENCH_MS:", "EQ_DIGEST:", "BENCH_OUT:")):
        return {
            "ok": False,
            "equivalent": False,
            "baseline_ms": base_ms,
            "error": "PROTOCOL_SPOOF_REJECTED: candidate code may not print harness timing/digest markers",
        }
    cand = _compile_and_time_native(language, candidate_code, harness_code, trials=trials, timeout_s=timeout_s)
    if not cand.get("ok"):
        return {
            "ok": False,
            "equivalent": False,
            "baseline_ms": base_ms,
            "error": str(cand.get("error", "candidate failed")),
        }
    if cand["eq_digest"] != base["eq_digest"]:
        return {
            "ok": False,
            "equivalent": False,
            "baseline_ms": base_ms,
            "error": f"EQ_DIGEST_MISMATCH: expected={base['eq_digest']!r} got={cand['eq_digest']!r}",
        }
    if cand["bench_out"] != base["bench_out"]:
        return {
            "ok": False,
            "equivalent": False,
            "baseline_ms": base_ms,
            "error": f"BENCH_OUT_MISMATCH: expected={base['bench_out']!r} got={cand['bench_out']!r}",
        }
    cand_ms = cand.get("median_ms")
    if cand_ms is None or not isinstance(cand_ms, (int, float)) or not math.isfinite(cand_ms) or cand_ms <= 0.0:
        return {
            "ok": False,
            "equivalent": False,
            "baseline_ms": base_ms,
            "error": f"INVALID_CANDIDATE_MS: {cand_ms!r}",
        }
    cand_ms = float(cand_ms)
    speedup = base_ms / cand_ms
    return {
        "ok": True,
        "equivalent": True,
        "baseline_ms": base_ms,
        "candidate_ms": cand_ms,
        "speedup": round(speedup, 2),
        "error": "",
    }


_PERF_DRIVER = r'''from __future__ import annotations
import cProfile, io, json, pstats, statistics, time, traceback

CFG = json.loads(__CFG_JSON__)
TRIALS = int(CFG.get("trials", 5))

base_ns = {}
exec(open("baseline.py", encoding="utf-8").read(), base_ns)

harness_code = open("harness.py", encoding="utf-8").read()
h_ns = {"MOD": base_ns}
exec(harness_code, h_ns)
get_inputs = h_ns["get_equivalence_inputs"]
run_target = h_ns["run_target"]
bench_input = h_ns["get_benchmark_input"]()
eq_inputs = get_inputs()

# 1. Golden outputs + baseline timing + optional cProfile
golden = [run_target(base_ns, inp) for inp in eq_inputs]

prof = cProfile.Profile()
prof.enable()
_ = run_target(base_ns, bench_input)
prof.disable()
s_io = io.StringIO()
pstats.Stats(prof, stream=s_io).sort_stats("tottime").print_stats(6)
hotspot = s_io.getvalue()[:900]

base_times = []
for _ in range(TRIALS):
    t0 = time.perf_counter()
    base_bench_out = run_target(base_ns, bench_input)
    base_times.append((time.perf_counter() - t0) * 1000.0)
base_med = statistics.median(base_times)

if not CFG.get("has_candidate"):
    print("__FF_PERF_JSON__:" + json.dumps({
        "ok": True,
        "baseline_ms": round(base_med, 4),
        "hotspot": hotspot,
        "num_eq_cases": len(eq_inputs),
    }))
    raise SystemExit(0)

# 2. Evaluate candidate strictly for 100% exact equivalence THEN median timing
cand_ns = {}
try:
    exec(open("candidate.py", encoding="utf-8").read(), cand_ns)
except Exception as exc:
    print("__FF_PERF_JSON__:" + json.dumps({
        "ok": False, "equivalent": False, "baseline_ms": round(base_med, 4),
        "error": f"IMPORT/EXEC_ERROR: {type(exc).__name__}: {exc}",
    }))
    raise SystemExit(0)

for idx, (inp, exp) in enumerate(zip(eq_inputs, golden)):
    try:
        got = run_target(cand_ns, inp)
    except Exception as exc:
        print("__FF_PERF_JSON__:" + json.dumps({
            "ok": False, "equivalent": False, "baseline_ms": round(base_med, 4),
            "error": f"CRASH on eq_case[{idx}]: {type(exc).__name__}: {exc}",
        }))
        raise SystemExit(0)
    if got != exp:
        print("__FF_PERF_JSON__:" + json.dumps({
            "ok": False, "equivalent": False, "baseline_ms": round(base_med, 4),
            "error": f"MISMATCH on eq_case[{idx}]: input={repr(inp)[:120]} expected={repr(exp)[:120]} got={repr(got)[:120]}",
        }))
        raise SystemExit(0)

# Also verify exact match on the large benchmark input!
try:
    cand_times = []
    for _ in range(TRIALS):
        t0 = time.perf_counter()
        cand_bench_out = run_target(cand_ns, bench_input)
        cand_times.append((time.perf_counter() - t0) * 1000.0)
    if cand_bench_out != base_bench_out:
        print("__FF_PERF_JSON__:" + json.dumps({
            "ok": False, "equivalent": False, "baseline_ms": round(base_med, 4),
            "error": f"MISMATCH on benchmark_input: expected={repr(base_bench_out)[:120]} got={repr(cand_bench_out)[:120]}",
        }))
        raise SystemExit(0)
    cand_med = statistics.median(cand_times)
    speedup = base_med / max(cand_med, 1e-6)
    print("__FF_PERF_JSON__:" + json.dumps({
        "ok": True,
        "equivalent": True,
        "baseline_ms": round(base_med, 4),
        "candidate_ms": round(cand_med, 4),
        "speedup": round(speedup, 2),
        "error": "",
    }))
except Exception as exc:
    print("__FF_PERF_JSON__:" + json.dumps({
        "ok": False, "equivalent": False, "baseline_ms": round(base_med, 4),
        "error": f"BENCH_CRASH: {type(exc).__name__}: {exc}",
    }))
'''


def _eval_perf_sandbox(
    baseline_code: str,
    harness_code: str,
    candidate_code: Optional[str] = None,
    *,
    trials: int = 5,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    cfg = {"trials": max(1, int(trials)), "has_candidate": candidate_code is not None}
    driver = _PERF_DRIVER.replace("__CFG_JSON__", json.dumps(json.dumps(cfg)))
    extra = {"baseline.py": baseline_code, "harness.py": harness_code}
    if candidate_code is not None:
        extra["candidate.py"] = candidate_code
    res = run_python(driver, timeout_s=timeout_s, extra_files=extra)
    for ln in reversed((res.stdout or "").splitlines()):
        if ln.startswith("__FF_PERF_JSON__:"):
            try:
                return json.loads(ln[len("__FF_PERF_JSON__:") :])
            except Exception:
                pass
    return {"ok": False, "equivalent": False, "error": res.short_error(400) or "Perf sandbox produced no output."}


async def run_perf_forge(
    client: TensorFoldClient,
    baseline_code: str,
    harness_code: str,
    *,
    language: str = "auto",
    file_path: Optional[str] = None,
    num_streams: Optional[int] = 4,
    hardware_profile: HardwareProfile = "auto",
    trials: int = 5,
    max_repairs: int = 1,
    timeout_s: float = 25.0,
    enable_thinking: bool = False,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> PerfForgeResult:
    """Profile baseline, lock exact equivalence, and race parallel optimizations (Python/C++/C/Rust/Go)."""
    t0 = time.perf_counter()
    sb = sandbox_backend()
    lang = detect_perf_language(baseline_code, harness_code, file_path) if language == "auto" else language.lower()
    if num_streams is None or num_streams <= 0:
        base_url = getattr(client, "base_url", "http://127.0.0.1:8080/v1")
        is_tf = bool(getattr(client, "_is_tensorfold", True))
        prof = infer_hardware_profile(base_url, hardware_profile, is_tensorfold=is_tf)
        pol = build_parallelism_policy(prof, num_streams=4)
        eff_streams = pol.god_perf_streams
    else:
        eff_streams = int(num_streams)
    _emit(on_event, {"engine": "god_perf", "event": "start", "language": lang, "streams": eff_streams, "sandbox": sb})

    def _eval_fn(cand_code: Optional[str]) -> dict[str, Any]:
        if lang == "python":
            return _eval_perf_sandbox(baseline_code, harness_code, cand_code, trials=trials, timeout_s=timeout_s)
        return _eval_perf_compiled_sandbox(lang, baseline_code, harness_code, cand_code, trials=trials, timeout_s=timeout_s)

    base_info = await asyncio.to_thread(_eval_fn, None)
    if not base_info.get("ok"):
        return PerfForgeResult(
            ok=False,
            speedup=1.0,
            baseline_ms=0.0,
            winner_ms=0.0,
            hotspot_summary=str(base_info.get("error", "")),
            wall_s=round(time.perf_counter() - t0, 3),
            sandbox_backend=sb,
            language=lang,
        )

    base_ms = float(base_info["baseline_ms"])
    hotspot = str(base_info.get("hotspot", ""))
    _emit(on_event, {"engine": "god_perf", "event": "baseline_profiled", "language": lang, "baseline_ms": base_ms})

    fence_lang = "python" if lang == "python" else lang
    if lang == "python":
        shared_sys = (
            "You are a principal performance engineer inside Cortheon PerfForge.\n"
            "Rewrite the given Python module to achieve MASSIVE speedup (target 10x–100x+) while preserving "
            "100% BIT-EXACT equivalence on every input and edge case.\n"
            "Output ONLY one complete, self-contained ```python ... ``` module keeping all public function names and signatures."
        )
        roles = [
            ("algo_drop", "Eliminate superlinear complexity (O(N^2)/O(N^3)/O(2^N) -> O(N log N) or O(N)) via optimal data structures, prefix sums, hash indexing, sorting, or algebra.", 0.15, 101),
            ("vectorize_numpy", "Vectorize hot numerical/array loops using NumPy/math/bitwise/C-speed stdlib builtins (itertools, bisect, collections.Counter, memoryview).", 0.35, 202),
            ("math_closed_form", "Look for exact algebraic identities, modular/number-theoretic shortcuts, memoization, or tight pruning that skips redundant work completely.", 0.45, 303),
            ("micro_tight", "Minimize Python interpreter overhead: hoist invariants, avoid per-element allocations/attribute lookups, use list comprehensions, local bindings, and fast built-ins.", 0.55, 404),
        ][: max(1, min(eff_streams, 4))]
    else:
        shared_sys = (
            f"You are a principal systems performance engineer inside Cortheon PerfForge ({lang.upper()}).\n"
            f"Rewrite the given {lang.upper()} solution file to achieve MASSIVE speedup (target 10x–100x+) while preserving "
            "100% BIT-EXACT output equivalence (exact EQ_DIGEST and BENCH_OUT) with zero warnings and zero UB.\n"
            f"Output ONLY one complete, self-contained ```{fence_lang} ... ``` file keeping all public symbols and signatures required by the harness."
        )
        roles = [
            ("algo_drop", "Eliminate superlinear complexity (O(N^2)/O(N^3) -> O(N log N) or O(N)) via prefix sums, flat hash tables, sorting, two-pointers, or algebraic identities.", 0.15, 101),
            ("cache_locality", "Optimize memory layout and CPU cache locality: flat contiguous arrays/vectors, pre-reserved buffers, sequential access, loop tiling/unrolling.", 0.35, 202),
            ("math_closed_form", "Apply exact mathematical/bitwise reductions, prefix/difference arrays, or invariant hoisting to eliminate redundant inner-loop work.", 0.45, 303),
            ("zero_alloc_tight", "Eliminate dynamic heap allocations, branches, and copies inside hot loops; use stack/scratch buffers and branchless arithmetic.", 0.55, 404),
        ][: max(1, min(eff_streams, 4))]

    base_prompt = (
        f"BASELINE {lang.upper()} CODE ({base_ms:.4f} ms median):\n```{fence_lang}\n{baseline_code}\n```\n\n"
        f"BENCHMARK HARNESS:\n```{fence_lang}\n{harness_code}\n```\n\n"
        f"PROFILE / BASELINE SUMMARY:\n```\n{hotspot}\n```\n"
    )

    async def _run_slot(rname: str, rcard: str, temp: float, seed: int) -> PerfCandidate:
        res = await client.complete(
            CallSpec(
                messages=[
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"{base_prompt}\nOPTIMIZATION STRATEGY ({rname}):\n{rcard}"},
                ],
                tag=f"perf_{rname}",
                max_tokens=2400,
                temperature=temp,
                seed=seed,
                enable_thinking=enable_thinking,
            )
        )
        code = _extract_code_for_language(res.content, lang) if res.ok else ""
        ev = await asyncio.to_thread(_eval_fn, code)
        cand = PerfCandidate(
            name=rname,
            code=code,
            equivalent=bool(ev.get("equivalent")),
            baseline_ms=float(ev.get("baseline_ms", base_ms)),
            candidate_ms=float(ev.get("candidate_ms", 0.0)),
            speedup=float(ev.get("speedup", 0.0)),
            error=str(ev.get("error", "")),
        )
        if (not cand.equivalent) and max_repairs > 0 and code:
            fix_res = await client.complete(
                CallSpec(
                    messages=[
                        {"role": "system", "content": shared_sys},
                        {
                            "role": "user",
                            "content": (
                                f"{base_prompt}\nYOUR PREVIOUS OPTIMIZATION (`{rname}`) FAILED COMPILE/EQUIVALENCE:\n"
                                f"```{fence_lang}\n{code[:3200]}\n```\n\nERROR:\n{cand.error}\n\n"
                                f"Fix the exact error while keeping the speedup. Output ONLY one ```{fence_lang}``` block."
                            ),
                        },
                    ],
                    tag=f"perf_{rname}_fix1",
                    max_tokens=2400,
                    temperature=0.1,
                    seed=seed + 1000,
                    enable_thinking=enable_thinking,
                )
            )
            rep_code = _extract_code_for_language(fix_res.content, lang) if fix_res.ok else ""
            if rep_code:
                rep_ev = await asyncio.to_thread(_eval_fn, rep_code)
                if rep_ev.get("equivalent"):
                    cand = PerfCandidate(
                        name=f"{rname}_repaired",
                        code=rep_code,
                        equivalent=True,
                        baseline_ms=float(rep_ev.get("baseline_ms", base_ms)),
                        candidate_ms=float(rep_ev.get("candidate_ms", 0.0)),
                        speedup=float(rep_ev.get("speedup", 0.0)),
                        error="",
                        repaired=True,
                    )
        _emit(on_event, {"engine": "god_perf", "event": "slot_done", "slot": cand.name, "equivalent": cand.equivalent, "speedup": cand.speedup})
        return cand

    cands = list(await asyncio.gather(*(_run_slot(rn, rc, t, sd) for rn, rc, t, sd in roles)))
    valid = [c for c in cands if c.equivalent and c.speedup > 1.0]
    valid.sort(key=lambda c: c.speedup, reverse=True)
    winner = valid[0] if valid else None
    wall = round(time.perf_counter() - t0, 3)
    _emit(on_event, {"engine": "god_perf", "event": "done", "ok": bool(winner), "language": lang, "speedup": winner.speedup if winner else 1.0, "wall_s": wall})
    return PerfForgeResult(
        ok=bool(winner),
        speedup=winner.speedup if winner else 1.0,
        baseline_ms=base_ms,
        winner_ms=winner.candidate_ms if winner else base_ms,
        winner_name=winner.name if winner else "baseline_kept",
        winner_code=winner.code if winner else baseline_code,
        hotspot_summary=hotspot,
        candidates=cands,
        wall_s=wall,
        sandbox_backend=sb,
        language=lang,
    )


# ---------------------------------------------------------------------------
# 2. PruneForge — Coverage + AST Delta-Debugging + Adversarial Safe Code Deletion
# ---------------------------------------------------------------------------


@dataclass
class PruneForgeResult:
    ok: bool
    baseline_sloc: int
    final_sloc: int
    lines_deleted: int
    reduction_pct: float
    deleted_symbols: list[str] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    verify_ok: bool = False
    guard_bugs_found: int = 0
    diff_text: str = ""
    wall_s: float = 0.0
    sandbox_backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_POLYGLOT_PRUNE_EXTS = (".py", ".c", ".h", ".cpp", ".cc", ".hpp", ".rs", ".go", ".js", ".ts")


def _is_test_path(rel: str) -> bool:
    parts = [p.lower() for p in Path(rel).parts]
    fn = Path(rel).name.lower()
    if any(p in {"tests", "test", "__tests__", "spec", "benchmarks", "bench"} for p in parts):
        return True
    if fn.startswith("test_") or fn.endswith(("_test.go", "_test.rs", "_test.py", "_test.cpp", "_test.c")):
        return True
    if ".test." in fn or ".spec." in fn:
        return True
    return False


def _list_polyglot_source_files(repo: Path, extensions: Optional[Sequence[str]] = None) -> list[str]:
    exts = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or _POLYGLOT_PRUNE_EXTS))
    out: list[str] = []
    skip = {".git", ".venv", "venv", "__pycache__", "build", "dist", ".pytest_cache", "target", "node_modules", "vendor"}
    for dp, dns, fns in os.walk(repo):
        dns[:] = sorted(d for d in dns if d not in skip and not d.startswith("."))
        for fn in sorted(fns):
            if not any(fn.lower().endswith(ext) for ext in exts):
                continue
            full = Path(dp) / fn
            if full.is_symlink():
                continue
            rel = str(full.relative_to(repo))
            if _is_test_path(rel):
                continue
            out.append(rel)
    return out


# Keep legacy alias for backwards compatibility
_list_py_source_files = lambda repo: _list_polyglot_source_files(repo, (".py",))  # noqa: E731


def _extract_brace_top_level_units(src: str) -> list[tuple[int, int, str]]:
    """Extract top-level brace-delimited function/struct/class/impl blocks with exact character offsets.

    Returns list of `(start_char_idx, end_char_idx_exclusive, unit_key)` so even two definitions on the
    exact same line (`int dead() { return 1; } int live() { return 2; }`) are isolated with zero collateral damage!
    """
    units: list[tuple[int, int, str]] = []
    n = len(src)
    depth = 0
    in_block_comment = False
    in_line_comment = False
    in_str: Optional[str] = None
    header_start: Optional[int] = None
    block_start: Optional[int] = None
    seen_names: dict[str, int] = {}
    i = 0

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                if depth == 0 and block_start is None and header_start is not None:
                    # Keep header_start if it's a multi-line signature; reset if only comments/directives
                    hdr_so_far = src[header_start:i].strip()
                    if not hdr_so_far or hdr_so_far.startswith(("#", "//", "package ", "import ", "use ", "using ", "extern ")):
                        header_start = None
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_str is not None:
            if ch == "\\" and in_str != "`":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
            i += 1
            continue

        # Skip preprocessor directive lines at top-level (`#include ...`, `#pragma ...`)
        if depth == 0 and ch == "#" and (i == 0 or src[i - 1] == "\n"):
            header_start = None
            nl = src.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue

        if depth == 0 and block_start is None:
            if not ch.isspace() and header_start is None:
                # Check if this statement starts with package/import/use/using/extern
                line_end = src.find("\n", i)
                line_slice = src[i : (n if line_end == -1 else line_end)].lstrip()
                if line_slice.startswith(("package ", "import ", "use ", "using ", "extern ")):
                    i = n if line_end == -1 else line_end + 1
                    continue
                header_start = i

        if ch == "{":
            if depth == 0:
                block_start = header_start if header_start is not None else i
            depth += 1
            i += 1
            continue

        if ch == "}":
            depth = max(0, depth - 1)
            if depth == 0 and block_start is not None:
                end_pos = i + 1
                # Include optional trailing `;` (e.g. C/C++ `struct Foo { ... };`)
                j = end_pos
                while j < n and src[j] in " \t":
                    j += 1
                if j < n and src[j] == ";":
                    end_pos = j + 1
                # Include a single trailing newline only when the unit ends the line cleanly
                if end_pos < n and src[end_pos] == "\n":
                    end_pos += 1
                hdr = src[block_start : src.find("{", block_start) + 1].strip()
                m_name = re.search(
                    r"(?:fn|func|function|class|struct|enum|impl|interface|trait|type)\s+([A-Za-z_]\w*)"
                    r"|([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:->[^{]+)?\{",
                    hdr,
                )
                sym = (m_name.group(1) or m_name.group(2)) if m_name else f"block_@{block_start}"
                if sym not in {"main", "init", "if", "for", "while", "switch", "namespace"} and not hdr.startswith(("namespace ", "extern ")):
                    cnt = seen_names.get(sym, 0) + 1
                    seen_names[sym] = cnt
                    key = sym if cnt == 1 else f"{sym}#{cnt}"
                    units.append((block_start, end_pos, key))
                block_start = None
                header_start = None
                i = end_pos
                continue
            i += 1
            continue

        if depth == 0 and ch == ";":
            header_start = None
        i += 1

    return units


def _remove_polyglot_nodes_from_source(rel: str, src: str, target_names: set[str]) -> tuple[str, list[str]]:
    """Remove top-level symbols from Python (AST) or C/C++/Rust/Go/JS/TS (exact char-span) files."""
    if rel.lower().endswith(".py"):
        return _remove_ast_nodes_from_source(src, target_names)
    units = _extract_brace_top_level_units(src)
    remove_spans: list[tuple[int, int]] = []
    removed_names: list[str] = []
    for s, e, key in units:
        if key in target_names:
            remove_spans.append((s, e))
            removed_names.append(key)
    if not remove_spans:
        return src, []
    remove_spans.sort()
    parts: list[str] = []
    cursor = 0
    for s, e in remove_spans:
        if s > cursor:
            parts.append(src[cursor:s])
        cursor = max(cursor, e)
    if cursor < len(src):
        parts.append(src[cursor:])
    new_src = "".join(parts)
    return new_src.lstrip(" \t") if remove_spans and remove_spans[0][0] == 0 else new_src, removed_names


def _find_dead_candidates_polyglot(repo: Path, rel_files: Sequence[str]) -> list[tuple[str, str]]:
    """Find top-level removable units across Python + C/C++/Rust/Go/JS/TS source files."""
    py_files = [r for r in rel_files if r.lower().endswith(".py")]
    other_files = [r for r in rel_files if not r.lower().endswith(".py")]
    candidates = _find_dead_candidates_ast(repo, py_files)
    for rel in other_files:
        src = (repo / rel).read_text(encoding="utf-8", errors="replace")
        for _, _, key in _extract_brace_top_level_units(src):
            candidates.append((rel, key))
    return candidates


def _remove_ast_nodes_from_source(src: str, target_names: set[str]) -> tuple[str, list[str]]:
    """Remove top-level functions, classes, and unused imports matching `target_names` cleanly via AST line spans."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, []
    lines = src.splitlines(keepends=True)
    remove_ranges: list[tuple[int, int]] = []
    removed_names: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in target_names and getattr(node, "lineno", None) and getattr(node, "end_lineno", None):
                start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", []) if getattr(d, "lineno", None)])
                remove_ranges.append((start, node.end_lineno))
                removed_names.append(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names_in_stmt = [a.asname or a.name.split(".")[0] for a in node.names]
            if names_in_stmt and all(f"import:{n}" in target_names for n in names_in_stmt):
                if getattr(node, "lineno", None) and getattr(node, "end_lineno", None):
                    remove_ranges.append((node.lineno, node.end_lineno))
                    removed_names.extend(f"import:{n}" for n in names_in_stmt)

    if not remove_ranges:
        return src, []

    keep = [True] * len(lines)
    for s, e in remove_ranges:
        for i in range(max(0, s - 1), min(len(lines), e)):
            keep[i] = False
    new_src = "".join(ln for ln, k in zip(lines, keep) if k)
    return new_src, removed_names


def _find_dead_candidates_ast(repo: Path, rel_files: Sequence[str]) -> list[tuple[str, str]]:
    """Find top-level defs/classes/imports across source files as candidate prune units `(rel_path, symbol_key)`."""
    candidates: list[tuple[str, str]] = []
    for rel in rel_files:
        src = (repo / rel).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        # Collect all identifier references in the file (for unused-import detection)
        used_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                used_names.add(node.attr)

        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                stmt_names = [a.asname or a.name.split(".")[0] for a in node.names]
                if stmt_names and all(n != "*" and n not in used_names for n in stmt_names):
                    for n in stmt_names:
                        candidates.append((rel, f"import:{n}"))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                candidates.append((rel, node.name))
    return candidates


async def run_prune_forge(
    repo_dir: str | Path,
    verify_cmd: str,
    *,
    client: Optional[TensorFoldClient] = None,
    extensions: Optional[Sequence[str]] = None,
    apply_winner: bool = False,
    enable_semantic_consolidation: bool = True,
    enable_guard_check: bool = False,
    sandbox: bool = True,
    strict_sandbox: bool = False,
    timeout_s: float = 25.0,
    enable_thinking: bool = False,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> PruneForgeResult:
    """Safely shrink a polyglot repository (Python/C/C++/Rust/Go/JS/TS) via hierarchical ddmin + guard-gated consolidation."""
    t0 = time.perf_counter()
    repo = Path(repo_dir).resolve()
    sb = sandbox_backend(unsafe_no_sandbox=not sandbox)
    src_files = _list_polyglot_source_files(repo, extensions=extensions)
    baseline_contents = {rel: (repo / rel).read_text(encoding="utf-8", errors="replace") for rel in src_files}
    baseline_sloc = sum(_count_sloc(txt) for txt in baseline_contents.values())
    _emit(on_event, {"engine": "god_prune", "event": "start", "baseline_sloc": baseline_sloc, "files": len(src_files)})

    # Byte-preserving working-tree snapshot via NUL-delimited `git status --porcelain -z -uall`
    # preserving uncommitted tests, nested untracked files, and tracked deletions while refusing
    # symlinks/path-traversal outside `repo`!
    dirty_overlay: dict[str, bytes] = {}
    deleted_overlay: set[str] = set()
    st_proc = subprocess.run(
        ["git", "status", "--porcelain", "-z", "-uall"],
        cwd=str(repo),
        capture_output=True,
        check=False,
    )
    entries = st_proc.stdout.split(b"\0")
    ei = 0
    while ei < len(entries):
        raw_ent = entries[ei]
        ei += 1
        if len(raw_ent) < 4:
            continue
        code = raw_ent[:2].decode("ascii", errors="replace")
        rel_dirty = raw_ent[3:].decode("utf-8", errors="replace")
        # Renamed entries consume a second NUL-delimited path (the original path)
        if "R" in code or "C" in code:
            if ei < len(entries):
                orig_rel = entries[ei].decode("utf-8", errors="replace")
                ei += 1
                if "R" in code and orig_rel:
                    deleted_overlay.add(orig_rel)
        if not rel_dirty:
            continue
        fp = repo / rel_dirty
        if fp.is_symlink():
            continue
        try:
            fp.resolve().relative_to(repo)
        except ValueError:
            continue
        if "D" in code and not fp.exists():
            deleted_overlay.add(rel_dirty)
        elif fp.is_file():
            try:
                dirty_overlay[rel_dirty] = fp.read_bytes()
            except OSError:
                pass

    def _safe_write_wt(wt: Path, rel_path: str, text: str) -> bool:
        dst = wt / rel_path
        if dst.is_symlink():
            return False
        try:
            dst.resolve().relative_to(wt.resolve())
        except ValueError:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        return True

    def _apply_overlay(wt: Path) -> None:
        wt_res = wt.resolve()
        for rel_del in deleted_overlay:
            dst = wt / rel_del
            if not dst.is_symlink() and dst.exists():
                try:
                    dst.resolve().relative_to(wt_res)
                    dst.unlink()
                except (ValueError, OSError):
                    pass
        for rel_d, data in dirty_overlay.items():
            dst = wt / rel_d
            if dst.is_symlink():
                continue
            try:
                dst.resolve().relative_to(wt_res)
            except ValueError:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)

    def _test_patch_set(contents_map: dict[str, str]) -> bool:
        wt = _create_ephemeral_worktree(repo)
        try:
            _apply_overlay(wt)
            for rel, txt in contents_map.items():
                if txt != baseline_contents.get(rel):
                    if rel.lower().endswith(".py") and check_syntax(txt) is not None:
                        return False
                    if not _safe_write_wt(wt, rel, txt):
                        return False
            res = _run_shell(verify_cmd, wt, timeout_s, sandbox=sandbox, writable_root=wt, strict_sandbox=strict_sandbox)
            return bool(res.ok)
        finally:
            _remove_ephemeral_worktree(repo, wt)

    # Verify baseline inside a disposable ephemeral snapshot before pruning anything!
    base_ok = await asyncio.to_thread(_test_patch_set, baseline_contents)
    if not base_ok:
        return PruneForgeResult(
            ok=False,
            baseline_sloc=baseline_sloc,
            final_sloc=baseline_sloc,
            lines_deleted=0,
            reduction_pct=0.0,
            verify_ok=False,
            wall_s=round(time.perf_counter() - t0, 3),
            sandbox_backend=sb,
        )

    current_contents = dict(baseline_contents)
    deleted_symbols: list[str] = []

    # Phase 1: Hierarchical Polyglot Delta Debugging (0 LLM calls — fast & 100% deterministic!)
    cands = _find_dead_candidates_polyglot(repo, src_files)

    async def _ddmin_prune(items: list[tuple[str, str]]) -> None:
        if not items:
            return
        # Try deleting the whole chunk first (O(log N) when whole groups are dead!)
        trial = dict(current_contents)
        by_file: dict[str, set[str]] = {}
        for rel, sym in items:
            by_file.setdefault(rel, set()).add(sym)
        actually_removed: list[str] = []
        for rel, syms in by_file.items():
            new_src, rem = _remove_polyglot_nodes_from_source(rel, trial[rel], syms)
            if rem:
                trial[rel] = new_src
                actually_removed.extend(f"{rel}:{r}" for r in rem)
        if not actually_removed:
            return
        ok = await asyncio.to_thread(_test_patch_set, trial)
        if ok:
            current_contents.update(trial)
            deleted_symbols.extend(actually_removed)
            _emit(on_event, {"engine": "god_prune", "event": "chunk_pruned", "count": len(actually_removed)})
            return
        if len(items) == 1:
            return
        mid = len(items) // 2
        await _ddmin_prune(items[:mid])
        await _ddmin_prune(items[mid:])

    await _ddmin_prune(cands)

    # Phase 1b: Re-sweep unused imports left behind by deleted dead Python functions/classes!
    leftover_imports: list[tuple[str, str]] = []
    for rel in src_files:
        if not rel.lower().endswith(".py"):
            continue
        src = current_contents[rel]
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        used_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                used_names.add(node.attr)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                stmt_names = [a.asname or a.name.split(".")[0] for a in node.names]
                if stmt_names and all(n != "*" and n not in used_names for n in stmt_names):
                    for n in stmt_names:
                        leftover_imports.append((rel, f"import:{n}"))
    if leftover_imports:
        await _ddmin_prune(leftover_imports)

    # Phase 2: Optional LLM Semantic Consolidation (shrinks bloated LIVE code while keeping tests green!)
    # When `enable_guard_check=True`, Phase 2's live-code rewrite is additionally gated by `cortheon guard`
    # against the Phase-1 snapshot (so guard tests live-code equivalence rather than flagging intentionally
    # deleted dead symbols, and automatically rolls back Phase 2 if a real regression is proven!).
    guard_bugs = 0
    if client is not None and enable_semantic_consolidation:
        file_blocks = "\n\n".join(
            f"=== FILE: {rel} ({_count_sloc(current_contents[rel])} SLOC) ===\n"
            f"```{Path(rel).suffix.lstrip('.') or 'text'}\n{current_contents[rel]}\n```"
            for rel in src_files[:8]
        )
        prompt = (
            "You are Cortheon PruneForge: aggressively simplify and shrink this codebase to its minimal, "
            "crystal-clean equivalent WITHOUT changing ANY public API behavior or breaking tests.\n"
            "Collapse redundant helper layers, duplicate branches, verbose boilerplate, and over-engineered indirection.\n"
            f"VERIFY COMMAND: `{verify_cmd}`\n\n{file_blocks}\n\n"
            "Output ONLY complete updated files using:\n"
            "<<<FILE: relative/path.ext>>>\n<minimal clean source file>\n<<<END_FILE>>>"
        )
        res = await client.complete(
            CallSpec(
                messages=[
                    {"role": "system", "content": "Emit ONLY <<<FILE: path>>> blocks with minimal equivalent source code."},
                    {"role": "user", "content": prompt},
                ],
                tag="prune_consolidate",
                max_tokens=3600,
                temperature=0.2,
                seed=42,
                enable_thinking=enable_thinking,
            )
        )
        if res.ok:
            ops = parse_patch_ops(res.content)
            # Source-only enforcement: Phase-2 consolidation may NEVER edit tests or config files!
            allowed_src_set = set(src_files)
            if ops and all(op.rel_path in allowed_src_set for op in ops):
                trial = dict(current_contents)
                wt = _create_ephemeral_worktree(repo)
                try:
                    _apply_overlay(wt)
                    for rel, txt in current_contents.items():
                        _safe_write_wt(wt, rel, txt)
                    if enable_guard_check:
                        # Snapshot Phase-1 as detached HEAD inside ephemeral worktree so `cortheon guard`
                        # adversarially verifies ONLY Phase-2's live-code semantic consolidation!
                        _git_cmd(wt, ["add", "-A"], check=False)
                        _git_cmd(
                            wt,
                            [
                                "-c", "user.email=cortheon@local",
                                "-c", "user.name=Cortheon",
                                "commit", "--no-verify", "--allow-empty", "-m", "prune phase1 snapshot",
                            ],
                            check=False,
                        )
                    ok_a, _, touched = apply_patch_ops(wt, ops)
                    if ok_a and touched:
                        cand_sloc = sum(_count_sloc((wt / rel).read_text(encoding="utf-8")) for rel in src_files)
                        cur_sloc = sum(_count_sloc(txt) for txt in current_contents.values())
                        if cand_sloc < cur_sloc:
                            chk = await asyncio.to_thread(_run_shell, verify_cmd, wt, timeout_s, sandbox=sandbox, writable_root=wt, strict_sandbox=strict_sandbox)
                            if chk.ok:
                                phase2_safe = True
                                if enable_guard_check:
                                    from .guard import run_guard
                                    g_rep = await run_guard(client, wt, num_adversaries=2, verify_baseline=True)
                                    guard_bugs = len(g_rep.proven_bugs)
                                    if guard_bugs > 0:
                                        phase2_safe = False
                                        deleted_symbols.append(f"semantic_consolidation_rejected_by_guard:{guard_bugs}_bugs")
                                if phase2_safe:
                                    for rel in src_files:
                                        trial[rel] = (wt / rel).read_text(encoding="utf-8")
                                    current_contents = trial
                                    deleted_symbols.append(f"semantic_consolidation:-{cur_sloc - cand_sloc}_sloc")
                finally:
                    _remove_ephemeral_worktree(repo, wt)

    # Final verification + diff generation against original repo HEAD
    final_sloc = sum(_count_sloc(txt) for txt in current_contents.values())
    lines_deleted = max(0, baseline_sloc - final_sloc)
    reduction_pct = round(100.0 * lines_deleted / max(1, baseline_sloc), 2)
    touched_files = [rel for rel in src_files if current_contents[rel] != baseline_contents[rel]]

    diff_text = ""
    verify_ok = True
    if touched_files:
        wt = _create_ephemeral_worktree(repo)
        try:
            _apply_overlay(wt)
            for rel in touched_files:
                (wt / rel).write_text(current_contents[rel], encoding="utf-8")
            chk = await asyncio.to_thread(_run_shell, verify_cmd, wt, timeout_s, sandbox=sandbox, writable_root=wt, strict_sandbox=strict_sandbox)
            verify_ok = bool(chk.ok)
            diff_text = _git_cmd(wt, ["diff"], check=False).stdout
        finally:
            _remove_ephemeral_worktree(repo, wt)

    if apply_winner and verify_ok and touched_files:
        for rel in touched_files:
            _safe_write_wt(repo, rel, current_contents[rel])

    wall = round(time.perf_counter() - t0, 3)
    _emit(on_event, {"engine": "god_prune", "event": "done", "reduction_pct": reduction_pct, "lines_deleted": lines_deleted, "wall_s": wall})
    return PruneForgeResult(
        ok=verify_ok and lines_deleted > 0,
        baseline_sloc=baseline_sloc,
        final_sloc=final_sloc,
        lines_deleted=lines_deleted,
        reduction_pct=reduction_pct,
        deleted_symbols=deleted_symbols,
        touched_files=touched_files,
        verify_ok=verify_ok,
        guard_bugs_found=guard_bugs,
        diff_text=diff_text,
        wall_s=wall,
        sandbox_backend=sb,
    )


# ---------------------------------------------------------------------------
# 3. ChronicleForge — Git Bug History -> Dual-Proven Property Tests
# ---------------------------------------------------------------------------


@dataclass
class ChronicleProperty:
    commit_sha: str
    parent_sha: str
    commit_subject: str
    test_name: str
    test_code: str
    failed_on_buggy_parent: bool
    passed_on_head: bool
    parent_failure_excerpt: str = ""
    head_output_excerpt: str = ""

    @property
    def dual_proven(self) -> bool:
        return self.failed_on_buggy_parent and self.passed_on_head


@dataclass
class ChronicleForgeResult:
    ok: bool
    commits_scanned: int
    proven_properties: list[ChronicleProperty] = field(default_factory=list)
    rejected_properties: list[ChronicleProperty] = field(default_factory=list)
    combined_test_file: str = ""
    wall_s: float = 0.0
    sandbox_backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _path_to_python_import_hint(rel_path: str) -> str:
    """Convert a repo-relative Python path like `src/pkg/mod.py` -> `pkg.mod`."""
    p = Path(rel_path)
    parts = list(p.parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if not parts:
        return ""
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = Path(parts[-1]).stem
    return ".".join(parts)


def _find_bugfix_commits(
    repo: Path,
    *,
    max_commits: int = 10,
    pathspec: Optional[str] = None,
    commit_filter_re: str = r"\b(?:fix|bug|regress|crash|overflow|edge|off-by-one|error|patch|prevent|guard|handle|correct|invalid|reject)\b",
) -> list[dict[str, str]]:
    """Scan `git log --no-merges` for real non-test bug-fix commits with HEAD source/import context."""
    log_args = ["log", "--no-merges", f"-n{max(40, max_commits * 15)}", "--pretty=format:%H\t%P\t%s"]
    if pathspec:
        log_args.extend(["--", pathspec])
    p = _git_cmd(repo, log_args, check=False)
    if p.returncode != 0:
        return []
    rx = re.compile(commit_filter_re, re.IGNORECASE)
    found: list[dict[str, str]] = []
    for ln in p.stdout.splitlines():
        parts = ln.split("\t", 2)
        if len(parts) < 3:
            continue
        sha, parents, subj = parts
        parent_list = parents.split()
        if not parent_list:
            continue
        if not rx.search(subj):
            continue
        parent = parent_list[0]
        changed_raw = _git_cmd(repo, ["diff", "--name-only", f"{parent}..{sha}"], check=False).stdout
        py_src_files = [
            f.strip()
            for f in changed_raw.splitlines()
            if f.strip().endswith(".py") and not _is_test_path(f.strip())
        ]
        if not py_src_files:
            continue
        diff = _git_cmd(repo, ["diff", f"{parent}..{sha}", "--", *py_src_files], check=False).stdout
        if not diff.strip():
            continue
        # Gather import hints + compact HEAD context for the modified source file(s)
        import_hints = [h for h in (_path_to_python_import_hint(f) for f in py_src_files) if h]
        head_snippets: list[str] = []
        for f in py_src_files[:2]:
            fp = repo / f
            if fp.is_file():
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    head_snippets.append(f"FILE AT HEAD `{f}` (import `{_path_to_python_import_hint(f)}`):\n```python\n{txt[:2200]}\n```")
                except OSError:
                    pass
        found.append(
            {
                "sha": sha,
                "parent": parent,
                "subject": subj,
                "diff": diff[:4000],
                "files": ", ".join(py_src_files),
                "import_hints": ", ".join(import_hints),
                "head_context": "\n\n".join(head_snippets),
            }
        )
        if len(found) >= max_commits:
            break
    return found


def _run_property_in_commit_worktree(
    repo: Path,
    ref: str,
    test_code: str,
    *,
    sandbox: bool = True,
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Execute a standalone property test script against an exact git commit inside an OS-sandboxed worktree."""
    wt = Path(tempfile.mkdtemp(prefix="ff_chronicle_"))
    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt), ref],
            cwd=str(repo),
            check=True,
            capture_output=True,
        )
        test_file = wt / "_chronicle_prop_check.py"
        path_preamble = (
            "import os, sys\n"
            "for _p in (os.path.abspath('src'), os.path.abspath('.')):\n"
            "    if os.path.isdir(_p) and _p not in sys.path:\n"
            "        sys.path.insert(0, _p)\n"
        )
        runner_epilogue = (
            "\n\nif __name__ == '__main__':\n"
            "    _invoked = 0\n"
            "    print('__FF_CHRONICLE_START__', flush=True)\n"
            "    for _k, _v in list(globals().items()):\n"
            "        if _k.startswith('test_') and callable(_v):\n"
            "            _invoked += 1\n"
            "            _v()\n"
            "    if _invoked == 0:\n"
            "        raise RuntimeError('NO_TEST_FUNCTION_DEFINED')\n"
            "    print('PROPERTY_OK')\n"
        )
        test_file.write_text(
            path_preamble + test_code + runner_epilogue,
            encoding="utf-8",
        )
        res = _run_shell(f"{sys.executable} _chronicle_prop_check.py", wt, timeout_s, sandbox=sandbox, writable_root=wt)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        return res.ok, out[-600:]
    except Exception as exc:
        return False, f"WORKTREE_ERR: {exc}"
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=str(repo), capture_output=True)
        shutil.rmtree(wt, ignore_errors=True)


async def run_chronicle_forge(
    client: TensorFoldClient,
    repo_dir: str | Path,
    *,
    max_commits: int = 8,
    pathspec: Optional[str] = None,
    max_repairs: int = 1,
    sandbox: bool = True,
    timeout_s: float = 15.0,
    enable_thinking: bool = False,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> ChronicleForgeResult:
    """Mine git history bug fixes, synthesize generalized property tests, and dual-prove FAIL(parent) + PASS(HEAD)."""
    t0 = time.perf_counter()
    repo = Path(repo_dir).resolve()
    sb = sandbox_backend(unsafe_no_sandbox=not sandbox)
    commits = _find_bugfix_commits(repo, max_commits=max_commits, pathspec=pathspec)
    _emit(on_event, {"engine": "god_chronicle", "event": "start", "commits_found": len(commits), "sandbox": sb})

    sys_msg = (
        "You are Cortheon ChronicleForge. Given a historical git bug-fix diff, write a self-contained "
        "generalized Python property/fuzz test (`def test_prop_<slug>(): ...`) that tests the underlying "
        "invariant across 100+ randomized inputs (using `random.Random(42)` + boundary cases) — NEVER just 1 hardcoded input.\n"
        "RULES:\n"
        "1. Import the target module directly using the exact module path shown (both repo root and `src/` are on `sys.path`).\n"
        "2. Define `def test_prop_<slug>():` using pure Python `assert` statements (do NOT require pytest fixtures or external packages).\n"
        "3. Must FAIL with AssertionError/exception on the buggy parent commit AND PASS 100% on HEAD.\n"
        "4. Output ONLY one ```python ... ``` block."
    )

    proven: list[ChronicleProperty] = []
    rejected: list[ChronicleProperty] = []

    for idx, c in enumerate(commits, 1):
        short_sha = c["sha"][:8]
        tname = f"test_prop_{short_sha}"
        ctx_block = f"\n\nCURRENT HEAD CONTEXT:\n{c['head_context']}\n" if c.get("head_context") else ""
        imp_line = f"IMPORTABLE MODULE(S): {c['import_hints']}\n" if c.get("import_hints") else ""
        user_msg = (
            f"BUG-FIX COMMIT `{short_sha}`: {c['subject']}\n"
            f"{imp_line}\n"
            f"GIT DIFF (parent -> fix):\n```diff\n{c['diff']}\n```"
            f"{ctx_block}\n"
            f"Write a generalized property test `{tname}()` covering 100+ randomized + boundary inputs."
        )
        res = await client.complete(
            CallSpec(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                tag=f"chronicle_{short_sha}",
                max_tokens=1200,
                temperature=0.1,
                seed=100 + idx,
                enable_thinking=enable_thinking,
            )
        )
        code = extract_python_code(res.content) if res.ok else ""

        async def _dual_check(test_src: str) -> tuple[bool, str, bool, str]:
            if not test_src or check_syntax(test_src) is not None:
                return False, "SyntaxError or empty test", False, "SyntaxError"
            # 1. Must PASS on HEAD first
            head_ok, head_out = await asyncio.to_thread(
                _run_property_in_commit_worktree, repo, "HEAD", test_src, sandbox=sandbox, timeout_s=timeout_s
            )
            # 2. Must FAIL cleanly from executing the property test (NEVER empty output, checkout error,
            #    sandbox error, import/syntax error, or timeout!) on buggy parent!
            parent_ok, parent_out = await asyncio.to_thread(
                _run_property_in_commit_worktree, repo, c["parent"], test_src, sandbox=sandbox, timeout_s=timeout_s
            )
            bad_parent_err = (
                not parent_out.strip()
                or any(
                    k in parent_out
                    for k in (
                        "WORKTREE_ERR:",
                        "SyntaxError",
                        "IndentationError",
                        "ModuleNotFoundError",
                        "ImportError",
                        "Strict OS sandbox",
                    )
                )
            )
            has_real_test_failure = (
                "Traceback" in parent_out
                or "AssertionError" in parent_out
                or "Error:" in parent_out
            )
            test_started = (
                "__FF_CHRONICLE_START__" in parent_out
                or "AssertionError" in parent_out
                or "_chronicle_prop_check.py" in parent_out
            )
            caught_bug = (not parent_ok) and (not bad_parent_err) and has_real_test_failure and test_started
            return caught_bug, parent_out, head_ok, head_out

        caught_bug, p_out, h_ok, h_out = await _dual_check(code)
        if not (caught_bug and h_ok) and max_repairs > 0 and code:
            fb = (
                f"HEAD result: ok={h_ok} output={h_out[:300]}\n"
                f"BUGGY PARENT result: caught_bug={caught_bug} output={p_out[:300]}"
            )
            fix_res = await client.complete(
                CallSpec(
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {
                            "role": "user",
                            "content": (
                                f"{user_msg}\n\nPREVIOUS PROPERTY TEST:\n```python\n{code}\n```\n\n"
                                f"DUAL-PROOF FEEDBACK:\n{fb}\n\n"
                                "Fix the test so it PASSES 100% on HEAD and FAILS cleanly on the buggy parent commit."
                            ),
                        },
                    ],
                    tag=f"chronicle_{short_sha}_fix1",
                    max_tokens=1200,
                    temperature=0.1,
                    seed=1100 + idx,
                    enable_thinking=enable_thinking,
                )
            )
            rep_code = extract_python_code(fix_res.content) if fix_res.ok else ""
            if rep_code:
                rc, rp, rh, rho = await _dual_check(rep_code)
                if rc and rh:
                    code, caught_bug, p_out, h_ok, h_out = rep_code, rc, rp, rh, rho

        prop = ChronicleProperty(
            commit_sha=c["sha"],
            parent_sha=c["parent"],
            commit_subject=c["subject"],
            test_name=tname,
            test_code=code,
            failed_on_buggy_parent=caught_bug,
            passed_on_head=h_ok,
            parent_failure_excerpt=p_out[:260],
            head_output_excerpt=h_out[:260],
        )
        if prop.dual_proven:
            proven.append(prop)
        else:
            rejected.append(prop)
        _emit(on_event, {"engine": "god_chronicle", "event": "commit_checked", "sha": short_sha, "dual_proven": prop.dual_proven})

    # Assemble ready-to-commit pytest suite containing ONLY dual-proven property tests!
    suite_parts = [
        '"""Auto-generated by Cortheon ChronicleForge — every property test is dual-proven:\n'
        'FAILS on historical buggy parent commit, PASSES on HEAD."""\n'
    ]
    for p in proven:
        suite_parts.append(f"\n# Commit {p.commit_sha[:8]}: {p.commit_subject}\n{p.test_code}\n")
    combined = "\n".join(suite_parts) if proven else ""
    wall = round(time.perf_counter() - t0, 3)
    _emit(on_event, {"engine": "god_chronicle", "event": "done", "proven": len(proven), "scanned": len(commits), "wall_s": wall})
    return ChronicleForgeResult(
        ok=len(proven) > 0,
        commits_scanned=len(commits),
        proven_properties=proven,
        rejected_properties=rejected,
        combined_test_file=combined,
        wall_s=wall,
        sandbox_backend=sb,
    )


# ---------------------------------------------------------------------------
# 4. InvariantForge — Implicit Invariant Discovery + Z3 Formal Proof / Concrete Counterexample
# ---------------------------------------------------------------------------

InvariantStatus = Literal["PROVEN", "REFUTED", "UNPROVEN"]


@dataclass
class InvariantFinding:
    name: str
    statement: str
    status: InvariantStatus
    proof_method: str = ""
    counterexample: str = ""
    z3_code: str = ""
    verified_against_real_code: bool = False


@dataclass
class InvariantForgeResult:
    ok: bool
    target_symbols: list[str] = field(default_factory=list)
    proven: list[InvariantFinding] = field(default_factory=list)
    refuted: list[InvariantFinding] = field(default_factory=list)
    unproven: list[InvariantFinding] = field(default_factory=list)
    wall_s: float = 0.0
    sandbox_backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_INVARIANT_VERIFY_DRIVER = r'''from __future__ import annotations
import json, traceback

target_ns = {}
exec(open("target.py", encoding="utf-8").read(), target_ns)

# Mechanically instrument target callables + z3.Solver.add/check so no model can fake PROVEN or REFUTED!
_stats = {"z3_add": 0, "z3_unsat": 0, "z3_sat": 0, "real_calls": 0}
try:
    import z3 as _z3_mod
    _orig_add = _z3_mod.Solver.add
    _orig_check = _z3_mod.Solver.check

    def _tracked_add(self, *args, **kwargs):
        if args:
            _stats["z3_add"] += 1
        return _orig_add(self, *args, **kwargs)

    def _tracked_check(self, *args, **kwargs):
        r = _orig_check(self, *args, **kwargs)
        if r == _z3_mod.unsat:
            _stats["z3_unsat"] += 1
        elif r == _z3_mod.sat:
            _stats["z3_sat"] += 1
        return r

    _z3_mod.Solver.add = _tracked_add
    _z3_mod.Solver.check = _tracked_check
    if hasattr(_z3_mod, "Optimize"):
        _orig_opt_add = _z3_mod.Optimize.add
        _orig_opt = _z3_mod.Optimize.check

        def _tracked_opt_add(self, *args, **kwargs):
            if args:
                _stats["z3_add"] += 1
            return _orig_opt_add(self, *args, **kwargs)

        def _tracked_opt(self, *args, **kwargs):
            r = _orig_opt(self, *args, **kwargs)
            if r == _z3_mod.unsat:
                _stats["z3_unsat"] += 1
            elif r == _z3_mod.sat:
                _stats["z3_sat"] += 1
            return r

        _z3_mod.Optimize.add = _tracked_opt_add
        _z3_mod.Optimize.check = _tracked_opt
except Exception:
    pass

wrapped_target_ns = dict(target_ns)
for _k, _v in list(target_ns.items()):
    if not _k.startswith("_") and callable(_v):
        if isinstance(_v, type):
            _orig_init = _v.__init__
            def _make_init(_oi):
                def _winit(self, *a, **kw):
                    _stats["real_calls"] += 1
                    return _oi(self, *a, **kw)
                return _winit
            try:
                _v.__init__ = _make_init(_orig_init)
            except Exception:
                pass
        else:
            def _make_wrap(_fn):
                def _wrapped(*a, **kw):
                    _stats["real_calls"] += 1
                    return _fn(*a, **kw)
                return _wrapped
            wrapped_target_ns[_k] = _make_wrap(_v)

z3_ns = {"TARGET": wrapped_target_ns}
try:
    exec(open("z3_check.py", encoding="utf-8").read(), z3_ns)
    result = z3_ns["check_invariant"](wrapped_target_ns)
    if not isinstance(result, dict):
        result = {"status": "UNPROVEN", "detail": f"Unexpected return: {result!r}"}
    result["_z3_add_calls"] = _stats["z3_add"]
    result["_z3_unsat_calls"] = _stats["z3_unsat"]
    result["_z3_sat_calls"] = _stats["z3_sat"]
    result["_real_target_calls"] = _stats["real_calls"]
    print("__FF_INV_JSON__:" + json.dumps(result))
except Exception as exc:
    print("__FF_INV_JSON__:" + json.dumps({
        "status": "UNPROVEN",
        "detail": f"Z3_SCRIPT_ERROR: {type(exc).__name__}: {exc}",
        "_z3_add_calls": _stats["z3_add"],
        "_z3_unsat_calls": _stats["z3_unsat"],
        "_z3_sat_calls": _stats["z3_sat"],
        "_real_target_calls": _stats["real_calls"],
    }))
'''


def verify_invariant_z3_sandbox(
    target_code: str,
    z3_check_code: str,
    *,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Execute a Z3 SMT proof-or-counterexample verifier inside Cortheon's OS sandbox.

    `z3_check_code` must define `check_invariant(target_ns: dict) -> dict` returning:
      - `{"status": "PROVEN", "method": "z3_unsat"}` when `s.check() == z3.unsat`
      - `{"status": "REFUTED", "counterexample": "...", "verified_real": True}` ONLY AFTER
        executing the real function in `target_ns` on the concrete Z3 counterexample!
    """
    res = run_python(
        _INVARIANT_VERIFY_DRIVER,
        timeout_s=timeout_s,
        extra_files={"target.py": target_code, "z3_check.py": z3_check_code},
    )
    for ln in reversed((res.stdout or "").splitlines()):
        if ln.startswith("__FF_INV_JSON__:"):
            try:
                return json.loads(ln[len("__FF_INV_JSON__:") :])
            except Exception:
                pass
    return {"status": "UNPROVEN", "detail": res.short_error(300) or "No output from Z3 verifier"}


async def run_invariant_forge(
    client: TensorFoldClient,
    target_code: str,
    *,
    max_invariants: int = 5,
    max_repairs: int = 1,
    timeout_s: float = 12.0,
    enable_thinking: bool = False,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> InvariantForgeResult:
    """Discover implicit invariants in Python code and formally PROVE them via Z3 SMT or REFUTE with real counterexamples."""
    t0 = time.perf_counter()
    sb = sandbox_backend()
    symbols: list[str] = []
    try:
        tree = ast.parse(target_code)
        symbols = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    except SyntaxError:
        pass
    _emit(on_event, {"engine": "god_invariants", "event": "start", "symbols": symbols, "sandbox": sb})

    propose_sys = (
        "You are Cortheon InvariantForge, a formal verification & SMT specialist.\n"
        "Inspect the Python code and discover its key IMPLICIT INVARIANTS (bounds, monotonicity, "
        "idempotency, conservation laws, no-overflow/no-division-by-zero, ordering, round-trip).\n"
        "Return ONLY valid JSON: "
        '{"invariants": [{"name": "snake_case_name", "statement": "precise mathematical invariant"}]}'
    )
    prop_res = await client.complete(
        CallSpec(
            messages=[
                {"role": "system", "content": propose_sys},
                {
                    "role": "user",
                    "content": (
                        f"TARGET PYTHON CODE:\n```python\n{target_code}\n```\n\n"
                        f"Propose up to {max_invariants} concrete implicit invariants (include BOTH likely-true "
                        "properties AND subtle edge invariants that might hide bugs like boundary/empty/negative cases)."
                    ),
                },
            ],
            tag="inv_propose",
            max_tokens=900,
            temperature=0.1,
            seed=42,
            enable_thinking=enable_thinking,
        )
    )
    raw_invs: list[dict[str, str]] = []
    payload = prop_res.json_payload() if hasattr(prop_res, "json_payload") else None
    if isinstance(payload, dict) and isinstance(payload.get("invariants"), list):
        for item in payload["invariants"][:max_invariants]:
            if isinstance(item, dict) and item.get("name") and item.get("statement"):
                raw_invs.append({"name": str(item["name"]), "statement": str(item["statement"])})

    z3_sys = (
        "You are a Z3 SMT verification engineer. Write a self-contained Python function "
        "`def check_invariant(target_ns: dict) -> dict:` inside ONE ```python ... ``` block.\n"
        "RULES:\n"
        "1. Import `z3`. Encode the EXACT logic of the target function symbolically in Z3, add `z3.Not(invariant)` to a `z3.Solver()`.\n"
        "   IMPORTANT Z3 API NOTE: Python Z3 `Int` variables do NOT support `//` (it raises TypeError) — use single `/` for integer division "
        "(for positive divisors, Z3 integer `/` matches Python `//`; or model Euclidean floor division with `q, r = z3.Ints('q r')`).\n"
        "2. If `s.check() == z3.unsat`: return `{'status': 'PROVEN', 'method': 'z3_unsat'}`.\n"
        "3. If `s.check() == z3.sat`: extract concrete Python values from `s.model()` using "
        "`m.eval(var, model_completion=True).as_long()` (NEVER `m[var].as_long()`, which can return None!), CALL THE REAL FUNCTION "
        "`target_ns['func_name'](...)` on those concrete inputs, verify the invariant REALLY FAILS on the real Python output, "
        "and ONLY then return `{'status': 'REFUTED', 'method': 'z3_sat_exec_confirmed', 'counterexample': '<exact input -> real output>', 'verified_real': True}`.\n"
        "4. If the real function actually satisfies the property on the Z3 model (modeling mismatch), return `{'status': 'UNPROVEN', 'detail': 'model_mismatch'}`.\n"
        "Output ONLY one ```python ... ``` block."
    )

    proven: list[InvariantFinding] = []
    refuted: list[InvariantFinding] = []
    unproven: list[InvariantFinding] = []

    for idx, inv in enumerate(raw_invs, 1):
        z_res = await client.complete(
            CallSpec(
                messages=[
                    {"role": "system", "content": z3_sys},
                    {
                        "role": "user",
                        "content": (
                            f"TARGET CODE:\n```python\n{target_code}\n```\n\n"
                            f"INVARIANT TO PROVE OR REFUTE (`{inv['name']}`):\n{inv['statement']}\n\n"
                            "Write `check_invariant(target_ns)` using Z3."
                        ),
                    },
                ],
                tag=f"inv_z3_{idx}",
                max_tokens=1400,
                temperature=0.0,
                seed=200 + idx,
                enable_thinking=enable_thinking,
            )
        )
        z3_code = extract_python_code(z_res.content) if z_res.ok else ""
        ver = (
            await asyncio.to_thread(verify_invariant_z3_sandbox, target_code, z3_code, timeout_s=timeout_s)
            if z3_code
            else {"status": "UNPROVEN", "detail": "empty_z3_code"}
        )

        def _classify(v: dict[str, Any], code_txt: str) -> tuple[str, bool]:
            st = str(v.get("status", "UNPROVEN")).upper()
            vreal = bool(v.get("verified_real", False))
            z3_add = int(v.get("_z3_add_calls", 0))
            z3_unsat = int(v.get("_z3_unsat_calls", 0))
            z3_sat = int(v.get("_z3_sat_calls", 0))
            real_calls = int(v.get("_real_target_calls", 0))
            # Anti-cheat + Zero-FP enforcement:
            # - PROVEN requires Z3 solver actually had negated constraints added AND returned `unsat`!
            # - REFUTED requires Z3 solver actually returned `sat` AND the concrete counterexample
            #   was confirmed by invoking the real Python target function!
            if st == "PROVEN" and (z3_unsat < 1 or z3_add < 1):
                return "UNPROVEN", False
            if st == "REFUTED" and not (z3_sat >= 1 and vreal and real_calls >= 1):
                return "UNPROVEN", False
            return (st if st in ("PROVEN", "REFUTED") else "UNPROVEN"), (z3_sat >= 1 and vreal and real_calls >= 1)

        raw_status, verified_real = _classify(ver, z3_code)
        if raw_status == "UNPROVEN" and max_repairs > 0 and z3_code:
            fix_res = await client.complete(
                CallSpec(
                    messages=[
                        {"role": "system", "content": z3_sys},
                        {
                            "role": "user",
                            "content": (
                                f"TARGET CODE:\n```python\n{target_code}\n```\n\n"
                                f"INVARIANT (`{inv['name']}`): {inv['statement']}\n\n"
                                f"PREVIOUS Z3 SCRIPT FAILED OR WAS UNVERIFIED:\n```python\n{z3_code}\n```\n\n"
                                f"VERIFIER FEEDBACK: {ver}\n\n"
                                "Fix the Z3 script so it genuinely calls `z3.Solver().check()` (for PROVEN) "
                                "or gets a `z3.sat` model and invokes `target_ns[...]` on the concrete Z3 model (for REFUTED). "
                                "Output ONLY one ```python ... ``` block."
                            ),
                        },
                    ],
                    tag=f"inv_z3_{idx}_fix1",
                    max_tokens=1400,
                    temperature=0.0,
                    seed=1200 + idx,
                    enable_thinking=enable_thinking,
                )
            )
            rep_code = extract_python_code(fix_res.content) if fix_res.ok else ""
            if rep_code:
                rep_ver = await asyncio.to_thread(verify_invariant_z3_sandbox, target_code, rep_code, timeout_s=timeout_s)
                rep_st, rep_vr = _classify(rep_ver, rep_code)
                if rep_st in ("PROVEN", "REFUTED"):
                    z3_code, ver, raw_status, verified_real = rep_code, rep_ver, rep_st, rep_vr

        finding = InvariantFinding(
            name=inv["name"],
            statement=inv["statement"],
            status=raw_status if raw_status in ("PROVEN", "REFUTED") else "UNPROVEN",  # type: ignore[arg-type]
            proof_method=str(ver.get("method", ver.get("detail", ""))),
            counterexample=str(ver.get("counterexample", "")),
            z3_code=z3_code,
            verified_against_real_code=verified_real or raw_status == "PROVEN",
        )
        if finding.status == "PROVEN":
            proven.append(finding)
        elif finding.status == "REFUTED":
            refuted.append(finding)
        else:
            unproven.append(finding)
        _emit(on_event, {"engine": "god_invariants", "event": "invariant_checked", "name": finding.name, "status": finding.status})

    wall = round(time.perf_counter() - t0, 3)
    _emit(on_event, {"engine": "god_invariants", "event": "done", "proven": len(proven), "refuted": len(refuted), "wall_s": wall})
    return InvariantForgeResult(
        ok=bool(proven or refuted),
        target_symbols=symbols,
        proven=proven,
        refuted=refuted,
        unproven=unproven,
        wall_s=wall,
        sandbox_backend=sb,
    )
