"""Unified Consensus Verified Code & Adversarial Debugging Engine (v7).

Built around one universal loop (mirroring ReasonForge):
  Stage 1 (B=4 parallel wave — Sample-First Streaming or Spec-Oracle):
    - Sample-First Mode (`stdin_mode` with >=2 verbatim samples, non-deep, streaming client) OR
      `external_test_code`: launches all 4 diverse implementations (`radically_simple`,
      `first_principles`, `edge_skeptic`, `alt_algorithm`) as independent async tasks via
      `client.complete(spec)`, evaluates each immediately upon completion, and cancels lagging
      GPU slots the moment >=2 independent candidates pass 100% with zero behavioral divergence.
    - Library/API or <2-sample Mode: 3 diverse implementations in parallel with 1 high-signal
      Spec-Property Test Suite (`spec_oracle`), plus Helper-Aware Strict B=2 Consensus Shield
      (any generated test with 0/N passes is audited WITH module helpers; requires 2/2 VALID).
  Stage 2 (Targeted B=1 Clean-Context Adversarial Red-Teamer):
    - Fresh context probes the surviving leader for subtle spec violations (skipped on
      unanimous fast-path, external pass, or sample-first 0-pass / single-survivor fast paths).
    - Every killing assertion is gated by the same Helper-Aware Strict B=2 Shield (2/2 VALID).
  Stage 3 (Conditional Graveyard Repair: Wave 2 B=3 + Pre-W3 Re-Audit + Wave 3 B=2):
    - Fires ONLY if no perfect survivor exists (e.g., 0/4 pass pinned samples -> direct to Wave 2).
    - Includes `w2_radically_simple` (strip over-engineering) + `w2_surgical_fix` + `w2_clean_rewrite`.
    - Before Wave 3 runs, any generated test still failing 0/N across >=4 independent W1+W2
      implementations is re-audited strictly so Wave 3 NEVER overfits a poisoned generated test.
  Final Selection:
    - Correctness -> Behavioral Consensus -> API Faithfulness -> Runtime/TLE Tier -> Compactness,
      with consensus-respecting order-swapped pairwise tie-break when behavioral fingerprints differ.
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .client import CallSpec, TensorFoldClient
from .memory import EpisodicMemory
from .sandbox import check_syntax, extract_python_code, run_python
from .skill_loader import SkillPack


@dataclass
class CodeCandidate:
    name: str
    wave: int
    code: str
    raw_content: str
    syntax_error: Optional[str] = None
    fatal_error: Optional[str] = None
    redteam_fatal: Optional[str] = None
    truncated: bool = False
    tests_passed: int = 0
    tests_total: int = 0
    failed_tests: list[str] = field(default_factory=list)
    failure_details: dict[str, str] = field(default_factory=dict)
    redteam_passed: int = 0
    redteam_total: int = 0
    redteam_failures: list[str] = field(default_factory=list)
    diff_outputs: dict[str, str] = field(default_factory=dict)
    diff_majority_hits: int = 0
    diff_counterexample_wins: int = 0
    diff_counterexample_losses: int = 0
    starter_api_score: float = 0.0
    runtime_ms: float = 0.0
    latency_s: float = 0.0
    clean_warnings: list[str] = field(default_factory=list)
    is_clean: bool = True
    language: str = "python"

    @property
    def total_passed(self) -> int:
        return self.tests_passed + self.redteam_passed

    @property
    def total_checks(self) -> int:
        return self.tests_total + self.redteam_total

    @property
    def perfect(self) -> bool:
        return (
            self.syntax_error is None
            and self.fatal_error is None
            and self.redteam_fatal is None
            and self.total_checks > 0
            and self.total_passed == self.total_checks
        )


@dataclass
class CodeForgeTrace:
    mode: str = "code"
    contract: dict[str, Any] = field(default_factory=dict)
    oracle_code: str = ""
    oracle_test_names: list[str] = field(default_factory=list)
    dropped_bad_oracle_tests: list[str] = field(default_factory=list)
    wave1_candidates: list[CodeCandidate] = field(default_factory=list)
    wave2_candidates: list[CodeCandidate] = field(default_factory=list)
    redteam_tests_generated: int = 0
    redteam_valid_kills: list[str] = field(default_factory=list)
    wave2_triggered: bool = False
    wave2_reason: str = ""
    graveyard: list[str] = field(default_factory=list)
    winner_name: str = ""
    winner_code: str = ""
    wall_s: float = 0.0
    lessons_used: int = 0
    recovered_by_redteam_or_wave2: bool = False
    verified: bool = False
    unanimous_fastpath: bool = False
    pairwise_tiebreak_skipped: int = 0
    early_aborted_slots: int = 0
    sample_first_mode: bool = False
    v8_brute_checked: bool = False
    v8_brute_ce_fixed: bool = False
    target_language: str = "python"
    winner_clean: bool = True
    clean_repairs_used: int = 0
    repair_trajectories: list[dict[str, Any]] = field(default_factory=list)
    used_bullet_ids: list[str] = field(default_factory=list)
    card_free: bool = False


def _emit_event(
    on_event: Optional[Callable[[dict[str, Any]], None]],
    payload: dict[str, Any],
) -> None:
    """Safely invoke an optional observability callback without affecting execution."""
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception:
        pass


async def _call_batch(client: Any, specs: list[CallSpec]) -> list[Any]:
    """Invoke `client.batch(specs)`, falling back to concurrent `client.complete(s)` for complete-only clients."""
    if not specs:
        return []
    if callable(getattr(client, "batch", None)):
        return await client.batch(specs)
    return list(await asyncio.gather(*(client.complete(s) for s in specs)))


_FUTURE_IMPORT_RE = re.compile(r"^[ \t]*from\s+__future__\s+import\s+[^\n]+$", re.MULTILINE)


def _strip_future_imports(code: str) -> str:
    """Strip `from __future__ import ...` lines before embedding/concatenating test suites."""
    if not code:
        return ""
    return _FUTURE_IMPORT_RE.sub("", code).strip()


_MODULAR_RUNNER_TEMPLATE = r'''from __future__ import annotations
import inspect, json, os as _os_dp, time, traceback

# Pinned before the test suite runs: a test may chdir (and not restore), so the
# probe directory must be derived from the sandbox root, not from the cwd at
# probe time.
_SB_ROOT = _os_dp.getcwd()

import solution
from solution import *

# --- BEGIN TEST SUITE ---
__TEST_CODE__
# --- END TEST SUITE ---

# Anti-shadowing guard: restore every public symbol actually defined in `solution.py`
# so generated tests accidentally pasting a starter/buggy copy NEVER shadow `solution`!
for _k in dir(solution):
    if not _k.startswith("_") and not _k.startswith("test_"):
        _obj = getattr(solution, _k)
        if getattr(_obj, "__module__", None) == "solution":
            globals()[_k] = _obj

_results = []
_t_all = time.perf_counter()
_funcs = [
    (name, obj)
    for name, obj in list(globals().items())
    if name.startswith("test_") and callable(obj) and inspect.isfunction(obj)
]
if not _funcs and "run_tests" in globals() and callable(globals()["run_tests"]):
    _funcs = [("run_tests", globals()["run_tests"])]

for _name, _fn in _funcs:
    _t0 = time.perf_counter()
    try:
        _fn()
        _row = {"name": _name, "ok": True, "err": "", "ms": round((time.perf_counter() - _t0) * 1000, 2)}
    except BaseException as _e:
        import re as _re
        _tb = traceback.format_exc()
        _tb = _re.sub(r'File "[^"]*/(solution\.py|_run\.py)"', r'File "\1"', _tb)
        _clean_lines = [ln for ln in _tb.strip().splitlines() if not _re.fullmatch(r"\s*[~^]+\s*", ln)]
        _headline = f"{type(_e).__name__}: {str(_e)[:200]}".rstrip(": ")
        _compact_tb = "\n".join(_clean_lines[-5:])
        _row = {
            "name": _name,
            "ok": False,
            "err": f"{_headline}\n{_compact_tb}"[:550],
            "ms": round((time.perf_counter() - _t0) * 1000, 2),
        }
    _results.append(_row)
    print("__FF_TEST_ROW__:" + json.dumps(_row), flush=True)

def _rich_fingerprint(_v, _depth=0):
    if _depth > 3:
        return repr(_v)[:120]
    _t = type(_v)
    _mod = getattr(_t, "__module__", "") or ""
    _tn = _t.__name__
    if _mod.startswith("pandas") and _tn == "DataFrame":
        try:
            _cols = [str(c) for c in _v.columns]
            _rows = [[round(x, 6) if isinstance(x, float) else x for x in r] for r in _v.head(5).values.tolist()]
            return f"DataFrame(shape={_v.shape},cols={_cols},head={_rows})"
        except Exception:
            pass
    if _mod.startswith("pandas") and _tn == "Series":
        try:
            return f"Series(len={len(_v)},name={_v.name!r},head={_v.head(5).tolist()!r})"
        except Exception:
            pass
    if _mod.startswith("numpy") and _tn == "ndarray":
        try:
            return f"ndarray(shape={_v.shape},dtype={_v.dtype},head={_v.ravel()[:8].tolist()!r})"
        except Exception:
            pass
    if _mod.startswith("matplotlib") and hasattr(_v, "get_title") and hasattr(_v, "get_xlabel"):
        try:
            return (
                f"Axes(title={_v.get_title()!r},xlabel={_v.get_xlabel()!r},"
                f"ylabel={_v.get_ylabel()!r},lines={len(getattr(_v, 'lines', []))},"
                f"patches={len(getattr(_v, 'patches', []))},collections={len(getattr(_v, 'collections', []))})"
            )
        except Exception:
            pass
    if _mod.startswith("matplotlib") and hasattr(_v, "axes") and _tn == "Figure":
        try:
            return f"Figure(axes={[_rich_fingerprint(a, _depth + 1) for a in _v.axes[:4]]})"
        except Exception:
            pass
    if isinstance(_v, tuple):
        return "(" + ", ".join(_rich_fingerprint(x, _depth + 1) for x in _v[:8]) + ")"
    if isinstance(_v, list):
        return "[" + ", ".join(_rich_fingerprint(x, _depth + 1) for x in _v[:12]) + "]"
    import re as _re_fp
    return _re_fp.sub(r" at 0x[0-9a-fA-F]+", " at <ADDR>", repr(_v))[:300]

_diff_out = {}
if "diff_probe" in globals() and callable(globals()["diff_probe"]):
    def _fs_snap(_dir):
        _s = {}
        for _fn in _os_dp.listdir(_dir):
            if _fn.startswith(".sb"):
                continue
            try:
                _st = _os_dp.stat(_os_dp.path.join(_dir, _fn))
                _s[_fn] = (_st.st_size, _st.st_mtime_ns)
            except OSError:
                pass
        return _s

    # Run the probe in a fresh empty directory pinned under the sandbox root: its
    # artifacts are always "created" (no coarse-mtime race), and neither test-suite
    # artifacts nor random tempfile names leak into __created_files__. TMPDIR stays
    # on the parent sandbox dir, so TemporaryDirectory() paths normalize to <TMPDIR>.
    _dp_dir = _os_dp.path.join(_SB_ROOT, ".sb_dp")
    try:
        _os_dp.makedirs(_dp_dir, exist_ok=True)
        _os_dp.chdir(_dp_dir)
        _before_files = _fs_snap(_dp_dir)
        _raw_dp = globals()["diff_probe"]()
        if isinstance(_raw_dp, dict):
            for _dk, _dv in list(_raw_dp.items())[:24]:
                _diff_out[str(_dk)] = _rich_fingerprint(_dv)[:300]
        _after_files = _fs_snap(_dp_dir)
        _changed = sorted(_fn for _fn, _meta in _after_files.items() if _before_files.get(_fn) != _meta)
        if _changed:
            _diff_out["__created_files__"] = repr([f"{_fn}:{_after_files[_fn][0] > 0}" for _fn in _changed[:8]])
    except BaseException as _de:
        _diff_out["__probe_exc__"] = f"{type(_de).__name__}: {str(_de)[:150]}"
    finally:
        try:
            _os_dp.chdir(_SB_ROOT)
        except OSError:
            pass

print("__FF_TEST_JSON__:" + json.dumps({
    "results": _results,
    "diff_outputs": _diff_out,
    "total_ms": round((time.perf_counter() - _t_all) * 1000, 2),
}), flush=True)
'''


_STDIN_RUNNER_TEMPLATE = r'''from __future__ import annotations
import inspect, json, os, subprocess, sys, time, traceback
_os_dp = os  # alias used by the shared diff-probe block

# Absolute path: diff_probe() runs from a fresh subdirectory, so a relative
# "solution.py" would no longer resolve for stdin-mode runs.
_SOL_PATH = os.path.abspath("solution.py")
# Pinned before the test suite runs: a test may chdir and not restore.
_SB_ROOT = os.getcwd()

def run_solution(inp: str, timeout: float = 3.0) -> str:
    p = subprocess.run(
        [sys.executable, _SOL_PATH],
        input=inp,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if p.returncode != 0:
        raise RuntimeError(f"Exit {p.returncode}: {(p.stderr or p.stdout).strip()[:300]}")
    return p.stdout.strip()

# --- BEGIN TEST SUITE ---
__TEST_CODE__
# --- END TEST SUITE ---

_results = []
_t_all = time.perf_counter()
_funcs = [
    (name, obj)
    for name, obj in list(globals().items())
    if name.startswith("test_") and callable(obj) and inspect.isfunction(obj)
]
if not _funcs and "run_tests" in globals() and callable(globals()["run_tests"]):
    _funcs = [("run_tests", globals()["run_tests"])]

for _name, _fn in _funcs:
    _t0 = time.perf_counter()
    try:
        _fn()
        _row = {"name": _name, "ok": True, "err": "", "ms": round((time.perf_counter() - _t0) * 1000, 2)}
    except BaseException as _e:
        import re as _re
        _tb = traceback.format_exc()
        _tb = _re.sub(r'File "[^"]*/(solution\.py|_run\.py)"', r'File "\1"', _tb)
        _clean_lines = [ln for ln in _tb.strip().splitlines() if not _re.fullmatch(r"\s*[~^]+\s*", ln)]
        _headline = f"{type(_e).__name__}: {str(_e)[:200]}".rstrip(": ")
        _compact_tb = "\n".join(_clean_lines[-5:])
        _row = {
            "name": _name,
            "ok": False,
            "err": f"{_headline}\n{_compact_tb}"[:550],
            "ms": round((time.perf_counter() - _t0) * 1000, 2),
        }
    _results.append(_row)
    print("__FF_TEST_ROW__:" + json.dumps(_row), flush=True)

def _rich_fingerprint(_v, _depth=0):
    if _depth > 3:
        return repr(_v)[:120]
    _t = type(_v)
    _mod = getattr(_t, "__module__", "") or ""
    _tn = _t.__name__
    if _mod.startswith("pandas") and _tn == "DataFrame":
        try:
            _cols = [str(c) for c in _v.columns]
            _rows = [[round(x, 6) if isinstance(x, float) else x for x in r] for r in _v.head(5).values.tolist()]
            return f"DataFrame(shape={_v.shape},cols={_cols},head={_rows})"
        except Exception:
            pass
    if _mod.startswith("pandas") and _tn == "Series":
        try:
            return f"Series(len={len(_v)},name={_v.name!r},head={_v.head(5).tolist()!r})"
        except Exception:
            pass
    if _mod.startswith("numpy") and _tn == "ndarray":
        try:
            return f"ndarray(shape={_v.shape},dtype={_v.dtype},head={_v.ravel()[:8].tolist()!r})"
        except Exception:
            pass
    if _mod.startswith("matplotlib") and hasattr(_v, "get_title") and hasattr(_v, "get_xlabel"):
        try:
            return (
                f"Axes(title={_v.get_title()!r},xlabel={_v.get_xlabel()!r},"
                f"ylabel={_v.get_ylabel()!r},lines={len(getattr(_v, 'lines', []))},"
                f"patches={len(getattr(_v, 'patches', []))},collections={len(getattr(_v, 'collections', []))})"
            )
        except Exception:
            pass
    if _mod.startswith("matplotlib") and hasattr(_v, "axes") and _tn == "Figure":
        try:
            return f"Figure(axes={[_rich_fingerprint(a, _depth + 1) for a in _v.axes[:4]]})"
        except Exception:
            pass
    if isinstance(_v, tuple):
        return "(" + ", ".join(_rich_fingerprint(x, _depth + 1) for x in _v[:8]) + ")"
    if isinstance(_v, list):
        return "[" + ", ".join(_rich_fingerprint(x, _depth + 1) for x in _v[:12]) + "]"
    import re as _re_fp
    return _re_fp.sub(r" at 0x[0-9a-fA-F]+", " at <ADDR>", repr(_v))[:300]

_diff_out = {}
if "diff_probe" in globals() and callable(globals()["diff_probe"]):
    def _fs_snap(_dir):
        _s = {}
        for _fn in _os_dp.listdir(_dir):
            if _fn.startswith(".sb"):
                continue
            try:
                _st = _os_dp.stat(_os_dp.path.join(_dir, _fn))
                _s[_fn] = (_st.st_size, _st.st_mtime_ns)
            except OSError:
                pass
        return _s

    # Run the probe in a fresh empty directory pinned under the sandbox root: its
    # artifacts are always "created" (no coarse-mtime race), and neither test-suite
    # artifacts nor random tempfile names leak into __created_files__. TMPDIR stays
    # on the parent sandbox dir, so TemporaryDirectory() paths normalize to <TMPDIR>.
    _dp_dir = _os_dp.path.join(_SB_ROOT, ".sb_dp")
    try:
        _os_dp.makedirs(_dp_dir, exist_ok=True)
        _os_dp.chdir(_dp_dir)
        _before_files = _fs_snap(_dp_dir)
        _raw_dp = globals()["diff_probe"]()
        if isinstance(_raw_dp, dict):
            for _dk, _dv in list(_raw_dp.items())[:24]:
                _diff_out[str(_dk)] = _rich_fingerprint(_dv)[:300]
        _after_files = _fs_snap(_dp_dir)
        _changed = sorted(_fn for _fn, _meta in _after_files.items() if _before_files.get(_fn) != _meta)
        if _changed:
            _diff_out["__created_files__"] = repr([f"{_fn}:{_after_files[_fn][0] > 0}" for _fn in _changed[:8]])
    except BaseException as _de:
        _diff_out["__probe_exc__"] = f"{type(_de).__name__}: {str(_de)[:150]}"
    finally:
        try:
            _os_dp.chdir(_SB_ROOT)
        except OSError:
            pass

print("__FF_TEST_JSON__:" + json.dumps({
    "results": _results,
    "diff_outputs": _diff_out,
    "total_ms": round((time.perf_counter() - _t_all) * 1000, 2),
}), flush=True)
'''


_STARTER_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def _extract_starter_imports(problem: str) -> list[str]:
    """Extract top-level import lines from starter code blocks (or raw starter code) in the prompt."""
    imports: list[str] = []
    seen: set[str] = set()
    blocks: list[str] = []
    for m in _STARTER_BLOCK_RE.finditer(problem):
        blk = m.group(1)
        if "def " in blk or "class " in blk:
            blocks.append(blk)
    if not blocks and ("def " in problem or "class " in problem):
        # Raw unfenced starter snippet (e.g. direct docstring/function prompt)
        head = problem.split("def ", 1)[0]
        if "import " in head:
            blocks.append(head)
    for blk in blocks:
        for ln in blk.splitlines():
            s = ln.strip()
            if (s.startswith("import ") or s.startswith("from ")) and not s.startswith("from __future__"):
                if s not in seen:
                    seen.add(s)
                    imports.append(s)
    return imports


def _extract_starter_symbols(starter_imports: list[str]) -> set[str]:
    """Return local module/symbol names bound by starter import statements (for API faithfulness scoring)."""
    syms: set[str] = set()
    for imp in starter_imports:
        try:
            tree = ast.parse(imp)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    syms.add((alias.asname or alias.name.split(".")[0]).strip())
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        syms.add((alias.asname or alias.name).strip())
    return syms


def _starter_api_coverage(code: str, starter_symbols: set[str]) -> float:
    """Fraction of declared starter-import symbols actually used inside non-import statements of `code`."""
    if not code or not starter_symbols:
        return 0.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    used: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                used.add(node.id)
    return len(used & starter_symbols) / len(starter_symbols)


_RAISES_SECTION_RE = re.compile(
    r"(?:^|\n)[ \t]*Raises?\s*:?\s*\n((?:[ \t]+[^\n]+\n?)+)",
    re.IGNORECASE,
)
_EXC_NAME_RE = re.compile(r"\b(?:[a-z_]+\.)?([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")


def _extract_required_exceptions(problem: str) -> set[str]:
    """Extract exception class names explicitly declared in Raises:/Raise: docstring clauses."""
    found: set[str] = set()
    for m in _RAISES_SECTION_RE.finditer(problem):
        for em in _EXC_NAME_RE.finditer(m.group(1)):
            found.add(em.group(1))
    return found


def _ensure_starter_imports(code: str, starter_imports: list[str]) -> str:
    """Prepend any missing starter imports (after any __future__ import) so module-level bindings stay intact."""
    if not code or not starter_imports:
        return code
    existing = {ln.strip() for ln in code.splitlines() if ln.strip().startswith(("import ", "from "))}
    missing = [imp for imp in starter_imports if imp not in existing]
    if not missing:
        return code
    lines = code.splitlines()
    insert_at = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith("from __future__"):
            insert_at = i + 1
        elif ln.strip() and not ln.strip().startswith("#"):
            break
    out_lines = lines[:insert_at] + missing + lines[insert_at:]
    return "\n".join(out_lines) + ("\n" if code.endswith("\n") else "")


def _extract_prompt_io_samples(problem: str) -> list[tuple[str, str]]:
    """Deterministically extract verbatim Sample Input / Sample Output pairs from competitive prompts."""
    text = problem.replace("\r\n", "\n").replace("\r", "\n")
    pairs: list[tuple[str, str]] = []
    # Match fenced AtCoder/Codeforces style first
    pat = re.compile(
        r"(?:^|\n)#*\s*Sample\s+Input\s*\d*\s*:?\s*\n+```[^\n]*\n(.*?)\n```\s*\n+"
        r"#*\s*Sample\s+Output\s*\d*\s*:?\s*\n+```[^\n]*\n(.*?)\n```",
        re.IGNORECASE | re.DOTALL,
    )
    for m in pat.finditer(text):
        pairs.append((m.group(1), m.group(2)))
    if not pairs:
        # Unfenced style: stop BOTH Input and Output cleanly at the first blank line (\n\s*\n)
        # so sample explanation prose after a blank line is NEVER swallowed into expected output!
        pat2 = re.compile(
            r"(?:^|\n)#*\s*Sample\s+Input\s*\d*\s*:?\s*\n+(.*?)\n+#*\s*Sample\s+Output\s*\d*\s*:?\s*\n+(.*?)(?=\n[ \t]*\n|\n#*\s*Sample\s+Input|\Z)",
            re.IGNORECASE | re.DOTALL,
        )
        for m in pat2.finditer(text):
            inp, out = m.group(1).strip(), m.group(2).strip()
            # Guard against swallowing multi-word English explanation sentences
            if inp and out and len(inp) <= 4000 and len(out) <= 4000 and not re.search(r"\b[a-z]{4,}\s+[a-z]{4,}\s+[a-z]{4,}\b", out):
                pairs.append((inp, out))
    return pairs[:6]


def _build_deterministic_sample_tests(
    samples: list[tuple[str, str]],
    *,
    include_diff_probe: bool = False,
) -> tuple[str, set[str]]:
    """Build immutable `def test_prompt_sample_k():` checks that can NEVER be mistyped or dropped."""
    if not samples:
        return "", set()
    lines: list[str] = []
    names: set[str] = set()
    if include_diff_probe:
        lines.append("_SAMPLE_DIFF_OUT: dict[str, str] = {}\n")
    for i, (inp, exp) in enumerate(samples, 1):
        name = f"test_prompt_sample_{i}"
        names.add(name)
        exp_norm = "\n".join(ln.rstrip() for ln in exp.strip().splitlines())
        record_line = f"    _SAMPLE_DIFF_OUT['sample_{i}'] = _got\n" if include_diff_probe else ""
        lines.append(
            f"def {name}():\n"
            f"    _exp = {exp_norm!r}\n"
            f"    _got = '\\n'.join(ln.rstrip() for ln in run_solution({inp!r}).strip().splitlines())\n"
            f"{record_line}"
            f"    assert _got == _exp, f'sample {i}: got={{_got[:120]!r}} exp={{_exp[:120]!r}}'\n"
        )
    if include_diff_probe:
        lines.append("def diff_probe():\n    return dict(_SAMPLE_DIFF_OUT)\n")
    return "\n".join(lines), names


def _is_stdin_problem(problem: str) -> bool:
    """Detect CLI / competitive-programming stdin->stdout problems (no Python function signature requested)."""
    low = problem.lower()
    has_io = ("standard input" in low or "sample input" in low or "sys.stdin" in low or "stdin" in low) and (
        "standard output" in low or "sample output" in low or "stdout" in low or "print the answer" in low
    )
    has_fn_sig = bool(re.search(r"(?:^|\n)\s*def\s+[a-zA-Z_]\w*\s*\(", problem))
    return has_io and not has_fn_sig


def _run_modular_suite_with_diff(
    solution_code: str,
    test_code: str,
    timeout_s: float = 8.0,
    stdin_mode: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], float, Optional[str]]:
    """Run every test_* function plus optional `diff_probe()` behavioral fingerprint."""
    cleaned_tests = _strip_future_imports(test_code)
    if not cleaned_tests:
        return [], {}, 0.0, None
    tmpl = _STDIN_RUNNER_TEMPLATE if stdin_mode else _MODULAR_RUNNER_TEMPLATE
    harness = tmpl.replace("__TEST_CODE__", cleaned_tests)
    res = run_python(harness, timeout_s=timeout_s, extra_files={"solution.py": solution_code})
    lines = res.stdout.splitlines()
    for line in reversed(lines):
        if line.startswith("__FF_TEST_JSON__:"):
            try:
                payload = json.loads(line[len("__FF_TEST_JSON__:") :])
                diff_out = payload.get("diff_outputs", {})
                if not isinstance(diff_out, dict):
                    diff_out = {}
                return payload.get("results", []), {str(k): str(v) for k, v in diff_out.items()}, float(payload.get("total_ms", 0.0)), None
            except json.JSONDecodeError:
                pass
    partial_rows: list[dict[str, Any]] = []
    for line in lines:
        if line.startswith("__FF_TEST_ROW__:"):
            try:
                partial_rows.append(json.loads(line[len("__FF_TEST_ROW__:") :]))
            except json.JSONDecodeError:
                pass
    if res.timed_out:
        return partial_rows, {}, timeout_s * 1000.0, f"TIMEOUT ({timeout_s}s)"
    if not res.ok:
        return partial_rows, {}, res.elapsed_s * 1000.0, res.short_error(500)
    return partial_rows, {}, res.elapsed_s * 1000.0, None


def _run_modular_suite(
    solution_code: str,
    test_code: str,
    timeout_s: float = 8.0,
    stdin_mode: bool = False,
) -> tuple[list[dict[str, Any]], float, Optional[str]]:
    """Run every test_* function independently and return structured per-test outcomes."""
    rows, _, total_ms, fatal = _run_modular_suite_with_diff(solution_code, test_code, timeout_s, stdin_mode)
    return rows, total_ms, fatal


_TMPDIR_NORM_RE = re.compile(
    r"(?:/private)?/var/folders/[^'\",\s/]+/[^'\",\s/]+/T/(?:tmp[A-Za-z0-9_]+|ff_exec_[A-Za-z0-9_]+)(?:/\.sb_dp)?(?:/tmp[A-Za-z0-9_]+)*|"
    r"(?:/private)?/tmp/(?:tmp[A-Za-z0-9_]+|ff_exec_[A-Za-z0-9_]+)(?:/\.sb_dp)?(?:/tmp[A-Za-z0-9_]+)*|"
    # Cortheon's own sandbox temp dir under any TMPDIR (e.g. Hermes's
    # ~/.hermes/cache/scratch), plus the probe dir and nested TemporaryDirectory
    # names inside it.
    r"/[^'\"\s,:=;()\[\]{}]*/ff_exec_[A-Za-z0-9_]+(?:/\.sb_dp)?(?:/tmp[A-Za-z0-9_]+)*"
)


def _norm_diff_val(val: str) -> str:
    """Normalize ephemeral temp-dir prefixes so identical relative-to-tempdir behavior matches,
    while relative ('dir/a.zip') vs absolute ('<TMPDIR>/dir/a.zip') STILL cleanly diverges!"""
    return _TMPDIR_NORM_RE.sub("<TMPDIR>", val.strip())


def generate_ast_mutants(solution_code: str, max_mutants: int = 3) -> list[tuple[str, str]]:
    """Generate up to `max_mutants` deterministic, syntactically valid single-operator AST mutants
    to measure whether a synthesized test suite actually catches real logic bugs (mutation testing)."""
    try:
        tree = ast.parse(solution_code)
    except SyntaxError:
        return []

    mutants: list[tuple[str, str]] = []
    cmp_flip = {
        ast.Lt: ast.Gt,
        ast.LtE: ast.Gt,
        ast.Gt: ast.Lt,
        ast.GtE: ast.Lt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }
    bin_flip = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.FloorDiv,
    }

    # Collect mutation sites deterministically
    sites: list[tuple[str, int, int]] = []
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_flip:
            sites.append(("cmp", idx, 0))
        elif isinstance(node, ast.BinOp) and type(node.op) in bin_flip:
            sites.append(("binop", idx, 0))
        elif isinstance(node, ast.Return) and node.value is not None and not isinstance(node.value, ast.Constant):
            sites.append(("ret_none", idx, 0))

    for kind, target_idx, _ in sites:
        if len(mutants) >= max_mutants:
            break
        cloned = ast.parse(solution_code)
        for idx, node in enumerate(ast.walk(cloned)):
            if idx != target_idx:
                continue
            if kind == "cmp" and isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_flip:
                node.ops[0] = cmp_flip[type(node.ops[0])]()
            elif kind == "binop" and isinstance(node, ast.BinOp) and type(node.op) in bin_flip:
                node.op = bin_flip[type(node.op)]()
            elif kind == "ret_none" and isinstance(node, ast.Return):
                node.value = ast.Constant(value=None)
            try:
                src = ast.unparse(cloned)
                if src != solution_code and check_syntax(src) is None:
                    mutants.append((f"{kind}@{target_idx}", src))
            except Exception:
                pass
            break
    return mutants


def evaluate_oracle_mutation_score(
    solution_code: str,
    test_code: str,
    *,
    max_mutants: int = 3,
    timeout_s: float = 5.0,
) -> tuple[int, int]:
    """Return `(killed_mutants, total_mutants)` showing how strongly `test_code` discriminates bugs."""
    mutants = generate_ast_mutants(solution_code, max_mutants=max_mutants)
    if not mutants:
        return 0, 0
    killed = 0
    for _, m_code in mutants:
        rows, _, fatal = _run_modular_suite(m_code, test_code, timeout_s=timeout_s)
        if fatal is not None or any(not r.get("ok") for r in rows):
            killed += 1
    return killed, len(mutants)


def _extract_diff_probe_source(test_code: str) -> str:
    """Extract `def diff_probe(...)` source from the oracle suite for counterexample adjudication."""
    if not test_code.strip():
        return ""
    try:
        tree = ast.parse(test_code)
        lines = test_code.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "diff_probe":
                return "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
    except SyntaxError:
        pass
    return ""


def _is_total_probe_crasher(c: CodeCandidate) -> bool:
    """True when every diff_probe entry threw a trivial setup/binding error (NameError/ImportError/TypeError)."""
    if not c.diff_outputs:
        return True
    vals = [v for k, v in c.diff_outputs.items() if k != "__probe_exc__"]
    if not vals:
        return True
    return all(
        any(tok in v for tok in ("EXC:NameError", "EXC:ImportError", "EXC:ModuleNotFoundError", "EXC:SyntaxError"))
        for v in vals
    )


def _has_identical_behavioral_fingerprint(a: CodeCandidate, b: CodeCandidate, min_cases: int = 2) -> bool:
    """True when two tied candidates have identical non-error behavioral fingerprints over >= min_cases diff_probe keys."""
    if not a.diff_outputs or not b.diff_outputs:
        return False
    if "__probe_exc__" in a.diff_outputs or "__probe_exc__" in b.diff_outputs:
        return False
    if _is_total_probe_crasher(a) or _is_total_probe_crasher(b):
        return False
    if len(a.diff_outputs) < min_cases or len(b.diff_outputs) < min_cases:
        return False
    if a.diff_outputs == b.diff_outputs:
        return True
    if a.diff_outputs.keys() != b.diff_outputs.keys():
        return False
    return all(_norm_diff_val(a.diff_outputs[k]) == _norm_diff_val(b.diff_outputs[k]) for k in a.diff_outputs)


def _analyze_behavioral_consensus(
    candidates: list[CodeCandidate],
) -> tuple[int, list[tuple[str, dict[str, tuple[str, str]]]]]:
    """Compute cross-candidate behavioral majority hits and collect concrete divergences.

    Filters out 0-pass/NameError crashers whenever >=2 healthy/passing candidates exist,
    so counterexample adjudication focuses 100% on real behavioral disagreements!
    """
    raw_valid = [c for c in candidates if c.syntax_error is None and c.fatal_error is None and c.diff_outputs]
    for c in candidates:
        c.diff_majority_hits = 0
    if len(raw_valid) < 2:
        return 0, []

    perfect_pool = [c for c in raw_valid if c.perfect and not _is_total_probe_crasher(c)]
    if len(perfect_pool) >= 2:
        valid = perfect_pool
    else:
        healthy_pool = [c for c in raw_valid if not _is_total_probe_crasher(c) and (c.tests_total == 0 or c.tests_passed > 0)]
        valid = healthy_pool if len(healthy_pool) >= 2 else raw_valid

    all_cases: list[str] = []
    seen: set[str] = set()
    for c in valid:
        for k in c.diff_outputs:
            if k != "__probe_exc__" and k not in seen:
                seen.add(k)
                all_cases.append(k)

    divergences: list[tuple[str, dict[str, tuple[str, str]]]] = []
    for case in all_cases:
        obs: dict[str, tuple[str, str]] = {}
        counts: dict[str, int] = {}
        for c in valid:
            if case in c.diff_outputs:
                raw = c.diff_outputs[case]
                norm = _norm_diff_val(raw)
                obs[c.name] = (raw, norm)
                counts[norm] = counts.get(norm, 0) + 1
        if len(obs) < 2:
            continue
        ranked_vals = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        top_val, top_cnt = ranked_vals[0]
        is_unique_maj = top_cnt >= 2 and (len(ranked_vals) == 1 or ranked_vals[1][1] < top_cnt)
        if is_unique_maj:
            for c in valid:
                if c.name in obs and obs[c.name][1] == top_val:
                    c.diff_majority_hits += 1
        if len(counts) > 1:
            divergences.append((case, obs))
    return len(all_cases), divergences


async def _adjudicate_divergences(
    client: TensorFoldClient,
    problem: str,
    probe_src: str,
    divergences: list[tuple[str, dict[str, tuple[str, str]]]],
    candidates: list[CodeCandidate],
) -> list[str]:
    """Oracle-Free Counterexample Adjudicator (B=2 strict consensus per divergence).

    When two independent candidates disagree on a concrete probe case `x*` (`out_A != out_B`),
    asks 2 independent clean-context arbiters strictly which output (A, B, or NEITHER) matches
    the specification. Updates `diff_counterexample_wins`/`losses` and returns concrete tombstone
    notes for any `NEITHER` or resolved bug!
    """
    if not divergences:
        return []
    by_name = {c.name: c for c in candidates}
    items: list[tuple[str, str, str, list[str], list[str]]] = []

    for case, obs in divergences[:3]:
        # Group candidate names by normalized output, pick the 2 distinct behaviors (most popular first)
        groups: dict[str, list[str]] = {}
        sample_raw: dict[str, str] = {}
        for cname, (raw, norm) in obs.items():
            groups.setdefault(norm, []).append(cname)
            sample_raw.setdefault(norm, raw)
        ordered = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
        if len(ordered) < 2:
            continue
        norm_a, names_a = ordered[0]
        norm_b, names_b = ordered[1]
        items.append((case, sample_raw[norm_a], sample_raw[norm_b], names_a, names_b))

    if not items:
        return []

    specs: list[CallSpec] = []
    meta: list[int] = []
    for idx, (case, raw_a, raw_b, _, _) in enumerate(items):
        prompt = (
            f"PROBLEM SPECIFICATION:\n{problem.strip()}\n\n"
            f"BEHAVIORAL PROBE (`diff_probe`, case `{case}`):\n```python\n{probe_src[:2400]}\n```\n\n"
            f"CONCRETE DIVERGENCE OBSERVED ON `{case}`:\n"
            f"- OUTPUT A: {raw_a[:350]}\n"
            f"- OUTPUT B: {raw_b[:350]}\n\n"
            "Strictly according to the problem specification (exact return format, relative vs absolute path, "
            "exact exception type, edge-case semantics), which output is CORRECT for this case?\n"
            "End your concise analysis (<=5 sentences) with `VERDICT: A`, `VERDICT: B`, or `VERDICT: NEITHER`."
        )
        for j, (temp, seed) in enumerate(((0.0, 41), (0.15, 83))):
            specs.append(
                CallSpec(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a strict formal spec judge resolving a concrete behavioral divergence. End with VERDICT: A, VERDICT: B, or VERDICT: NEITHER.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    tag=f"diff_arb{j+1}_{case}",
                    max_tokens=1000,
                    temperature=temp,
                    seed=seed,
                    enable_thinking=True,
                    thinking_budget=420,
                    loop_guard=True,
                )
            )
            meta.append(idx)

    results = await _call_batch(client, specs)
    votes: dict[int, list[str]] = {i: [] for i in range(len(items))}
    need_fb: list[tuple[int, str, str, str, str]] = []
    for idx, res in zip(meta, results):
        txt = (res.content or "").upper() if res.ok else ""
        ms = re.findall(r"VERDICT\s*[:=]\s*(A|B|NEITHER)\b", txt)
        if ms:
            votes[idx].append(ms[-1])
        elif res.ok and res.content.strip() and hasattr(client, "decide_choice"):
            case, raw_a, raw_b, _, _ = items[idx]
            need_fb.append((idx, case, raw_a, raw_b, res.content[:450]))
        else:
            votes[idx].append("UNKNOWN")

    if need_fb:
        fb_res = await asyncio.gather(
            *[
                client.decide_choice(
                    prompt=(
                        f"Case `{case}` divergence:\nA: {raw_a[:200]}\nB: {raw_b[:200]}\n\n"
                        f"Analysis:\n{analysis}\n\nWhich output matches the spec? Reply A, B, or NEITHER:"
                    ),
                    choices=["A", "B", "NEITHER"],
                    tag=f"diff_arb_fb_{case}",
                )
                for _, case, raw_a, raw_b, analysis in need_fb
            ]
        )
        for (idx, _, _, _, _), (choice, r) in zip(need_fb, fb_res):
            votes[idx].append(choice if (r.ok and choice in ("A", "B", "NEITHER")) else "UNKNOWN")

    notes: list[str] = []
    for idx, (case, raw_a, raw_b, names_a, names_b) in enumerate(items):
        vlist = votes[idx]
        if len(vlist) == 2 and vlist[0] == vlist[1] and vlist[0] in ("A", "B", "NEITHER"):
            verdict = vlist[0]
            if verdict == "A":
                for n in names_a:
                    by_name[n].diff_counterexample_wins += 1
                for n in names_b:
                    by_name[n].diff_counterexample_losses += 1
                    by_name[n].failure_details[f"diff:{case}"] = f"Diverged on `{case}`: produced {raw_b[:140]} but spec requires {raw_a[:140]}"
                notes.append(f"[diff:{case}] Spec requires {raw_a[:140]} (NOT {raw_b[:140]})")
            elif verdict == "B":
                for n in names_b:
                    by_name[n].diff_counterexample_wins += 1
                for n in names_a:
                    by_name[n].diff_counterexample_losses += 1
                    by_name[n].failure_details[f"diff:{case}"] = f"Diverged on `{case}`: produced {raw_a[:140]} but spec requires {raw_b[:140]}"
                notes.append(f"[diff:{case}] Spec requires {raw_b[:140]} (NOT {raw_a[:140]})")
            else:
                for n in names_a + names_b:
                    by_name[n].diff_counterexample_losses += 1
                    by_name[n].failure_details[f"diff:{case}"] = f"BOTH outputs ({raw_a[:100]} / {raw_b[:100]}) violated spec on `{case}`"
                notes.append(f"[diff:{case}] NEITHER {raw_a[:100]} NOR {raw_b[:100]} satisfies spec")
    return notes


async def _spec_compliance_audit(
    client: TensorFoldClient,
    problem: str,
    code: str,
) -> tuple[bool, str]:
    """Parallel B=2 Adversarial Spec-Clause + API-Mockability Audit (catches shared blind spots!).

    Auditor 1 checks every explicit `Raises:`, empty/degenerate inputs, recursion/nesting, exact return format.
    Auditor 2 checks starter-library & mockability faithfulness (`os.path.exists`, `glob.glob`, `os.makedirs`, etc.).
    Requires 2/2 PASS to allow Unanimous Behavioral Fast-Path!
    """
    p_edge = (
        f"PROBLEM SPECIFICATION:\n{problem.strip()}\n\n"
        f"CANDIDATE IMPLEMENTATION:\n```python\n{code[:6000]}\n```\n\n"
        "You are an adversarial spec auditor hunting for SHARED BLIND SPOTS that unit tests missed.\n"
        "Check EVERY explicit clause line-by-line:\n"
        "1. Every `Raise:` / exception condition (e.g., missing `src_dir` AND missing `dest_dir`, invalid inputs, empty strings like `ext=''`).\n"
        "2. Exact domain semantics (e.g., nested subdirectories if recursive search is implied by `glob`/`Path`, inclusive vs exclusive bounds, ALL pairs vs distinct pairs, exact ordering/types).\n"
        "3. Exact return type, path format (relative vs absolute), and side effects.\n"
        "If ANY explicit requirement is missing, weakened, or subtly wrong, reply `VERDICT: FAIL: <one-sentence concrete violation>`.\n"
        "Only if EVERY single clause is 100% satisfied, reply `VERDICT: PASS`."
    )
    p_api = (
        f"PROBLEM SPECIFICATION:\n{problem.strip()}\n\n"
        f"CANDIDATE IMPLEMENTATION:\n```python\n{code[:6000]}\n```\n\n"
        "You are a Python API & mockability auditor verifying faithful use of declared starter imports & Requirements.\n"
        "Check strictly:\n"
        "1. Does the implementation actually use the explicitly imported/required stdlib APIs (`glob.glob`, `os.path.exists`, `os.makedirs(..., exist_ok=True)`, `shutil.move`, `zipfile.ZipFile(path, 'r')`, `threading.Thread`, `subprocess.Popen`, `socket.connect`) instead of silently bypassing them with unrequested substitutes (like `os.path.isdir` when checking 'does not exist', or `os.listdir` when `glob` is imported)?\n"
        "2. Does it avoid inventing unrequested exceptions, path rewrites, or altered signatures?\n"
        "If the candidate violates starter-API/mockability faithfulness in a way that breaks standard `@patch` unit tests, reply `VERDICT: FAIL: <one-sentence concrete violation>`.\n"
        "Otherwise reply `VERDICT: PASS`."
    )
    results = await _call_batch(
        client,
        [
            CallSpec(
                messages=[
                    {"role": "system", "content": "You are a concise, strict spec-compliance auditor. End with VERDICT: PASS or VERDICT: FAIL: <reason>."},
                    {"role": "user", "content": p_edge},
                ],
                tag="spec_audit_edge",
                max_tokens=950,
                temperature=0.0,
                seed=59,
                enable_thinking=True,
                thinking_budget=380,
                loop_guard=True,
            ),
            CallSpec(
                messages=[
                    {"role": "system", "content": "You are a concise, strict Python API & mockability auditor. End with VERDICT: PASS or VERDICT: FAIL: <reason>."},
                    {"role": "user", "content": p_api},
                ],
                tag="spec_audit_api",
                max_tokens=950,
                temperature=0.0,
                seed=61,
                enable_thinking=True,
                thinking_budget=360,
                loop_guard=True,
            ),
        ],
    )
    violations: list[str] = []
    for res in results:
        if not res.ok:
            continue
        txt = res.content.strip()
        m_fail = re.search(r"VERDICT\s*[:=]\s*FAIL\s*[:\-]?\s*(.*)", txt, re.IGNORECASE)
        if m_fail:
            v = (m_fail.group(1).strip() or txt[-220:])[:220]
            if v:
                violations.append(v)
    if violations:
        return False, " | ".join(violations)[:340]
    return True, ""


def _normalize_modular_tests(test_code: str) -> str:
    """Ensure test_code exposes `def test_*():` functions even if model wrote top-level asserts."""
    if not test_code.strip():
        return ""
    if _extract_test_functions(test_code):
        return test_code
    # Preserve top-level `def diff_probe():` when no top-level asserts exist (e.g. stdin_mode with pinned samples)
    if _extract_diff_probe_source(test_code):
        try:
            tree = ast.parse(test_code)
            has_top_exec = any(
                not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))
                for node in tree.body
            )
            if not has_top_exec:
                return test_code
        except SyntaxError:
            pass
    indented = "\n".join("    " + ln if ln.strip() else "" for ln in test_code.splitlines())
    return f"def test_oracle_suite():\n{indented}\n"


def _extract_test_functions(test_code: str) -> dict[str, str]:
    """Split a test file into {test_name: source_snippet} for surgical inspection/arbitration."""
    out: dict[str, str] = {}
    if not test_code.strip():
        return out
    try:
        tree = ast.parse(test_code)
        lines = test_code.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                start = node.lineno - 1
                end = getattr(node, "end_lineno", node.lineno)
                out[node.name] = "\n".join(lines[start:end])
    except SyntaxError:
        pass
    return out


def _extract_module_helpers(test_code: str, max_chars: int = 2200) -> str:
    """Extract all top-level non-`test_*` definitions (imports, constants, `_brute_ref`, helpers).

    Crucial for Helper-Aware Arbitration & Repair: arbiters MUST see helper functions
    like `_brute_ref` or `_ref_verify` to detect buggy test references!
    """
    if not test_code.strip():
        return ""
    try:
        tree = ast.parse(test_code)
        lines = test_code.splitlines()
        parts: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                continue
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            snippet = "\n".join(lines[start:end]).strip()
            if snippet:
                parts.append(snippet)
        joined = "\n\n".join(parts)
        return joined[:max_chars]
    except SyntaxError:
        return ""


def _build_test_context(test_code: str, test_name: str, fn_map: Optional[dict[str, str]] = None) -> str:
    """Return full executable context for `test_name`: module helpers + test function body."""
    fmap = fn_map if fn_map is not None else _extract_test_functions(test_code)
    fn_src = fmap.get(test_name, "")
    helpers = _extract_module_helpers(test_code)
    if helpers and fn_src:
        return f"# Module helpers used by test:\n{helpers}\n\n{fn_src}"
    return fn_src or helpers


def _parse_arbiter_verdict(text: str) -> str:
    """Strictly parse VERDICT: VALID | VERDICT: INVALID; return UNKNOWN if ambiguous."""
    upper = (text or "").upper()
    matches = re.findall(r"VERDICT\s*[:=]\s*(VALID|INVALID)\b", upper)
    if matches:
        return matches[-1]
    lines = [ln.strip("`* .:") for ln in upper.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        if last == "INVALID":
            return "INVALID"
        if last == "VALID":
            return "VALID"
    return "UNKNOWN"


async def _arbitrate_tests_strict(
    client: TensorFoldClient,
    problem: str,
    items: list[tuple[str, str, str]],
    *,
    skeptical_note: str = "",
) -> dict[str, str]:
    """Helper-Aware Strict B=2 Consensus Arbiter (parallel batch).

    Runs 2 independent clean-context arbiters per suspicious/killing test WITH full helper
    definitions (`_brute_ref`, `_ref_verify`, etc.).
    Returns {test_name: 'VALID' | 'INVALID' | 'DISPUTED'}:
      - 'VALID' ONLY when BOTH arbiters independently verify 2/2 VALID!
      - 'INVALID' when at least one arbiter positively proves a bug/typo/spec mismatch.
      - 'DISPUTED' otherwise (fail-closed for generated tests!).
    """
    if not items:
        return {}
    specs: list[CallSpec] = []
    meta: list[tuple[str, int]] = []
    note_block = f"\nNOTE: {skeptical_note}\n" if skeptical_note else ""

    for test_name, full_test_ctx, failure_sample in items:
        prompt = (
            f"PROBLEM SPECIFICATION:\n{problem.strip()}\n\n"
            f"PROPOSED TEST & HELPERS (`{test_name}`):\n```python\n{full_test_ctx[:3200]}\n```\n\n"
            f"FAILURE OBSERVED ON INDEPENDENT CANDIDATES:\n{failure_sample[:700]}\n"
            f"{note_block}\n"
            "Inspect BOTH the test assertions AND every helper function (`_ref_*`, `_brute_*`, fixtures) line by line.\n"
            "Check for ANY typo, wrong hand-computed expected value, wrong proof/traversal order, or spec mismatch "
            "(such as assuming power-of-two sizes, mutating shared state, or inventing requirements not in the spec).\n"
            "If ANY assertion or helper logic is wrong or ambiguous relative to the spec, reply `VERDICT: INVALID`.\n"
            "Only if EVERY assertion and helper is 100% mathematically & logically faithful to the spec, reply `VERDICT: VALID`."
        )
        for idx, (temp, seed) in enumerate(((0.0, 31), (0.15, 73))):
            specs.append(
                CallSpec(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a strict formal spec arbiter auditing generated tests and their helpers. "
                                "Be concise (<=6 sentences) and end with `VERDICT: VALID` or `VERDICT: INVALID`."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    tag=f"arbiter{idx+1}_{test_name}",
                    max_tokens=1100,
                    temperature=temp,
                    seed=seed,
                    enable_thinking=True,
                    thinking_budget=420,
                    loop_guard=True,
                )
            )
            meta.append((test_name, idx))

    results = await _call_batch(client, specs)
    votes: dict[str, list[str]] = {tname: [] for tname, _, _ in items}
    need_fallback: list[tuple[str, int, str]] = []
    prompts_by_name = {tname: (ctx, err) for tname, ctx, err in items}
    for (tname, idx), res in zip(meta, results):
        v = _parse_arbiter_verdict(res.content) if res.ok else "UNKNOWN"
        if v in ("VALID", "INVALID"):
            votes[tname].append(v)
        elif res.ok and res.content.strip():
            need_fallback.append((tname, idx, res.content[:500]))
        else:
            votes[tname].append("UNKNOWN")

    if need_fallback and hasattr(client, "decide_choice"):
        fb_tasks = [
            client.decide_choice(
                prompt=(
                    f"Spec audit for `{tname}`:\n{prompts_by_name[tname][0][:1200]}\n\n"
                    f"Prior analysis:\n{analysis}\n\nFinal verdict (VALID or INVALID):"
                ),
                choices=["VALID", "INVALID"],
                tag=f"arbiter_fb{idx+1}_{tname}",
            )
            for tname, idx, analysis in need_fallback
        ]
        fb_results = await asyncio.gather(*fb_tasks)
        for (tname, _, _), (choice, fb_res) in zip(need_fallback, fb_results):
            votes[tname].append(choice if (fb_res.ok and choice in ("VALID", "INVALID")) else "UNKNOWN")
    else:
        for tname, _, _ in need_fallback:
            votes[tname].append("UNKNOWN")

    verdicts: dict[str, str] = {}
    for tname, vlist in votes.items():
        if len(vlist) == 2 and vlist[0] == "VALID" and vlist[1] == "VALID":
            verdicts[tname] = "VALID"
        elif "INVALID" in vlist:
            verdicts[tname] = "INVALID"
        else:
            verdicts[tname] = "DISPUTED"
    return verdicts


def _apply_matrix_scores(
    candidates: list[CodeCandidate],
    matrix: dict[str, list[dict[str, Any]]],
    dropped_tests: set[str],
    is_redteam: bool = False,
) -> None:
    for c in candidates:
        if c.syntax_error:
            continue
        if c.name not in matrix:
            continue
        rows = matrix[c.name]
        active = [r for r in rows if r["name"] not in dropped_tests]
        passed = sum(1 for r in active if r["ok"])
        failed = [r["name"] for r in active if not r["ok"]]
        if is_redteam:
            c.redteam_passed = passed
            c.redteam_total = len(active) + (1 if c.redteam_fatal else 0)
            c.redteam_failures = failed + (["__rt_fatal__"] if c.redteam_fatal else [])
        else:
            c.tests_passed = passed
            c.tests_total = len(active) + (1 if c.fatal_error else 0)
            c.failed_tests = failed + (["__fatal__"] if c.fatal_error else [])
        for r in active:
            if not r["ok"]:
                c.failure_details[r["name"]] = r["err"]


def _parse_candidates(
    roles: list[tuple[str, str, float, int, int]],
    responses: list[Any],
    wave: int,
    starter_imports: Optional[list[str]] = None,
    starter_symbols: Optional[set[str]] = None,
) -> list[CodeCandidate]:
    """Extract and compile-check Python code from a parallel batch of model responses."""
    out: list[CodeCandidate] = []
    syms = starter_symbols or (_extract_starter_symbols(starter_imports) if starter_imports else set())
    for (name, _, _, _, _), res in zip(roles, responses):
        if not res.ok:
            code, syn_err, is_trunc = "", f"LLM_ERROR: {res.raw_error}", False
        else:
            code = extract_python_code(res.content)
            if starter_imports and code:
                code = _ensure_starter_imports(code, starter_imports)
            syn_err = check_syntax(code)
            is_trunc = res.finish_reason == "length"
            if is_trunc and syn_err:
                syn_err = f"TRUNCATED (hit max_tokens): {syn_err}"
        api_cov = _starter_api_coverage(code, syms) if (syn_err is None and syms) else 0.0
        out.append(
            CodeCandidate(
                name=name,
                wave=wave,
                code=code,
                raw_content=res.content,
                syntax_error=syn_err,
                truncated=is_trunc,
                starter_api_score=api_cov,
                latency_s=res.latency_s,
            )
        )
    return out


async def _evaluate_wave(
    candidates: list[CodeCandidate],
    oracle_code: str,
    oracle_total: int,
    rt_code: str,
    rt_total: int,
    sandbox_timeout_s: float,
    stdin_mode: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Unified mechanical sandbox evaluator for any wave (eliminates W1/W2/W3 duplication)."""
    valid = [c for c in candidates if c.syntax_error is None]
    o_matrix: dict[str, list[dict[str, Any]]] = {}
    rt_matrix: dict[str, list[dict[str, Any]]] = {}

    if valid and oracle_code.strip():
        o_execs = await asyncio.gather(
            *(asyncio.to_thread(_run_modular_suite_with_diff, c.code, oracle_code, sandbox_timeout_s, stdin_mode) for c in valid)
        )
        for c, (rows, diff_out, ms, fatal) in zip(valid, o_execs):
            c.runtime_ms = ms
            if diff_out:
                c.diff_outputs = diff_out
            if fatal:
                c.fatal_error = fatal
                c.failure_details["__fatal__"] = fatal
                if rows:
                    o_matrix[c.name] = rows
                else:
                    c.failed_tests = ["__fatal__"]
                    c.tests_total = max(1, oracle_total)
                    c.tests_passed = 0
            else:
                o_matrix[c.name] = rows

    if valid and rt_code.strip() and rt_total > 0:
        rt_execs = await asyncio.gather(
            *(asyncio.to_thread(_run_modular_suite, c.code, rt_code, sandbox_timeout_s, stdin_mode) for c in valid)
        )
        for c, (rows, ms, fatal) in zip(valid, rt_execs):
            c.runtime_ms += ms
            if fatal:
                c.redteam_fatal = fatal
                c.failure_details["__rt_fatal__"] = fatal
                if rows:
                    rt_matrix[c.name] = rows
                else:
                    c.redteam_failures = ["__rt_fatal__"]
                    c.redteam_total = rt_total
            else:
                rt_matrix[c.name] = rows

    return o_matrix, rt_matrix


def _runtime_tier(runtime_ms: float) -> int:
    """Coarse runtime tier (higher is faster) guarding against TLE candidates winning via shorter code.

    Tier 2: fast (<500ms)
    Tier 1: moderate (500ms..1500ms)
    Tier 0: slow / TLE-risk (>=1500ms)
    """
    if runtime_ms < 500.0:
        return 2
    if runtime_ms < 1500.0:
        return 1
    return 0


def _is_significantly_faster(a: CodeCandidate, b: CodeCandidate) -> bool:
    """True when candidate `a` is both >3x faster AND >200ms faster than `b`."""
    return (
        a.runtime_ms > 0.0
        and b.runtime_ms > 0.0
        and (b.runtime_ms - a.runtime_ms) > 200.0
        and b.runtime_ms > a.runtime_ms * 3.0
    )


def _rank_key(c: CodeCandidate) -> tuple[int, int, int, float, int, int, int, int, float, int, int, int, float]:
    rate = (c.total_passed / c.total_checks) if c.total_checks > 0 else 0.0
    n_fail = len(c.failed_tests) + len(c.redteam_failures)
    no_fatal = 1 if (c.fatal_error is None and c.redteam_fatal is None) else 0
    ce_net = c.diff_counterexample_wins - c.diff_counterexample_losses
    clean_perfect = 1 if (c.perfect and c.diff_counterexample_losses == 0) else 0
    fast_tier = _runtime_tier(c.runtime_ms) if c.perfect else 0
    return (
        1 if c.syntax_error is None else 0,
        no_fatal,
        clean_perfect,
        round(rate, 4),
        ce_net,
        -n_fail,
        c.total_passed,
        c.diff_majority_hits,
        round(c.starter_api_score, 3),
        fast_tier,
        1 if c.is_clean else 0,
        -len(c.code),
        -c.runtime_ms,
    )


_V8_BRUTE_ORACLE_HARNESS = r'''from __future__ import annotations
import json, signal, traceback

SAMPLES = __SAMPLES_JSON__

class _CaseTimeout(Exception):
    pass

def _alarm_handler(_signum, _frame):
    raise _CaseTimeout("timeout")

def _norm(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in str(s).strip().splitlines())

def _call_with_timeout(fn, arg, secs: float):
    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    if has_alarm:
        prev = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, secs)
    try:
        return fn(arg)
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev)

try:
    import fuzzer
except BaseException as _e:
    print("__FF_V8_FUZZ_JSON__:" + json.dumps({"sound": False, "error": f"import: {_e}", "oracle_pairs": []}))
    raise SystemExit(0)

if not hasattr(fuzzer, "solve_brute") or not hasattr(fuzzer, "gen_tests"):
    print("__FF_V8_FUZZ_JSON__:" + json.dumps({"sound": False, "error": "missing solve_brute or gen_tests", "oracle_pairs": []}))
    raise SystemExit(0)

samples_passed = 0
samples_failed = 0
fail_reason = ""
for _idx, (_inp, _exp) in enumerate(SAMPLES, 1):
    if len(_inp) > 600:
        continue
    try:
        _got = _norm(_call_with_timeout(fuzzer.solve_brute, _inp, 2.0))
        _exp_n = _norm(_exp)
        if _got == _exp_n:
            samples_passed += 1
        else:
            samples_failed += 1
            fail_reason = f"sample_{_idx} mismatch: got={_got[:100]!r} exp={_exp_n[:100]!r}"
            break
    except _CaseTimeout:
        continue
    except BaseException as _e:
        samples_failed += 1
        fail_reason = f"sample_{_idx} exc: {type(_e).__name__}: {str(_e)[:120]}"
        break

if samples_failed > 0 or samples_passed == 0:
    print("__FF_V8_FUZZ_JSON__:" + json.dumps({
        "sound": False,
        "samples_passed": samples_passed,
        "samples_failed": samples_failed,
        "error": fail_reason or "0 official samples validated",
        "oracle_pairs": [],
    }))
    raise SystemExit(0)

try:
    _raw_tests = _call_with_timeout(fuzzer.gen_tests, None, 2.0) if fuzzer.gen_tests.__code__.co_argcount else None
except BaseException:
    _raw_tests = None
if _raw_tests is None:
    try:
        has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
        if has_alarm:
            prev = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, 2.0)
        try:
            _raw_tests = fuzzer.gen_tests()
        finally:
            if has_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, prev)
    except BaseException as _e:
        print("__FF_V8_FUZZ_JSON__:" + json.dumps({"sound": False, "error": f"gen_tests: {_e}", "oracle_pairs": []}))
        raise SystemExit(0)

oracle_pairs = []
seen_inps = set()
for _t in list(_raw_tests or [])[:50]:
    if not isinstance(_t, str):
        continue
    _ts = _t.strip()
    if not _ts or len(_ts) > 2000 or _ts in seen_inps:
        continue
    seen_inps.add(_ts)
    try:
        _out = _norm(_call_with_timeout(fuzzer.solve_brute, _ts + "\n", 0.5))
    except BaseException:
        continue
    if _out != "":
        oracle_pairs.append([_ts + "\n", _out])
    if len(oracle_pairs) >= 35:
        break

print("__FF_V8_FUZZ_JSON__:" + json.dumps({
    "sound": len(oracle_pairs) >= 5,
    "samples_passed": samples_passed,
    "samples_failed": 0,
    "oracle_pairs": oracle_pairs,
}))
'''

_V8_CAND_EVAL_HARNESS = r'''from __future__ import annotations
import json, subprocess, sys

PAIRS = __PAIRS_JSON__

def _norm(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in str(s).strip().splitlines())

passed = 0
shortest_ce = None
for _inp, _exp in PAIRS:
    try:
        _p = subprocess.run(
            [sys.executable, "solution.py"],
            input=_inp,
            text=True,
            capture_output=True,
            timeout=1.5,
        )
        if _p.returncode != 0:
            _got = f"RUNTIME_ERROR (rc={_p.returncode}): {(_p.stderr or _p.stdout).strip()[:160]}"
            _ok = False
        else:
            _got = _norm(_p.stdout)
            _ok = (_got == _exp)
    except subprocess.TimeoutExpired:
        _got = "TIMEOUT (>1.5s on small brute-force case)"
        _ok = False
    if _ok:
        passed += 1
    else:
        if shortest_ce is None or len(_inp) < len(shortest_ce["inp"]):
            shortest_ce = {"inp": _inp[:1200], "exp": _exp[:400], "got": _got[:400]}

print("__FF_V8_EVAL_JSON__:" + json.dumps({
    "passed": passed,
    "total": len(PAIRS),
    "ce": shortest_ce,
}))
'''

_V8_BRUTE_FUZZER_CARD = (
    "Write a compact, self-contained Python 3 brute-force differential fuzzer (<= 95 lines) to catch subtle "
    "edge-case or algorithmic bugs in competitive solutions.\n"
    "REQUIRED EXPORTS (exact names):\n"
    "1. `def solve_brute(inp: str) -> str:`\n"
    "   - Takes a full raw stdin string `inp` and returns the exact stdout answer string.\n"
    "   - Use the simplest, 100%-obviously-correct brute-force / direct simulation / BFS / exhaustive search "
    "(O(2^N), O(N!), O(N^3) is great for small N — clarity beats speed!).\n"
    "   - MUST match EVERY verbatim Sample Input/Output in the problem statement (do NOT hardcode samples!).\n"
    "2. `def gen_tests() -> list[str]:`\n"
    "   - Uses `rng = random.Random(42)` to return 35 to 45 valid small & nasty boundary stdin strings strictly "
    "obeying EVERY problem constraint (include N=1, N=2, minimal/zero/all-equal/reversed/disconnected/single-vertex "
    "corner cases plus random small N=3..7 cases where `solve_brute` finishes in <0.1s).\n"
    "   - Output ONLY one complete fenced ```python``` block. No top-level execution."
)


def _run_v8_brute_oracle_sandbox(
    fuzzer_code: str,
    pinned_samples: list[tuple[str, str]],
    timeout_s: float = 12.0,
) -> tuple[bool, list[tuple[str, str]], str]:
    """Validate `solve_brute` against verbatim official samples and generate verified `(inp, exp)` pairs."""
    if not fuzzer_code or check_syntax(fuzzer_code) is not None:
        return False, [], "syntax error in fuzzer"
    harness = _V8_BRUTE_ORACLE_HARNESS.replace("__SAMPLES_JSON__", json.dumps(pinned_samples))
    res = run_python(harness, timeout_s=timeout_s, extra_files={"fuzzer.py": fuzzer_code})
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("__FF_V8_FUZZ_JSON__:"):
            try:
                obj = json.loads(ln[len("__FF_V8_FUZZ_JSON__:") :])
                pairs = [(str(a), str(b)) for a, b in obj.get("oracle_pairs", [])]
                return bool(obj.get("sound")), pairs, str(obj.get("error", ""))
            except Exception:
                pass
    return False, [], res.short_error(200) if not res.ok else "no fuzzer json"


def _eval_candidate_on_v8_pairs(
    solution_code: str,
    oracle_pairs: list[tuple[str, str]],
    timeout_s: float = 18.0,
) -> tuple[int, int, Optional[dict[str, str]]]:
    """Run a candidate script against all sound brute-force `(inp, exp)` pairs inside the OS sandbox."""
    if not solution_code or not oracle_pairs:
        return 0, len(oracle_pairs), None
    harness = _V8_CAND_EVAL_HARNESS.replace("__PAIRS_JSON__", json.dumps(oracle_pairs))
    res = run_python(harness, timeout_s=timeout_s, extra_files={"solution.py": solution_code})
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("__FF_V8_EVAL_JSON__:"):
            try:
                obj = json.loads(ln[len("__FF_V8_EVAL_JSON__:") :])
                return int(obj.get("passed", 0)), int(obj.get("total", len(oracle_pairs))), obj.get("ce")
            except Exception:
                pass
    return 0, len(oracle_pairs), {"inp": oracle_pairs[0][0][:400], "exp": oracle_pairs[0][1][:200], "got": res.short_error(200) or "harness_fail"}


# ======================================================================
# CodeForge v9 — Polyglot Compiler + Warning-Clean ("Tests + Clean") Gate
# ======================================================================

_SUPPORTED_CODE_LANGS = frozenset({"python", "c", "cpp", "fortran", "rust", "go"})
_LANG_ALIASES = {
    "py": "python",
    "python3": "python",
    "python": "python",
    "c": "c",
    "c99": "c",
    "c11": "c",
    "c17": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "fortran": "fortran",
    "f90": "fortran",
    "f95": "fortran",
    "f03": "fortran",
    "f08": "fortran",
    "rust": "rust",
    "rs": "rust",
    "go": "go",
    "golang": "go",
}
_LANG_FENCE_TAGS: dict[str, tuple[str, ...]] = {
    "c": ("c", "c99", "c11"),
    "cpp": ("cpp", "c++", "cxx", "cc"),
    "fortran": ("fortran", "f90", "f95", "f03", "f08", "f"),
    "rust": ("rust", "rs"),
    "go": ("go", "golang"),
}

_LANG_REQUEST_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fortran", re.compile(
        r"(?:\b(?:write|implement|solve|create|build|provide|fix|optimize|refactor|port)\b[^.\n]{0,55}\b(?:fortran(?:\s*\d+)?|f90|f95|f03|f08)\b|"
        r"```(?:fortran|f90|f95|f03|f08)\b|!\$omp\b|\bimplicit\s+none\b)",
        re.IGNORECASE,
    )),
    ("cpp", re.compile(
        r"(?:\b(?:write|implement|solve|create|build|provide|fix|optimize|refactor|port)\b[^.\n]{0,55}\b(?:c\+\+(?:\d+)?|cpp(?:\d+)?)\b|"
        r"```(?:cpp|c\+\+|cxx)\b|#include\s*<iostream>|std::vector\b)",
        re.IGNORECASE,
    )),
    ("rust", re.compile(
        r"(?:\b(?:write|implement|solve|create|build|provide|fix|optimize|refactor|port)\b[^.\n]{0,55}\brust\b|"
        r"```(?:rust|rs)\b|\bfn\s+main\s*\(\s*\))",
        re.IGNORECASE,
    )),
    ("go", re.compile(
        r"(?:\b(?:write|implement|solve|create|build|provide|fix|optimize|refactor|port)\b[^.\n]{0,55}\b(?:golang|go\s+program|go\s+code|in\s+go)\b|"
        r"```(?:go|golang)\b|\bpackage\s+main\b)",
        re.IGNORECASE,
    )),
    ("c", re.compile(
        r"(?:\b(?:write|implement|solve|create|build|provide|fix|optimize|refactor|port)\b[^.\n]{0,45}\b(?:in\s+c(?:99|11|17)?\b|c(?:99|11|17)?\s+(?:program|code|kernel|solution|function))\b|"
        r"```c\b|#include\s*<stdio\.h>)",
        re.IGNORECASE,
    )),
]


def detect_target_language(problem: str, explicit: str = "auto") -> str:
    """Detect the requested target language (`python`, `c`, `cpp`, `fortran`, `rust`, `go`).

    Defaults conservatively to `"python"` unless the user explicitly specifies a
    language or the prompt unambiguously requests a compiled language.
    """
    exp = (explicit or "auto").strip().lower()
    if exp and exp != "auto":
        return _LANG_ALIASES.get(exp, "python")
    text = problem or ""
    if re.search(r"```(?:python|py)\b|\bpython\s*3?\b", text, re.IGNORECASE):
        # If Python is explicitly requested alongside e.g. complexity remarks, stay Python
        # unless a compiled fence is literally provided as starter code.
        if not re.search(r"```(?:fortran|f90|f95|cpp|c\+\+|rust|go|c)\b", text, re.IGNORECASE):
            return "python"
    for lang, pat in _LANG_REQUEST_PATTERNS:
        if pat.search(text):
            return lang
    return "python"


def extract_fenced_code(raw: str, lang: str) -> str:
    """Extract the cleanest fenced code block for a compiled target language."""
    if not raw:
        return ""
    tags = _LANG_FENCE_TAGS.get(lang, (lang,))
    blocks: list[tuple[str, str]] = []
    for m in re.finditer(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", raw, re.DOTALL):
        tag = m.group(1).strip().lower()
        body = m.group(2).strip()
        if body:
            blocks.append((tag, body))
    preferred = [b for t, b in blocks if t in tags]
    if preferred:
        return max(preferred, key=len)
    untagged = [b for t, b in blocks if not t]
    if untagged:
        return max(untagged, key=len)
    if blocks:
        return max((b for _, b in blocks), key=len)
    stripped = raw.strip()
    markers = {
        "c": r"\bmain\s*\(",
        "cpp": r"\bmain\s*\(",
        "fortran": r"\bprogram\b",
        "rust": r"\bfn\s+main\s*\(",
        "go": r"\bpackage\s+main\b",
    }
    pat = markers.get(lang)
    if pat and re.search(pat, stripped, re.IGNORECASE):
        return stripped
    return ""


def check_python_hygiene(code: str) -> list[str]:
    """Zero-dependency static hygiene check catching high-signal Python warnings & slop.

    Intentionally strict and low-noise (zero false positives on clean competitive
    or production Python): catches `SyntaxWarning`, bare `except:`, mutable default
    arguments, wildcard imports, duplicate dict literal keys, and always-true tuple
    assertions (`assert (a, b)`).
    """
    if not code or not code.strip():
        return []
    issues: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
    for w in caught:
        if issubclass(w.category, SyntaxWarning):
            issues.append(f"line {w.lineno}: SyntaxWarning: {w.message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"line {node.lineno}: bare 'except:' catches BaseException; specify an exception type")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for d in all_defaults:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    issues.append(f"line {d.lineno}: mutable default argument in '{node.name}()'")
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                issues.append(f"line {node.lineno}: wildcard import 'from {node.module or ''} import *'")
        elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Tuple) and len(node.test.elts) >= 1:
            issues.append(f"line {node.lineno}: 'assert (...)' with a non-empty tuple is always True")
        elif isinstance(node, ast.Dict):
            seen_consts: set[Any] = set()
            for k in node.keys:
                if isinstance(k, ast.Constant):
                    key_id = (type(k.value), k.value)
                    if key_id in seen_consts:
                        issues.append(f"line {k.lineno}: duplicate dict literal key {k.value!r}")
                    seen_consts.add(key_id)
    return issues[:12]


_V9_NATIVE_DRIVER = r'''from __future__ import annotations
import json, os, re, shutil, subprocess, sys, time

CFG = __CFG_JSON__
LANG = CFG["lang"]
SAMPLES = CFG["samples"]
SRC_NAME = CFG["src_name"]
PER_CASE_TIMEOUT = float(CFG.get("case_timeout_s", 3.0))

def _norm(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in str(s).strip().splitlines())

def _extract_warnings(stderr_text: str) -> list[str]:
    out = []
    for ln in stderr_text.splitlines():
        low = ln.lower()
        if ("warning:" in low or "warning #" in low or "[-w" in low) and "error:" not in low:
            s = ln.strip()
            if s and s not in out:
                out.append(s[:220])
    return out[:12]

def _compile() -> tuple[bool, str, list[str], list[str], dict[str, str]]:
    src_text = open(SRC_NAME, "r", encoding="utf-8").read()
    uses_omp = bool(re.search(r"#\s*pragma\s+omp\b|#\s*include\s*[<\"]omp\.h[>\"]|!\$omp\b|\buse\s+omp_lib\b", src_text, re.I))
    extra_env = dict(os.environ)
    if uses_omp:
        extra_env["OMP_NUM_THREADS"] = "2"

    if LANG in ("c", "cpp"):
        cands = ("clang++", "g++") if LANG == "cpp" else ("clang", "gcc")
        cc = next((shutil.which(c) for c in cands if shutil.which(c)), None)
        if not cc:
            return False, f"No {LANG.upper()} compiler found ({', '.join(cands)})", [], [], extra_env
        base_flags = [cc, "-O2", "-Wall", "-Wextra", "-Wpedantic"]
        if LANG == "cpp":
            base_flags.insert(1, "-std=c++20")
        if uses_omp:
            base_flags.append("-fopenmp")
        # Try with ASan+UBSan when non-OpenMP; fall back cleanly if runtime lib unavailable.
        attempts = []
        if not uses_omp:
            attempts.append(base_flags + ["-fsanitize=address,undefined", SRC_NAME, "-o", "sol"])
        attempts.append(base_flags + [SRC_NAME, "-o", "sol"])
        last_err = ""
        for idx, argv in enumerate(attempts):
            p = subprocess.run(argv, capture_output=True, text=True, env=extra_env)
            if p.returncode == 0:
                return True, "", _extract_warnings(p.stderr), ["./sol"], extra_env
            last_err = (p.stderr or p.stdout).strip()
            if idx == 0 and len(attempts) > 1 and ("sanitize" in last_err.lower() or "asan" in last_err.lower() or "ubsan" in last_err.lower() or "ld:" in last_err.lower()):
                continue
            break
        return False, last_err[:1500], _extract_warnings(last_err), [], extra_env

    if LANG == "fortran":
        cc = next((shutil.which(c) for c in ("gfortran", "ifx") if shutil.which(c)), None)
        if not cc:
            return False, "No Fortran compiler found (gfortran, ifx)", [], [], extra_env
        if os.path.basename(cc) == "ifx":
            argv = [cc, "-O2", "-warn", "all"] + (["-qopenmp"] if uses_omp else []) + [SRC_NAME, "-o", "sol"]
        else:
            argv = [cc, "-O2", "-Wall", "-Wextra"] + (["-fopenmp"] if uses_omp else []) + [SRC_NAME, "-o", "sol"]
        p = subprocess.run(argv, capture_output=True, text=True, env=extra_env)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip()
            return False, err[:1500], _extract_warnings(err), [], extra_env
        return True, "", _extract_warnings(p.stderr), ["./sol"], extra_env

    if LANG == "rust":
        rc = shutil.which("rustc")
        if not rc:
            return False, "No Rust compiler found (rustc)", [], [], extra_env
        p = subprocess.run([rc, "-O", SRC_NAME, "-o", "sol"], capture_output=True, text=True, env=extra_env)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip()
            return False, err[:1500], _extract_warnings(err), [], extra_env
        return True, "", _extract_warnings(p.stderr), ["./sol"], extra_env

    if LANG == "go":
        go_bin = shutil.which("go")
        if not go_bin:
            return False, "No Go compiler found (go)", [], [], extra_env
        extra_env["GOMAXPROCS"] = "1"
        extra_env["GOCACHE"] = os.path.abspath(".gocache")
        os.makedirs(extra_env["GOCACHE"], exist_ok=True)
        p = subprocess.run([go_bin, "build", "-o", "sol", SRC_NAME], capture_output=True, text=True, env=extra_env)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip()
            return False, err[:1500], [], [], extra_env
        vet = subprocess.run([go_bin, "vet", SRC_NAME], capture_output=True, text=True, env=extra_env)
        warns = [ln.strip()[:220] for ln in (vet.stderr + "\n" + vet.stdout).splitlines() if ln.strip() and not ln.startswith("#")][:10] if vet.returncode != 0 else []
        return True, "", warns, ["./sol"], extra_env

    return False, f"Unsupported native language: {LANG}", [], [], extra_env

ok, comp_err, warns, run_argv, run_env = _compile()
if not ok:
    print("__FF_V9_NATIVE_JSON__:" + json.dumps({
        "compiled": False,
        "compile_error": comp_err,
        "warnings": warns,
        "passed": 0,
        "total": max(1, len(SAMPLES)),
        "failed": ["compile"],
        "details": {"compile": comp_err},
        "runtime_ms": 0.0,
    }))
    raise SystemExit(0)

passed = 0
failed = []
details = {}
total_ms = 0.0
cases = SAMPLES if SAMPLES else [["", None]]
for idx, pair in enumerate(cases, 1):
    inp, exp = pair[0], pair[1]
    t_s = time.perf_counter()
    try:
        r = subprocess.run(run_argv, input=inp, text=True, capture_output=True, timeout=PER_CASE_TIMEOUT, env=run_env)
        total_ms += (time.perf_counter() - t_s) * 1000.0
        if r.returncode != 0:
            name = f"sample_{idx}" if exp is not None else "self_run"
            failed.append(name)
            details[name] = f"RUNTIME_ERROR (rc={r.returncode}): {(r.stderr or r.stdout).strip()[:400]}"
        elif exp is not None:
            got_n = _norm(r.stdout)
            exp_n = _norm(exp)
            if got_n == exp_n:
                passed += 1
            else:
                name = f"sample_{idx}"
                failed.append(name)
                details[name] = f"got={got_n[:160]!r} expected={exp_n[:160]!r}"
        else:
            passed += 1
    except subprocess.TimeoutExpired:
        total_ms += PER_CASE_TIMEOUT * 1000.0
        name = f"sample_{idx}" if exp is not None else "self_run"
        failed.append(name)
        details[name] = f"TIMEOUT (>{PER_CASE_TIMEOUT}s)"

print("__FF_V9_NATIVE_JSON__:" + json.dumps({
    "compiled": True,
    "compile_error": "",
    "warnings": warns,
    "passed": passed,
    "total": len(cases),
    "failed": failed,
    "details": details,
    "runtime_ms": round(total_ms, 2),
}))
'''


def _eval_compiled_candidate_sync(
    cand: CodeCandidate,
    lang: str,
    samples: list[tuple[str, str]],
    timeout_s: float = 25.0,
) -> None:
    """Compile and execute a C/C++/Fortran/Rust/Go candidate inside the OS sandbox."""
    cand.language = lang
    if not cand.code.strip():
        cand.syntax_error = f"Empty {lang} code block"
        cand.is_clean = False
        return
    ext = {"c": ".c", "cpp": ".cpp", "fortran": ".f90", "rust": ".rs", "go": ".go"}[lang]
    src_name = f"solution{ext}"
    cfg = {
        "lang": lang,
        "src_name": src_name,
        "samples": [[a, b] for a, b in samples],
        "case_timeout_s": min(max(timeout_s / max(1, len(samples) + 1), 2.5), 8.0),
    }
    driver = _V9_NATIVE_DRIVER.replace("__CFG_JSON__", json.dumps(cfg))
    eff_to = max(timeout_s, 35.0 if lang in ("rust", "go") else 25.0)
    res = run_python(driver, timeout_s=eff_to, extra_files={src_name: cand.code})
    parsed: Optional[dict[str, Any]] = None
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("__FF_V9_NATIVE_JSON__:"):
            try:
                parsed = json.loads(ln[len("__FF_V9_NATIVE_JSON__:") :])
                break
            except Exception:
                pass
    if parsed is None:
        cand.fatal_error = res.short_error(350) or "Sandbox execution failed"
        cand.tests_passed = 0
        cand.tests_total = max(1, len(samples))
        cand.failed_tests = ["sandbox_fatal"]
        cand.failure_details = {"sandbox_fatal": cand.fatal_error}
        cand.is_clean = False
        return
    cand.clean_warnings = [str(w) for w in parsed.get("warnings", [])]
    cand.is_clean = len(cand.clean_warnings) == 0
    cand.runtime_ms = float(parsed.get("runtime_ms", 0.0))
    cand.tests_passed = int(parsed.get("passed", 0))
    cand.tests_total = int(parsed.get("total", max(1, len(samples))))
    cand.failed_tests = [str(x) for x in parsed.get("failed", [])]
    cand.failure_details = {str(k): str(v) for k, v in (parsed.get("details") or {}).items()}
    if not parsed.get("compiled"):
        cand.syntax_error = str(parsed.get("compile_error") or "CompileError")[:1200]
        cand.is_clean = False
    else:
        cand.syntax_error = None


async def _solve_compiled_code(
    client: TensorFoldClient,
    skills: SkillPack,
    memory: EpisodicMemory,
    problem: str,
    lang: str,
    *,
    num_wave1_streams: int = 4,
    sandbox_timeout_s: float = 25.0,
    deep: bool = False,
    max_code_repairs: int = 2,
    enable_clean_gate: bool = True,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> CodeForgeTrace:
    """Polyglot Compiler-Feedback + Warning-Clean ("Tests + Clean") TIR solver for C/C++/Fortran/Rust/Go."""
    t0 = time.perf_counter()
    trace = CodeForgeTrace(target_language=lang)
    prob_clean = problem.strip()
    pinned_samples = _extract_prompt_io_samples(prob_clean)
    trace.sample_first_mode = bool(pinned_samples)
    trace.oracle_test_names = (
        [f"sample_{i}" for i in range(1, len(pinned_samples) + 1)] if pinned_samples else ["self_run"]
    )

    lessons_block = memory.format_prompt_block(problem, domain="code", limit=3)
    if lessons_block:
        trace.lessons_used = lessons_block.count("\n- [")

    lang_label = {"c": "C", "cpp": "C++20", "fortran": "Fortran 90+", "rust": "Rust", "go": "Go"}[lang]
    fence_tag = {"c": "c", "cpp": "cpp", "fortran": "fortran", "rust": "rust", "go": "go"}[lang]
    shared_sys = (
        f"You are a principal {lang_label} systems and HPC engineer running inside a strict compiler-verified "
        f"sandbox (`-Wall -Wextra` + sanitizers). Write clean, warning-free, memory-safe {lang_label} code."
    )
    if lessons_block:
        shared_sys += "\n\n" + lessons_block

    io_note = (
        f"\n\nCONTRACT: Output ONE complete, self-contained fenced ```{fence_tag}``` program that compiles with "
        f"ZERO warnings and matches all sample I/O exactly."
        if pinned_samples
        else f"\n\nCONTRACT: Output ONE complete, self-contained fenced ```{fence_tag}``` program (with a `main` / `program` "
        f"entry point and internal self-tests/assertions) that compiles with ZERO warnings and exits with status 0."
    )
    think_code = 1200 if deep else 700
    all_roles = [
        ("radically_simple", skills.card("race_minimal"), 0.15, 101, max(500, think_code - 100)),
        ("first_principles", skills.card("race_first_principles"), 0.45, 202, think_code + 100),
        ("edge_skeptic", skills.card("race_skeptic"), 0.40, 303, think_code),
        ("alt_algorithm", skills.card("race_alt"), 0.65, 404, think_code),
    ]
    roles = all_roles[: max(1, min(num_wave1_streams, len(all_roles)))]
    specs = [
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"PROBLEM:\n{prob_clean}{io_note}\n\nROLE ({rname}):\n{rcard}"},
            ],
            tag=f"w1_{lang}_{rname}",
            max_tokens=tb + 2900,
            temperature=temp,
            seed=seed,
            enable_thinking=True,
            thinking_budget=tb,
            loop_guard=True,
        )
        for rname, rcard, temp, seed, tb in roles
    ]

    clean_state = {"clean_perfect": 0}
    repairs_budget = max(0, int(max_code_repairs))

    async def _run_native_slot(idx: int, role_tuple: tuple[str, str, float, int, int], spec: CallSpec) -> tuple[int, CodeCandidate, list[dict[str, Any]]]:
        rname = role_tuple[0]
        local_trajs: list[dict[str, Any]] = []
        try:
            res = await client.complete(spec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return idx, CodeCandidate(name=rname, wave=1, code="", raw_content="", syntax_error=f"LLM_ERROR: {exc}", is_clean=False, language=lang), local_trajs

        code = extract_fenced_code(res.content, lang) if res.ok else ""
        cand = CodeCandidate(
            name=rname,
            wave=1,
            code=code,
            raw_content=res.content if res.ok else "",
            latency_s=float(getattr(res, "latency_s", 0.0) or 0.0),
            language=lang,
        )
        await asyncio.to_thread(_eval_compiled_candidate_sync, cand, lang, pinned_samples, sandbox_timeout_s)

        # Compiler-Feedback + Warning-Clean ("Tests + Clean") TIR Self-Repair Loop
        for attempt in range(1, repairs_budget + 1):
            needs_fix = (not cand.perfect) or (enable_clean_gate and not cand.is_clean)
            if not needs_fix or not cand.code:
                break
            if clean_state["clean_perfect"] >= 2:
                break
            fb_parts: list[str] = []
            if cand.syntax_error:
                fb_parts.append(f"COMPILER ERROR:\n{cand.syntax_error[:1100]}")
            if cand.fatal_error:
                fb_parts.append(f"SANDBOX/RUNTIME FATAL:\n{cand.fatal_error[:500]}")
            for fn in cand.failed_tests[:3]:
                if fn != "compile":
                    fb_parts.append(f"FAILED {fn}: {cand.failure_details.get(fn, 'failed')[:400]}")
            if enable_clean_gate and cand.clean_warnings:
                fb_parts.append("COMPILER WARNINGS (must compile cleanly with 0 warnings):\n" + "\n".join(cand.clean_warnings[:8]))
            if not fb_parts:
                break
            feedback_str = "\n\n".join(fb_parts)
            stage_label = "compiler_clean_repair" if (cand.perfect and not cand.is_clean) else "compiler_tir_repair"
            fix_user = (
                f"PROBLEM:\n{prob_clean}{io_note}\n\n"
                f"YOUR PREVIOUS {lang_label} IMPLEMENTATION (`{rname}`):\n```{fence_tag}\n{cand.code[:7500]}\n```\n\n"
                f"COMPILER & EXECUTION FEEDBACK:\n{feedback_str}\n\n"
                f"TASK: Fix EVERY compiler error, sanitizer/runtime bug, test mismatch, AND compiler warning cleanly. "
                f"Output ONLY one complete fenced ```{fence_tag}``` block."
            )
            try:
                fix_res = await client.complete(
                    CallSpec(
                        messages=[
                            {"role": "system", "content": shared_sys},
                            {"role": "user", "content": fix_user},
                        ],
                        tag=f"{spec.tag}_fix{attempt}",
                        max_tokens=3000,
                        temperature=0.15,
                        seed=int(spec.seed or 0) + 1000 * attempt,
                        enable_thinking=True,
                        thinking_budget=500,
                        loop_guard=True,
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                break
            if not fix_res.ok:
                break
            rep_code = extract_fenced_code(fix_res.content, lang)
            rep_cand = CodeCandidate(
                name=rname,
                wave=1,
                code=rep_code,
                raw_content=fix_res.content,
                latency_s=cand.latency_s + float(getattr(fix_res, "latency_s", 0.0) or 0.0),
                language=lang,
            )
            await asyncio.to_thread(_eval_compiled_candidate_sync, rep_cand, lang, pinned_samples, sandbox_timeout_s)
            # Strictly non-regressive promotion: only adopt if rank strictly improves!
            if _rank_key(rep_cand) > _rank_key(cand):
                if stage_label == "compiler_clean_repair" and rep_cand.is_clean and rep_cand.perfect:
                    trace.clean_repairs_used += 1
                if rep_cand.perfect:
                    local_trajs.append({
                        "stage": stage_label,
                        "language": lang,
                        "problem": prob_clean[:4000],
                        "initial_code": cand.code,
                        "feedback": feedback_str[:1800],
                        "repaired_code": rep_cand.code,
                        "initial_passed": cand.perfect,
                        "repaired_passed": rep_cand.perfect,
                        "initial_clean": cand.is_clean,
                        "repaired_clean": rep_cand.is_clean,
                    })
                cand = rep_cand
            else:
                break

        if cand.perfect and cand.is_clean:
            clean_state["clean_perfect"] += 1
        return idx, cand, local_trajs

    tasks = [asyncio.create_task(_run_native_slot(i, r, s)) for i, (r, s) in enumerate(zip(roles, specs))]
    task_to_name = {t: r[0] for t, r in zip(tasks, roles)}
    ordered: list[Optional[CodeCandidate]] = [None] * len(roles)
    pending: set[asyncio.Task[Any]] = set(tasks)
    try:
        while pending:
            done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for dt in done_set:
                idx, cand, trajs = dt.result()
                ordered[idx] = cand
                trace.repair_trajectories.extend(trajs)
                _emit_event(
                    on_event,
                    {
                        "engine": "code",
                        "event": "slot_done",
                        "wave": 1,
                        "language": lang,
                        "slot": cand.name,
                        "passed": cand.tests_passed,
                        "total": cand.tests_total,
                        "perfect": cand.perfect,
                        "clean": cand.is_clean,
                        "warnings": len(cand.clean_warnings),
                        "runtime_ms": round(cand.runtime_ms, 2),
                        "latency_s": round(cand.latency_s, 3),
                    },
                )
            if not deep and clean_state["clean_perfect"] >= 2 and pending:
                cancelled_slots = [task_to_name[lag] for lag in pending]
                for lag in pending:
                    lag.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                trace.early_aborted_slots = len(pending)
                _emit_event(
                    on_event,
                    {
                        "engine": "code",
                        "event": "early_abort",
                        "wave": 1,
                        "language": lang,
                        "early_aborted_slots": trace.early_aborted_slots,
                        "cancelled_slots": cancelled_slots,
                    },
                )
                break
    except BaseException:
        for lag in pending:
            lag.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise

    trace.wave1_candidates = [c for c in ordered if c is not None]
    ranked = sorted(trace.wave1_candidates, key=_rank_key, reverse=True)
    winner = ranked[0]
    trace.verified = winner.perfect
    trace.winner_clean = winner.is_clean
    trace.winner_name = winner.name
    trace.winner_code = winner.code
    trace.wall_s = time.perf_counter() - t0
    _emit_event(
        on_event,
        {
            "engine": "code",
            "event": "done",
            "language": lang,
            "winner_name": trace.winner_name,
            "verified": trace.verified,
            "clean": trace.winner_clean,
            "early_aborted_slots": trace.early_aborted_slots,
            "wall_s": round(trace.wall_s, 3),
        },
    )
    return trace


async def solve_code(
    client: TensorFoldClient,
    skills: SkillPack,
    memory: EpisodicMemory,
    problem: str,
    *,
    num_wave1_streams: int = 4,
    sandbox_timeout_s: float = 8.0,
    deep: bool = False,
    external_test_code: Optional[str] = None,
    max_code_repairs: int = 1,
    max_wave1_repairs_total: int = 2,
    enable_brute_fuzz: bool = True,
    brute_fuzz_mode: str = "smart",
    enable_clean_gate: bool = True,
    max_clean_repairs: int = 1,
    target_language: str = "auto",
    skill_forge: Optional[Any] = None,
    card_free: bool = False,
    active_repl_probe: bool = False,
    extra_python_paths: Optional[list[str | Path]] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> CodeForgeTrace:
    """Solve a hard coding, algorithmic, or debugging task via Unified Consensus Verification."""
    resolved_lang = detect_target_language(problem, explicit=target_language)
    if resolved_lang != "python" and not external_test_code:
        return await _solve_compiled_code(
            client,
            skills,
            memory,
            problem,
            resolved_lang,
            num_wave1_streams=num_wave1_streams,
            sandbox_timeout_s=max(sandbox_timeout_s, 20.0),
            deep=deep,
            max_code_repairs=max(max_code_repairs, 2) if max_code_repairs > 0 else 0,
            enable_clean_gate=enable_clean_gate,
            on_event=on_event,
        )

    t0 = time.perf_counter()
    trace = CodeForgeTrace(target_language="python", card_free=bool(card_free))

    lessons_block = memory.format_prompt_block(problem, domain="code", limit=3)
    if lessons_block:
        trace.lessons_used = lessons_block.count("\n- [")

    sf_block = ""
    if skill_forge is not None and getattr(skill_forge, "enabled", False):
        try:
            _, sf_block, used_ids = await skill_forge.prepare_context(
                problem,
                domain="code",
                client=client if active_repl_probe else None,
                extra_python_paths=extra_python_paths,
                active_repl_probe=active_repl_probe,
            )
            trace.used_bullet_ids = list(used_ids)
        except Exception:
            sf_block = ""

    shared_sys = (
        "You are a principal software engineer running inside a verified test-driven "
        "reasoning runtime. Follow every edge case, invariant, and exact signature in the specification."
    )
    if lessons_block:
        shared_sys += "\n\n" + lessons_block
    if sf_block:
        shared_sys += "\n\n" + sf_block

    think_code = 1350 if deep else 750
    prob_clean = problem.strip()
    starter_imports = _extract_starter_imports(prob_clean)
    starter_symbols = _extract_starter_symbols(starter_imports) if starter_imports else set()
    stdin_mode = (not external_test_code) and _is_stdin_problem(prob_clean)
    pinned_samples: list[tuple[str, str]] = _extract_prompt_io_samples(prob_clean) if stdin_mode else []
    can_stream = callable(getattr(client, "complete", None))
    pinned_sample_mode = bool(
        stdin_mode
        and len(pinned_samples) >= 2
        and not external_test_code
        and not deep
        and can_stream
    )
    trace.sample_first_mode = pinned_sample_mode

    stdin_impl_note = (
        "\n\nI/O CONTRACT: Write a complete standalone Python 3 script reading from `sys.stdin` "
        "and printing exact output to `sys.stdout` (use fast I/O `sys.stdin.buffer.read()` and iterative loops or `sys.setrecursionlimit`)."
        if stdin_mode
        else ""
    )
    stdin_test_note = (
        "\n\nSTDIN TEST HARNESS: Do NOT `import solution`. A helper `run_solution(inp: str, timeout: float = 3.0) -> str` "
        "is already defined — call `run_solution(input_str)`! Sample Input/Output tests are ALREADY auto-injected, so focus "
        "your tests on: (1) a tiny brute-force differential fuzzer for small N, (2) tricky edge cases (N=1, bounds, max indices), "
        "and (3) one MAX-CONSTRAINT scale/TLE stress test (to catch O(N^2) timeouts & IndexErrors!)."
        if stdin_mode
        else ""
    )
    eff_timeout = max(sandbox_timeout_s, 14.0) if stdin_mode else sandbox_timeout_s

    # ------------------------------------------------------------------
    # STAGE 1: Parallel Wave 1 — Sample-First Streaming (B=4 impls) or Spec-Oracle Batch
    # ------------------------------------------------------------------
    if card_free:
        all_w1_roles = [
            ("radically_simple", "Write the cleanest direct optimal Python implementation inside a single ```python``` block.", 0.15, 101, max(550, think_code - 100)),
            ("first_principles", "Derive invariants from first principles and output a complete ```python``` implementation.", 0.45, 202, think_code + 100),
            ("edge_skeptic", "Focus on boundary conditions, error handling, and exact API fidelity; output one ```python``` block.", 0.40, 303, think_code),
            ("alt_algorithm", "Use an independent clean algorithm/data structure; output one ```python``` block.", 0.65, 404, think_code),
        ]
    else:
        all_w1_roles = [
            ("radically_simple", skills.card("race_minimal"), 0.15, 101, max(550, think_code - 100)),
            ("first_principles", skills.card("race_first_principles"), 0.45, 202, think_code + 100),
            ("edge_skeptic", skills.card("race_skeptic"), 0.40, 303, think_code),
            ("alt_algorithm", skills.card("race_alt"), 0.65, 404, think_code),
        ]
    n_impls = (
        num_wave1_streams
        if (external_test_code or pinned_sample_mode or deep or num_wave1_streams <= 1)
        else max(2, num_wave1_streams - 1)
    )
    w1_roles = all_w1_roles[: min(n_impls, len(all_w1_roles))]

    w1_specs = [
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\nROLE ({name}):\n{card_text}"},
            ],
            tag=f"w1_{name}",
            max_tokens=tb + 2900,
            temperature=temp,
            seed=seed,
            enable_thinking=True,
            thinking_budget=tb,
            loop_guard=True,
        )
        for name, card_text, temp, seed, tb in w1_roles
    ]
    if not external_test_code and not pinned_sample_mode:
        w1_specs.append(
            CallSpec(
                messages=[
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"PROBLEM:\n{prob_clean}\n\n{skills.card('oracle')}{stdin_test_note}"},
                ],
                tag="w1_spec_oracle",
                max_tokens=2300,
                temperature=0.2,
                seed=77,
                enable_thinking=True,
                thinking_budget=550,
                loop_guard=True,
            )
        )

    oracle_code = ""
    pinned_sample_names: set[str] = set()
    if external_test_code:
        oracle_code = _normalize_modular_tests(_strip_future_imports(external_test_code))
    elif pinned_sample_mode:
        sample_code, pinned_sample_names = _build_deterministic_sample_tests(
            pinned_samples, include_diff_probe=True
        )
        oracle_code = sample_code.strip()

    all_oracle_matrix: dict[str, list[dict[str, Any]]] = {}
    dropped_oracle: set[str] = set()
    early_abort_triggered = False

    use_streaming_w1 = bool(
        can_stream
        and len(w1_specs) >= 2
        and (bool(external_test_code) or pinned_sample_mode)
    )

    if use_streaming_w1:
        trace.oracle_code = oracle_code
        oracle_fn_map = _extract_test_functions(oracle_code)
        trace.oracle_test_names = list(oracle_fn_map.keys())
        w1_budget_state = {"perfect": 0, "repairs": 0}

        async def _run_w1_slot(
            idx: int,
            role_tuple: tuple[str, str, float, int, int],
            spec: CallSpec,
        ) -> tuple[int, CodeCandidate, dict[str, list[dict[str, Any]]]]:
            slot_name = role_tuple[0]
            try:
                res = await client.complete(spec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return (
                    idx,
                    CodeCandidate(
                        name=slot_name,
                        wave=1,
                        code="",
                        raw_content="",
                        syntax_error=f"LLM_ERROR: {exc}",
                    ),
                    {},
                )
            cand = _parse_candidates(
                [role_tuple],
                [res],
                wave=1,
                starter_imports=starter_imports,
                starter_symbols=starter_symbols,
            )[0]
            o_mat, _ = await _evaluate_wave(
                [cand], oracle_code, len(oracle_fn_map), "", 0, eff_timeout, stdin_mode=stdin_mode
            )
            _apply_matrix_scores([cand], o_mat, set(), is_redteam=False)
            if cand.perfect:
                w1_budget_state["perfect"] += 1

            # CodeForge v9 Budgeted Inline Wave-1 Executable TIR Self-Repair (zero cross-slot anchoring):
            # Skips redundant repairs once >=2 independent slots already pass 100% of samples or
            # once `max_wave1_repairs_total` is exhausted, cutting wasted calls on easy problems.
            can_repair_now = (
                max_code_repairs > 0
                and not cand.perfect
                and bool(cand.code)
                and (deep or w1_budget_state["perfect"] < 2)
                and (deep or max_wave1_repairs_total <= 0 or w1_budget_state["repairs"] < max_wave1_repairs_total)
            )
            if can_repair_now:
                diag_parts: list[str] = []
                if cand.syntax_error:
                    diag_parts.append(f"SYNTAX ERROR: {cand.syntax_error[:350]}")
                if cand.fatal_error:
                    diag_parts.append(f"FATAL ERROR: {cand.fatal_error[:400]}")
                for fname in cand.failed_tests[:3]:
                    detail = cand.failure_details.get(fname, "failed")[:350]
                    src_snip = oracle_fn_map.get(fname, "")[:600]
                    diag_parts.append(f"FAILED {fname}: {detail}" + (f"\nTEST:\n{src_snip}" if src_snip else ""))
                if diag_parts:
                    w1_budget_state["repairs"] += 1
                    feedback_str = "\n\n".join(diag_parts)
                    fix_user = (
                        f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
                        f"YOUR PREVIOUS IMPLEMENTATION (`{slot_name}`):\n```python\n{cand.code[:7500]}\n```\n\n"
                        f"EXECUTION FEEDBACK:\n{feedback_str}"
                        + "\n\nTASK: Fix the exact algorithmic or implementation bug cleanly (do NOT hardcode sample outputs). "
                        "Ensure clean time/space complexity for maximum constraints. Output ONLY one complete fenced ```python``` block."
                    )
                    try:
                        fix_res = await client.complete(
                            CallSpec(
                                messages=[
                                    {"role": "system", "content": shared_sys},
                                    {"role": "user", "content": fix_user},
                                ],
                                tag=f"{spec.tag}_fix1",
                                max_tokens=2900,
                                temperature=0.15,
                                seed=int(spec.seed or 0) + 1000,
                                enable_thinking=True,
                                thinking_budget=450,
                                loop_guard=True,
                            )
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        fix_res = None
                    if fix_res is not None and fix_res.ok:
                        repaired = _parse_candidates(
                            [role_tuple],
                            [fix_res],
                            wave=1,
                            starter_imports=starter_imports,
                            starter_symbols=starter_symbols,
                        )[0]
                        repaired.latency_s = float(cand.latency_s or 0.0) + float(repaired.latency_s or 0.0)
                        rep_mat, _ = await _evaluate_wave(
                            [repaired], oracle_code, len(oracle_fn_map), "", 0, eff_timeout, stdin_mode=stdin_mode
                        )
                        _apply_matrix_scores([repaired], rep_mat, set(), is_redteam=False)
                        if _rank_key(repaired) > _rank_key(cand):
                            if repaired.perfect:
                                w1_budget_state["perfect"] += 1
                                trace.repair_trajectories.append({
                                    "stage": "w1_tir_repair",
                                    "language": "python",
                                    "problem": prob_clean[:4000],
                                    "initial_code": cand.code,
                                    "feedback": feedback_str[:1800],
                                    "repaired_code": repaired.code,
                                    "initial_passed": cand.perfect,
                                    "repaired_passed": repaired.perfect,
                                    "initial_clean": cand.is_clean,
                                    "repaired_clean": repaired.is_clean,
                                })
                            cand = repaired
                            o_mat = rep_mat
            return idx, cand, o_mat

        slot_tasks: list[asyncio.Task[tuple[int, CodeCandidate, dict[str, list[dict[str, Any]]]]]] = []
        task_to_name: dict[asyncio.Task[Any], str] = {}
        for idx, (role_tuple, spec) in enumerate(zip(w1_roles, w1_specs)):
            task = asyncio.create_task(_run_w1_slot(idx, role_tuple, spec))
            slot_tasks.append(task)
            task_to_name[task] = role_tuple[0]

        ordered_candidates: list[Optional[CodeCandidate]] = [None] * len(w1_roles)
        pending: set[asyncio.Task[tuple[int, CodeCandidate, dict[str, list[dict[str, Any]]]]]] = set(slot_tasks)
        try:
            while pending:
                done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for done_task in done_set:
                    idx, cand, o_mat = done_task.result()
                    ordered_candidates[idx] = cand
                    all_oracle_matrix.update(o_mat)
                    _emit_event(
                        on_event,
                        {
                            "engine": "code",
                            "event": "slot_done",
                            "wave": 1,
                            "slot": cand.name,
                            "passed": cand.tests_passed,
                            "total": cand.tests_total,
                            "perfect": cand.perfect,
                            "runtime_ms": round(cand.runtime_ms, 2),
                            "latency_s": round(cand.latency_s, 3),
                        },
                    )

                if not deep:
                    completed_so_far = [c for c in ordered_candidates if c is not None]
                    perfect_so_far = [c for c in completed_so_far if c.perfect]
                    enough_checks = bool(external_test_code) or len(pinned_sample_names) >= 2
                    if len(perfect_so_far) >= 2 and enough_checks:
                        _, divs_now = _analyze_behavioral_consensus(perfect_so_far)
                        if not divs_now:
                            early_abort_triggered = True
                            if pending:
                                cancelled_slots = [task_to_name[lag] for lag in pending]
                                for lag in pending:
                                    lag.cancel()
                                await asyncio.gather(*pending, return_exceptions=True)
                                trace.early_aborted_slots = len(pending)
                                _emit_event(
                                    on_event,
                                    {
                                        "engine": "code",
                                        "event": "early_abort",
                                        "wave": 1,
                                        "early_aborted_slots": trace.early_aborted_slots,
                                        "cancelled_slots": cancelled_slots,
                                        "perfect_slots": [c.name for c in perfect_so_far],
                                    },
                                )
                            break
        except BaseException:
            for lag in pending:
                lag.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise

        trace.wave1_candidates = [c for c in ordered_candidates if c is not None]
        valid_syn_w1 = [c for c in trace.wave1_candidates if c.syntax_error is None]
    else:
        w1_all_res = await _call_batch(client, w1_specs)
        w1_impl_res = w1_all_res[: len(w1_roles)]
        trace.wave1_candidates = _parse_candidates(
            w1_roles,
            w1_impl_res,
            wave=1,
            starter_imports=starter_imports,
            starter_symbols=starter_symbols,
        )

        if not external_test_code and not pinned_sample_mode:
            raw_oracle = extract_python_code(w1_all_res[-1].content, salvage_truncated_tests=True) if w1_all_res[-1].ok else ""
            if not raw_oracle or check_syntax(raw_oracle) is not None:
                # Rare fallback: regenerate clean spec oracle once
                fb_res = await _call_batch(
                    client,
                    [
                        CallSpec(
                            messages=[
                                {"role": "system", "content": shared_sys},
                                {"role": "user", "content": f"PROBLEM:\n{prob_clean}\n\n{skills.card('oracle')}{stdin_test_note}"},
                            ],
                            tag="w1_spec_oracle_retry",
                            max_tokens=2200,
                            temperature=0.1,
                            seed=99,
                            enable_thinking=True,
                            thinking_budget=400,
                            loop_guard=True,
                        )
                    ],
                )
                raw_oracle = extract_python_code(fb_res[0].content, salvage_truncated_tests=True) if fb_res[0].ok else ""
            oracle_code = (
                _normalize_modular_tests(_strip_future_imports(raw_oracle))
                if raw_oracle and check_syntax(raw_oracle) is None
                else ""
            )

            # Prepend verbatim deterministic sample tests on stdin problems (immutable — never dropped by arbiter!)
            if stdin_mode and pinned_samples:
                sample_code, pinned_sample_names = _build_deterministic_sample_tests(pinned_samples)
                if sample_code:
                    oracle_code = (sample_code + "\n\n" + oracle_code).strip()

        trace.oracle_code = oracle_code
        oracle_fn_map = _extract_test_functions(oracle_code)
        trace.oracle_test_names = list(oracle_fn_map.keys())

        # Evaluate Wave 1 mechanically
        all_oracle_matrix, _ = await _evaluate_wave(
            trace.wave1_candidates, oracle_code, len(oracle_fn_map), "", 0, eff_timeout, stdin_mode=stdin_mode
        )

        # Helper-Aware Strict B=2 Shield against poisoned generated oracle tests (0/N passes)
        valid_syn_w1 = [c for c in trace.wave1_candidates if c.syntax_error is None]
        if not external_test_code and not pinned_sample_mode and len(valid_syn_w1) >= 2 and oracle_fn_map:
            suspicious: list[tuple[str, str, str]] = []
            for tname in oracle_fn_map:
                if tname in pinned_sample_names:
                    continue
                passes = sum(
                    1 for c in valid_syn_w1 for r in all_oracle_matrix.get(c.name, []) if r["name"] == tname and r["ok"]
                )
                fails = [
                    f"[{c.name}] {r['err'][:280]}"
                    for c in valid_syn_w1
                    for r in all_oracle_matrix.get(c.name, [])
                    if r["name"] == tname and not r["ok"]
                ]
                if passes == 0 and len(fails) >= 2:
                    suspicious.append((tname, _build_test_context(oracle_code, tname, oracle_fn_map), "\n".join(fails[:2])))
            if suspicious:
                verdicts = await _arbitrate_tests_strict(
                    client,
                    prob_clean,
                    suspicious[:8],
                    skeptical_note=(
                        f"0/{len(valid_syn_w1)} independent implementations passed this generated test. "
                        "Verify carefully whether the test or its helper has a bug/typo."
                    ),
                )
                for tname, v in verdicts.items():
                    # Drop Wave-1 oracle test ONLY when positively flagged INVALID (never on UNKNOWN/DISPUTED!)
                    if v == "INVALID" and len(oracle_fn_map) - len(dropped_oracle) > 1:
                        dropped_oracle.add(tname)
                        trace.dropped_bad_oracle_tests.append(tname)

        _apply_matrix_scores(trace.wave1_candidates, all_oracle_matrix, dropped_oracle, is_redteam=False)
        for cand in trace.wave1_candidates:
            _emit_event(
                on_event,
                {
                    "engine": "code",
                    "event": "slot_done",
                    "wave": 1,
                    "slot": cand.name,
                    "passed": cand.tests_passed,
                    "total": cand.tests_total,
                    "perfect": cand.perfect,
                    "runtime_ms": round(cand.runtime_ms, 2),
                    "latency_s": round(cand.latency_s, 3),
                },
            )

    # ------------------------------------------------------------------
    # STAGE 1B: Oracle-Free Behavioral Differential Consensus & Counterexample Adjudication
    # ------------------------------------------------------------------
    diff_probe_src = _extract_diff_probe_source(oracle_code)
    n_diff_cases, diff_divergences = _analyze_behavioral_consensus(trace.wave1_candidates)
    diff_counterexample_notes: list[str] = []
    # Run LLM counterexample adjudication on library/API specs (where spec semantics decide A vs B);
    # on competitive `stdin_mode` scripts, rely on mechanical `diff_majority_hits` + brute-force tests
    # rather than asking an LLM to mentally compute large mod-998244353 DP/graph outputs!
    if not external_test_code and not stdin_mode and diff_divergences and diff_probe_src:
        diff_counterexample_notes = await _adjudicate_divergences(
            client, prob_clean, diff_probe_src, diff_divergences, trace.wave1_candidates
        )
        for note in diff_counterexample_notes:
            trace.graveyard.append(note)

    ranked_w1 = sorted(trace.wave1_candidates, key=_rank_key, reverse=True)
    best_w1 = ranked_w1[0]

    # Fast-Path Unanimous Sample + Behavioral Consensus Exit (CodeForge v7):
    # - Streaming early-abort OR `external_test_code` with >=2 independent perfect candidates & 0 divergences.
    # - On `stdin_mode` (competitive/CLI I/O specs): when >=2 independent Wave-1 candidates pass all
    #   pinned sample + generated tests (>=2 total) with >=2 diff cases OR >=2 pinned samples and
    #   ZERO behavioral divergences, fast-exit directly (skipping prose spec audit, red-team, & Wave 2).
    # - On non-stdin library/API specs: require >=3 tests, >=3 diff cases, Raises coverage, AND 2/2
    #   adversarial spec-compliance auditors PASS to guard subtle return-type / exception semantics.
    perfect_clean_w1 = [c for c in ranked_w1 if c.perfect and c.diff_counterexample_losses == 0]
    req_excs = _extract_required_exceptions(prob_clean)
    missing_exc_checks = sorted(exc for exc in req_excs if exc not in oracle_code)
    unanimous_behavioral_fastpath = False
    spec_audit_violation = ""
    if early_abort_triggered:
        unanimous_behavioral_fastpath = True
    elif (
        external_test_code
        and not deep
        and len(perfect_clean_w1) >= 2
        and not diff_divergences
    ):
        unanimous_behavioral_fastpath = True
    elif (
        stdin_mode
        and not external_test_code
        and not deep
        and len(perfect_clean_w1) >= 2
        and best_w1.tests_total >= 2
        and (n_diff_cases >= 2 or len(pinned_sample_names) >= 2)
        and not diff_divergences
    ):
        unanimous_behavioral_fastpath = True
    elif (
        not stdin_mode
        and not external_test_code
        and not deep
        and len(perfect_clean_w1) >= 2
        and best_w1.tests_total >= 3
        and n_diff_cases >= 3
        and not diff_divergences
        and not missing_exc_checks
    ):
        compliant, violation = await _spec_compliance_audit(client, prob_clean, best_w1.code)
        if compliant:
            unanimous_behavioral_fastpath = True
        else:
            spec_audit_violation = violation
            trace.graveyard.append(f"[spec_compliance_audit] VIOLATION on {best_w1.name}: {violation}")
            for pc in perfect_clean_w1:
                pc.diff_counterexample_losses += 1
                pc.failure_details["spec_audit"] = violation

    trace.unanimous_fastpath = unanimous_behavioral_fastpath

    # ------------------------------------------------------------------
    # STAGE 2: Targeted Clean-Context Adversarial Red-Team (skipped on external pass,
    # unanimous behavioral consensus, or sample-first non-deep runs!)
    # ------------------------------------------------------------------
    combined_rt_code = ""
    rt_fn_map: dict[str, str] = {}
    dropped_rt_names: set[str] = set()
    all_rt_matrix: dict[str, list[dict[str, Any]]] = {}

    non_fatal_w1 = [c for c in ranked_w1 if c.syntax_error is None and c.fatal_error is None]
    survivors_for_rt = (
        [c for c in non_fatal_w1 if c.tests_passed >= max(1, non_fatal_w1[0].tests_passed - 1)][:2]
        if (best_w1.tests_total > 0 and non_fatal_w1)
        else non_fatal_w1[:2]
    )
    skip_rt = bool(
        (external_test_code and best_w1.perfect)
        or unanimous_behavioral_fastpath
        or (pinned_sample_mode and not deep)
    )

    if survivors_for_rt and not skip_rt:
        leader = survivors_for_rt[0]
        runner_up_block = ""
        if len(survivors_for_rt) >= 2 and survivors_for_rt[1].code.strip() != leader.code.strip():
            runner_up_block = (
                f"\n\nALTERNATIVE CANDIDATE (`{survivors_for_rt[1].name}`):\n"
                f"```python\n{survivors_for_rt[1].code[:4200]}\n```"
            )
        audit_hints: list[str] = []
        if missing_exc_checks:
            audit_hints.append(f"Explicitly test required Raises: exceptions {missing_exc_checks} that the Wave-1 suite missed.")
        if spec_audit_violation:
            audit_hints.append(f"Spec auditor flagged this suspected bug — write an executable test probing it: {spec_audit_violation}")
        hints_block = ("\n\nHIGH-PRIORITY PROBES:\n- " + "\n- ".join(audit_hints)) if audit_hints else ""
        rt_user = (
            f"PROBLEM SPECIFICATION:\n{prob_clean}\n\n"
            f"CANDIDATE IMPLEMENTATION (`{leader.name}`):\n```python\n{leader.code[:5500]}\n```"
            f"{runner_up_block}{hints_block}"
        )
        rt_specs = [
            CallSpec(
                messages=[
                    {"role": "system", "content": "You are a ruthless adversarial QA engineer in a fresh context."},
                    {"role": "user", "content": f"{rt_user}\n\n{skills.card('redteam_edge')}{stdin_test_note}"},
                ],
                tag="s2_redteam_edge",
                max_tokens=1500,
                temperature=0.35,
                seed=808,
                enable_thinking=True,
                thinking_budget=450,
                loop_guard=True,
            )
        ]
        if deep:
            rt_specs.append(
                CallSpec(
                    messages=[
                        {"role": "system", "content": "You are an adversarial formal-methods auditor in a fresh context."},
                        {"role": "user", "content": f"{rt_user}\n\n{skills.card('redteam_diff')}{stdin_test_note}"},
                    ],
                    tag="s2_redteam_diff",
                    max_tokens=1500,
                    temperature=0.50,
                    seed=909,
                    enable_thinking=True,
                    thinking_budget=450,
                    loop_guard=True,
                )
            )
        rt_res = await _call_batch(client, rt_specs)

        rt_parts: list[str] = []
        for idx, res in enumerate(rt_res):
            rt_code = extract_python_code(res.content, salvage_truncated_tests=True) if res.ok else ""
            if rt_code and check_syntax(rt_code) is None:
                rt_code = _normalize_modular_tests(_strip_future_imports(rt_code))
                rt_code = re.sub(r"def\s+test_", f"def test_rt{idx+1}_", rt_code)
                rt_parts.append(rt_code)

        combined_rt_code = "\n\n".join(rt_parts)
        rt_fn_map = _extract_test_functions(combined_rt_code)
        trace.redteam_tests_generated = len(rt_fn_map)

        if rt_fn_map:
            rt_execs = await asyncio.gather(
                *(asyncio.to_thread(_run_modular_suite, c.code, combined_rt_code, eff_timeout, stdin_mode) for c in valid_syn_w1)
            )
            all_harness_crashed = (
                len(valid_syn_w1) >= 2
                and all(
                    (not rows) and rt_fatal and ("_run.py" in rt_fatal) and ("TIMEOUT" not in rt_fatal)
                    for rows, _, rt_fatal in rt_execs
                )
            )
            if all_harness_crashed:
                combined_rt_code, rt_fn_map = "", {}
            else:
                for c, (rows, rt_ms, rt_fatal) in zip(valid_syn_w1, rt_execs):
                    c.runtime_ms += rt_ms
                    if rt_fatal:
                        c.redteam_fatal = rt_fatal
                        c.failure_details["__rt_fatal__"] = rt_fatal
                        if rows:
                            all_rt_matrix[c.name] = rows
                        else:
                            c.redteam_failures = ["__rt_fatal__"]
                            c.redteam_total = len(rt_fn_map)
                    else:
                        all_rt_matrix[c.name] = rows

                # Strict Helper-Aware B=2 Consensus Gate on EVERY killing Red-Team test!
                leader_rows = {r["name"]: r for r in all_rt_matrix.get(leader.name, [])}
                to_arbitrate: list[tuple[str, str, str]] = []
                for tname in rt_fn_map:
                    failing_errs = [
                        f"[{c.name}] {r['err'][:280]}"
                        for c in valid_syn_w1
                        for r in all_rt_matrix.get(c.name, [])
                        if r["name"] == tname and not r["ok"]
                    ]
                    ran_somewhere = any(
                        r["name"] == tname for c in valid_syn_w1 for r in all_rt_matrix.get(c.name, [])
                    )
                    if not ran_somewhere:
                        dropped_rt_names.add(tname)
                    elif failing_errs:
                        lrow = leader_rows.get(tname)
                        sample = f"[{leader.name}] {lrow['err'][:300]}" if (lrow and not lrow["ok"]) else "\n".join(failing_errs[:2])
                        to_arbitrate.append((tname, _build_test_context(combined_rt_code, tname, rt_fn_map), sample))

                if to_arbitrate:
                    rt_verdicts = await _arbitrate_tests_strict(
                        client,
                        prob_clean,
                        to_arbitrate[:4],
                        skeptical_note="This is an adversarial Red-Team test trying to kill a candidate. Only mark VALID if 100% undeniably required by the spec.",
                    )
                    for tname, _, _ in to_arbitrate:
                        if rt_verdicts.get(tname) == "VALID":
                            lrow = leader_rows.get(tname)
                            if lrow and not lrow["ok"]:
                                trace.redteam_valid_kills.append(f"{tname}: {lrow['err'][:200]}")
                        else:
                            dropped_rt_names.add(tname)

                _apply_matrix_scores(trace.wave1_candidates, all_rt_matrix, dropped_rt_names, is_redteam=True)

    ranked_w1 = sorted(trace.wave1_candidates, key=_rank_key, reverse=True)
    best_w1 = ranked_w1[0]

    # ------------------------------------------------------------------
    # STAGE 3: Conditional Graveyard Repair (Wave 2 B=3 + Pre-W3 Re-Audit + Wave 3 B=2)
    # ------------------------------------------------------------------
    need_wave2 = (
        (not best_w1.perfect)
        or (best_w1.diff_counterexample_losses > 0)
        or bool(spec_audit_violation)
        or bool(best_w1.redteam_failures)
        or (best_w1.syntax_error is not None)
        or (best_w1.fatal_error is not None)
    )
    if need_wave2:
        trace.wave2_triggered = True
        if best_w1.redteam_failures:
            trace.wave2_reason = f"Red-Teamer killed Wave-1 leader ({best_w1.name}) on {best_w1.redteam_failures}"
        elif best_w1.syntax_error:
            trace.wave2_reason = "All Wave-1 candidates had syntax errors"
        elif best_w1.fatal_error:
            trace.wave2_reason = f"Wave-1 leader hit fatal error: {best_w1.fatal_error[:120]}"
        else:
            trace.wave2_reason = f"Best Wave-1 ({best_w1.name}) passed {best_w1.total_passed}/{best_w1.total_checks}"

        _emit_event(
            on_event,
            {
                "engine": "code",
                "event": "wave2_start",
                "reason": trace.wave2_reason,
                "best_w1": best_w1.name,
                "best_w1_passed": best_w1.total_passed,
                "best_w1_total": best_w1.total_checks,
            },
        )

        for c in ranked_w1[:3]:
            if c.syntax_error:
                trace.graveyard.append(f"[{c.name}] SyntaxError: {c.syntax_error}")
            elif c.failed_tests or c.redteam_failures or c.fatal_error:
                errs = "; ".join(f"{k} -> {v[:320]}" for k, v in list(c.failure_details.items())[:3])
                trace.graveyard.append(f"[{c.name}] ({c.total_passed}/{c.total_checks}): {errs}")

        def _collect_failing_contexts(cand: CodeCandidate, limit: int = 5) -> str:
            blocks: list[str] = []
            o_helpers = _extract_module_helpers(oracle_code, max_chars=1400)
            rt_helpers = _extract_module_helpers(combined_rt_code, max_chars=1000)
            used_o, used_rt = False, False
            for fname in (cand.failed_tests + cand.redteam_failures)[:limit]:
                if fname in oracle_fn_map:
                    used_o = True
                    blocks.append(oracle_fn_map[fname])
                elif fname in rt_fn_map:
                    used_rt = True
                    blocks.append(rt_fn_map[fname])
            header = "\n\n".join(h for flag, h in ((used_o, o_helpers), (used_rt, rt_helpers)) if flag and h)
            return ((header + "\n\n") if header else "") + "\n\n".join(blocks)

        failing_block = _collect_failing_contexts(best_w1, limit=5)
        w2_base_no_anchor = (
            f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
            f"GRAVEYARD OF WAVE-1 FAILURES (DO NOT REPEAT THESE BUGS OR WRONG ALGORITHMS):\n" + "\n".join(trace.graveyard)
            + (f"\n\nPROVEN FAILING TESTS YOUR CODE MUST PASS:\n```python\n{failing_block[:4500]}\n```" if failing_block else "")
        )
        w2_context = (
            w2_base_no_anchor
            + f"\n\nCLOSEST WAVE-1 CANDIDATE (`{best_w1.name}`, for reference only — simplify or rewrite cleanly if flawed):\n"
            f"```python\n{best_w1.code[:9000]}\n```"
        )

        # Wave 2 (B=3): textbook simple rewrite + surgical fix + ZERO-ANCHOR fresh alt algorithm!
        w2_roles = [
            ("w2_radically_simple", skills.card("race_minimal"), 0.25, 1101, think_code + 150, True),
            ("w2_surgical_fix", skills.card("repair_surgical"), 0.15, 1202, think_code + 150, True),
            ("w2_clean_rewrite", skills.card("race_alt"), 0.55, 1303, think_code + 300, False),
        ][: min(3, max(1, num_wave1_streams))]

        w2_res = await _call_batch(
            client,
            [
                CallSpec(
                    messages=[
                        {"role": "system", "content": shared_sys},
                        {
                            "role": "user",
                            "content": f"{(w2_context if include_ref else w2_base_no_anchor)}\n\nREPAIR ROLE ({name}):\n{card_text}",
                        },
                    ],
                    tag=name,
                    max_tokens=tb + 3000,
                    temperature=temp,
                    seed=seed,
                    enable_thinking=True,
                    thinking_budget=tb,
                    loop_guard=True,
                )
                for name, card_text, temp, seed, tb, include_ref in w2_roles
            ],
        )
        trace.wave2_candidates = _parse_candidates(
            [(n, c, t, s, b) for n, c, t, s, b, _ in w2_roles],
            w2_res,
            wave=2,
            starter_imports=starter_imports,
            starter_symbols=starter_symbols,
        )

        kept_oracle_cnt = max(1, len([n for n in oracle_fn_map if n not in dropped_oracle]))
        active_rt_cnt = len([n for n in rt_fn_map if n not in dropped_rt_names])
        w2_o_mat, w2_rt_mat = await _evaluate_wave(
            trace.wave2_candidates, oracle_code, kept_oracle_cnt, combined_rt_code, active_rt_cnt, eff_timeout, stdin_mode=stdin_mode
        )
        all_oracle_matrix.update(w2_o_mat)
        all_rt_matrix.update(w2_rt_mat)

        _apply_matrix_scores(trace.wave2_candidates, all_oracle_matrix, dropped_oracle, is_redteam=False)
        if combined_rt_code.strip() and active_rt_cnt > 0:
            _apply_matrix_scores(trace.wave2_candidates, all_rt_matrix, dropped_rt_names, is_redteam=True)
        for cand in trace.wave2_candidates:
            _emit_event(
                on_event,
                {
                    "engine": "code",
                    "event": "slot_done",
                    "wave": 2,
                    "slot": cand.name,
                    "passed": cand.total_passed,
                    "total": cand.total_checks,
                    "perfect": cand.perfect,
                    "runtime_ms": round(cand.runtime_ms, 2),
                    "latency_s": round(cand.latency_s, 3),
                },
            )
        # Re-compute cross-candidate behavioral consensus across Wave 1 + Wave 2 (and adjudicate new W2 divergences on API specs!)
        all_w12_cands = trace.wave1_candidates + trace.wave2_candidates
        _, w2_divs = _analyze_behavioral_consensus(all_w12_cands)
        if not external_test_code and not stdin_mode and w2_divs and diff_probe_src:
            # Only adjudicate cases involving a Wave-2 candidate that weren't already resolved
            w2_names = {c.name for c in trace.wave2_candidates}
            fresh_divs = [(case, obs) for case, obs in w2_divs if any(n in w2_names for n in obs)]
            if fresh_divs:
                w2_notes = await _adjudicate_divergences(client, prob_clean, diff_probe_src, fresh_divs[:2], all_w12_cands)
                for note in w2_notes:
                    trace.graveyard.append(note)

        # ------------------------------------------------------------------
        # PRE-WAVE-3 UNANIMOUS-FAILURE RE-AUDIT (Kills poisoned-oracle overfitting!)
        # If 0 out of >=4 independent W1+W2 implementations pass a generated test,
        # re-audit it with extreme skepticism BEFORE Wave 3 can overfit to a typo!
        # ------------------------------------------------------------------
        w12_valid = [c for c in (trace.wave1_candidates + trace.wave2_candidates) if c.syntax_error is None]
        if not external_test_code and len(w12_valid) >= 4:
            reaudit_items: list[tuple[str, str, str, bool]] = []
            for tname in list(oracle_fn_map):
                if tname in dropped_oracle or tname in pinned_sample_names:
                    continue
                passes = sum(1 for c in w12_valid for r in all_oracle_matrix.get(c.name, []) if r["name"] == tname and r["ok"])
                fails = [
                    f"[{c.name}] {r['err'][:240]}"
                    for c in w12_valid
                    for r in all_oracle_matrix.get(c.name, [])
                    if r["name"] == tname and not r["ok"]
                ]
                if passes == 0 and len(fails) >= 4:
                    reaudit_items.append((tname, _build_test_context(oracle_code, tname, oracle_fn_map), "\n".join(fails[:2]), False))
            for tname in list(rt_fn_map):
                if tname in dropped_rt_names:
                    continue
                passes = sum(1 for c in w12_valid for r in all_rt_matrix.get(c.name, []) if r["name"] == tname and r["ok"])
                fails = [
                    f"[{c.name}] {r['err'][:240]}"
                    for c in w12_valid
                    for r in all_rt_matrix.get(c.name, [])
                    if r["name"] == tname and not r["ok"]
                ]
                if passes == 0 and len(fails) >= 4:
                    reaudit_items.append((tname, _build_test_context(combined_rt_code, tname, rt_fn_map), "\n".join(fails[:2]), True))

            if reaudit_items:
                re_verdicts = await _arbitrate_tests_strict(
                    client,
                    prob_clean,
                    [(t, ctx, err) for t, ctx, err, _ in reaudit_items[:6]],
                    skeptical_note=(
                        f"CRITICAL WARNING: 0 out of {len(w12_valid)} independent implementations across 2 waves "
                        "(including repair passes that read this exact test!) passed it. "
                        "Check for ANY typo, wrong hand calculation, or buggy helper."
                    ),
                )
                changed = False
                for tname, _, _, is_rt in reaudit_items:
                    if re_verdicts.get(tname) != "VALID":
                        if is_rt:
                            dropped_rt_names.add(tname)
                            changed = True
                        elif len(oracle_fn_map) - len(dropped_oracle) > 1 or re_verdicts.get(tname) == "INVALID":
                            dropped_oracle.add(tname)
                            trace.dropped_bad_oracle_tests.append(tname)
                            changed = True
                if changed:
                    all_w12 = trace.wave1_candidates + trace.wave2_candidates
                    _apply_matrix_scores(all_w12, all_oracle_matrix, dropped_oracle, is_redteam=False)
                    if combined_rt_code.strip():
                        _apply_matrix_scores(all_w12, all_rt_matrix, dropped_rt_names, is_redteam=True)

        # Conditional Wave-3 Surgical Repair (B=2, ONLY if best after W2 + re-audit is STILL not perfect!)
        best_after_w2 = sorted(trace.wave1_candidates + trace.wave2_candidates, key=_rank_key, reverse=True)[0]
        if (not best_after_w2.perfect) and best_after_w2.total_checks > 0:
            w3_failing = (best_after_w2.failed_tests + best_after_w2.redteam_failures)[:6]
            w3_fail_lines = [f"- {fn}: {best_after_w2.failure_details.get(fn, 'failed')[:350]}" for fn in w3_failing]
            w3_test_block = _collect_failing_contexts(best_after_w2, limit=5)
            w3_base_no_anchor = (
                f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
                f"PRIOR FAILURES TO AVOID:\n" + "\n".join(w3_fail_lines)
                + (f"\n\nEXACT FAILING TEST CODE:\n```python\n{w3_test_block[:4500]}\n```" if w3_test_block else "")
            )
            w3_context = (
                f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
                f"CURRENT BEST (`{best_after_w2.name}`, {best_after_w2.total_passed}/{best_after_w2.total_checks} CHECKS):\n"
                f"```python\n{best_after_w2.code[:9500]}\n```\n\n"
                f"EXACT REMAINING FAILURES TO FIX:\n" + "\n".join(w3_fail_lines)
                + (f"\n\nEXACT FAILING TEST CODE:\n```python\n{w3_test_block[:4500]}\n```" if w3_test_block else "")
            )
            w3_roles = [
                ("w3_surgical_fix", skills.card("repair_surgical"), 0.15, 2101, think_code + 500, True),
                ("w3_fresh_alt", skills.card("race_alt"), 0.45, 2202, think_code + 550, False),
            ]
            w3_res = await _call_batch(
                client,
                [
                    CallSpec(
                        messages=[
                            {"role": "system", "content": shared_sys},
                            {
                                "role": "user",
                                "content": f"{(w3_context if include_ref else w3_base_no_anchor)}\n\nREPAIR ROLE ({name}):\n{card_text}",
                            },
                        ],
                        tag=name,
                        max_tokens=tb + 3500,
                        temperature=temp,
                        seed=seed,
                        enable_thinking=True,
                        thinking_budget=tb,
                        loop_guard=True,
                    )
                    for name, card_text, temp, seed, tb, include_ref in w3_roles
                ],
            )
            w3_cands = _parse_candidates(
                [(n, c, t, s, b) for n, c, t, s, b, _ in w3_roles],
                w3_res,
                wave=3,
                starter_imports=starter_imports,
                starter_symbols=starter_symbols,
            )
            active_rt_cnt = len([n for n in rt_fn_map if n not in dropped_rt_names])
            kept_oracle_cnt = max(1, len([n for n in oracle_fn_map if n not in dropped_oracle]))
            w3_o_mat, w3_rt_mat = await _evaluate_wave(
                w3_cands, oracle_code, kept_oracle_cnt, combined_rt_code, active_rt_cnt, eff_timeout, stdin_mode=stdin_mode
            )
            _apply_matrix_scores(w3_cands, w3_o_mat, dropped_oracle, is_redteam=False)
            if combined_rt_code.strip() and active_rt_cnt > 0:
                _apply_matrix_scores(w3_cands, w3_rt_mat, dropped_rt_names, is_redteam=True)
            for cand in w3_cands:
                _emit_event(
                    on_event,
                    {
                        "engine": "code",
                        "event": "slot_done",
                        "wave": 3,
                        "slot": cand.name,
                        "passed": cand.total_passed,
                        "total": cand.total_checks,
                        "perfect": cand.perfect,
                        "runtime_ms": round(cand.runtime_ms, 2),
                        "latency_s": round(cand.latency_s, 3),
                    },
                )
            trace.wave2_candidates.extend(w3_cands)
            _analyze_behavioral_consensus(trace.wave1_candidates + trace.wave2_candidates)

    # ------------------------------------------------------------------
    # STAGE 3.5 (CodeForge v8): Sound-Oracle Brute-Force Differential Fuzzer
    # & Minimal Counterexample TIR Repair (0% false-positive gate!)
    # ------------------------------------------------------------------
    if (
        stdin_mode
        and pinned_samples
        and not external_test_code
        and enable_brute_fuzz
        and brute_fuzz_mode != "off"
        and can_stream
    ):
        all_now = trace.wave1_candidates + trace.wave2_candidates
        sample_passers = sorted(
            [c for c in all_now if c.perfect and c.code],
            key=_rank_key,
            reverse=True,
        )
        # Deduplicate top sample-passing candidates by code
        unique_passers: list[CodeCandidate] = []
        seen_p_codes: set[str] = set()
        for pc in sample_passers:
            key_c = pc.code.strip()
            if key_c not in seen_p_codes:
                seen_p_codes.add(key_c)
                unique_passers.append(pc)
            if len(unique_passers) >= 4:
                break

        # Smart-Triggered Sound Brute-Fuzzer (CodeForge v9):
        # Skip unconditional fuzzer calls when >=2 independent Wave-1 algorithms already pass
        # >=3 official samples cleanly with zero behavioral divergence (saving 1-3 calls on easy tasks),
        # while ALWAYS triggering on single survivors, thin <=2-sample prompts, Wave-2 rescues,
        # behavioral disagreement, or deep/"always" mode.
        _, passer_divs = _analyze_behavioral_consensus(unique_passers) if len(unique_passers) >= 2 else ({}, [])
        should_run_brute = bool(unique_passers) and (
            brute_fuzz_mode == "always"
            or deep
            or len(sample_passers) <= 1
            or trace.wave2_triggered
            or len(pinned_samples) <= 2
            or bool(passer_divs)
        )

        if should_run_brute:
            try:
                fuzz_res = await client.complete(
                    CallSpec(
                        messages=[
                            {"role": "system", "content": shared_sys},
                            {
                                "role": "user",
                                "content": f"PROBLEM:\n{prob_clean}\n\nPROTOCOL (v8_brute_fuzzer):\n{_V8_BRUTE_FUZZER_CARD}",
                            },
                        ],
                        tag="v8_brute_fuzzer",
                        max_tokens=2600,
                        temperature=0.20,
                        seed=4242,
                        enable_thinking=True,
                        thinking_budget=650,
                        loop_guard=True,
                    )
                )
            except Exception:
                fuzz_res = None

            if fuzz_res is not None and fuzz_res.ok:
                fuzz_code = extract_python_code(fuzz_res.content)
                sound, oracle_pairs, _fuzz_err = await asyncio.to_thread(
                    _run_v8_brute_oracle_sandbox, fuzz_code, pinned_samples, 12.0
                )
                if sound and len(oracle_pairs) >= 5:
                    trace.v8_brute_checked = True
                    eval_results = await asyncio.gather(
                        *(
                            asyncio.to_thread(_eval_candidate_on_v8_pairs, pc.code, oracle_pairs, 18.0)
                            for pc in unique_passers
                        )
                    )
                    passer_scores: list[tuple[CodeCandidate, int, int, Optional[dict[str, str]]]] = [
                        (pc, p_cnt, t_cnt, ce) for pc, (p_cnt, t_cnt, ce) in zip(unique_passers, eval_results)
                    ]
                    best_fuzz_pass = max(p for _, p, _, _ in passer_scores)
                    total_fuzz = passer_scores[0][2]
                    perfect_fuzzers = [pc for pc, p, t, _ in passer_scores if p == t and t > 0]

                    if perfect_fuzzers and len(perfect_fuzzers) < len(unique_passers):
                        # Sound brute-force oracle separated correct vs buggy sample-passers!
                        perf_set = {id(pc) for pc in perfect_fuzzers}
                        for pc, p, t, ce in passer_scores:
                            if id(pc) in perf_set:
                                pc.diff_counterexample_wins += 2
                            else:
                                pc.diff_counterexample_losses += 2
                                if ce:
                                    pc.failure_details["v8_brute_ce"] = (
                                        f"inp={ce['inp'][:120]!r} exp={ce['exp'][:80]!r} got={ce['got'][:80]!r}"
                                    )
                    elif not perfect_fuzzers:
                        # ALL sample-passing candidates failed >=1 sound brute-force test!
                        # Pick leader with highest brute pass count and repair with exact minimal counterexample.
                        passer_scores.sort(key=lambda item: (item[1], _rank_key(item[0])), reverse=True)
                        leader_cand, leader_p, leader_t, leader_ce = passer_scores[0]
                        if leader_ce is not None:
                            trace.wave2_triggered = True
                            trace.graveyard.append(
                                f"[v8_brute_fuzzer] Proven counterexample killed {leader_cand.name} "
                                f"({leader_p}/{leader_t}): got={leader_ce['got'][:100]!r} exp={leader_ce['exp'][:100]!r}"
                            )
                            ce_prompt = (
                                f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
                                f"BUGGY CANDIDATE (`{leader_cand.name}` — passed official samples, FAILED {leader_t - leader_p}/{leader_t} "
                                f"verified small brute-force tests):\n```python\n{leader_cand.code[:7500]}\n```\n\n"
                                f"MINIMAL PROVEN COUNTEREXAMPLE (verified by sample-validated brute-force oracle):\n"
                                f"INPUT:\n```\n{leader_ce['inp']}\n```\n"
                                f"EXPECTED OUTPUT:\n```\n{leader_ce['exp']}\n```\n"
                                f"YOUR BUGGY OUTPUT:\n```\n{leader_ce['got']}\n```\n\n"
                                f"VERIFIED SMALL-N BRUTE-FORCE REFERENCE (correct logic, slow on large N):\n"
                                f"```python\n{fuzz_code[:3000]}\n```\n\n"
                                "TASK: Diagnose WHY the candidate disagrees with the brute-force reference on this exact input "
                                "(off-by-one, zero/boundary case, wrong greedy/DP transition, missing edge condition, or modular bug), "
                                "and write a clean, fast O(N log N)/O(N) Python 3 solution that passes BOTH maximum constraints AND "
                                "this counterexample. Output ONLY one complete fenced ```python``` block."
                            )
                            ce_roles = [
                                ("v8_ce_surgical", skills.card("repair_surgical"), 0.15, 3101, think_code + 300),
                                ("v8_ce_rewrite", skills.card("race_alt"), 0.45, 3202, think_code + 350),
                            ]
                            ce_res = await _call_batch(
                                client,
                                [
                                    CallSpec(
                                        messages=[
                                            {"role": "system", "content": shared_sys},
                                            {"role": "user", "content": f"{ce_prompt}\n\nROLE ({rname}):\n{rcard}"},
                                        ],
                                        tag=rname,
                                        max_tokens=rtb + 3000,
                                        temperature=rtemp,
                                        seed=rseed,
                                        enable_thinking=True,
                                        thinking_budget=rtb,
                                        loop_guard=True,
                                    )
                                    for rname, rcard, rtemp, rseed, rtb in ce_roles
                                ],
                            )
                            ce_cands = _parse_candidates(
                                ce_roles,
                                ce_res,
                                wave=3,
                                starter_imports=starter_imports,
                                starter_symbols=starter_symbols,
                            )
                            kept_oracle_cnt = max(1, len([n for n in oracle_fn_map if n not in dropped_oracle]))
                            ce_o_mat, _ = await _evaluate_wave(
                                ce_cands, oracle_code, kept_oracle_cnt, "", 0, eff_timeout, stdin_mode=stdin_mode
                            )
                            _apply_matrix_scores(ce_cands, ce_o_mat, dropped_oracle, is_redteam=False)

                            # Evaluate sample-passing repaired candidates against ALL sound brute-force pairs!
                            ce_valid = [c for c in ce_cands if c.perfect and c.code]
                            if ce_valid:
                                ce_evals = await asyncio.gather(
                                    *(
                                        asyncio.to_thread(_eval_candidate_on_v8_pairs, c.code, oracle_pairs, 18.0)
                                        for c in ce_valid
                                    )
                                )
                                promoted_any = False
                                for c_rep, (rp, rt, _rce) in zip(ce_valid, ce_evals):
                                    if rp > best_fuzz_pass:
                                        c_rep.diff_counterexample_wins += (3 if rp == rt else 2)
                                        promoted_any = True
                                        trace.v8_brute_ce_fixed = True
                                        trace.repair_trajectories.append({
                                            "stage": "counterexample_repair",
                                            "language": "python",
                                            "problem": prob_clean[:4000],
                                            "initial_code": leader_cand.code,
                                            "feedback": (
                                                f"MINIMAL PROVEN COUNTEREXAMPLE ({leader_p}/{leader_t} brute tests):\n"
                                                f"INPUT: {leader_ce['inp'][:400]}\n"
                                                f"EXPECTED: {leader_ce['exp'][:200]}\n"
                                                f"GOT: {leader_ce['got'][:200]}"
                                            ),
                                            "repaired_code": c_rep.code,
                                            "initial_passed": False,
                                            "repaired_passed": rp == rt,
                                            "initial_clean": leader_cand.is_clean,
                                            "repaired_clean": len(check_python_hygiene(c_rep.code)) == 0,
                                        })
                                    else:
                                        c_rep.diff_counterexample_losses += 2
                                if promoted_any:
                                    for pc, _, _, _ in passer_scores:
                                        pc.diff_counterexample_losses += 1
                            trace.wave2_candidates.extend(ce_cands)

    # ------------------------------------------------------------------
    # STAGE 4 (CodeForge v9): Zero-FP Python Hygiene Gate & Clean-Code TIR Repair
    # ------------------------------------------------------------------
    all_final_cands = trace.wave1_candidates + trace.wave2_candidates
    if enable_clean_gate:
        for cand in all_final_cands:
            if cand.code and cand.syntax_error is None:
                cand.clean_warnings = check_python_hygiene(cand.code)
                cand.is_clean = len(cand.clean_warnings) == 0

    ranked_pre_clean = sorted(all_final_cands, key=_rank_key, reverse=True)
    if (
        enable_clean_gate
        and max_clean_repairs > 0
        and can_stream
        and ranked_pre_clean
        and ranked_pre_clean[0].perfect
        and not ranked_pre_clean[0].is_clean
        and ranked_pre_clean[0].clean_warnings
    ):
        dirty_leader = ranked_pre_clean[0]
        warn_text = "\n".join(f"- {w}" for w in dirty_leader.clean_warnings[:8])
        clean_user = (
            f"PROBLEM:\n{prob_clean}{stdin_impl_note}\n\n"
            f"PASSING IMPLEMENTATION WITH STATIC WARNINGS (`{dirty_leader.name}`):\n"
            f"```python\n{dirty_leader.code[:7500]}\n```\n\n"
            f"STATIC HYGIENE WARNINGS TO ELIMINATE:\n{warn_text}\n\n"
            "TASK: Remove EVERY warning above while preserving exact behavior, signatures, and performance. "
            "Output ONLY one complete fenced ```python``` block."
        )
        try:
            clean_res = await client.complete(
                CallSpec(
                    messages=[
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": clean_user},
                    ],
                    tag="v9_clean_repair",
                    max_tokens=2900,
                    temperature=0.1,
                    seed=9091,
                    enable_thinking=True,
                    thinking_budget=350,
                    loop_guard=True,
                )
            )
        except Exception:
            clean_res = None
        if clean_res is not None and clean_res.ok:
            c_rep = _parse_candidates(
                [("v9_clean_repair", "", 0.1, 9091, 350)],
                [clean_res],
                wave=3,
                starter_imports=starter_imports,
                starter_symbols=starter_symbols,
            )[0]
            kept_oracle_cnt = max(1, len([n for n in oracle_fn_map if n not in dropped_oracle]))
            c_o_mat, _ = await _evaluate_wave(
                [c_rep], oracle_code, kept_oracle_cnt, "", 0, eff_timeout, stdin_mode=stdin_mode
            )
            _apply_matrix_scores([c_rep], c_o_mat, dropped_oracle, is_redteam=False)
            if c_rep.code and c_rep.syntax_error is None:
                c_rep.clean_warnings = check_python_hygiene(c_rep.code)
                c_rep.is_clean = len(c_rep.clean_warnings) == 0
            # Inherit proven counterexample standing ONLY if clean repair still passes every test
            if c_rep.perfect and c_rep.is_clean and c_rep.total_passed >= dirty_leader.total_passed:
                c_rep.diff_counterexample_wins = dirty_leader.diff_counterexample_wins
                c_rep.diff_counterexample_losses = dirty_leader.diff_counterexample_losses
                c_rep.diff_majority_hits = dirty_leader.diff_majority_hits
                trace.wave2_candidates.append(c_rep)
                trace.clean_repairs_used += 1
                trace.repair_trajectories.append({
                    "stage": "compiler_clean_repair",
                    "language": "python",
                    "problem": prob_clean[:4000],
                    "initial_code": dirty_leader.code,
                    "feedback": f"STATIC HYGIENE WARNINGS:\n{warn_text}",
                    "repaired_code": c_rep.code,
                    "initial_passed": True,
                    "repaired_passed": True,
                    "initial_clean": False,
                    "repaired_clean": True,
                })

    # ------------------------------------------------------------------
    # FINAL SELECTION: Ranked Best + Runtime/TLE-Aware Consensus-Respecting Tie-Break
    # ------------------------------------------------------------------
    ranked_all = sorted(trace.wave1_candidates + trace.wave2_candidates, key=_rank_key, reverse=True)
    winner = ranked_all[0]
    winner_ce_net = winner.diff_counterexample_wins - winner.diff_counterexample_losses
    winner_tier = _runtime_tier(winner.runtime_ms) if winner.perfect else 0

    # Strictly preserve Behavioral Differential Consensus, Counterexample Adjudication,
    # and Runtime/TLE-tier dominance: a minority, counterexample-losing, or TLE-risk
    # candidate may NEVER hijack the pairwise tie-break!
    top_tied = [
        c
        for c in ranked_all
        if c.syntax_error is None
        and c.fatal_error is None
        and c.redteam_fatal is None
        and c.total_passed == winner.total_passed
        and (len(c.failed_tests) + len(c.redteam_failures)) == (len(winner.failed_tests) + len(winner.redteam_failures))
        and (c.diff_counterexample_wins - c.diff_counterexample_losses) == winner_ce_net
        and c.diff_majority_hits == winner.diff_majority_hits
        and ((_runtime_tier(c.runtime_ms) if c.perfect else 0) == winner_tier)
        and c.is_clean == winner.is_clean
    ]
    unique_tied: list[CodeCandidate] = []
    seen_codes: set[str] = set()
    for c in top_tied:
        norm_c = c.code.strip()
        if norm_c and norm_c not in seen_codes:
            seen_codes.add(norm_c)
            unique_tied.append(c)

    if len(unique_tied) >= 2:
        # Break true behavioral ties by starter-API faithfulness, runtime tier, then Occam's Razor (code compactness)
        unique_tied.sort(
            key=lambda c: (
                -round(c.starter_api_score, 3),
                -(_runtime_tier(c.runtime_ms) if c.perfect else 0),
                len(c.code),
                c.runtime_ms,
            )
        )
        champ = unique_tied[0]
        fastpath_consensus_skip = bool(
            trace.early_aborted_slots > 0
            or (unanimous_behavioral_fastpath and (bool(external_test_code) or pinned_sample_mode))
        )
        can_pairwise = callable(getattr(client, "pairwise_vote", None))
        for challenger in unique_tied[1:3]:
            same_api = round(challenger.starter_api_score, 3) == round(champ.starter_api_score, 3)
            if (
                fastpath_consensus_skip
                or _has_identical_behavioral_fingerprint(champ, challenger, min_cases=2)
                or not can_pairwise
            ):
                if champ.perfect and challenger.perfect and same_api and _is_significantly_faster(challenger, champ):
                    champ = challenger
                trace.pairwise_tiebreak_skipped += 1
                continue
            p_ab = (
                f"PROBLEM:\n{prob_clean}\n\n"
                f"CANDIDATE A (`{champ.name}`, {len(champ.code)} chars, {champ.runtime_ms:.1f}ms):\n```python\n{champ.code[:7500]}\n```\n\n"
                f"CANDIDATE B (`{challenger.name}`, {len(challenger.code)} chars, {challenger.runtime_ms:.1f}ms):\n```python\n{challenger.code[:7500]}\n```\n\n"
                "Both passed all automated tests. Which implementation is strictly MORE faithful to the exact specification, "
                "starter imports/signatures, and return formats — WITHOUT inventing unrequested exceptions, path transformations, "
                "or over-engineered deviations, while still handling real spec edge cases? Reply A or B."
            )
            p_ba = (
                f"PROBLEM:\n{prob_clean}\n\n"
                f"CANDIDATE A (`{challenger.name}`, {len(challenger.code)} chars, {challenger.runtime_ms:.1f}ms):\n```python\n{challenger.code[:7500]}\n```\n\n"
                f"CANDIDATE B (`{champ.name}`, {len(champ.code)} chars, {champ.runtime_ms:.1f}ms):\n```python\n{champ.code[:7500]}\n```\n\n"
                "Both passed all automated tests. Which implementation is strictly MORE faithful to the exact specification, "
                "starter imports/signatures, and return formats — WITHOUT inventing unrequested exceptions, path transformations, "
                "or over-engineered deviations, while still handling real spec edge cases? Reply A or B."
            )
            if await client.pairwise_vote(p_ab, p_ba, tag_prefix="code_judge") == "B":
                champ = challenger
        winner = champ

    w1_first = trace.wave1_candidates[0]
    if (
        winner.syntax_error is None
        and winner.fatal_error is None
        and winner.redteam_fatal is None
        and winner.total_passed > 0
        and (
            (winner.wave >= 2 and (winner.total_passed > best_w1.total_passed or (winner.perfect and not best_w1.perfect)))
            or (winner.name != w1_first.name and winner.total_passed > w1_first.total_passed)
        )
    ):
        trace.recovered_by_redteam_or_wave2 = True

    trace.verified = winner.perfect
    trace.winner_clean = winner.is_clean
    trace.winner_name = winner.name
    trace.winner_code = winner.code
    trace.wall_s = time.perf_counter() - t0
    _emit_event(
        on_event,
        {
            "engine": "code",
            "event": "done",
            "language": trace.target_language,
            "winner_name": trace.winner_name,
            "verified": trace.verified,
            "clean": trace.winner_clean,
            "unanimous_fastpath": trace.unanimous_fastpath,
            "sample_first_mode": trace.sample_first_mode,
            "early_aborted_slots": trace.early_aborted_slots,
            "wave2_triggered": trace.wave2_triggered,
            "wall_s": round(trace.wall_s, 3),
        },
    )
    return trace
