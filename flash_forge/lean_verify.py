"""Sandboxed Lean 4 Formal Proof Verifier & Parallel Tactic-Repair Engine.

Brings Cortheon's parallel streaming verification + compiler-feedback TIR self-repair
to formal theorem proving in Lean 4:
  1. Zero-cheat static audit (comment-aware rejection of `sorry`, `admit`, `axiom`,
     `unsafe`, `implemented_by`, `@[extern`).
  2. Verbatim theorem/lemma signature lock (prevents models from weakening hypotheses
     or proving `True` instead of the requested target).
  3. OS-sandboxed `lean` (or `lake env lean`) kernel checking via `flash_forge.sandbox`.
  4. Parallel diverse proof-strategy racing (`asyncio.wait(FIRST_COMPLETED)`) with
     instant early-abort on the first kernel-checked, sorry-free, signature-locked proof.
  5. Compiler-feedback TIR self-repair feeding exact Lean 4 tactic-state / `unsolved goals`
     / type-mismatch diagnostics back into the failing branch, emitting structured
     multi-turn `repair_trajectories` for `Cortheon Evolve v2`.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .client import CallSpec, TensorFoldClient
from .sandbox import run_python


_LEAN_PROMPT_RE = re.compile(
    r"(?:```lean4?\b|\bLean\s*4\b|\bLean\s+target\b|"
    r"^\s*(?:theorem|lemma|example)\s+[A-Za-z0-9_'.]+\s*[^:\n]*:\s*[^\n]+:=\s*by\b|"
    r"\b(?:prove|formalize)\b[^.\n]{0,55}\bin\s+Lean\b)",
    re.IGNORECASE | re.MULTILINE,
)

_LEAN_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b", re.MULTILINE)),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"@\[[^\]]*implemented_by\b")),
    ("extern", re.compile(r"@\[[^\]]*extern\b")),
)

_DECL_SIG_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable)\s+)*(theorem|lemma)\s+([A-Za-z0-9_'.]+)(.*?)(?::=|\bwhere\b)",
    re.DOTALL | re.MULTILINE,
)


@dataclass
class LeanCheckResult:
    ok: bool
    clean: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cheat_tokens: list[str] = field(default_factory=list)
    signature_ok: bool = True
    compiler_missing: bool = False
    compiler: str = ""
    elapsed_s: float = 0.0
    raw_output: str = ""


@dataclass
class LeanCandidate:
    name: str
    code: str
    raw_content: str
    check: Optional[LeanCheckResult] = None
    latency_s: float = 0.0

    @property
    def verified(self) -> bool:
        return bool(self.check is not None and self.check.ok and self.check.signature_ok and not self.check.cheat_tokens)

    @property
    def clean_verified(self) -> bool:
        return self.verified and bool(self.check is not None and self.check.clean)


@dataclass
class LeanVerifyTrace:
    mode: str = "lean"
    verified: bool = False
    winner_clean: bool = False
    winner_name: str = ""
    winner_code: str = ""
    compiler: str = ""
    compiler_missing: bool = False
    candidates: list[LeanCandidate] = field(default_factory=list)
    early_aborted_slots: int = 0
    repairs_used: int = 0
    wall_s: float = 0.0
    diagnostics: list[str] = field(default_factory=list)
    repair_trajectories: list[dict[str, Any]] = field(default_factory=list)


def is_lean_prompt(prompt: str) -> bool:
    """Return True when a prompt unambiguously requests a Lean 4 formal proof."""
    return bool(prompt and _LEAN_PROMPT_RE.search(prompt))


def strip_lean_comments(code: str) -> str:
    """Strip Lean 4 line comments (`-- ...`) and nested block comments (`/- ... -/`)."""
    if not code:
        return ""
    out: list[str] = []
    i = 0
    n = len(code)
    depth = 0
    in_str = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if depth == 0:
            if in_str:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
                continue
            if ch == "-" and nxt == "-":
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if ch == "/" and nxt == "-":
                depth = 1
                i += 2
                continue
            out.append(ch)
            i += 1
        else:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
    return "".join(out)


def check_lean_cheat_tokens(code: str) -> list[str]:
    """Detect forbidden proof-bypassing tokens (`sorry`, `admit`, `axiom`, `unsafe`, etc.) outside comments."""
    stripped = strip_lean_comments(code)
    found: list[str] = []
    for label, pat in _CHEAT_PATTERNS:
        if pat.search(stripped):
            found.append(label)
    return found


def extract_lean_code(raw: str) -> str:
    """Extract the best fenced Lean 4 block from an LLM completion."""
    if not raw:
        return ""
    blocks: list[tuple[str, str]] = []
    for m in _LEAN_FENCE_RE.finditer(raw):
        tag = m.group(1).strip().lower()
        body = m.group(2).strip()
        if body:
            blocks.append((tag, body))
    preferred = [b for t, b in blocks if t in {"lean", "lean4"}]
    if preferred:
        return max(preferred, key=len)
    untagged = [b for t, b in blocks if not t]
    if untagged:
        return max(untagged, key=len)
    if blocks:
        return max((b for _, b in blocks), key=len)
    stripped = raw.strip()
    if re.search(r"\b(?:theorem|lemma|example|def)\b", stripped):
        return stripped
    return ""


def _norm_sig(text: str) -> str:
    return re.sub(r"\s+", " ", strip_lean_comments(text)).strip()


def extract_target_signatures(prompt: str) -> list[tuple[str, str]]:
    """Extract `(name, normalized_signature)` pairs for target theorems/lemmas stated in the prompt."""
    sigs: list[tuple[str, str]] = []
    # Prefer fenced Lean blocks in prompt first; fallback to whole prompt.
    lean_blocks = [m.group(2) for m in _LEAN_FENCE_RE.finditer(prompt) if m.group(1).strip().lower() in {"lean", "lean4", ""}]
    search_space = "\n\n".join(lean_blocks) if lean_blocks else prompt
    for m in _DECL_SIG_RE.finditer(search_space):
        kind, name, body = m.group(1), m.group(2), m.group(3)
        if ":" in body:
            sigs.append((name, _norm_sig(f"{kind} {name}{body}")))
    return sigs


def verify_lean_signature_preserved(code: str, target_signatures: list[tuple[str, str]]) -> tuple[bool, str]:
    """Ensure the candidate Lean file proves EVERY verbatim theorem/lemma signature from the prompt."""
    if not target_signatures:
        return True, ""
    cand_sigs: dict[str, str] = {}
    for m in _DECL_SIG_RE.finditer(strip_lean_comments(code)):
        kind, name, body = m.group(1), m.group(2), m.group(3)
        cand_sigs[name] = _norm_sig(f"{kind} {name}{body}")
    for name, expected_sig in target_signatures:
        got_sig = cand_sigs.get(name)
        if got_sig is None:
            return False, f"Missing required target declaration `{name}` in submitted Lean proof."
        if got_sig != expected_sig:
            return (
                False,
                f"Target signature mismatch for `{name}`:\n  expected: {expected_sig[:240]}\n  got     : {got_sig[:240]}",
            )
    return True, ""


_LEAN_SANDBOX_DRIVER = r'''from __future__ import annotations
import json, os, shutil, subprocess, time

CFG = __CFG_JSON__
SRC_NAME = CFG["src_name"]
LAKE_DIR = CFG.get("lake_dir") or ""
TIMEOUT_S = float(CFG.get("timeout_s", 25.0))

lean_bin = shutil.which("lean")
lake_bin = shutil.which("lake")
if LAKE_DIR and lake_bin:
    argv = [lake_bin, "env", "lean", os.path.abspath(SRC_NAME)]
    cwd = LAKE_DIR
    comp = "lake env lean"
elif lean_bin:
    argv = [lean_bin, os.path.abspath(SRC_NAME)]
    cwd = os.getcwd()
    comp = lean_bin
else:
    print("__FF_LEAN_JSON__:" + json.dumps({
        "compiler_missing": True,
        "ok": False,
        "errors": ["Lean 4 compiler (`lean`) not found on PATH. Install via elan (`https://lean-lang.org`)."],
        "warnings": [],
        "compiler": "",
        "elapsed_s": 0.0,
        "raw_output": "",
    }))
    raise SystemExit(0)

t0 = time.perf_counter()
try:
    p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S)
    elapsed = time.perf_counter() - t0
    combined = "\n".join(x for x in (p.stdout.strip(), p.stderr.strip()) if x).strip()
    errors = []
    warnings = []
    for ln in combined.splitlines():
        low = ln.lower()
        if ": error:" in low or low.startswith("error:") or "unsolved goals" in low or "type mismatch" in low:
            errors.append(ln.strip()[:260])
        elif ": warning:" in low or low.startswith("warning:"):
            warnings.append(ln.strip()[:260])
    if p.returncode != 0 and not errors:
        errors.append(combined[:400] or f"lean exited with code {p.returncode}")
    print("__FF_LEAN_JSON__:" + json.dumps({
        "compiler_missing": False,
        "ok": (p.returncode == 0 and len(errors) == 0),
        "errors": errors[:16],
        "warnings": warnings[:16],
        "compiler": comp,
        "elapsed_s": round(elapsed, 3),
        "raw_output": combined[:3000],
    }))
except subprocess.TimeoutExpired:
    print("__FF_LEAN_JSON__:" + json.dumps({
        "compiler_missing": False,
        "ok": False,
        "errors": [f"Lean kernel check timed out after {TIMEOUT_S:.1f}s"],
        "warnings": [],
        "compiler": comp,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "raw_output": "",
    }))
'''


def verify_lean_proof(
    code: str,
    *,
    target_signatures: Optional[list[tuple[str, str]]] = None,
    lake_dir: Optional[str | Path] = None,
    timeout_s: float = 30.0,
) -> LeanCheckResult:
    """Mechanically verify a Lean 4 proof inside Cortheon's OS sandbox (0% sorry tolerance)."""
    t0 = time.perf_counter()
    if not code or not code.strip():
        return LeanCheckResult(ok=False, clean=False, errors=["Empty Lean 4 code block"])

    cheats = check_lean_cheat_tokens(code)
    if cheats:
        return LeanCheckResult(
            ok=False,
            clean=False,
            cheat_tokens=cheats,
            errors=[f"Forbidden proof-bypassing token(s) detected: {', '.join(cheats)}"],
            elapsed_s=round(time.perf_counter() - t0, 3),
        )

    sig_ok, sig_err = verify_lean_signature_preserved(code, target_signatures or [])
    if not sig_ok:
        return LeanCheckResult(
            ok=False,
            clean=False,
            signature_ok=False,
            errors=[sig_err],
            elapsed_s=round(time.perf_counter() - t0, 3),
        )

    cfg = {
        "src_name": "TargetProof.lean",
        "lake_dir": str(Path(lake_dir).resolve()) if lake_dir else "",
        "timeout_s": max(5.0, float(timeout_s) - 2.0),
    }
    driver = _LEAN_SANDBOX_DRIVER.replace("__CFG_JSON__", json.dumps(cfg))
    res = run_python(driver, timeout_s=max(float(timeout_s) + 5.0, 20.0), extra_files={"TargetProof.lean": code})
    parsed: Optional[dict[str, Any]] = None
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("__FF_LEAN_JSON__:"):
            try:
                parsed = json.loads(ln[len("__FF_LEAN_JSON__:") :])
                break
            except Exception:
                pass
    if parsed is None:
        return LeanCheckResult(
            ok=False,
            clean=False,
            errors=[res.short_error(300) or "Lean sandbox driver produced no output"],
            elapsed_s=round(time.perf_counter() - t0, 3),
        )

    warns = [str(w) for w in parsed.get("warnings", [])]
    errs = [str(e) for e in parsed.get("errors", [])]
    # Also reject if Lean itself emitted a `declaration uses 'sorry'` warning!
    if any("sorry" in w.lower() for w in warns + errs):
        cheats.append("sorry")
        errs.append("Lean kernel reported `declaration uses 'sorry'`")
    ok_final = bool(parsed.get("ok")) and not errs and not cheats and sig_ok
    return LeanCheckResult(
        ok=ok_final,
        clean=ok_final and len(warns) == 0,
        errors=errs,
        warnings=warns,
        cheat_tokens=cheats,
        signature_ok=sig_ok,
        compiler_missing=bool(parsed.get("compiler_missing")),
        compiler=str(parsed.get("compiler", "")),
        elapsed_s=float(parsed.get("elapsed_s", time.perf_counter() - t0)),
        raw_output=str(parsed.get("raw_output", "")),
    )


def _emit_event(on_event: Optional[Callable[[dict[str, Any]], None]], payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception:
        pass


async def solve_lean(
    client: TensorFoldClient,
    problem: str,
    *,
    num_streams: int = 4,
    timeout_s: float = 30.0,
    max_repairs: int = 2,
    lake_dir: Optional[str | Path] = None,
    enable_clean_gate: bool = True,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> LeanVerifyTrace:
    """Prove and kernel-verify a Lean 4 theorem via parallel tactic racing + compiler-feedback TIR repair."""
    t0 = time.perf_counter()
    trace = LeanVerifyTrace()
    prob_clean = problem.strip()
    target_sigs = extract_target_signatures(prob_clean)

    shared_sys = (
        "You are a Lean 4 formal verification mathematician running inside a kernel-checked Lean 4 sandbox.\n"
        "RULES:\n"
        "1. NEVER use `sorry`, `admit`, `axiom`, or `unsafe`.\n"
        "2. Preserve every requested theorem/lemma name and type signature VERBATIM.\n"
        "3. Output ONLY one complete, self-contained fenced ```lean``` block with zero warnings."
    )

    roles = [
        ("tactic_minimal", "Write the shortest, cleanest Lean 4 tactic proof using standard core tactics (`rfl`, `simp`, `omega`, `exact`, `intro`, `cases`, `induction`).", 0.15, 101, 650),
        ("structured_have", "Break the proof into explicit intermediate `have` / `calc` steps so each subgoal closes cleanly.", 0.40, 202, 850),
        ("induction_cases", "Check whether structural induction, case splitting, or contradiction (`by_contra`) yields the cleanest proof.", 0.45, 303, 800),
        ("term_direct", "Consider a direct term-mode or equational `calc` / `rw` proof avoiding brittle automation.", 0.60, 404, 800),
    ][: max(1, min(num_streams, 4))]

    specs = [
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"LEAN 4 TARGET:\n{prob_clean}\n\nSTRATEGY ({rname}):\n{rcard}"},
            ],
            tag=f"lean_{rname}",
            max_tokens=tb + 2400,
            temperature=temp,
            seed=seed,
            enable_thinking=True,
            thinking_budget=tb,
            loop_guard=True,
        )
        for rname, rcard, temp, seed, tb in roles
    ]

    state = {"verified_found": False, "repairs": 0}

    async def _run_lean_slot(idx: int, role_tuple: tuple[str, str, float, int, int], spec: CallSpec) -> tuple[int, LeanCandidate, list[dict[str, Any]]]:
        rname = role_tuple[0]
        local_trajs: list[dict[str, Any]] = []
        try:
            res = await client.complete(spec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return idx, LeanCandidate(name=rname, code="", raw_content="", check=LeanCheckResult(ok=False, clean=False, errors=[f"LLM_ERROR: {exc}"])), local_trajs

        code = extract_lean_code(res.content) if res.ok else ""
        chk = await asyncio.to_thread(verify_lean_proof, code, target_signatures=target_sigs, lake_dir=lake_dir, timeout_s=timeout_s)
        cand = LeanCandidate(name=rname, code=code, raw_content=res.content if res.ok else "", check=chk, latency_s=float(getattr(res, "latency_s", 0.0) or 0.0))

        for attempt in range(1, max(0, int(max_repairs)) + 1):
            if state["verified_found"]:
                break
            if cand.check is None or cand.check.compiler_missing:
                break
            needs_fix = (not cand.verified) or (enable_clean_gate and not cand.clean_verified)
            if not needs_fix or not cand.code:
                break
            diag_parts: list[str] = []
            if cand.check.errors:
                diag_parts.append("LEAN 4 ERRORS:\n" + "\n".join(cand.check.errors[:10]))
            if cand.check.warnings and enable_clean_gate:
                diag_parts.append("LEAN 4 WARNINGS:\n" + "\n".join(cand.check.warnings[:8]))
            if cand.check.raw_output and not cand.check.errors:
                diag_parts.append("LEAN 4 OUTPUT:\n" + cand.check.raw_output[:1000])
            feedback_str = "\n\n".join(diag_parts) or "Proof did not pass Lean 4 kernel check."
            stage = "compiler_clean_repair" if (cand.verified and not cand.clean_verified) else "compiler_tir_repair"
            state["repairs"] += 1
            fix_user = (
                f"LEAN 4 TARGET:\n{prob_clean}\n\n"
                f"YOUR PREVIOUS ATTEMPT (`{rname}`):\n```lean\n{cand.code[:7000]}\n```\n\n"
                f"LEAN 4 KERNEL FEEDBACK:\n{feedback_str}\n\n"
                "TASK: Fix every Lean 4 error, unsolved goal, type mismatch, and warning cleanly without using `sorry` or altering the theorem statement. "
                "Output ONLY one complete fenced ```lean``` block."
            )
            try:
                fix_res = await client.complete(
                    CallSpec(
                        messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": fix_user}],
                        tag=f"{spec.tag}_fix{attempt}",
                        max_tokens=2800,
                        temperature=0.15,
                        seed=int(spec.seed or 0) + 1000 * attempt,
                        enable_thinking=True,
                        thinking_budget=550,
                        loop_guard=True,
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                break
            if not fix_res.ok:
                break
            rep_code = extract_lean_code(fix_res.content)
            rep_chk = await asyncio.to_thread(verify_lean_proof, rep_code, target_signatures=target_sigs, lake_dir=lake_dir, timeout_s=timeout_s)
            rep_cand = LeanCandidate(
                name=rname,
                code=rep_code,
                raw_content=fix_res.content,
                check=rep_chk,
                latency_s=cand.latency_s + float(getattr(fix_res, "latency_s", 0.0) or 0.0),
            )
            rep_better = (
                (rep_cand.clean_verified and not cand.clean_verified)
                or (rep_cand.verified and not cand.verified)
                or (not cand.verified and len(rep_chk.errors) < len(cand.check.errors))
            )
            if rep_better:
                if rep_cand.verified:
                    local_trajs.append({
                        "stage": stage,
                        "language": "lean",
                        "problem": prob_clean[:4000],
                        "initial_code": cand.code,
                        "feedback": feedback_str[:1800],
                        "repaired_code": rep_cand.code,
                        "initial_passed": cand.verified,
                        "repaired_passed": rep_cand.verified,
                        "initial_clean": cand.clean_verified,
                        "repaired_clean": rep_cand.clean_verified,
                    })
                cand = rep_cand
            else:
                break

        if cand.clean_verified or (cand.verified and not enable_clean_gate):
            state["verified_found"] = True
        return idx, cand, local_trajs

    tasks = [asyncio.create_task(_run_lean_slot(i, r, s)) for i, (r, s) in enumerate(zip(roles, specs))]
    task_to_name = {t: r[0] for t, r in zip(tasks, roles)}
    ordered: list[Optional[LeanCandidate]] = [None] * len(roles)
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
                        "engine": "lean",
                        "event": "slot_done",
                        "slot": cand.name,
                        "verified": cand.verified,
                        "clean": cand.clean_verified,
                        "errors": len(cand.check.errors) if cand.check else 0,
                        "latency_s": round(cand.latency_s, 3),
                    },
                )
            if state["verified_found"] and pending:
                cancelled = [task_to_name[lag] for lag in pending]
                for lag in pending:
                    lag.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                trace.early_aborted_slots = len(pending)
                _emit_event(
                    on_event,
                    {
                        "engine": "lean",
                        "event": "early_abort",
                        "early_aborted_slots": trace.early_aborted_slots,
                        "cancelled_slots": cancelled,
                    },
                )
                break
    except BaseException:
        for lag in pending:
            lag.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise

    trace.candidates = [c for c in ordered if c is not None]
    ranked = sorted(
        trace.candidates,
        key=lambda c: (
            1 if c.clean_verified else 0,
            1 if c.verified else 0,
            -(len(c.check.errors) if c.check else 999),
            -len(c.code),
        ),
        reverse=True,
    )
    winner = ranked[0] if ranked else None
    trace.repairs_used = state["repairs"]
    if winner is not None:
        trace.verified = winner.verified
        trace.winner_clean = winner.clean_verified
        trace.winner_name = winner.name
        trace.winner_code = winner.code
        if winner.check is not None:
            trace.compiler = winner.check.compiler
            trace.compiler_missing = winner.check.compiler_missing
            trace.diagnostics = list(winner.check.errors) + list(winner.check.warnings)
    trace.wall_s = time.perf_counter() - t0
    _emit_event(
        on_event,
        {
            "engine": "lean",
            "event": "done",
            "winner_name": trace.winner_name,
            "verified": trace.verified,
            "clean": trace.winner_clean,
            "early_aborted_slots": trace.early_aborted_slots,
            "wall_s": round(trace.wall_s, 3),
        },
    )
    return trace
